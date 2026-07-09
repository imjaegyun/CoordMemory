from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

from boxes import box_iou, clamp_xyxy, generalized_box_iou_loss


@dataclass
class ModelOutput:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


class CoordLatentMemoryModel(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        bbox_loss_weight: float = 1.0,
        giou_weight: float = 2.0,
        answer_loss_weight: float = 1.0,
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        try:
            self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
                attn_implementation="flash_attention_2",
            )
        except Exception as exc:
            print(f"flash_attention_2 load failed, falling back to sdpa: {exc}", flush=True)
            self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
                attn_implementation="sdpa",
            )
        self.vlm.config.use_cache = False
        try:
            self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            self.vlm.gradient_checkpointing_enable()
        lora_cfg = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.vlm = get_peft_model(self.vlm, lora_cfg)
        self.vlm.enable_input_require_grads()
        hidden = int(getattr(self.vlm.config, "hidden_size", self.vlm.base_model.config.hidden_size))
        self.region_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 4),
        )
        self.bbox_loss_weight = float(bbox_loss_weight)
        self.giou_weight = float(giou_weight)
        self.answer_loss_weight = float(answer_loss_weight)

    def print_trainable_parameters(self) -> None:
        self.vlm.print_trainable_parameters()
        extra = sum(p.numel() for p in self.region_head.parameters() if p.requires_grad)
        print(f"region_head trainable params: {extra}", flush=True)

    def forward(self, batch: dict[str, Any]) -> ModelOutput:
        target_boxes = batch.pop("target_boxes")
        prompt_lengths = batch.pop("prompt_lengths")
        batch.pop("sample_ids", None)
        batch.pop("datasets", None)
        outputs = self.vlm(**batch, output_hidden_states=True, return_dict=True)
        hidden = outputs.hidden_states[-1]
        idx = (prompt_lengths.to(hidden.device) - 1).clamp(min=0, max=hidden.size(1) - 1)
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), idx]
        pred_boxes = clamp_xyxy(torch.sigmoid(self.region_head(pooled.float()))).to(target_boxes.dtype)
        target_boxes = target_boxes.to(device=pred_boxes.device, dtype=pred_boxes.dtype)
        l1_loss = torch.nn.functional.l1_loss(pred_boxes, target_boxes)
        giou_loss = generalized_box_iou_loss(pred_boxes, target_boxes).mean()
        bbox_loss = l1_loss + self.giou_weight * giou_loss
        answer_loss = outputs.loss
        loss = self.answer_loss_weight * answer_loss + self.bbox_loss_weight * bbox_loss
        iou = box_iou(pred_boxes.detach(), target_boxes.detach()).mean()
        metrics = {
            "loss": loss.detach(),
            "answer_loss": answer_loss.detach(),
            "bbox_l1": l1_loss.detach(),
            "bbox_giou_loss": giou_loss.detach(),
            "bbox_loss": bbox_loss.detach(),
            "selected_iou": iou.detach(),
        }
        return ModelOutput(loss=loss, metrics=metrics)

    def save_cleanroom(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.vlm.save_pretrained(path / "lora_adapter")
        torch.save(self.region_head.state_dict(), path / "region_head.pt")
