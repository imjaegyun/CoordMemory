from __future__ import annotations

"""Coordinate-supervised SFT training entry for coord_latent_memory_v1."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoProcessor

from data import DEFAULT_SOURCES, QwenEvidenceCollator, ViscotEvidenceDataset
from model import CoordLatentMemoryModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="/data/home/ijg2603/data/models/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--viscot_root", default="/data/home/ijg2603/data/datasets/cev_viscot/visual_cot")
    p.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    p.add_argument("--output_dir", default="other/coord_latent_memory_v1/outputs/full_viscot_qwen25_7b_lora")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=0, help="0 means full epoch schedule")
    p.add_argument("--max_samples_per_source", type=int, default=0, help="0 means use all usable rows")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--max_pixels", type=int, default=602112)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--bbox_loss_weight", type=float, default=1.0)
    p.add_argument("--giou_weight", type=float, default=2.0)
    p.add_argument("--answer_loss_weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2603)
    return p.parse_args()


def setup_distributed() -> tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return True, rank, world_size, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, 0, device


def is_main(rank: int) -> bool:
    return rank == 0


def move_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def reduce_metrics(metrics: dict[str, torch.Tensor], world_size: int) -> dict[str, float]:
    out = {}
    for k, v in metrics.items():
        t = v.detach().float()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            t = t / float(world_size)
        out[k] = float(t.item())
    return out


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    distributed, rank, world_size, local_rank, device = setup_distributed()
    torch.manual_seed(args.seed + rank)
    output_dir = Path(args.output_dir)
    if is_main(rank):
        output_dir.mkdir(parents=True, exist_ok=True)
        save_json(output_dir / "train_args.json", vars(args))

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    dataset = ViscotEvidenceDataset(
        root=args.viscot_root,
        sources=args.sources,
        split="train",
        max_samples_per_source=args.max_samples_per_source,
        seed=args.seed,
    )
    if is_main(rank):
        save_json(
            output_dir / "dataset_summary.json",
            {
                "num_samples": len(dataset),
                "source_counts": dataset.source_counts(),
                "sources": args.sources,
                "max_samples_per_source": args.max_samples_per_source,
            },
        )
        print(json.dumps({"dataset_samples": len(dataset), "source_counts": dataset.source_counts()}, ensure_ascii=False), flush=True)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if distributed else None
    collator = QwenEvidenceCollator(processor=processor, max_pixels=args.max_pixels)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0,
        collate_fn=collator,
        pin_memory=False,
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, args.grad_accum_steps)))
    planned_steps = int(math.ceil(float(args.epochs) * steps_per_epoch))
    max_steps = int(args.max_steps) if int(args.max_steps) > 0 else planned_steps

    model = CoordLatentMemoryModel(
        model_name_or_path=args.model_name_or_path,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bbox_loss_weight=args.bbox_loss_weight,
        giou_weight=args.giou_weight,
        answer_loss_weight=args.answer_loss_weight,
        torch_dtype=torch.bfloat16,
    ).to(device)
    if is_main(rank):
        model.print_trainable_parameters()
    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    warmup_steps = int(max_steps * args.warmup_ratio)

    def lr_for_step(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return args.learning_rate * float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return args.learning_rate * max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    if is_main(rank):
        print(json.dumps({"max_steps": max_steps, "steps_per_epoch": steps_per_epoch, "world_size": world_size}, ensure_ascii=False), flush=True)

    global_step = 0
    micro_step = 0
    best_iou = -1.0
    accum_metrics: dict[str, float] = {}
    accum_count = 0
    start = time.time()
    model.train()
    while global_step < max_steps:
        if sampler is not None:
            sampler.set_epoch(global_step)
        for batch in loader:
            batch = move_to_device(batch, device)
            result = model(batch)
            loss = result.loss / float(args.grad_accum_steps)
            loss.backward()
            reduced = reduce_metrics(result.metrics, world_size)
            for k, v in reduced.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v
            accum_count += 1
            micro_step += 1
            if micro_step % args.grad_accum_steps == 0:
                lr = lr_for_step(global_step)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if is_main(rank) and (global_step % args.logging_steps == 0 or global_step == 1):
                    metrics = {k: v / max(1, accum_count) for k, v in accum_metrics.items()}
                    metrics.update(
                        {
                            "step": global_step,
                            "micro_step": micro_step,
                            "lr": lr,
                            "elapsed_min": (time.time() - start) / 60.0,
                        }
                    )
                    print(json.dumps(metrics, ensure_ascii=False), flush=True)
                    with (output_dir / "train.log").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                    current_iou = float(metrics.get("selected_iou", 0.0))
                    if current_iou > best_iou:
                        best_iou = current_iou
                        module = model.module if isinstance(model, DDP) else model
                        module.save_cleanroom(output_dir / "best_checkpoint")
                        processor.save_pretrained(output_dir / "best_checkpoint" / "processor")
                        save_json(output_dir / "best_checkpoint" / "best_metrics.json", metrics)
                    accum_metrics = {}
                    accum_count = 0
                if is_main(rank) and args.save_steps > 0 and global_step % args.save_steps == 0:
                    module = model.module if isinstance(model, DDP) else model
                    module.save_cleanroom(output_dir / f"step_{global_step}")
                if global_step >= max_steps:
                    break
        if global_step >= max_steps:
            break

    if is_main(rank):
        module = model.module if isinstance(model, DDP) else model
        module.save_cleanroom(output_dir / "final_checkpoint")
        save_json(output_dir / "final_status.json", {"global_step": global_step, "best_iou": best_iou, "elapsed_min": (time.time() - start) / 60.0})
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
