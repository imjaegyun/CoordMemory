from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from qwen_vl_utils import process_vision_info

from boxes import to_coord1000, union_xyxy


DEFAULT_SOURCES = ("gqa", "vsr", "openimages", "visual7w", "cub", "flickr30k")


@dataclass
class EvidenceSample:
    sample_id: str
    dataset: str
    image_path: str
    question: str
    answer: str
    bbox: list[float]


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _dataset_aliases(name: str) -> list[str]:
    aliases = [name]
    if name == "visual7w":
        aliases.extend(["v7w", "visual7w"])
    if name == "v7w":
        aliases.extend(["visual7w", "v7w"])
    return list(dict.fromkeys(aliases))


def resolve_viscot_image(root: Path, dataset: str, image_name: str) -> Path | None:
    p = Path(image_name)
    if p.is_absolute() and p.exists():
        return p
    candidates: list[Path] = []
    for alias in _dataset_aliases(dataset):
        candidates.append(root / "cot_image_data" / alias / image_name)
        candidates.append(root / "cot_image_data" / "cot_image_data" / alias / image_name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


class ViscotEvidenceDataset(Dataset):
    def __init__(
        self,
        root: str,
        sources: str | list[str] = DEFAULT_SOURCES,
        split: str = "train",
        max_samples_per_source: int = 0,
        seed: int = 2603,
    ) -> None:
        self.root = Path(root)
        if isinstance(sources, str):
            sources = [s.strip() for s in sources.split(",") if s.strip()]
        self.sources = list(sources)
        self.split = split
        self.max_samples_per_source = int(max_samples_per_source)
        self.seed = int(seed)
        self.samples = self._load()

    def _load_source(self, source: str) -> list[EvidenceSample]:
        meta = self.root / "metadata" / f"{source}_cot_{self.split}.jsonl"
        if not meta.exists():
            raise FileNotFoundError(f"missing VisCoT metadata: {meta}")
        rows: list[EvidenceSample] = []
        for idx, row in enumerate(_read_jsonl(meta)):
            boxes = row.get("bboxs") or row.get("bboxes") or []
            width = float(row.get("width") or 0)
            height = float(row.get("height") or 0)
            bbox = union_xyxy(boxes, width=width, height=height)
            if bbox is None:
                continue
            image = row.get("image") or row.get("image_path")
            if not image:
                continue
            dataset_name = str(row.get("dataset") or source)
            image_path = resolve_viscot_image(self.root, dataset_name, str(image))
            if image_path is None:
                image_path = resolve_viscot_image(self.root, source, str(image))
            if image_path is None:
                continue
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or row.get("full_answer") or "").strip()
            if not question or not answer:
                continue
            sample_id = str(row.get("id") or row.get("sample_id") or f"{source}_{idx}")
            rows.append(
                EvidenceSample(
                    sample_id=sample_id,
                    dataset=dataset_name,
                    image_path=str(image_path),
                    question=question,
                    answer=answer,
                    bbox=bbox,
                )
            )
        if self.max_samples_per_source > 0 and len(rows) > self.max_samples_per_source:
            rng = random.Random(self.seed + hash(source) % 100000)
            rng.shuffle(rows)
            rows = rows[: self.max_samples_per_source]
        return rows

    def _load(self) -> list[EvidenceSample]:
        samples: list[EvidenceSample] = []
        for source in self.sources:
            part = self._load_source(source)
            samples.extend(part)
        if not samples:
            raise RuntimeError("no usable VisCoT evidence samples found")
        rng = random.Random(self.seed)
        rng.shuffle(samples)
        return samples

    def source_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.samples:
            counts[s.dataset] = counts.get(s.dataset, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> EvidenceSample:
        return self.samples[index]


def build_prompt(question: str) -> str:
    return (
        "Question: "
        + question
        + "\nFirst identify the minimum visual evidence region needed to answer. "
        + "Output exactly one normalized evidence box in the format "
        + "<region_start>[x1,y1,x2,y2]<region_end> using integer coordinates from 0 to 1000. "
        + "Then provide the final answer."
    )


def build_response(answer: str, bbox: list[float]) -> str:
    x1, y1, x2, y2 = to_coord1000(bbox)
    return f"<region_start>[{x1},{y1},{x2},{y2}]<region_end>\nAnswer: {answer}"


class QwenEvidenceCollator:
    def __init__(self, processor: Any, max_pixels: int = 602112) -> None:
        self.processor = processor
        self.max_pixels = int(max_pixels)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "right"

    def _messages(self, sample: EvidenceSample, with_response: bool) -> list[dict[str, Any]]:
        user = {
            "role": "user",
            "content": [
                {"type": "image", "image": sample.image_path, "max_pixels": self.max_pixels},
                {"type": "text", "text": build_prompt(sample.question)},
            ],
        }
        messages = [user]
        if with_response:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": build_response(sample.answer, sample.bbox)}]})
        return messages

    def __call__(self, batch: list[EvidenceSample]) -> dict[str, Any]:
        prompt_messages = [self._messages(sample, with_response=False) for sample in batch]
        full_messages = [self._messages(sample, with_response=True) for sample in batch]
        prompt_texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in prompt_messages
        ]
        full_texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in full_messages
        ]
        image_inputs, video_inputs = process_vision_info(full_messages)
        full_inputs = self.processor(
            text=full_texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        prompt_inputs = self.processor(
            text=prompt_texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        labels = full_inputs["input_ids"].clone()
        labels[full_inputs["attention_mask"] == 0] = -100
        prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1).long()
        for i, plen in enumerate(prompt_lengths.tolist()):
            labels[i, : min(plen, labels.size(1))] = -100
        full_inputs["labels"] = labels
        full_inputs["prompt_lengths"] = prompt_lengths.clamp(max=full_inputs["input_ids"].size(1))
        full_inputs["target_boxes"] = torch.tensor([s.bbox for s in batch], dtype=torch.float32)
        full_inputs["sample_ids"] = [s.sample_id for s in batch]
        full_inputs["datasets"] = [s.dataset for s in batch]
        return full_inputs

