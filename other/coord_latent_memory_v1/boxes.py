from __future__ import annotations

import torch


def clamp_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    x1 = x1.clamp(0.0, 1.0)
    y1 = y1.clamp(0.0, 1.0)
    x2 = x2.clamp(0.0, 1.0)
    y2 = y2.clamp(0.0, 1.0)
    nx1 = torch.minimum(x1, x2)
    ny1 = torch.minimum(y1, y2)
    nx2 = torch.maximum(x1, x2)
    ny2 = torch.maximum(y1, y2)
    return torch.stack([nx1, ny1, nx2, ny2], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    boxes = clamp_xyxy(boxes)
    wh = (boxes[..., 2:] - boxes[..., :2]).clamp(min=0.0)
    return wh[..., 0] * wh[..., 1]


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = clamp_xyxy(boxes1)
    boxes2 = clamp_xyxy(boxes2)
    lt = torch.maximum(boxes1[..., :2], boxes2[..., :2])
    rb = torch.minimum(boxes1[..., 2:], boxes2[..., 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(boxes1) + box_area(boxes2) - inter
    return inter / union.clamp(min=1e-6)


def generalized_box_iou_loss(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = clamp_xyxy(boxes1)
    boxes2 = clamp_xyxy(boxes2)
    iou = box_iou(boxes1, boxes2)
    lt = torch.minimum(boxes1[..., :2], boxes2[..., :2])
    rb = torch.maximum(boxes1[..., 2:], boxes2[..., 2:])
    wh = (rb - lt).clamp(min=0.0)
    enclosing = (wh[..., 0] * wh[..., 1]).clamp(min=1e-6)
    union = box_area(boxes1) + box_area(boxes2)
    inter = iou * union / (1.0 + iou).clamp(min=1e-6)
    true_union = (union - inter).clamp(min=1e-6)
    giou = iou - (enclosing - true_union) / enclosing
    return 1.0 - giou


def union_xyxy(boxes: list[list[float]], width: float, height: float) -> list[float] | None:
    if not boxes or width <= 0 or height <= 0:
        return None
    xs1, ys1, xs2, ys2 = [], [], [], []
    for box in boxes:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        xs1.append(x1)
        ys1.append(y1)
        xs2.append(x2)
        ys2.append(y2)
    if not xs1:
        return None
    return [
        min(xs1) / float(width),
        min(ys1) / float(height),
        max(xs2) / float(width),
        max(ys2) / float(height),
    ]


def to_coord1000(box: list[float]) -> list[int]:
    return [int(round(max(0.0, min(1.0, float(v))) * 1000.0)) for v in box]

