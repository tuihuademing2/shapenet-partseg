"""ShapeNetPart instance and class mean-IoU metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from pointseg.constants import CATEGORY_NAMES, NUM_CATEGORIES, parts_for_category


def shape_part_iou(
    predictions: torch.Tensor, targets: torch.Tensor, category_ids: torch.Tensor
) -> torch.Tensor:
    """Calculate one mean part IoU per shape using only legal category parts."""

    if predictions.shape != targets.shape or predictions.ndim != 2:
        raise ValueError("predictions and targets must both have shape [B,N]")
    if category_ids.shape != (predictions.shape[0],):
        raise ValueError("category_ids must have shape [B]")

    values: list[torch.Tensor] = []
    for prediction, target, category_id in zip(predictions, targets, category_ids, strict=True):
        part_ious: list[torch.Tensor] = []
        for part in parts_for_category(int(category_id.item())):
            predicted = prediction == part
            actual = target == part
            union = (predicted | actual).sum()
            if union.item() == 0:
                part_ious.append(torch.ones((), dtype=torch.float64, device=targets.device))
            else:
                intersection = (predicted & actual).sum()
                part_ious.append(intersection.to(torch.float64) / union)
        values.append(torch.stack(part_ious).mean())
    return torch.stack(values)


@dataclass
class PartSegmentationMetrics:
    """Accumulate shape IoUs without bias from variable batch sizes."""

    shape_iou_sum: float = 0.0
    shape_count: int = 0
    category_iou_sum: np.ndarray = field(
        default_factory=lambda: np.zeros(NUM_CATEGORIES, dtype=np.float64)
    )
    category_count: np.ndarray = field(
        default_factory=lambda: np.zeros(NUM_CATEGORIES, dtype=np.int64)
    )

    def update(
        self, predictions: torch.Tensor, targets: torch.Tensor, category_ids: torch.Tensor
    ) -> None:
        ious = shape_part_iou(predictions, targets, category_ids).detach().cpu().numpy()
        categories = category_ids.detach().cpu().numpy()
        self.shape_iou_sum += float(ious.sum())
        self.shape_count += len(ious)
        for category_id, iou in zip(categories, ious, strict=True):
            self.category_iou_sum[int(category_id)] += float(iou)
            self.category_count[int(category_id)] += 1

    def compute(self) -> dict[str, object]:
        if self.shape_count == 0:
            raise RuntimeError("Cannot compute metrics before any samples are added")
        observed = self.category_count > 0
        category_iou = np.full(NUM_CATEGORIES, np.nan, dtype=np.float64)
        category_iou[observed] = self.category_iou_sum[observed] / self.category_count[observed]
        per_category = {
            name: (float(category_iou[index]) if observed[index] else None)
            for index, name in enumerate(CATEGORY_NAMES)
        }
        return {
            "instance_miou": self.shape_iou_sum / self.shape_count,
            "class_miou": float(category_iou[observed].mean()),
            "observed_categories": int(observed.sum()),
            "per_category_iou": per_category,
        }
