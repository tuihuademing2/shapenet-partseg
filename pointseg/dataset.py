"""ShapeNetPart dataset loading, sampling, and coordinate normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from pointseg.constants import CATEGORY_TO_ID, SYNSET_TO_CATEGORY, parts_for_category

Split = Literal["train", "val", "test"]
SPLIT_PRIORITY: tuple[Split, ...] = ("test", "val", "train")


@dataclass(frozen=True)
class ShapeRecord:
    sample_id: str
    path: Path
    category_id: int


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    """Center a point cloud and scale it into the unit sphere."""

    normalized = np.asarray(xyz, dtype=np.float32).copy()
    normalized -= normalized.mean(axis=0, keepdims=True)
    radius = np.linalg.norm(normalized, axis=1).max(initial=0.0)
    if radius > 0:
        normalized /= radius
    return normalized


def _read_published_splits(root: Path) -> dict[Split, list[str]]:
    split_dir = root / "train_test_split"
    result: dict[Split, list[str]] = {}
    for split in ("train", "val", "test"):
        path = split_dir / f"shuffled_{split}_file_list.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing ShapeNetPart split file: {path}")
        with path.open(encoding="utf-8") as stream:
            result[split] = [str(item) for item in json.load(stream)]
    return result


def load_split_ids(root: str | Path, split: Split) -> list[str]:
    """Load one official split after removing cross-split duplicates safely.

    The distributed archive contains a small number of IDs in more than one
    split. Test samples take precedence over validation, then training, so an
    evaluation shape can never leak into a lower-priority split.
    """

    root = Path(root)
    published = _read_published_splits(root)
    assigned: set[str] = set()
    cleaned: dict[Split, set[str]] = {}
    for name in SPLIT_PRIORITY:
        current = set(published[name]) - assigned
        cleaned[name] = current
        assigned.update(current)
    return sorted(cleaned[split])


class ShapeNetPartDataset(Dataset[dict[str, torch.Tensor | str]]):
    """ShapeNetPart normal dataset with aligned point and label sampling."""

    def __init__(
        self,
        root: str | Path,
        split: Split,
        num_points: int = 1024,
        use_normals: bool = False,
        max_samples: int | None = None,
        subset_seed: int = 42,
    ) -> None:
        if num_points <= 0:
            raise ValueError("num_points must be positive")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive when provided")

        self.root = Path(root)
        self.split = split
        self.num_points = num_points
        self.use_normals = use_normals
        self.random_sampling = split == "train"

        sample_ids = load_split_ids(self.root, split)
        if max_samples is not None and max_samples < len(sample_ids):
            rng = np.random.default_rng(subset_seed)
            indices = np.sort(rng.choice(len(sample_ids), size=max_samples, replace=False))
            sample_ids = [sample_ids[index] for index in indices]

        self.records = [self._record_from_id(sample_id) for sample_id in sample_ids]
        if not self.records:
            raise RuntimeError(f"No samples found for split={split!r} in {self.root}")

    def _record_from_id(self, sample_id: str) -> ShapeRecord:
        parts = sample_id.replace("\\", "/").split("/")
        if len(parts) < 3:
            raise ValueError(f"Invalid ShapeNetPart sample ID: {sample_id}")
        synset, shape_id = parts[-2], parts[-1]
        try:
            category_name = SYNSET_TO_CATEGORY[synset]
        except KeyError as exc:
            raise ValueError(f"Unknown ShapeNetPart synset in {sample_id}: {synset}") from exc
        path = self.root / synset / f"{shape_id}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Point-cloud file listed by split is missing: {path}")
        return ShapeRecord(sample_id=sample_id, path=path, category_id=CATEGORY_TO_ID[category_name])

    def __len__(self) -> int:
        return len(self.records)

    def _sample_indices(self, point_count: int) -> np.ndarray:
        if point_count <= 0:
            raise ValueError("Cannot sample an empty point cloud")
        if self.random_sampling:
            return np.random.randint(0, point_count, size=self.num_points, dtype=np.int64)
        if point_count >= self.num_points:
            return np.linspace(0, point_count - 1, self.num_points, dtype=np.int64)
        return np.arange(self.num_points, dtype=np.int64) % point_count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        raw = np.loadtxt(record.path, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 7:
            raise ValueError(f"Expected seven columns in {record.path}, got shape {raw.shape}")

        xyz = normalize_xyz(raw[:, :3])
        normals = raw[:, 3:6]
        labels = raw[:, 6].astype(np.int64)
        legal_parts = parts_for_category(record.category_id)
        if not np.isin(labels, legal_parts).all():
            invalid = sorted(set(labels.tolist()) - set(legal_parts))
            raise ValueError(f"Illegal part labels {invalid} for {record.sample_id}")

        sample_indices = self._sample_indices(len(raw))
        features = np.concatenate((xyz, normals), axis=1) if self.use_normals else xyz
        return {
            "points": torch.from_numpy(features[sample_indices].copy()),
            "labels": torch.from_numpy(labels[sample_indices].copy()),
            "category_id": torch.tensor(record.category_id, dtype=torch.long),
            "sample_id": record.sample_id,
        }
