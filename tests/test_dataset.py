import json
from pathlib import Path

import numpy as np

from pointseg.dataset import ShapeNetPartDataset, load_split_ids, normalize_xyz


def _write_shape(path: Path, labels: list[int]) -> None:
    xyz = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        dtype=np.float32,
    )
    normals = np.array([[1.0, 0.0, 0.0]] * 4, dtype=np.float32)
    values = np.column_stack((xyz, normals, np.asarray(labels, dtype=np.float32)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, values)


def _fake_dataset(root: Path) -> None:
    split_dir = root / "train_test_split"
    split_dir.mkdir(parents=True)
    splits = {
        "train": ["shape_data/02691156/train", "shape_data/02691156/shared"],
        "val": ["shape_data/03001627/val"],
        "test": ["shape_data/02691156/shared"],
    }
    for split, entries in splits.items():
        (split_dir / f"shuffled_{split}_file_list.json").write_text(
            json.dumps(entries), encoding="utf-8"
        )
    _write_shape(root / "02691156" / "train.txt", [0, 1, 2, 3])
    _write_shape(root / "02691156" / "shared.txt", [0, 0, 1, 1])
    _write_shape(root / "03001627" / "val.txt", [12, 13, 14, 15])


def test_normalize_xyz_centers_and_scales() -> None:
    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    normalized = normalize_xyz(xyz)
    np.testing.assert_allclose(normalized.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1).max(), 1.0, atol=1e-6)


def test_split_priority_prevents_test_leakage(tmp_path: Path) -> None:
    _fake_dataset(tmp_path)
    assert load_split_ids(tmp_path, "train") == ["shape_data/02691156/train"]
    assert load_split_ids(tmp_path, "test") == ["shape_data/02691156/shared"]


def test_validation_sampling_is_deterministic_and_aligned(tmp_path: Path) -> None:
    _fake_dataset(tmp_path)
    dataset = ShapeNetPartDataset(tmp_path, "val", num_points=8, use_normals=True)
    first = dataset[0]
    second = dataset[0]
    np.testing.assert_allclose(first["points"].numpy(), second["points"].numpy())
    np.testing.assert_array_equal(first["labels"].numpy(), second["labels"].numpy())
    assert first["points"].shape == (8, 6)
    assert set(first["labels"].tolist()) == {12, 13, 14, 15}
    expected_normals = np.tile([1.0, 0.0, 0.0], (8, 1))
    np.testing.assert_allclose(first["points"][:, 3:].numpy(), expected_normals)
