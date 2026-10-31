from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from pointseg.models import PointNetPartSeg
from pointseg.trainer import evaluate, load_checkpoint, save_checkpoint, train_one_epoch


class TinyDataset(Dataset[dict[str, torch.Tensor]]):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        return {
            "points": torch.randn(8, 3),
            "labels": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
            "category_id": torch.tensor(0),
        }


def test_training_evaluation_and_checkpoint_round_trip(tmp_path: Path) -> None:
    loader = DataLoader(TinyDataset(), batch_size=2)
    model = PointNetPartSeg(width=8, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1)
    train_metrics = train_one_epoch(model, loader, optimizer, torch.device("cpu"))
    val_metrics = evaluate(model, loader, torch.device("cpu"))
    assert train_metrics["loss"] > 0
    assert 0 <= val_metrics["instance_miou"] <= 1

    checkpoint_path = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint_path, model, optimizer, scheduler, 1, 0.25, {"model": "pointnet"})
    restored = PointNetPartSeg(width=8, dropout=0.0)
    checkpoint = load_checkpoint(checkpoint_path, restored)
    assert checkpoint["epoch"] == 1
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
