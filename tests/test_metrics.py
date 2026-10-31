import pytest
import torch

from pointseg.metrics import PartSegmentationMetrics, shape_part_iou


def test_shape_iou_counts_absent_legal_parts_as_one() -> None:
    target = torch.tensor([[0, 0, 1, 1]])
    prediction = torch.tensor([[0, 1, 1, 1]])
    category = torch.tensor([0])
    expected = (0.5 + 2.0 / 3.0 + 1.0 + 1.0) / 4.0
    assert shape_part_iou(prediction, target, category).item() == pytest.approx(expected)


def test_instance_and_class_miou_are_accumulated_per_shape() -> None:
    accumulator = PartSegmentationMetrics()
    accumulator.update(
        predictions=torch.tensor([[0, 1, 1, 1], [4, 4, 5, 5]]),
        targets=torch.tensor([[0, 0, 1, 1], [4, 4, 5, 5]]),
        category_ids=torch.tensor([0, 1]),
    )
    metrics = accumulator.compute()
    airplane = (0.5 + 2.0 / 3.0 + 1.0 + 1.0) / 4.0
    expected = (airplane + 1.0) / 2.0
    assert metrics["instance_miou"] == pytest.approx(expected)
    assert metrics["class_miou"] == pytest.approx(expected)
    assert metrics["observed_categories"] == 2
    assert metrics["per_category_iou"]["Chair"] is None
