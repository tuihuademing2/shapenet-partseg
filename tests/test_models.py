import pytest
import torch

from pointseg.models import LocalGeoGatePointNet, PointNetPartSeg


@pytest.mark.parametrize(
    ("model", "input_dim"),
    [
        (PointNetPartSeg(width=8), 3),
        (PointNetPartSeg(input_dim=6, width=8), 6),
        (LocalGeoGatePointNet(width=8, knn_k=3), 3),
        (LocalGeoGatePointNet(input_dim=6, width=8, knn_k=3), 6),
    ],
)
def test_model_shapes_masks_and_gradients(model: torch.nn.Module, input_dim: int) -> None:
    points = torch.randn(2, 12, input_dim)
    categories = torch.tensor([0, 4])
    logits = model(points, categories)
    assert logits.shape == (2, 12, 50)
    assert torch.isfinite(logits[0, :, :4]).all()
    assert (logits[0, :, 4:] == torch.finfo(logits.dtype).min).all()
    labels = torch.tensor([[0] * 12, [12] * 12])
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 50), labels.reshape(-1))
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize(
    "model",
    [PointNetPartSeg(width=8), LocalGeoGatePointNet(width=8, knn_k=3)],
)
def test_model_is_permutation_equivariant(model: torch.nn.Module) -> None:
    model.eval()
    points = torch.randn(1, 10, 3)
    category = torch.tensor([0])
    permutation = torch.randperm(points.shape[1])
    with torch.inference_mode():
        original = model(points, category)
        permuted = model(points[:, permutation], category)
    torch.testing.assert_close(permuted, original[:, permutation], atol=1e-5, rtol=1e-5)
