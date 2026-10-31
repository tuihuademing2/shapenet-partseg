"""PointNet and lightweight local-geometry segmentation models."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from pointseg.constants import NUM_CATEGORIES, NUM_PARTS, parts_for_category


def category_part_mask() -> torch.Tensor:
    mask = torch.zeros(NUM_CATEGORIES, NUM_PARTS, dtype=torch.bool)
    for category_id in range(NUM_CATEGORIES):
        mask[category_id, list(parts_for_category(category_id))] = True
    return mask


def mask_invalid_part_logits(
    logits: torch.Tensor, category_ids: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Set logits for parts outside each object's category to a large negative value."""

    if logits.ndim != 3 or logits.shape[-1] != NUM_PARTS:
        raise ValueError(f"Expected logits [B,N,{NUM_PARTS}], got {tuple(logits.shape)}")
    if category_ids.shape != (logits.shape[0],):
        raise ValueError(f"Expected category_ids [B], got {tuple(category_ids.shape)}")
    valid = (category_part_mask() if mask is None else mask).to(logits.device)[category_ids]
    return logits.masked_fill(~valid[:, None, :], torch.finfo(logits.dtype).min)


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )


class PointNetPartSeg(nn.Module):
    """Simplified PointNet part segmentation baseline without T-Net."""

    def __init__(self, input_dim: int = 3, width: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        if input_dim not in (3, 6):
            raise ValueError("input_dim must be 3 (XYZ) or 6 (XYZ + normals)")
        self.input_dim = input_dim
        self.point_encoder = nn.Sequential(
            ConvBlock(input_dim, width),
            ConvBlock(width, width),
        )
        self.global_encoder = nn.Sequential(
            ConvBlock(width, width * 2),
            ConvBlock(width * 2, width * 4),
        )
        fusion_dim = width + width * 4 + NUM_CATEGORIES
        self.head = nn.Sequential(
            ConvBlock(fusion_dim, width * 4),
            nn.Dropout(dropout),
            ConvBlock(width * 4, width * 2),
            ConvBlock(width * 2, width),
            nn.Conv1d(width, NUM_PARTS, kernel_size=1),
        )
        self.register_buffer("part_mask", category_part_mask(), persistent=False)

    def _fused_point_features(self, points: torch.Tensor, category_ids: torch.Tensor) -> torch.Tensor:
        features = points.transpose(1, 2)
        point_features = self.point_encoder(features)
        global_features = self.global_encoder(point_features).amax(dim=2, keepdim=True)
        global_features = global_features.expand(-1, -1, points.shape[1])
        categories = F.one_hot(category_ids, NUM_CATEGORIES).to(points.dtype)
        categories = categories.unsqueeze(-1).expand(-1, -1, points.shape[1])
        return torch.cat((point_features, global_features, categories), dim=1)

    def forward(self, points: torch.Tensor, category_ids: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != self.input_dim:
            raise ValueError(f"Expected points [B,N,{self.input_dim}], got {tuple(points.shape)}")
        logits = self.head(self._fused_point_features(points, category_ids)).transpose(1, 2)
        return mask_invalid_part_logits(logits, category_ids, self.part_mask)


def knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """Return indices of each point's nearest non-self neighbors."""

    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"Expected xyz [B,N,3], got {tuple(xyz.shape)}")
    point_count = xyz.shape[1]
    if point_count < 2:
        raise ValueError("KNN requires at least two points")
    effective_k = min(k, point_count - 1)
    distances = torch.cdist(xyz, xyz)
    diagonal = torch.eye(point_count, dtype=torch.bool, device=xyz.device).unsqueeze(0)
    distances = distances.masked_fill(diagonal, float("inf"))
    return distances.topk(effective_k, dim=-1, largest=False, sorted=False).indices


def gather_neighbors(features: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather [B,N,C] features into [B,N,K,C] using per-point indices."""

    batch_size = features.shape[0]
    batch = torch.arange(batch_size, device=features.device)[:, None, None]
    return features[batch, indices]


class LocalGeoGatePointNet(PointNetPartSeg):
    """PointNet with KNN relative geometry and gated local feature fusion."""

    def __init__(
        self,
        input_dim: int = 3,
        width: int = 64,
        dropout: float = 0.3,
        knn_k: int = 16,
    ) -> None:
        if knn_k <= 0:
            raise ValueError("knn_k must be positive")
        super().__init__(input_dim=input_dim, width=width, dropout=dropout)
        self.knn_k = knn_k
        self.local_mlp = nn.Sequential(
            nn.Linear(width + 3, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Linear(width, width),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(nn.Linear(width * 2, width), nn.Sigmoid())

    def _fused_point_features(self, points: torch.Tensor, category_ids: torch.Tensor) -> torch.Tensor:
        point_features = self.point_encoder(points.transpose(1, 2)).transpose(1, 2)
        indices = knn_indices(points[:, :, :3], self.knn_k)
        neighbor_xyz = gather_neighbors(points[:, :, :3], indices)
        relative_xyz = neighbor_xyz - points[:, :, None, :3]
        neighbor_features = gather_neighbors(point_features, indices)
        relative_features = neighbor_features - point_features[:, :, None, :]
        edges = torch.cat((relative_xyz, relative_features), dim=-1)

        shape = edges.shape
        local = self.local_mlp(edges.reshape(-1, shape[-1])).reshape(*shape[:-1], -1)
        local = local.amax(dim=2)
        gate = self.gate(torch.cat((point_features, local), dim=-1))
        fused = gate * local + (1.0 - gate) * point_features

        fused_channels = fused.transpose(1, 2)
        global_features = self.global_encoder(fused_channels).amax(dim=2, keepdim=True)
        global_features = global_features.expand(-1, -1, points.shape[1])
        categories = F.one_hot(category_ids, NUM_CATEGORIES).to(points.dtype)
        categories = categories.unsqueeze(-1).expand(-1, -1, points.shape[1])
        return torch.cat((fused_channels, global_features, categories), dim=1)


def build_model(
    name: str,
    input_dim: int = 3,
    width: int = 64,
    dropout: float = 0.3,
    knn_k: int = 16,
) -> nn.Module:
    if name == "pointnet":
        return PointNetPartSeg(input_dim=input_dim, width=width, dropout=dropout)
    if name == "localgeo":
        return LocalGeoGatePointNet(
            input_dim=input_dim, width=width, dropout=dropout, knn_k=knn_k
        )
    raise ValueError(f"Unknown model: {name}")
