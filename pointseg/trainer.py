"""Training, evaluation, and checkpoint helpers."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from pointseg.constants import NUM_PARTS
from pointseg.metrics import PartSegmentationMetrics


def _move_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
    points = batch["points"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    category_ids = batch["category_id"].to(device, non_blocking=True)
    return points, labels, category_ids


def train_one_epoch(
    model: torch.nn.Module,
    loader: Iterable[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    scaler: Any | None = None,
) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    point_count = 0
    start = time.perf_counter()
    for batch in loader:
        points, labels, category_ids = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        autocast = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with autocast:
            logits = model(points, category_ids)
            loss = F.cross_entropy(logits.reshape(-1, NUM_PARTS), labels.reshape(-1))
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        batch_points = labels.numel()
        loss_sum += float(loss.detach()) * batch_points
        point_count += batch_points
    return {"loss": loss_sum / point_count, "seconds": time.perf_counter() - start}


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: Iterable[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, object]:
    model.eval()
    loss_sum = 0.0
    point_count = 0
    metrics = PartSegmentationMetrics()
    start = time.perf_counter()
    for batch in loader:
        points, labels, category_ids = _move_batch(batch, device)
        autocast = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with autocast:
            logits = model(points, category_ids)
            loss = F.cross_entropy(logits.reshape(-1, NUM_PARTS), labels.reshape(-1))
        predictions = logits.argmax(dim=-1)
        metrics.update(predictions, labels, category_ids)
        batch_points = labels.numel()
        loss_sum += float(loss) * batch_points
        point_count += batch_points
    return {
        "loss": loss_sum / point_count,
        "seconds": time.perf_counter() - start,
        **metrics.compute(),
    }


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_instance_miou: float,
    config: dict[str, Any],
    scaler: Any | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain_config = json.loads(json.dumps(config, ensure_ascii=False))
    checkpoint = {
            "epoch": epoch,
            "best_instance_miou": best_instance_miou,
            "config": plain_config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        }
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler_state"] = scaler.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    if scaler is not None and scaler.is_enabled() and "scaler_state" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state"])
    return checkpoint
