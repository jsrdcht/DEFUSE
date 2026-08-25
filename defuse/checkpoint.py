from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {name: value.detach().cpu() for name, value in model.state_dict().items() if name in trainable}


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _numpy_rng_state() -> tuple[str, list[int], int, int, float]:
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return algorithm, keys.tolist(), position, has_gauss, cached_gaussian


def _restore_numpy_rng_state(state: tuple[str, list[int], int, int, float]) -> tuple[Any, ...]:
    algorithm, keys, position, has_gauss, cached_gaussian = state
    return algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian


def _validate_metadata(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    keys = (
        "model_type",
        "image_tokens",
        "feature_dim",
        "feature_mode",
        "cross_attention_dim",
        "include_text_tokens",
        "conditioning_version",
    )
    mismatches = [f"{key}: checkpoint={actual.get(key)!r}, current={expected.get(key)!r}" for key in keys if actual.get(key) != expected.get(key)]
    if mismatches:
        raise ValueError("Checkpoint is incompatible with the current model: " + "; ".join(mismatches))


def load_model_weights(model: nn.Module, path: str | Path, metadata: dict[str, Any]) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_metadata(payload.get("metadata", {}), metadata)
    state = payload.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint is missing model weights: {path}")
    current = model.state_dict()
    missing = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name not in state
    ]
    unexpected = [name for name in state if name not in current]
    if missing or unexpected:
        raise ValueError(f"Checkpoint weights are incomplete: missing={missing[:5]}, unexpected={unexpected[:5]}")
    current.update(state)
    model.load_state_dict(current, strict=True)
    return payload


def save_model_weights(model: nn.Module, path: str | Path, metadata: dict[str, Any], step: int) -> None:
    path = Path(path)
    _atomic_torch_save(
        {"version": 1, "step": step, "metadata": metadata, "model": trainable_state_dict(model)},
        path,
    )


def prune_model_checkpoints(directory: str | Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    checkpoints = sorted(Path(directory).glob("model-step-*.pt"))
    for path in checkpoints[:-keep_last]:
        path.unlink()


def save_latest(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str | Path,
    metadata: dict[str, Any],
    step: int,
    epoch: int,
    batch_in_epoch: int,
    scaler: Any = None,
) -> None:
    payload = {
        "version": 1,
        "step": step,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "metadata": metadata,
        "model": trainable_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": _numpy_rng_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    _atomic_torch_save(payload, Path(path))


def load_latest(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str | Path,
    metadata: dict[str, Any],
    scaler: Any = None,
) -> dict[str, int]:
    payload = load_model_weights(model, path, metadata)
    if "optimizer" not in payload:
        raise ValueError("Latest checkpoint is missing optimizer state")
    optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    rng = payload.get("rng", {})
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(_restore_numpy_rng_state(rng["numpy"]))
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
    return {key: int(payload.get(key, 0)) for key in ("step", "epoch", "batch_in_epoch")}
