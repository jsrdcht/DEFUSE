from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from skimage.metrics import structural_similarity
from transformers import AutoImageProcessor, AutoModel


def pixel_metrics(original: torch.Tensor, reconstruction: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample mean squared L2 distance and SSIM for tensors in [0, 1]."""
    original = original.detach().float().cpu().clamp(0, 1)
    reconstruction = reconstruction.detach().float().cpu().clamp(0, 1)
    if original.shape != reconstruction.shape or original.ndim != 4:
        raise ValueError(
            f"Metric inputs must have the same [B,C,H,W] shape: {original.shape} and {reconstruction.shape}"
        )
    l2 = (original - reconstruction).square().flatten(1).mean(1).numpy()
    ssim = np.asarray(
        [
            structural_similarity(
                left.permute(1, 2, 0).numpy(),
                right.permute(1, 2, 0).numpy(),
                data_range=1.0,
                channel_axis=2,
            )
            for left, right in zip(original, reconstruction)
        ]
    )
    return l2, ssim


class DINOv2Similarity:
    def __init__(self, model_name: str, device: torch.device) -> None:
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def _features(self, images: torch.Tensor) -> torch.Tensor:
        inputs = self.processor(images=list(images.float().cpu()), return_tensors="pt", do_rescale=False)
        pixels = inputs.pixel_values.to(self.device)
        features = self.model(pixel_values=pixels).last_hidden_state[:, 0]
        return F.normalize(features.float(), dim=-1)

    @torch.no_grad()
    def __call__(self, original: torch.Tensor, reconstruction: torch.Tensor) -> np.ndarray:
        return (self._features(original) * self._features(reconstruction)).sum(-1).cpu().numpy()


def _summary(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    return {
        "mean": float(finite.mean()) if len(finite) else math.nan,
        "std": float(finite.std()) if len(finite) else math.nan,
    }


def aggregate_metrics(records: Sequence[dict[str, Any]], dino_threshold: float = 0.1) -> dict[str, Any]:
    valid = [record for record in records if all(np.isfinite(record.get(key, math.nan)) for key in ("l2", "ssim", "dino"))]
    if not valid:
        raise RuntimeError("All validation samples failed; cannot compute metrics")
    result: dict[str, Any] = {
        key: _summary(np.asarray([record[key] for record in valid], dtype=np.float64)) for key in ("l2", "ssim", "dino")
    }
    labels = np.asarray([record.get("label", -1) for record in valid], dtype=np.int64)
    labeled = labels >= 0
    result["detection"] = {
        "positive_class": "backdoor",
        "score_direction": {
            "l2": "higher_is_more_backdoor",
            "ssim": "lower_is_more_backdoor",
            "dino": "lower_is_more_backdoor",
        },
        "dino_threshold": float(dino_threshold),
    }
    if labeled.sum() == 0 or len(np.unique(labels[labeled])) < 2:
        warnings.warn(
            "Validation set does not contain both clean and backdoor labels; skipping detection metrics",
            RuntimeWarning,
        )
        result["detection"]["status"] = "skipped_requires_clean_and_backdoor"
        return result
    y = labels[labeled]
    scores = {
        "l2": np.asarray([record["l2"] for record in valid])[labeled],
        "ssim": -np.asarray([record["ssim"] for record in valid])[labeled],
        "dino": -np.asarray([record["dino"] for record in valid])[labeled],
    }
    result["detection"]["status"] = "computed"
    for name, score in scores.items():
        result["detection"][name] = {
            "auroc": float(roc_auc_score(y, score)),
            "auprc": float(average_precision_score(y, score)),
            "count": int(len(y)),
        }
    dino = np.asarray([record["dino"] for record in valid])[labeled]
    prediction = (dino < dino_threshold).astype(np.int64)
    result["detection"]["dino"]["recall_at_threshold"] = float(recall_score(y, prediction, zero_division=0))
    result["detection"]["dino"]["precision_at_threshold"] = float(precision_score(y, prediction, zero_division=0))
    return result
