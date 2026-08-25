import numpy as np
import pytest
import torch

from defuse.metrics import aggregate_metrics, pixel_metrics


def test_pixel_metrics_known_examples():
    zeros = torch.zeros(1, 3, 8, 8)
    ones = torch.ones(1, 3, 8, 8)
    l2_same, ssim_same = pixel_metrics(zeros, zeros)
    l2_diff, ssim_diff = pixel_metrics(zeros, ones)
    assert l2_same[0] == pytest.approx(0.0)
    assert l2_diff[0] == pytest.approx(1.0)
    assert ssim_same[0] == pytest.approx(1.0)
    assert ssim_diff[0] < ssim_same[0]


def test_detection_metric_directions_and_threshold():
    records = [
        {"label": 0, "l2": 0.0, "ssim": 1.0, "dino": 0.9},
        {"label": 0, "l2": 0.1, "ssim": 0.9, "dino": 0.8},
        {"label": 1, "l2": 0.9, "ssim": 0.1, "dino": 0.05},
        {"label": 1, "l2": 1.0, "ssim": 0.0, "dino": 0.0},
    ]
    result = aggregate_metrics(records, dino_threshold=0.1)
    for name in ("l2", "ssim", "dino"):
        assert set(result[name]) == {"mean", "std"}
        assert result["detection"][name]["auroc"] == pytest.approx(1.0)
        assert result["detection"][name]["auprc"] == pytest.approx(1.0)
    assert result["detection"]["dino"]["recall_at_threshold"] == pytest.approx(1.0)
    assert result["detection"]["dino"]["precision_at_threshold"] == pytest.approx(1.0)


def test_detection_skips_one_class():
    records = [{"label": 0, "l2": 0.0, "ssim": 1.0, "dino": 1.0}]
    with pytest.warns(RuntimeWarning, match="skipping"):
        result = aggregate_metrics(records)
    assert result["detection"]["status"].startswith("skipped")
