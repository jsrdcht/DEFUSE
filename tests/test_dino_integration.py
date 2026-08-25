import os

import pytest
import torch

from defuse.metrics import DINOv2Similarity


@pytest.mark.skipif("DEFUSE_DINO_MODEL" not in os.environ, reason="requires a local DINOv2 checkpoint")
def test_real_dinov2_similarity_is_highest_for_identical_images():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = DINOv2Similarity(os.environ["DEFUSE_DINO_MODEL"], device)
    generator = torch.Generator().manual_seed(7)
    reference = torch.rand(1, 3, 224, 224, generator=generator)
    different = 1 - reference
    identical_score = float(metric(reference, reference)[0])
    different_score = float(metric(reference, different)[0])
    assert identical_score == pytest.approx(1.0, abs=1e-5)
    assert different_score < identical_score - 1e-3
