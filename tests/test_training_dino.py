from contextlib import nullcontext

import numpy as np
import pytest
import torch
from torch import nn

import defuse.evaluation as evaluation


class FakeAccelerator:
    device = torch.device("cpu")
    is_main_process = True

    @staticmethod
    def autocast():
        return nullcontext()

    @staticmethod
    def gather(tensor):
        return tensor


class CaptureLogger:
    def __init__(self):
        self.event = None
        self.values = None

    def log_train_dino(self, event, values):
        self.event = event
        self.values = values


def test_training_similarity_uses_one_sample_and_restores_train_mode(monkeypatch, tmp_path):
    model = nn.Linear(1, 1)
    model.train()
    logger = CaptureLogger()
    evaluator = evaluation.Evaluator.__new__(evaluation.Evaluator)
    evaluator.accelerator = FakeAccelerator()
    evaluator.components = type("Components", (), {"conditioned_unet": model})()
    evaluator.image_encoder = object()
    evaluator.config = {"seed": 10, "inference_steps": 25}
    evaluator.run_logger = logger
    evaluator.dino = lambda original, reconstructed: np.asarray([0.3], dtype=np.float32)

    def fake_reconstruct(_components, _encoder, batch, _device, seed, inference_steps):
        assert len(batch["diffusion_pixels"]) == 1
        assert seed == 210 and inference_steps == 25
        return torch.ones_like(batch["diffusion_pixels"])

    monkeypatch.setattr(evaluation, "reconstruct_batch", fake_reconstruct)
    batch = {
        "diffusion_pixels": torch.zeros(2, 3, 8, 8),
        "index": torch.tensor([4, 5]),
        "text": ["first", "second"],
    }
    event = evaluator.run_training_similarity(batch, global_step=200, epoch=1)

    assert model.training
    assert event["dino"]["mean"] == np.float32(0.3)
    assert event["dino"]["count"] == 1
    assert logger.event is event
    assert np.array_equal(logger.values, np.asarray([0.3], dtype=np.float32))


def test_evaluation_does_not_hide_reconstruction_failures(monkeypatch, tmp_path):
    model = nn.Linear(1, 1)
    model.train()
    evaluator = evaluation.Evaluator.__new__(evaluation.Evaluator)
    evaluator.accelerator = FakeAccelerator()
    evaluator.components = type("Components", (), {"conditioned_unet": model})()
    evaluator.image_encoder = object()
    evaluator.config = {"seed": 10, "inference_steps": 25}
    evaluator.dataloader = [
        {
            "errors": [],
            "batch": {
                "diffusion_pixels": torch.zeros(1, 3, 8, 8),
                "index": torch.tensor([0]),
            },
        }
    ]

    def failing_reconstruct(*_args, **_kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(evaluation, "reconstruct_batch", failing_reconstruct)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        evaluator.run(global_step=0, epoch=0, train_loss=0.0)
    assert model.training
