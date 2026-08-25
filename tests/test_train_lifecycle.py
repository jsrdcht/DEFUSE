import pytest
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from diffusers import DDPMScheduler

import defuse.train as training


def test_resume_position_advances_completed_epoch():
    assert training._normalize_resume_position(0, 192413, 192413) == (1, 0)
    assert training._normalize_resume_position(1, 7, 100) == (1, 7)


@pytest.mark.parametrize("prediction_type", ["epsilon", "v_prediction"])
def test_diffusion_target_matches_scheduler_prediction_type(prediction_type):
    scheduler = DDPMScheduler(prediction_type=prediction_type)
    latents = torch.randn(2, 4, 8, 8)
    noise = torch.randn_like(latents)
    timesteps = torch.tensor([0, scheduler.config.num_train_timesteps - 1])

    target = training._diffusion_target(scheduler, latents, noise, timesteps)
    expected = noise if prediction_type == "epsilon" else scheduler.get_velocity(latents, noise, timesteps)

    assert torch.equal(target, expected)


def test_diffusion_target_rejects_unsupported_prediction_type():
    scheduler = DDPMScheduler(prediction_type="sample")
    with pytest.raises(ValueError, match="sample"):
        training._diffusion_target(
            scheduler,
            torch.randn(1, 4, 8, 8),
            torch.randn(1, 4, 8, 8),
            torch.tensor([0]),
        )


def test_resumed_epoch_reconstructs_the_original_sample_order():
    accelerator = Accelerator(
        cpu=True,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=42),
    )
    loader = training._loader(range(20), 4, 0, True, torch.tensor)
    loader = accelerator.prepare(loader)

    loader.set_epoch(3)
    original_batches = [batch.tolist() for batch in loader]
    resumed_loader = accelerator.skip_first_batches(loader, 2)
    resumed_loader.set_epoch(3)
    resumed_batches = [batch.tolist() for batch in resumed_loader]
    loader.set_epoch(4)
    next_epoch_batches = [batch.tolist() for batch in loader]

    assert resumed_batches == original_batches[2:]
    assert next_epoch_batches != original_batches


def test_training_cleanup_runs_in_reverse_order_on_failure(monkeypatch):
    calls = []

    def fail(_config, cleanup):
        cleanup.extend((lambda: calls.append("accelerator"), lambda: calls.append("logger")))
        raise RuntimeError("failed")

    monkeypatch.setattr(training, "_train", fail)
    with pytest.raises(RuntimeError, match="failed"):
        training.train({})
    assert calls == ["logger", "accelerator"]
