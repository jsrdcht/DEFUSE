from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from .checkpoint import load_latest, prune_model_checkpoints, save_latest, save_model_weights
from .config import config_from_args, config_parser
from .data import ImageManifestDataset, SkipBadSamples, collate_evaluation, collate_samples
from .encoders import build_encoder
from .evaluation import Evaluator
from .model import encode_text, frozen_inference_dtype, load_sdxl, make_time_ids, trainable_parameters
from .tracking import RunLogger, configure_logging

LOGGER = logging.getLogger(__name__)


def _loader(dataset: Any, batch_size: int, workers: int, shuffle: bool, collate: Any) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def _resolve_resume(value: Any, output_dir: Path) -> Path | None:
    if value in (None, False, "none"):
        return None
    if value in (True, "latest"):
        path = output_dir / "latest.pt"
    else:
        path = Path(str(value))
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    return path


def _normalize_resume_position(epoch: int, batch: int, batches_per_epoch: int) -> tuple[int, int]:
    completed_epochs, batch = divmod(batch, batches_per_epoch)
    return epoch + completed_epochs, batch


def _diffusion_target(
    noise_scheduler: Any,
    latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
) -> torch.Tensor:
    prediction_type = noise_scheduler.config.prediction_type
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "v_prediction":
        return noise_scheduler.get_velocity(latents, noise, timesteps)
    raise ValueError(f"Unsupported diffusion prediction type: {prediction_type}")


def _train(config: dict[str, Any], cleanup: list[Any]) -> None:
    training = config["training"]
    accelerator = Accelerator(
        mixed_precision=training["mixed_precision"],
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=config["seed"]),
    )
    cleanup.append(accelerator.end_training)
    set_seed(config["seed"], device_specific=False)
    output_dir = Path(training["output_dir"])
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    resume = _resolve_resume(training["resume"], output_dir)
    configure_logging(output_dir, config["logging"]["level"], accelerator.is_main_process)
    run_logger = RunLogger(config, output_dir, accelerator.is_main_process, resume is not None)
    cleanup.append(run_logger.finish)

    image_encoder = build_encoder(config["encoder"])
    feature_dim = (
        image_encoder.feature_dim
        if config["encoder"]["feature_mode"] == "global"
        else image_encoder.dense_dim
    )
    components = load_sdxl(config["model"], feature_dim, config["encoder"]["feature_mode"])
    data = config["data"]
    train_dataset = ImageManifestDataset(
        data["train_manifest"],
        data["root"],
        data["resolution"],
        image_encoder.preprocess,
        data["center_crop"],
    )
    val_dataset = ImageManifestDataset(
        data["val_manifest"],
        data["val_root"] or data["root"],
        data["resolution"],
        image_encoder.preprocess,
        True,
        limit=config["evaluation"]["num_samples"],
    )
    workers = data["num_workers"]
    train_loader = _loader(train_dataset, training["batch_size"], workers, True, collate_samples)
    val_loader = _loader(
        SkipBadSamples(val_dataset), config["evaluation"]["batch_size"], workers, False, collate_evaluation
    )
    model = components.conditioned_unet
    optimizer = torch.optim.AdamW(
        trainable_parameters(model),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)
    components.conditioned_unet = model
    frozen_dtype = frozen_inference_dtype(training["mixed_precision"], accelerator.device)
    components.to_device(accelerator.device, text_dtype=frozen_dtype)
    if not config["model"]["include_text_tokens"]:
        components.cache_empty_text(accelerator.device)
    image_dtype = frozen_dtype if config["encoder"]["type"] == "hf_clip" else torch.float32
    image_encoder.to(device=accelerator.device, dtype=image_dtype).eval()
    evaluator = Evaluator(
        accelerator,
        components,
        image_encoder,
        val_loader,
        config["evaluation"],
        output_dir,
        run_logger,
    )

    unwrapped = accelerator.unwrap_model(model)
    metadata = unwrapped.metadata
    start = {"step": 0, "epoch": 0, "batch_in_epoch": 0}
    if resume:
        start = load_latest(unwrapped, optimizer, resume, metadata, accelerator.scaler)
        run_logger.truncate_local_metrics(start["step"])
        LOGGER.info("Resuming from %s: step=%d epoch=%d batch=%d", resume, start["step"], start["epoch"], start["batch_in_epoch"])

    global_step = start["step"]
    epoch, skip_batches = _normalize_resume_position(
        start["epoch"], start["batch_in_epoch"], len(train_loader)
    )
    max_steps = training["max_steps"]
    checkpoint_interval = training["checkpoint_interval"]
    checkpoint_keep_last = training["checkpoint_keep_last"]
    eval_interval = training["eval_interval"]
    train_dino_interval = config["logging"]["train_dino_interval"]
    last_loss = math.nan
    last_batch_in_epoch = skip_batches
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if global_step == 0 and config["evaluation"]["run_at_start"]:
        accelerator.wait_for_everyone()
        evaluator.run(0, epoch, 0.0)
        accelerator.wait_for_everyone()
    while global_step < max_steps:
        epoch_loader = accelerator.skip_first_batches(train_loader, skip_batches) if skip_batches else train_loader
        epoch_loader.set_epoch(epoch)
        for batch_index, batch in enumerate(epoch_loader, start=skip_batches):
            with accelerator.accumulate(model):
                with torch.no_grad(), torch.autocast(device_type=accelerator.device.type, enabled=False):
                    pixels = batch["diffusion_pixels"].to(accelerator.device, dtype=torch.float32)
                    latents = components.vae.encode(pixels).latent_dist.sample() * components.vae.config.scaling_factor
                    encoder_dtype = next(image_encoder.parameters()).dtype
                    image_features = image_encoder(batch["encoder_pixels"].to(accelerator.device, dtype=encoder_dtype))
                    text_tokens, pooled = encode_text(
                        components, batch["text"], accelerator.device, unwrapped.include_text_tokens
                    )
                for name, tensor in (("VAE latent", latents), ("encoder feature", image_features), ("pooled text", pooled)):
                    if not torch.isfinite(tensor).all():
                        raise RuntimeError(f"{name} contains non-finite values")
                with accelerator.autocast():
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0, components.noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device
                    ).long()
                    noisy = components.noise_scheduler.add_noise(latents, noise, timesteps)
                    time_ids = make_time_ids(batch, accelerator.device, latents.dtype)
                    prediction = model(noisy, timesteps, image_features, text_tokens, pooled, time_ids)
                    target = _diffusion_target(components.noise_scheduler, latents, noise, timesteps)
                    loss = F.mse_loss(prediction.float(), target.float())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Training loss is non-finite: {loss.item()}")
                accelerator.backward(loss)
                if accelerator.sync_gradients and training["max_grad_norm"] is not None:
                    accelerator.clip_grad_norm_(trainable_parameters(model), training["max_grad_norm"])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            gathered_loss = accelerator.gather(loss.detach().reshape(1)).mean().item()
            if not accelerator.sync_gradients:
                continue
            global_step += 1
            last_batch_in_epoch = batch_index + 1
            last_loss = gathered_loss
            learning_rate = optimizer.param_groups[0]["lr"]
            if accelerator.is_main_process:
                LOGGER.info("epoch=%d step=%d loss=%.6f lr=%.3g", epoch, global_step, last_loss, learning_rate)
                if global_step % config["logging"]["train_interval"] == 0:
                    run_logger.log_train(global_step, epoch, last_loss, learning_rate)
            if global_step % checkpoint_interval == 0:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    save_model_weights(unwrapped, output_dir / "checkpoints" / f"model-step-{global_step:08d}.pt", metadata, global_step)
                    prune_model_checkpoints(output_dir / "checkpoints", checkpoint_keep_last)
                    save_latest(
                        unwrapped,
                        optimizer,
                        output_dir / "latest.pt",
                        metadata,
                        global_step,
                        epoch,
                        batch_index + 1,
                        accelerator.scaler,
                    )
            if global_step % train_dino_interval == 0:
                accelerator.wait_for_everyone()
                event = evaluator.run_training_similarity(batch, global_step, epoch)
                if accelerator.is_main_process:
                    LOGGER.info("Training reconstruction at step=%d: DINOv2=%s", global_step, event["dino"])
                accelerator.wait_for_everyone()
            if global_step % eval_interval == 0:
                accelerator.wait_for_everyone()
                event = evaluator.run(global_step, epoch, last_loss)
                if accelerator.is_main_process:
                    LOGGER.info("Evaluation at step=%d: %s", global_step, event["metrics"])
                accelerator.wait_for_everyone()
            if global_step >= max_steps:
                break
        if global_step >= max_steps:
            break
        epoch += 1
        skip_batches = 0

    accelerator.wait_for_everyone()
    if config["evaluation"]["run_at_end"] and global_step % eval_interval != 0:
        event = evaluator.run(global_step, epoch, last_loss)
        if accelerator.is_main_process:
            LOGGER.info("Final evaluation at step=%d: %s", global_step, event["metrics"])
        accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_latest(
            unwrapped,
            optimizer,
            output_dir / "latest.pt",
            metadata,
            global_step,
            epoch,
            last_batch_in_epoch,
            accelerator.scaler,
        )
        save_model_weights(unwrapped, output_dir / "final.pt", metadata, global_step)


def train(config: dict[str, Any]) -> None:
    cleanup = []
    try:
        _train(config, cleanup)
    finally:
        for close in reversed(cleanup):
            close()


def main() -> None:
    parser = config_parser("Train DEFUSE SDXL reconstruction")
    args = parser.parse_args()
    config = config_from_args(args)
    if config is not None:
        train(config)


if __name__ == "__main__":
    main()
