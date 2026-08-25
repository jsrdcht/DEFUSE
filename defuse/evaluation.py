from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate.utils import gather_object
from PIL import Image

from .metrics import DINOv2Similarity, aggregate_metrics, pixel_metrics
from .model import SDXLComponents, encode_text, make_time_ids
from .tracking import JsonlLogger

LOGGER = logging.getLogger(__name__)


def gather_sample_records(local_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gather raw sample records; global metrics must be computed only afterwards."""
    gathered = gather_object(local_records)
    # Accelerate pads a final uneven batch by repeating samples. Deduplicate by
    # the stable manifest index before computing any global statistic.
    unique = {int(record["index"]): record for record in gathered}
    return [unique[index] for index in sorted(unique)]


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = (tensor.detach().float().cpu().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def _random_latents(batch_size: int, height: int, width: int, seeds: list[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    tensors = []
    for seed in seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        tensors.append(torch.randn((4, height // 8, width // 8), generator=generator, device=device, dtype=dtype))
    return torch.stack(tensors)


@torch.no_grad()
def reconstruct_batch(
    components: SDXLComponents,
    image_encoder: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    seed: int,
    inference_steps: int,
) -> torch.Tensor:
    model = components.conditioned_unet
    base_model = model.module if hasattr(model, "module") else model
    encoder_dtype = next(image_encoder.parameters()).dtype
    image_features = image_encoder(batch["encoder_pixels"].to(device=device, dtype=encoder_dtype))
    text_tokens, pooled = encode_text(components, batch["text"], device, base_model.include_text_tokens)
    dtype = next(model.parameters()).dtype
    time_ids = make_time_ids(batch, device, dtype)
    height, width = batch["diffusion_pixels"].shape[-2:]
    seeds = [seed + int(index) for index in batch["index"]]
    latent = _random_latents(len(seeds), height, width, seeds, device, dtype)
    scheduler = components.sample_scheduler
    scheduler.set_timesteps(inference_steps, device=device)
    latent *= scheduler.init_noise_sigma
    for timestep in scheduler.timesteps:
        model_input = scheduler.scale_model_input(latent, timestep)
        predicted = model(model_input, timestep, image_features, text_tokens, pooled, time_ids)
        latent = scheduler.step(predicted, timestep, latent).prev_sample
    with torch.autocast(device_type=device.type, enabled=False):
        decoded = components.vae.decode((latent.float() / components.vae.config.scaling_factor).to(components.vae.dtype)).sample
    return (decoded.float().clamp(-1, 1) + 1) / 2


class Evaluator:
    def __init__(
        self,
        accelerator: Any,
        components: SDXLComponents,
        image_encoder: torch.nn.Module,
        dataloader: Any,
        config: dict[str, Any],
        output_dir: str | Path,
        run_logger: Any | None = None,
    ) -> None:
        self.accelerator = accelerator
        self.components = components
        self.image_encoder = image_encoder
        self.dataloader = dataloader
        self.config = config
        self.output_dir = Path(output_dir)
        self.logger = JsonlLogger(self.output_dir / "metrics.jsonl")
        self.run_logger = run_logger
        self.dino = DINOv2Similarity(config["dino_model"], accelerator.device)
        labels = [record.get("label") for record in dataloader.dataset.dataset.records]
        if not ({"clean", "backdoor"} <= set(labels)):
            LOGGER.warning("Validation set does not contain both clean and backdoor labels; detection metrics will be skipped")

    @torch.no_grad()
    def run_training_similarity(self, batch: dict[str, Any], global_step: int, epoch: int) -> dict[str, Any]:
        """Reconstruct one current sample per process and log its DINOv2 similarity."""
        started = time.perf_counter()
        model = self.components.conditioned_unet
        was_training = model.training
        model.eval()
        try:
            sample = {key: value[:1] for key, value in batch.items()}
            with self.accelerator.autocast():
                reconstructed = reconstruct_batch(
                    self.components,
                    self.image_encoder,
                    sample,
                    self.accelerator.device,
                    self.config["seed"] + global_step,
                    self.config["inference_steps"],
                )
            original = (sample["diffusion_pixels"].float().clamp(-1, 1) + 1) / 2
            original = self.accelerator.gather(original)
            reconstructed = self.accelerator.gather(reconstructed)
            if not self.accelerator.is_main_process:
                return {}
            values = self.dino(original, reconstructed)
            event = {
                "global_step": int(global_step),
                "epoch": int(epoch),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "duration_seconds": float(time.perf_counter() - started),
                "dino": {
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "count": int(len(values)),
                },
            }
            self.run_logger.log_train_dino(event, values)
            return event
        finally:
            model.train(was_training)

    def run(self, global_step: int, epoch: int, train_loss: float) -> dict[str, Any]:
        started = time.perf_counter()
        model = self.components.conditioned_unet
        was_training = model.training
        model.eval()
        local_records: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        try:
            for packed in self.dataloader:
                errors.extend(packed["errors"])
                batch = packed["batch"]
                if batch is None:
                    continue
                with self.accelerator.autocast():
                    reconstructed = reconstruct_batch(
                        self.components,
                        self.image_encoder,
                        batch,
                        self.accelerator.device,
                        self.config["seed"],
                        self.config["inference_steps"],
                    )
                original = (batch["diffusion_pixels"].float().clamp(-1, 1) + 1) / 2
                l2, ssim = pixel_metrics(original, reconstructed)
                dino = self.dino(original, reconstructed)
                for offset, index in enumerate(batch["index"].tolist()):
                    row = {
                        "index": int(index),
                        "label": int(batch["label"][offset]),
                        "l2": float(l2[offset]),
                        "ssim": float(ssim[offset]),
                        "dino": float(dino[offset]),
                    }
                    if index < self.config["save_images"]:
                        row["original_image"] = np.asarray(tensor_to_image(original[offset]))
                        row["reconstruction_image"] = np.asarray(tensor_to_image(reconstructed[offset]))
                    local_records.append(row)
            records = gather_sample_records(local_records)
            all_errors = gather_object(errors)
            if not self.accelerator.is_main_process:
                return {}
            metrics = aggregate_metrics(records, self.config["dino_threshold"])
            images_dir = self.output_dir / "reconstructions" / f"step-{global_step:08d}"
            media = []
            for row in records:
                if "original_image" not in row:
                    continue
                images_dir.mkdir(parents=True, exist_ok=True)
                original_path = images_dir / f"{row['index']:04d}-original.png"
                reconstruction_path = images_dir / f"{row['index']:04d}-reconstruction.png"
                Image.fromarray(np.asarray(row.pop("original_image"), dtype=np.uint8)).save(original_path)
                Image.fromarray(np.asarray(row.pop("reconstruction_image"), dtype=np.uint8)).save(reconstruction_path)
                media.append({**row, "original": original_path, "reconstruction": reconstruction_path})
            event = {
                "global_step": int(global_step),
                "epoch": int(epoch),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "train_loss": float(train_loss),
                "duration_seconds": float(time.perf_counter() - started),
                "metrics": metrics,
                "failed_samples": all_errors,
            }
            if self.run_logger is None:
                self.logger.write(event)
            else:
                self.run_logger.log_evaluation(event, records, media)
            return event
        finally:
            model.train(was_training)
