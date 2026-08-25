from __future__ import annotations

import logging
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from .checkpoint import load_model_weights
from .config import config_from_args, config_parser
from .data import ImageManifestDataset, SkipBadSamples, collate_evaluation
from .encoders import build_encoder
from .evaluation import Evaluator
from .model import frozen_inference_dtype, load_sdxl


def reconstruct(config: dict) -> None:
    settings = config.get("reconstruction", {})
    checkpoint = settings.get("checkpoint")
    if not checkpoint:
        raise ValueError("Specify the conditioning weights with reconstruction.checkpoint")
    accelerator = Accelerator(mixed_precision=config["training"]["mixed_precision"])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    encoder = build_encoder(config["encoder"])
    dim = encoder.feature_dim if config["encoder"]["feature_mode"] == "global" else encoder.dense_dim
    components = load_sdxl(config["model"], dim, config["encoder"]["feature_mode"])
    payload = load_model_weights(components.conditioned_unet, checkpoint, components.conditioned_unet.metadata)
    dataset = ImageManifestDataset(
        settings["manifest"] or config["data"]["val_manifest"],
        config["data"]["val_root"] or config["data"]["root"],
        config["data"]["resolution"],
        encoder.preprocess,
        True,
        limit=config["evaluation"]["num_samples"],
    )
    loader = DataLoader(
        SkipBadSamples(dataset),
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        collate_fn=collate_evaluation,
    )
    components.conditioned_unet, loader = accelerator.prepare(components.conditioned_unet, loader)
    frozen_dtype = frozen_inference_dtype(config["training"]["mixed_precision"], accelerator.device)
    components.to_device(accelerator.device, text_dtype=frozen_dtype)
    if not config["model"]["include_text_tokens"]:
        components.cache_empty_text(accelerator.device)
    image_dtype = frozen_dtype if config["encoder"]["type"] == "hf_clip" else torch.float32
    encoder.to(device=accelerator.device, dtype=image_dtype).eval()
    evaluator = Evaluator(accelerator, components, encoder, loader, config["evaluation"], Path(settings["output_dir"]))
    step = int(payload.get("step", 0))
    evaluator.run(step, 0, 0.0)


def main() -> None:
    parser = config_parser("Reconstruct images with trained DEFUSE weights")
    args = parser.parse_args()
    config = config_from_args(args)
    if config is not None:
        reconstruct(config)


if __name__ == "__main__":
    main()
