from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from torch import nn
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from .conditioning import build_projector, install_ip_adapter_attention

LOGGER = logging.getLogger(__name__)


@dataclass
class SDXLComponents:
    noise_scheduler: DDPMScheduler
    sample_scheduler: DDIMScheduler
    vae: AutoencoderKL
    tokenizer: CLIPTokenizer
    tokenizer_2: CLIPTokenizer
    text_encoder: CLIPTextModel | None
    text_encoder_2: CLIPTextModelWithProjection | None
    conditioned_unet: "ConditionedUNet"
    empty_text_tokens: torch.Tensor | None = None
    empty_pooled_text: torch.Tensor | None = None

    def to_device(self, device: torch.device, text_dtype: torch.dtype = torch.float32) -> None:
        self.vae.to(device).eval()
        for encoder in (self.text_encoder, self.text_encoder_2):
            if encoder is not None:
                encoder.to(device=device, dtype=text_dtype).eval()

    @torch.no_grad()
    def cache_empty_text(self, device: torch.device) -> None:
        self.empty_text_tokens, self.empty_pooled_text = _encode_prompts(self, [""], device)
        self.text_encoder = None
        self.text_encoder_2 = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        LOGGER.info("Cached empty-text conditioning and released both text encoders")


class ConditionedUNet(nn.Module):
    def __init__(
        self,
        unet: UNet2DConditionModel,
        projector: nn.Module,
        image_tokens: int,
        feature_dim: int,
        feature_mode: str,
        include_text_tokens: bool,
    ) -> None:
        super().__init__()
        self.unet = unet
        self.projector = projector
        self.image_tokens = image_tokens
        self.feature_dim = feature_dim
        self.feature_mode = feature_mode
        self.include_text_tokens = include_text_tokens

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_type": "sdxl",
            "image_tokens": self.image_tokens,
            "feature_dim": self.feature_dim,
            "feature_mode": self.feature_mode,
            "cross_attention_dim": self.unet.config.cross_attention_dim,
            "include_text_tokens": self.include_text_tokens,
            "conditioning_version": 2,
        }

    def condition_tokens(
        self, image_features: torch.Tensor, text_tokens: torch.Tensor | None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        image_tokens = self.projector(image_features.to(dtype=next(self.projector.parameters()).dtype))
        if text_tokens is None:
            raise ValueError("Dual-branch conditional attention requires text tokens")
        return text_tokens.to(image_tokens.dtype), [image_tokens]

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        image_features: torch.Tensor,
        text_tokens: torch.Tensor | None,
        pooled_text: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.condition_tokens(image_features, text_tokens)
        return self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=condition,
            added_cond_kwargs={"text_embeds": pooled_text, "time_ids": time_ids},
        ).sample


def load_sdxl(config: dict[str, Any], feature_dim: int, feature_mode: str) -> SDXLComponents:
    path = config["pretrained"]
    if config["type"] != "sdxl":
        raise ValueError("Only SDXL is supported in stage one")
    scheduler = DDPMScheduler.from_pretrained(path, subfolder="scheduler")
    sample_scheduler = DDIMScheduler.from_pretrained(path, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(path, subfolder="text_encoder")
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(path, subfolder="text_encoder_2")
    vae = AutoencoderKL.from_pretrained(path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(path, subfolder="unet")
    selected = install_ip_adapter_attention(unet, config["image_tokens"])
    projector = build_projector(feature_mode, feature_dim, unet.config.cross_attention_dim, config["image_tokens"])
    model = ConditionedUNet(
        unet,
        projector,
        config["image_tokens"],
        feature_dim,
        feature_mode,
        bool(config["include_text_tokens"]),
    )
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
    LOGGER.info("Trainable parameters: %d tensors, %d parameters total", len(trainable), sum(size for _, size in trainable))
    LOGGER.info("Trainable IP-Adapter cross-attention tensors: %d", len(selected))
    for name, size in trainable:
        LOGGER.debug("trainable %s: %d", name, size)
    return SDXLComponents(scheduler, sample_scheduler, vae, tokenizer, tokenizer_2, text_encoder, text_encoder_2, model)


@torch.no_grad()
def _encode_prompts(
    components: SDXLComponents, prompts: Sequence[str], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if components.text_encoder is None or components.text_encoder_2 is None:
        raise RuntimeError("Text encoders have been released; cannot encode new prompts")
    ids = components.tokenizer(
        list(prompts),
        padding="max_length",
        truncation=True,
        max_length=components.tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids.to(device)
    ids_2 = components.tokenizer_2(
        list(prompts),
        padding="max_length",
        truncation=True,
        max_length=components.tokenizer_2.model_max_length,
        return_tensors="pt",
    ).input_ids.to(device)
    first = components.text_encoder(ids, output_hidden_states=True)
    second = components.text_encoder_2(ids_2, output_hidden_states=True)
    tokens = torch.cat((first.hidden_states[-2], second.hidden_states[-2]), dim=-1)
    return tokens, second.text_embeds


@torch.no_grad()
def encode_text(
    components: SDXLComponents,
    texts: Sequence[str],
    device: torch.device,
    include_text_tokens: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if include_text_tokens:
        return _encode_prompts(components, texts, device)
    if components.empty_text_tokens is None or components.empty_pooled_text is None:
        raise RuntimeError("Empty-text conditioning has not been precomputed")
    batch_size = len(texts)
    return (
        components.empty_text_tokens.repeat(batch_size, 1, 1),
        components.empty_pooled_text.repeat(batch_size, 1),
    )


def frozen_inference_dtype(mixed_precision: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mixed_precision, torch.float32)


def make_time_ids(batch: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.cat((batch["original_size"], batch["crop_coords"], batch["target_size"]), dim=1).to(
        device=device, dtype=dtype
    )


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
