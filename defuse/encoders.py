from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models, transforms
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

LOGGER = logging.getLogger(__name__)


def _load_file(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def _unwrap_state_dict(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict):
        raise ValueError("Encoder checkpoint does not contain state_dict")
    cleaned = {}
    for name, value in state.items():
        if not torch.is_tensor(value):
            continue
        while name.startswith(("module.", "model.")):
            name = name.split(".", 1)[1]
        cleaned[name] = value
    return cleaned


class FrozenImageEncoder(nn.Module):
    feature_dim: int
    dense_dim: int

    def __init__(self, feature_mode: str) -> None:
        super().__init__()
        self.feature_mode = feature_mode

    def train(self, mode: bool = True) -> "FrozenImageEncoder":
        super().train(False)
        return self

    def freeze(self) -> None:
        self.requires_grad_(False)
        self.eval()


class HFCLIPEncoder(FrozenImageEncoder):
    def __init__(self, model_name: str, checkpoint: str | None, feature_mode: str) -> None:
        super().__init__(feature_mode)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        if checkpoint:
            state = _unwrap_state_dict(_load_file(checkpoint))
            vision = {k: v for k, v in state.items() if k.startswith(("vision_model.", "visual_projection."))}
            if not vision:
                raise ValueError("Checkpoint contains no weights for the Hugging Face CLIP vision branch")
            incompatible = self.model.load_state_dict(vision, strict=False)
            loaded = len(self.model.state_dict()) - len(incompatible.missing_keys)
            if loaded / len(self.model.state_dict()) < 0.9:
                raise ValueError(f"CLIP checkpoint matched only {loaded}/{len(self.model.state_dict())} tensors")
            if incompatible.unexpected_keys:
                LOGGER.warning("Encoder checkpoint contains unused keys: %s", incompatible.unexpected_keys[:5])
        self.feature_dim = self.model.config.projection_dim
        self.dense_dim = self.model.config.hidden_size
        self.freeze()

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.processor(images=image, return_tensors="pt").pixel_values[0]

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        output = self.model(pixels, output_hidden_states=self.feature_mode == "dense")
        if self.feature_mode == "global":
            features = output.image_embeds
            if features.ndim != 2:
                raise RuntimeError(f"Invalid global CLIP feature shape: {tuple(features.shape)}")
            return features
        features = output.hidden_states[-2]
        if features.ndim != 3:
            raise RuntimeError(f"Invalid dense CLIP feature shape: {tuple(features.shape)}")
        return features


class TorchvisionCNNEncoder(FrozenImageEncoder):
    def __init__(self, architecture: str, checkpoint: str | None, feature_mode: str) -> None:
        super().__init__(feature_mode)
        if architecture not in models.list_models():
            raise ValueError(f"Unsupported torchvision model: {architecture}")
        if not architecture.startswith("resnet"):
            raise ValueError(f"The torchvision encoder supports only ResNet, got: {architecture}")
        self.model = models.get_model(architecture, weights=None)
        if checkpoint:
            state = _unwrap_state_dict(_load_file(checkpoint))
            incompatible = self.model.load_state_dict(state, strict=False)
            loaded = len(self.model.state_dict()) - len(incompatible.missing_keys)
            if loaded / len(self.model.state_dict()) < 0.8:
                raise ValueError(f"Torchvision checkpoint matched only {loaded}/{len(self.model.state_dict())} tensors")
        self.feature_dim = self.model.fc.in_features
        self.features = nn.Sequential(*list(self.model.children())[:-2])
        self.dense_dim = self.feature_dim
        self.transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
        self.freeze()

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        feature_map = self.features(pixels)
        if feature_map.ndim != 4:
            raise RuntimeError(f"Invalid CNN feature-map shape: {tuple(feature_map.shape)}")
        if self.feature_mode == "dense":
            return feature_map.flatten(2).transpose(1, 2)
        return F.adaptive_avg_pool2d(feature_map, 1).flatten(1)


def build_encoder(config: dict[str, Any]) -> FrozenImageEncoder:
    feature_mode = config["feature_mode"]
    checkpoint = config.get("checkpoint")
    if config["type"] == "hf_clip":
        encoder: FrozenImageEncoder = HFCLIPEncoder(config["model"], checkpoint, feature_mode)
    elif config["type"] == "torchvision":
        encoder = TorchvisionCNNEncoder(config["model"], checkpoint, feature_mode)
    else:
        raise ValueError(f"Unknown encoder.type: {config['type']}")
    LOGGER.info(
        "encoder=%s mode=%s feature_dim=%d dense_dim=%d (frozen, eval)",
        config["type"],
        feature_mode,
        encoder.feature_dim,
        encoder.dense_dim,
    )
    return encoder
