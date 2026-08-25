from __future__ import annotations

import math

import torch
from diffusers.models.attention_processor import AttnProcessor2_0, IPAdapterAttnProcessor2_0
from torch import nn


class FeedForward(nn.Sequential):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__(nn.LayerNorm(dim), nn.Linear(dim, dim * mult, bias=False), nn.GELU(), nn.Linear(dim * mult, dim, bias=False))


class PerceiverAttention(nn.Module):
    def __init__(self, dim: int, dim_head: int = 64, heads: int = 12) -> None:
        super().__init__()
        self.heads = heads
        inner = dim_head * heads
        self.scale = dim_head**-0.5
        self.norm_x = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, features: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        features, normalized_latents = self.norm_x(features), self.norm_latents(latents)
        query = self.to_q(normalized_latents)
        key, value = self.to_kv(torch.cat((features, normalized_latents), dim=1)).chunk(2, dim=-1)
        batch, heads = query.shape[0], self.heads
        reshape = lambda tensor: tensor.view(batch, -1, heads, tensor.shape[-1] // heads).transpose(1, 2)
        query, key, value = map(reshape, (query, key, value))
        weights = (query * self.scale) @ key.transpose(-1, -2)
        output = weights.softmax(dim=-1) @ value
        return self.to_out(output.transpose(1, 2).reshape(batch, -1, heads * output.shape[-1]))


class PerceiverResampler(nn.Module):
    """Small IP-Adapter-style resampler for CNN or ViT dense feature maps."""

    def __init__(self, input_dim: int, output_dim: int, num_tokens: int, depth: int = 1) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, output_dim)
        self.latents = nn.Parameter(torch.randn(1, num_tokens, output_dim) / math.sqrt(output_dim))
        self.layers = nn.ModuleList(
            [nn.ModuleList((PerceiverAttention(output_dim), FeedForward(output_dim))) for _ in range(depth)]
        )
        self.output_proj = nn.Linear(output_dim, output_dim)
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.input_proj(features)
        latents = self.latents.expand(features.shape[0], -1, -1)
        for attention, feed_forward in self.layers:
            latents = attention(features, latents) + latents
            latents = feed_forward(latents) + latents
        return self.output_norm(self.output_proj(latents))


class GlobalTokenProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_tokens: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.output_dim = output_dim
        self.proj = nn.Linear(input_dim, output_dim * num_tokens)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(f"Global projection expects [B,D], got {tuple(features.shape)}")
        return self.norm(self.proj(features).view(features.shape[0], self.num_tokens, self.output_dim))


def build_projector(mode: str, input_dim: int, output_dim: int, num_tokens: int) -> nn.Module:
    if mode == "global":
        return GlobalTokenProjector(input_dim, output_dim, num_tokens)
    if mode == "dense":
        return PerceiverResampler(input_dim, output_dim, num_tokens)
    raise ValueError(f"Unknown feature mode: {mode}")


def install_ip_adapter_attention(unet: nn.Module, num_tokens: int) -> list[str]:
    """Install separate image-attention branches and match the legacy trainable set."""
    unet.requires_grad_(False)
    state = unet.state_dict()
    processors = {}
    for name in unet.attn_processors:
        if name.endswith("attn1.processor"):
            processors[name] = AttnProcessor2_0()
            continue
        layer_name = name.removesuffix(".processor")
        text_key = state[f"{layer_name}.to_k.weight"]
        processor = IPAdapterAttnProcessor2_0(
            hidden_size=text_key.shape[0],
            cross_attention_dim=text_key.shape[1],
            num_tokens=num_tokens,
        )
        processor.to_k_ip[0].weight.data.copy_(text_key)
        processor.to_v_ip[0].weight.data.copy_(state[f"{layer_name}.to_v.weight"])
        processors[name] = processor
    unet.set_attn_processor(processors)

    selected = []
    for name, parameter in unet.named_parameters():
        frozen_projection = any(part in name for part in (".to_q.", ".to_k.", ".to_v."))
        if ".attn2." in name and not frozen_projection:
            parameter.requires_grad_(True)
            selected.append(name)
    if not selected:
        raise ValueError("No trainable IP-Adapter cross-attention parameters found in the UNet")
    return selected
