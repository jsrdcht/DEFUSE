from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention
from diffusers.models.attention_processor import IPAdapterAttnProcessor2_0
from torch import nn

from defuse.conditioning import build_projector, install_ip_adapter_attention
from defuse.encoders import TorchvisionCNNEncoder
from defuse.model import ConditionedUNet, SDXLComponents, encode_text, frozen_inference_dtype


def test_torchvision_global_and_dense_shapes():
    pixels = torch.randn(2, 3, 224, 224)
    global_encoder = TorchvisionCNNEncoder("resnet18", None, "global")
    dense_encoder = TorchvisionCNNEncoder("resnet18", None, "dense")
    with torch.no_grad():
        assert global_encoder(pixels).shape == (2, 512)
        dense = dense_encoder(pixels)
    assert dense.ndim == 3 and dense.shape[0] == 2 and dense.shape[-1] == 512
    assert not global_encoder.training
    assert not any(parameter.requires_grad for parameter in global_encoder.parameters())


@pytest.mark.parametrize("architecture", ["vgg11", "alexnet"])
def test_torchvision_rejects_non_resnet_architectures(architecture):
    with pytest.raises(ValueError, match="supports only ResNet"):
        TorchvisionCNNEncoder(architecture, None, "global")


def test_global_and_dense_projection_shapes():
    global_projector = build_projector("global", 32, 64, 4)
    assert isinstance(global_projector.proj, nn.Linear)
    assert global_projector(torch.randn(2, 32)).shape == (2, 4, 64)
    assert build_projector("dense", 32, 64, 4)(torch.randn(2, 17, 32)).shape == (2, 4, 64)


class ToyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"cross_attention_dim": 4})()
        self.block = nn.Module()
        self.block.attn1 = Attention(query_dim=4, heads=1, dim_head=4)
        self.block.attn2 = Attention(query_dim=4, cross_attention_dim=4, heads=1, dim_head=4)

    @property
    def attn_processors(self):
        return {
            "block.attn1.processor": self.block.attn1.processor,
            "block.attn2.processor": self.block.attn2.processor,
        }

    def set_attn_processor(self, processors):
        self.block.attn1.set_processor(processors["block.attn1.processor"])
        self.block.attn2.set_processor(processors["block.attn2.processor"])


def test_conditioning_keeps_text_and_image_tokens_separate_when_text_is_disabled():
    projector = build_projector("global", 4, 4, 2)
    model = ConditionedUNet(ToyUNet(), projector, 2, 4, "global", include_text_tokens=False)
    text = torch.randn(1, 77, 4)
    text_condition, image_conditions = model.condition_tokens(torch.randn(1, 4), text)
    assert text_condition.shape == (1, 77, 4)
    assert len(image_conditions) == 1 and image_conditions[0].shape == (1, 2, 4)


def test_install_ip_adapter_freezes_original_projections_and_copies_kv():
    unet = ToyUNet()
    original_k = unet.block.attn2.to_k.weight.detach().clone()
    selected = install_ip_adapter_attention(unet, num_tokens=2)
    states = {name: parameter.requires_grad for name, parameter in unet.named_parameters()}
    assert selected
    assert not states["block.attn2.to_q.weight"]
    assert not states["block.attn2.to_k.weight"]
    assert not states["block.attn2.to_v.weight"]
    assert states["block.attn2.to_out.0.weight"]
    assert states["block.attn2.processor.to_k_ip.0.weight"]
    assert torch.equal(unet.block.attn2.processor.to_k_ip[0].weight, original_k)


def test_ip_adapter_attention_uses_two_independent_softmax_branches():
    attention = Attention(query_dim=4, cross_attention_dim=4, heads=1, dim_head=4, bias=False, out_bias=False)
    processor = IPAdapterAttnProcessor2_0(hidden_size=4, cross_attention_dim=4, num_tokens=2)
    attention.set_processor(processor)
    identity = torch.eye(4)
    with torch.no_grad():
        for layer in (attention.to_q, attention.to_k, attention.to_v, attention.to_out[0]):
            layer.weight.copy_(identity)
        processor.to_k_ip[0].weight.copy_(identity)
        processor.to_v_ip[0].weight.copy_(identity)

    query = torch.tensor([[[2.0, 0.0, 0.0, 0.0]]])
    text = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
    image = torch.tensor([[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]])
    actual = attention(query, encoder_hidden_states=(text, [image]))
    q = query.view(1, 1, 1, 4)
    expected = F.scaled_dot_product_attention(q, text.view(1, 1, 2, 4), text.view(1, 1, 2, 4))
    expected += F.scaled_dot_product_attention(q, image.view(1, 1, 2, 4), image.view(1, 1, 2, 4))
    assert torch.allclose(actual, expected.view(1, 1, 4))


class FakeTokenizer:
    model_max_length = 77

    def __init__(self):
        self.calls = 0

    def __call__(self, prompts, **_kwargs):
        self.calls += 1
        return SimpleNamespace(input_ids=torch.ones(len(prompts), 77, dtype=torch.long))


class FakeTextEncoder(nn.Module):
    def __init__(self, width, projected=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.projected = projected

    def forward(self, input_ids, output_hidden_states=False):
        hidden = self.weight.view(1, 1, -1).expand(len(input_ids), input_ids.shape[1], -1)
        output = SimpleNamespace(hidden_states=(hidden, hidden))
        if self.projected:
            output.text_embeds = self.weight.view(1, -1).expand(len(input_ids), -1)
        return output


def test_empty_text_is_cached_once_and_text_encoders_are_released():
    tokenizer, tokenizer_2 = FakeTokenizer(), FakeTokenizer()
    components = SDXLComponents(
        None,
        None,
        nn.Linear(1, 1),
        tokenizer,
        tokenizer_2,
        FakeTextEncoder(2),
        FakeTextEncoder(3, projected=True),
        ToyUNet(),
    )
    components.to_device(torch.device("cpu"), text_dtype=torch.float32)
    components.cache_empty_text(torch.device("cpu"))

    assert components.text_encoder is None and components.text_encoder_2 is None
    tokens, pooled = encode_text(components, ["ignored", "ignored"], torch.device("cpu"), False)
    assert tokens.shape == (2, 77, 5) and pooled.shape == (2, 3)
    assert tokenizer.calls == tokenizer_2.calls == 1
    assert torch.equal(tokens[0], tokens[1]) and torch.equal(pooled[0], pooled[1])


def test_frozen_inference_dtype_uses_half_only_on_cuda():
    assert frozen_inference_dtype("fp16", torch.device("cuda")) == torch.float16
    assert frozen_inference_dtype("bf16", torch.device("cuda")) == torch.bfloat16
    assert frozen_inference_dtype("fp16", torch.device("cpu")) == torch.float32
