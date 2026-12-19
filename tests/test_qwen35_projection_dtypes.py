from types import SimpleNamespace

import torch
import torch.nn as nn

from g05.models.g05.qwen35.mixture_qwen35 import (
    MixtureQwen35,
    _cast_attention_mask_for_query,
)
from g05.models.g05.qwen35.gated_deltanet import Qwen3_5GatedDeltaNet
from g05.models.g05.qwen35.vision import Qwen3_5VisionAttention, Qwen3_5VisionMLP


def test_vision_qkv_casts_fp32_norm_output_to_projection_dtype():
    config = SimpleNamespace(hidden_size=8, num_heads=2)
    attention = Qwen3_5VisionAttention(config).half()

    query, key, value = attention._project_qkv(torch.randn(4, 8, dtype=torch.float32))

    assert query.dtype == key.dtype == value.dtype == torch.float16
    assert query.shape == key.shape == value.shape == (4, 2, 4)


def test_vision_mlp_casts_fp32_norm_output_to_projection_dtype():
    config = SimpleNamespace(hidden_size=8, intermediate_size=16)
    mlp = Qwen3_5VisionMLP(config).half()

    output = mlp(torch.randn(4, 8, dtype=torch.float32))

    assert output.dtype == torch.float16
    assert output.shape == (4, 8)


def test_mixture_casts_fp32_projector_output_to_backbone_dtype():
    class _LinearAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = nn.Linear(8, 12, bias=False).half()

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = _LinearAttention()

    mixture = MixtureQwen35.__new__(MixtureQwen35)
    nn.Module.__init__(mixture)
    mixture.layers = nn.ModuleList([_Layer()])

    output = mixture._cast_inputs_to_backbone(torch.randn(2, 4, 8, dtype=torch.float32))

    assert mixture.backbone_dtype == torch.float16
    assert output.dtype == torch.float16


def test_gated_deltanet_casts_sensitive_fp32_outputs_at_projection_boundaries():
    module = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    nn.Module.__init__(module)
    module.conv1d = nn.Conv1d(12, 12, kernel_size=2, groups=12, bias=False).half()
    module.out_proj = nn.Linear(8, 8, bias=False).half()

    conv_input = module._cast_for_conv1d(torch.randn(2, 12, 4, dtype=torch.float32))
    projection_input = module._cast_for_output_projection(
        torch.randn(2, 4, 8, dtype=torch.float32)
    )

    assert conv_input.dtype == torch.float16
    assert projection_input.dtype == torch.float16


def test_attention_mask_matches_half_query_for_mps_sdpa():
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.float32)
    query = torch.randn(1, 2, 4, 8, dtype=torch.float16)

    output = _cast_attention_mask_for_query(mask, query)

    assert output.dtype == torch.float16
    assert _cast_attention_mask_for_query(None, query) is None
