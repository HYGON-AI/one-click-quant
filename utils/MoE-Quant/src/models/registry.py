# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Model adapter registry."""

from typing import Any, List, Type

from .base import ModelAdapter
from .deepseek_v3_adapter import DeepSeekV3Adapter
from .glm5_next_adapter import Glm5NextAdapter
from .glm_moe_dsa_adapter import GlmMoeDsaAdapter
from .kimi_k3_adapter import KimiK3Adapter
from .mimo_v2_adapter import MiMoV2Adapter
from .qwen3_5_moe_adapter import Qwen35MoeAdapter
from .qwen4_moe_adapter import Qwen4MoeAdapter
from .step5_adapter import Step5Adapter


# More specific adapters must appear before less specific adapters.
_ADAPTER_CLASSES: List[Type[ModelAdapter]] = [
    MiMoV2Adapter,
    Step5Adapter,
    KimiK3Adapter,
    Glm5NextAdapter,
    GlmMoeDsaAdapter,
    Qwen4MoeAdapter,
    Qwen35MoeAdapter,
    DeepSeekV3Adapter,
]


def get_model_adapter(config: Any) -> ModelAdapter:
    """Select an adapter from a Transformers config."""
    for adapter_class in _ADAPTER_CLASSES:
        if adapter_class.matches(config):
            return adapter_class(config)

    raise ValueError(
        "Unsupported model configuration: "
        f"model_type={getattr(config, 'model_type', None)!r}, "
        f"architectures={getattr(config, 'architectures', None)!r}. "
        "MoE-Quant currently supports DeepSeek-V3-style models, "
        "Qwen3.5/Qwen3.8 MoE text models, Qwen4-MoE (qwen4_moe), "
        "GLM-5.3 (glm_moe_dsa), GLM-5.3-Flash (glm5_next), Kimi-K3, and MiMo-V2 (mimo_v2)."
    )


__all__ = [
    "ModelAdapter",
    "DeepSeekV3Adapter",
    "Glm5NextAdapter",
    "GlmMoeDsaAdapter",
    "KimiK3Adapter",
    "MiMoV2Adapter",
    "Qwen35MoeAdapter",
    "Qwen4MoeAdapter",
    "get_model_adapter",
]
