"""Resolve local checkpoint adapters, falling back to the MoE-Quant registry."""

from __future__ import annotations

import logging
from typing import Any, Optional

from preprocess.fused_RTN.models.qwen_flash_next import Qwen38FlashNextCheckpointAdapter

logger = logging.getLogger(__name__)

# Add local model implementations here; the orchestration needs no model names.
LOCAL_ADAPTERS = (Qwen38FlashNextCheckpointAdapter,)


def resolve_checkpoint_adapter(config: Any, *, model_dir: Optional[str] = None):
    for adapter_class in LOCAL_ADAPTERS:
        if adapter_class.matches(config):
            adapter = adapter_class(config, model_dir=model_dir)
            logger.info("fused_RTN checkpoint adapter: %s (local)", adapter.name)
            return adapter

    # Import MoE-Quant subclasses only after the library path is configured.
    if getattr(config, "model_type", None) == "kimi_k31":
        from preprocess.fused_RTN.models.kimi_k31_pro import KimiK31ProCheckpointAdapter

        return KimiK31ProCheckpointAdapter(config, model_dir=model_dir)

    from src.models.registry import get_model_adapter

    adapter = get_model_adapter(config)
    logger.info("fused_RTN checkpoint adapter: %s (MoE-Quant)", adapter.name)
    return adapter
