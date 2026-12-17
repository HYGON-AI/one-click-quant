"""Compatibility imports for the former checkpoint-adapter module.

Implementations live in models/: shared config/registry helpers are separate
from architecture-specific adapters and scheduling policies.
"""

from preprocess.fused_RTN.models import load_checkpoint_config, resolve_checkpoint_adapter
from preprocess.fused_RTN.models.qwen_flash_next import (
    Qwen38FlashNextCheckpointAdapter,
    _glob_matches,  # Compatibility for existing Qwen plan-checking scripts.
)

__all__ = [
    "Qwen38FlashNextCheckpointAdapter",
    "load_checkpoint_config",
    "resolve_checkpoint_adapter",
]
