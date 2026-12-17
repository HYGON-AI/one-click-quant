"""Model-independent config loading, including unregistered architectures."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)


def get_config_value(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _dict_to_namespace(obj: Any) -> Any:
    """Recursively turn nested dicts into ``SimpleNamespace`` (attr access)."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _dict_to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_dict_to_namespace(v) for v in obj]
    return obj


def load_checkpoint_config(model_dir: str | os.PathLike) -> Any:
    """Load HF config for fused_RTN without requiring Transformers registration.

    Tries ``AutoConfig.from_pretrained`` first (works when the arch is known or
    remote-code ships ``configuration_*.py``). Falls back to ``config.json`` as
    nested ``SimpleNamespace`` so brand-new ``model_type`` values like
    ``qwen4_moe`` / ``qwen4_exp`` still resolve through local adapters.
    """
    model_dir = str(model_dir)
    try:
        from transformers import AutoConfig  # noqa: WPS433

        return AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001 — any AutoConfig failure -> JSON
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing config.json under {model_dir}") from exc
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        logger.warning(
            "AutoConfig failed for %s (%s); using config.json namespace fallback",
            model_dir,
            type(exc).__name__,
        )
        return _dict_to_namespace(raw)
