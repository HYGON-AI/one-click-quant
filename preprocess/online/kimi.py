# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Kimi text-prefill execution. Model code owns attention; this adapter owns EP/state."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import os
import re
import types
from pathlib import Path

import torch
from torch import nn

from .base import LayerBatch, LayerModelAdapter, bind_weights, register_model_adapter
from .distributed import coordinated, sum_tensor
from preprocess.transforms.absorb import match_include


class KimiLayerAdapter(LayerModelAdapter):
    name = "kimi"

    def __init__(self, *, model_dir, raw_config, code_dir=None, dtype=torch.bfloat16,
                 expert_range=None, **_kwargs):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        self.model_dir = str(model_dir)
        self.code_dir = Path(code_dir or os.environ.get("KIMI_K31_CODE_DIR") or model_dir)
        for filename in ("modeling_kimi_linear.py", "configuration_kimi_k3.py"):
            if not (self.code_dir / filename).is_file():
                raise ValueError(f"missing Kimi runtime code {self.code_dir / filename}; use --calib-model-code")
        self.layer_class = get_class_from_dynamic_module(
            "modeling_kimi_linear.KimiDecoderLayer", str(self.code_dir), local_files_only=True)
        modeling = inspect.getmodule(self.layer_class)
        self.modeling = modeling
        self.config = modeling.KimiLinearConfig(**(raw_config.get("text_config") or raw_config))
        if (getattr(self.config, "dsa_config", None) or {}).get("dsa_layers") and not hasattr(modeling, "KimiDSAAttention"):
            raise ValueError("checkpoint requires DSA; the selected Kimi runtime code does not implement it")
        self.config._attn_implementation = "eager"
        self.config.use_cache = False
        self.dtype = dtype
        self.expert_range = expert_range or (0, int(self.config.num_experts or 0))
        self.embedding_key = "language_model.model.embed_tokens.weight"

    def identity(self):
        result = super().identity()
        result["model_code"] = {name: hashlib.sha256((self.code_dir / name).read_bytes()).hexdigest()
                                for name in ("modeling_kimi_linear.py", "configuration_kimi_k3.py")}
        result["class"] = self.layer_class.__name__
        result["execution_dependencies"] = {}
        for package in ("fla-core", "triton", "transformers"):
            try:
                result["execution_dependencies"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result["execution_dependencies"][package] = "unpackaged"
        return result

    def owns_module(self, name):
        expert = re.search(r"\.experts\.(\d+)\.", name + ".")
        return not expert or self.expert_range[0] <= int(expert[1]) < self.expert_range[1]

    def prepare_inputs(self, samples, loader, device):
        tensors = loader.materialize([self.embedding_key])
        try:
            embedding = tensors[self.embedding_key].to(device)
            result = []
            for sample in samples:
                ids, mask = sample["input_ids"].to(device), sample["attention_mask"].to(device)
                if ids.max() >= embedding.shape[0]:
                    raise ValueError("calibration token outside embedding vocabulary")
                # Text CLI uses one sequence at a time. Remove padding BEFORE any
                # model unpadding/routing, so every internal observation is valid.
                if ids.shape[0] != 1:
                    raise ValueError("Kimi calibration currently requires microbatch=1")
                ids = ids[:, mask[0].bool()]
                hidden = nn.functional.embedding(ids, embedding)
                positions = torch.arange(ids.shape[-1], device=device)[None, :]
                state = {"block_residual": hidden.new_zeros(hidden.shape[1], 0, hidden.shape[-1])}
                result.append(LayerBatch(hidden, torch.ones_like(ids, dtype=torch.bool), positions, state).copy())
            return result
        finally:
            loader.release([self.embedding_key])
            loader.clear()

    def build_layer(self, index, weights, prefix, device):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.dtype)
            with torch.device("meta"):
                layer = self.layer_class(self.config, index)
        finally:
            torch.set_default_dtype(previous)
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is not None:
            start, end = self.expert_range
            for expert in range(len(moe.experts)):
                if not start <= expert < end:
                    moe.experts[expert] = None
            # No global monkey patch of imported modeling classes.
            moe.moe_infer = types.MethodType(self._local_experts, moe)
        bind_weights(layer, weights, prefix)
        return layer

    @staticmethod
    def _local_experts(moe, x, topk_ids, topk_weight):
        def compute():
            result = torch.zeros_like(x, dtype=torch.float32)
            for expert_id, expert in enumerate(moe.experts):
                if expert is None:
                    continue
                token, slot = torch.where(topk_ids == expert_id)
                if not token.numel():
                    continue
                values = expert(x[token]).float() * topk_weight[token, slot, None].float()
                result.index_add_(0, token, values)
            return result
        # All ranks see the same inputs. Only local experts execute; shared
        # branches remain replicated. No duplicate-token all-gather is needed.
        result = coordinated("kimi-local-experts", compute)
        return sum_tensor(result).to(x.dtype)

    def attach_observers(self, layer, collector, prefix, batch):
        super().attach_observers(layer, collector, prefix, batch)
        # Router is a custom module with a functional linear, and is usually BF16.
        # Its input is nevertheless required by complete NormLinear groups.
        for name, module in layer.named_modules():
            if name.endswith("block_sparse_moe.gate") and not isinstance(module, nn.Linear):
                full_name = prefix + "." + name
                if not match_include(full_name, collector.include):
                    continue
                collector.register(full_name, module.weight.shape[-1])
                collector.handles.append(module.register_forward_pre_hook(
                    lambda mod, args, name=full_name: collector.observe(name, args[0], mask=batch.mask)))

    def observation_mask(self, name, value, batch):
        return None if ".experts." in name else batch.mask

    def forward(self, layer, batch):
        from transformers.masking_utils import create_causal_mask

        if not batch.mask.all():
            raise ValueError("Kimi adapter expects prepare_inputs to remove padding")
        cache_position = torch.arange(batch.hidden.shape[1], device=batch.hidden.device)
        mask = None
        if not layer.is_linear_attn:
            mask = create_causal_mask(config=self.config, inputs_embeds=batch.hidden,
                                      attention_mask=None, past_key_values=None,
                                      position_ids=batch.positions)
        output = layer(batch.hidden, attention_mask=mask, position_ids=batch.positions,
                       past_key_values=None, use_cache=False, output_attentions=False,
                       cache_position=cache_position, block_residual=batch.state["block_residual"])
        hidden, residual = output if isinstance(output, tuple) else (output, batch.state["block_residual"])
        return LayerBatch(hidden, batch.mask, batch.positions, {"block_residual": residual})


for _name in ("kimi", "kimi_k3", "kimi_k31_pro"):
    register_model_adapter(_name, KimiLayerAdapter)
