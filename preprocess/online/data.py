# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bounded text input loading; model input/state construction stays in adapters."""

import hashlib
import json
from pathlib import Path

import torch


def load_samples(path, model, *, max_samples, max_length, trust_remote_code=False):
    if min(max_samples, max_length) <= 0:
        raise ValueError("calibration sample count and length must be positive")
    samples, tokenizer = [], None
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("each calibration JSONL row must be an object")
            if any(k in row for k in ("pixel_values", "images", "video", "past_key_values")):
                raise ValueError("online CLI currently supports text prefill only")
            if "input_ids" in row:
                if not isinstance(row["input_ids"], list) or any(type(v) is not int for v in row["input_ids"]):
                    raise ValueError("input_ids must be a list of integers")
                ids = torch.tensor([row["input_ids"][:max_length]], dtype=torch.long)
                mask = torch.tensor([row.get("attention_mask", [1] * ids.shape[-1])[:max_length]])
            else:
                if tokenizer is None:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
                text = row.get("text", row.get("inputs_pretokenized"))
                if text is None and "messages" in row:
                    text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
                if not isinstance(text, str):
                    raise ValueError("calibration JSONL needs text/messages/input_ids/inputs_pretokenized")
                batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
                ids, mask = batch["input_ids"], batch["attention_mask"]
            if ids.ndim != 2 or not ids.numel() or mask.shape != ids.shape or not mask.any():
                raise ValueError("invalid/empty calibration tokens or attention_mask")
            if not torch.all((mask == 0) | (mask == 1)) or (ids < 0).any():
                raise ValueError("invalid token ids or nonbinary calibration mask")
            samples.append({"input_ids": ids, "attention_mask": mask.bool()})
            if len(samples) >= max_samples:
                break
    if not samples:
        raise ValueError("empty calibration dataset")
    return samples


def input_identity(samples, path):
    digest = hashlib.sha256()
    for batch in samples:
        for key in sorted(batch):
            value = batch[key].contiguous()
            digest.update(key.encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.numpy().tobytes())
    return {"data": str(Path(path).resolve()), "tokenized_sha256": digest.hexdigest(),
            "samples": len(samples), "tokens": sum(int(s["attention_mask"].sum()) for s in samples)}
