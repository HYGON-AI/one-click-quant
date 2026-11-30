#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Drive 128-sample calibration collection on SGLang and audit captured 93-layer activations."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import torch


def build_calib_prompts(num_samples: int = 128) -> List[str]:
    seeds = [
        "请用简洁清晰的步骤推导二次方程 ax^2 + bx + c = 0 的求根公式，并讨论判别式小于零时的复数解。",
        "Write a production-ready Python async worker pool with bounded queue, graceful shutdown, and backpressure.",
        "Explain the mathematical difference between Kimi Delta Attention (KDA) linear recurrence and DeepSeek Sparse Attention (DSA) top-k indexer.",
        "给定一个包含 N 个整数的数组，如何在 O(N log N) 时间内统计逆序对数量？请给出归并排序实现并分析空间复杂度。",
        "Compare INT4 channel-wise SSZ quantization vs W8A8 dynamic SmoothQuant on MoE routed experts and shared latent projections.",
        "请阅读以下系统架构描述并总结三个潜在性能瓶颈：分布式推理中 TP8xPP4 跨机流水线气泡、EP32 All-to-All 尾延迟与 KV Cache 碎片。",
        "Implement a thread-safe LRU cache in C++17 using std::list and std::unordered_map with O(1) get and put.",
        "在离散概率论中，为什么大数定律不能直接推出中心极限定理？请从特征函数与方差收敛条件角度说明。",
    ]
    prompts: List[str] = []
    for i in range(num_samples):
        base = seeds[i % len(seeds)]
        repeat_pad = " ".join(
            [f"[sample={i:03d}, topic={i % 8}]"]
            + ["详细分析数值稳定性、边界条件、时间复杂度与工程权衡。"] * (1 + (i % 4))
        )
        prompts.append(f"{base}\n\n补充约束 {i}: {repeat_pad}")
    return prompts


def send_one(url: str, model: str, prompt: str, idx: int) -> bool:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return bool(data.get("choices"))


def cmd_send(args: argparse.Namespace) -> int:
    if args.num_samples <= 0:
        raise ValueError(f"--num-samples must be > 0, got {args.num_samples}")
    if args.concurrency <= 0:
        raise ValueError(f"--concurrency must be > 0, got {args.concurrency}")
    prompts = build_calib_prompts(args.num_samples)
    t0 = time.time()
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(send_one, args.url, args.model, p, i)
            for i, p in enumerate(prompts)
        ]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok += 1
            if i % 16 == 0 or i == len(prompts):
                print(f"[calib-send] {i}/{len(prompts)} ok={ok} elapsed={time.time()-t0:.1f}s", flush=True)
    if ok != len(prompts):
        raise RuntimeError(f"Only {ok}/{len(prompts)} calibration requests succeeded")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    if args.num_layers <= 0:
        raise ValueError(f"--num-layers must be > 0, got {args.num_layers}")
    if args.min_rows <= 0:
        raise ValueError(f"--min-rows must be > 0, got {args.min_rows}")
    calib_dir = Path(args.calib_dir)
    if not calib_dir.exists():
        raise FileNotFoundError(f"Missing calib_dir: {calib_dir}")

    missing = []
    bad = []
    checked_tensors = 0
    min_rows_seen = 10**9
    for lid in range(args.num_layers):
        p = calib_dir / f"layer_{lid}.pt"
        if not p.exists():
            missing.append(lid)
            continue
        data: Dict[str, torch.Tensor] = torch.load(p, map_location="cpu", weights_only=True)
        expected_keys = ["attn_in", "mlp_in"] + (["routed_up_in"] if lid >= 1 else [])
        for k in expected_keys:
            if k not in data:
                bad.append((lid, k, "missing_key"))
                continue
            t = data[k]
            if t.ndim != 2 or t.shape[0] < args.min_rows:
                bad.append((lid, k, f"shape={tuple(t.shape)} < min_rows={args.min_rows}"))
                continue
            exp_dim = 3584 if k == "routed_up_in" else 7168
            if t.shape[1] != exp_dim:
                bad.append((lid, k, f"dim={t.shape[1]} != {exp_dim}"))
                continue
            if not torch.isfinite(t.float()).all():
                bad.append((lid, k, "nan_or_inf"))
                continue
            checked_tensors += 1
            min_rows_seen = min(min_rows_seen, int(t.shape[0]))

    if missing or bad or checked_tensors == 0:
        raise RuntimeError(
            f"Calib audit failed! checked_tensors={checked_tensors}, "
            f"missing_layers={missing[:10]} (total {len(missing)}), "
            f"bad_entries={bad[:10]} (total {len(bad)})"
        )
    print(
        f"CALIB_AUDIT_PASSED: layers=0..{args.num_layers - 1}, checked_tensors={checked_tensors}, "
        f"min_rows={min_rows_seen}, 0 NaN/Inf in {calib_dir}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_send = sub.add_parser("send")
    sp_send.add_argument("--url", default="http://127.0.0.1:30000")
    sp_send.add_argument("--model", default="kimi-k3.1-pro")
    sp_send.add_argument("--num-samples", type=int, default=128)
    sp_send.add_argument("--concurrency", type=int, default=8)

    sp_aud = sub.add_parser("audit")
    sp_aud.add_argument("--calib-dir", required=True)
    sp_aud.add_argument("--num-layers", type=int, default=93)
    sp_aud.add_argument("--min-rows", type=int, default=512)

    args = ap.parse_args()
    if args.cmd == "send":
        return cmd_send(args)
    return cmd_audit(args)


if __name__ == "__main__":
    sys.exit(main())
