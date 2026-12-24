# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Two real Gloo ranks: expert outputs merge, and local failures reach peers."""

import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from preprocess.fused_RTN.resume import restore_rank_progress
from preprocess.fused_RTN.writer import ShardWriter
from preprocess.online.distributed import CoordinatedError, coordinated
from preprocess.online.kimi import KimiLayerAdapter
from preprocess.quantization import QuantSpec
from preprocess.transforms.search import search_scales


def _worker(rank, init, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=25))
    try:
        torch.manual_seed(72)
        experts = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(4)])
        x = torch.randn(5, 8)
        ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2]])
        weights = torch.softmax(torch.randn(5, 2), -1)
        expected = torch.zeros_like(x)
        for e, expert in enumerate(experts):
            token, slot = torch.where(ids == e)
            expected.index_add_(0, token, expert(x[token]) * weights[token, slot, None])
        moe = SimpleNamespace(experts=[e if rank * 2 <= i < (rank + 1) * 2 else None
                                      for i, e in enumerate(experts)])
        actual = KimiLayerAdapter._local_experts(moe, x, ids, weights)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

        # Kimi reuses a single global statistic for selection and absorption.
        consumers = [(experts[rank].weight, QuantSpec(8))]
        search = search_scales(x, consumers, distributed=True, statistic="abs_mean",
                               keep_first_minimum=True, search_step=0.5)
        results = [torch.empty_like(search.scales) for _ in range(2)]
        dist.all_gather(results, search.scales)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        try:
            search_scales(x, consumers, distributed=True,
                          result_act_max=x.abs().amax(0) if rank == 0 else None)
        except ValueError as exc:
            assert "statistics differ across ranks" in str(exc)
        else:
            raise AssertionError("ranks with different reduction layouts must fail together")

        def broken_forward():
            if rank == 0:
                raise ValueError("injected before MoE")
            return KimiLayerAdapter._local_experts(moe, x, ids, weights)
        try:
            coordinated("outer-forward", broken_forward)
        except CoordinatedError as exc:
            assert "injected before MoE" in str(exc)
        else:
            raise AssertionError("rank-local failure was not propagated")

        # Only rank 1 has a legacy --act-stats checkpoint. Neither rank may
        # continue into layer processing after the other rejects its progress.
        writer = ShardWriter(Path(output) / f"rank_{rank}")
        progress = {"done": [0], "shards": {}}
        if rank == 0:
            progress["calibration_coverage"] = {"flex_awq_ssz": {"hits": 1, "missing": 0}}
        (writer.out_dir / "progress.json").write_text(json.dumps(progress))
        try:
            restore_rank_progress(writer, SimpleNamespace(bits={}), require_coverage=True)
        except CoordinatedError as exc:
            assert "rank_1" in str(exc) and "no saved calibration coverage" in str(exc)
        else:
            raise AssertionError("missing rank-local calibration coverage was not propagated")
        torch.save({"merged": True, "error_propagated": True}, Path(output) / f"{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_ep_merge_and_nested_failure_are_coordinated(tmp_path):
    init = "file://" + str(tmp_path / "group")
    mp.spawn(_worker, args=(init, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        assert torch.load(tmp_path / f"{rank}.pt", weights_only=True)["error_propagated"]
