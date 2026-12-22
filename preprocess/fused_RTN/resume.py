# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Durable per-rank layer boundaries for the streaming RTN writer."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
from contextlib import contextmanager
from pathlib import Path

from safetensors import safe_open

logger = logging.getLogger(__name__)
STATE = ".fused_rtn.json"
LOCK = ".fused_rtn.lock"


def _atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


@contextmanager
def output_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another pack is writing {root}") from exc
        yield


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(ns, recipe, plan, weight_map, world_size, layout, round_scale_bf16):
    model = Path(ns.model).resolve()
    stats = getattr(ns, "act_stats", None)
    return {
        "version": 3, "search_version": 3, "model": str(model),
        "source": _digest([json.loads((model / "config.json").read_text()), weight_map,
                           {s: _stamp(model / s) for s in set(weight_map.values())}]),
        "plan": _digest([plan.bits, plan.ignore, plan.weight_key,
                          plan.weight_methods, plan.ssz_steps]),
        "recipe": _digest(recipe),
        **({"ssz_keep_int4_codes": True, "ssz_stop": "no_improvement"}
           if getattr(plan, "ssz_keep_int4_codes", False) else {}),
        "act_stats": (
            [str(Path(stats).resolve()),
             {str(p.relative_to(stats)): _stamp(p) for p in sorted(Path(stats).rglob("*.pt"))}
             if Path(stats).is_dir() else _stamp(Path(stats))]
            if stats else None
        ),
        "world_size": world_size, "layout": layout, "round_scale_bf16": round_scale_bf16,
        **{k: getattr(ns, k, None) for k in (
            "dtype", "bits", "activation_bits", "pack_format", "weight_dtype",
            "max_layers", "layer_budget_gb", "max_shard_size_mb", "verify",
        )},
        **({"online_calibration": ns._calibration_identity} if getattr(ns, "_calibration_identity", None) else {}),
    }


def start(root, identity) -> bool:
    """Validate the job under the rank-zero lock and return whether it is complete."""
    path = root / STATE
    if path.exists():
        state = json.loads(path.read_text())
        if state["identity"] != identity:
            raise ValueError("incompatible --resume source, quantization settings, preprocessing math version or parallel layout")
        return state["complete"]
    if any(p.name not in {LOCK, STATE + ".tmp"} for p in root.iterdir()):
        raise ValueError(f"no fused_RTN resume state in non-empty directory: {root}")
    _atomic_json(path, {"identity": identity, "complete": False})
    return False


def finish(root, world_size):
    """Keep provisional hard links until verification and the final commit succeed."""
    path = root / STATE
    state = json.loads(path.read_text())
    if not state["complete"]:
        state["complete"] = True
        _atomic_json(path, state)
    for rank in range(world_size):
        directory = root / f"rank_{rank}"
        if directory.is_dir() and not directory.is_symlink():
            # A crash during cleanup leaves only redundant hard links.
            for entry in directory.iterdir():
                if entry.name in {"weight_map.json", "progress.json"} or (
                    re.fullmatch(r"shard-\d+\.safetensors", entry.name)
                    and entry.stat().st_nlink > 1
                ) or re.fullmatch(r"calibration-\d+\.pt(?:\.tmp)?", entry.name
                ):
                    entry.unlink()
            if not any(directory.iterdir()):
                directory.rmdir()


def restore_rank_progress(writer, plan, *, require_coverage):
    """Propagate rank-local read and validation failures before any rank resumes."""
    from preprocess.online.distributed import coordinated

    return coordinated("restore-layer-progress", lambda: RankProgress(
        writer, plan, require_coverage=require_coverage,
    ))


class RankProgress:
    """Only shards covered by an atomic progress record are reusable."""

    def __init__(self, writer, plan, *, require_coverage=False):
        self.writer = writer
        if writer.out_dir.is_symlink():
            raise ValueError(f"invalid rank directory: {writer.out_dir}")
        self.path = writer.out_dir / "progress.json"
        self.done = []
        self.shards = {}
        self.calibration_state = None
        self.calibration_file = None
        self.calibration_coverage = None
        if self.path.exists():
            record = json.loads(self.path.read_text())
            self.done = record["done"]
            self.shards = record["shards"]
            self.calibration_coverage = record.get("calibration_coverage")
            if require_coverage and self.done and self.calibration_coverage is None:
                raise ValueError(
                    f"{self.path}: --act-stats resume has no saved calibration coverage. "
                    "Restart with a new output directory."
                )
            calibration = record.get("calibration")
            if calibration:
                import torch
                self.calibration_file = calibration["file"]
                if not re.fullmatch(r"calibration-\d+\.pt", self.calibration_file):
                    raise ValueError("invalid calibration checkpoint filename")
                path = writer.out_dir / self.calibration_file
                if _file_digest(path) != calibration["sha256"]:
                    raise ValueError("committed calibration state changed")
                self.calibration_state = torch.load(path, map_location="cpu", weights_only=True)
        for i in range(1, len(self.shards) + 1):
            name = writer.shard_name(i)
            path = writer.out_dir / name
            if _stamp(path) != self.shards[name]:
                raise ValueError(f"committed shard changed: {path}")
            with safe_open(path, framework="pt", device="cpu") as handle:
                writer.restore_shard(name, handle.keys(), plan.bits)
        # An interrupted bucket may already have flushed several shards.
        for path in writer.out_dir.glob("shard-*.safetensors*"):
            if path.name not in self.shards and re.fullmatch(
                r"shard-\d+\.safetensors(?:\.tmp)?", path.name
            ):
                path.unlink()
        for path in writer.out_dir.glob("calibration-*.pt*"):
            if path.name != self.calibration_file and re.fullmatch(r"calibration-\d+\.pt(?:\.tmp)?", path.name):
                path.unlink()
        logger.info("resume %s: %s buckets, last=%s, %s shards", writer.out_dir.name,
                    len(self.done), self.done[-1:] or None, len(self.shards))

    def commit(self, bucket, *, calibration=None, coverage=None):
        state_record = None
        if calibration is not None:
            import torch
            if not isinstance(bucket, int) or calibration["next_layer"] != bucket + 1:
                raise ValueError("calibration state does not match layer commit")
            path = self.writer.out_dir / f"calibration-{bucket}.pt"
            temp = path.with_name(path.name + ".tmp")
            with temp.open("wb") as stream:
                torch.save(calibration, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
            state_record = {"file": path.name, "sha256": _file_digest(path)}
        self.writer.flush()
        for i in range(len(self.shards) + 1, self.writer.num_shards + 1):
            name = self.writer.shard_name(i)
            self.shards[name] = _stamp(self.writer.out_dir / name)
        self.done.append(bucket)
        record = {"done": self.done, "shards": self.shards}
        if coverage is not None:
            self.calibration_coverage = coverage
        if self.calibration_coverage is not None:
            record["calibration_coverage"] = self.calibration_coverage
        if state_record:
            record["calibration"] = state_record
        _atomic_json(self.path, record)
        if state_record:
            previous = self.calibration_file
            self.calibration_file = state_record["file"]
            if previous and previous != self.calibration_file:
                (self.writer.out_dir / previous).unlink(missing_ok=True)
        logger.info("committed %s bucket=%s shards=%s",
                    self.writer.out_dir.name, bucket, len(self.shards))
