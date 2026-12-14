#!/usr/bin/env python3
"""Rank checkpoint roles by stored tensor bytes, including scales and packed padding."""

import argparse
from collections import Counter
import json
from pathlib import Path

from skills.scripts.report_quant_coverage import classify_role, read_header


def inventory(artifact, *, details=False):
    root = Path(artifact)
    index = root / "model.safetensors.index.json"
    weight_map = None
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Expected a nonempty index weight_map")
        shards = [root / name for name in sorted(set(weight_map.values()))]
    else:
        shards = sorted(root.glob("*.safetensors"))
    seen = set()
    totals = Counter()
    tensors = {}
    for shard in shards:
        header = read_header(shard)
        header.pop("__metadata__", None)
        with shard.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
        end_of_data = shard.stat().st_size - 8 - header_size
        intervals = []
        for name, meta in header.items():
            if name in seen or (weight_map is not None and weight_map.get(name) != str(shard.relative_to(root))):
                raise ValueError(f"Duplicate or incorrectly indexed tensor: {name}")
            seen.add(name)
            start, end = meta["data_offsets"]
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= end_of_data:
                raise ValueError(f"Invalid tensor offsets: {shard}/{name}")
            intervals.append((start, end))
            totals[classify_role(name)] += end - start
            if details:
                tensors[name] = {"dtype": meta["dtype"], "shape": meta["shape"], "bytes": end - start}
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise ValueError(f"Invalid payload layout in {shard}")
            cursor = end
        if cursor != end_of_data:
            raise ValueError(f"Incomplete payload in {shard}")
    if weight_map is not None and seen != weight_map.keys():
        raise ValueError("Checkpoint is missing indexed tensors")
    total = sum(totals.values())
    if not total:
        raise ValueError("No checkpoint payload found")
    result = {"payload_bytes": total, "roles": [
        {"role": role, "bytes": count, "share": count / total}
        for role, count in totals.most_common()
    ]}

    if details:
        result["tensors"] = tensors
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--details", action="store_true", help="Include physical tensor shapes, dtypes and bytes")
    args = parser.parse_args()
    print(json.dumps(inventory(args.artifact, details=args.details), ensure_ascii=False, indent=2))
