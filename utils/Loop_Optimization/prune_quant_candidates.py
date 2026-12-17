#!/usr/bin/env python3
"""Remove explicitly retired checkpoint and deployment-view directories."""

import argparse
import json
import os
from pathlib import Path
import shutil


def absolute(path):
    return Path(os.path.abspath(path))


def within(path, parent):
    return path == parent or parent in path.parents


def protected_paths(keepers):
    protected = set()
    for path in keepers:
        path = absolute(path)
        resolved = path.resolve(strict=True)
        protected.update((path, resolved))
        symlinks = [path] if not resolved.is_dir() else [path, *resolved.rglob("*")]
        for link in symlinks:
            if link.is_symlink():
                target = link.parent / os.readlink(link)
                protected.update((absolute(target), target.resolve()))
    return protected


def prune(workspace, candidate_roots, keepers, discarded, dry_run=False):
    workspace = workspace.resolve(strict=True)
    roots = {root.resolve(strict=True) for root in candidate_roots}
    if any(not root.is_dir() or workspace not in root.parents for root in roots):
        raise ValueError("Candidate roots must be directories inside the task workspace")
    if not any(path.is_dir() and not path.is_symlink() for path in keepers):
        raise ValueError("Keep at least one existing checkpoint directory")
    protected = protected_paths(keepers)
    planned = {}
    for entry in discarded:
        entry = absolute(entry)
        parent = entry.parent.resolve(strict=True)
        if parent not in roots:
            raise ValueError(f"Retired path must be a direct child of a candidate root: {entry}")
        target = parent / entry.name
        if any(within(path, target) or within(target, path) for path in protected):
            raise ValueError(f"Retired path overlaps a retained candidate or its weights: {target}")
        if target.is_symlink():
            planned[target] = "symlink"
        elif target.is_dir() and not os.path.ismount(target):
            planned[target] = "directory"
        elif os.path.lexists(target):
            raise ValueError(f"Expected a candidate directory or a deployment symlink: {target}")
        else:
            planned[target] = "missing"

    for target, kind in planned.items():
        if kind == "missing":
            status = "already_absent"
        elif dry_run:
            status = "would_remove"
        else:
            if kind == "symlink":
                target.unlink()
            else:
                shutil.rmtree(target)
            status = "removed"
        yield {"path": str(target), "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--candidate-root", action="append", required=True, type=Path)
    parser.add_argument("--keep", action="append", required=True, type=Path)
    parser.add_argument("--discard", action="append", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        for result in prune(args.workspace, args.candidate_root, args.keep, args.discard, args.dry_run):
            print(json.dumps(result), flush=True)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Candidate cleanup failed: {exc}\n")


if __name__ == "__main__":
    main()
