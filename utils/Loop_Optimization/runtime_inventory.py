"""Collect checkpoint-linked operations during representative PyTorch forwards."""
from collections import defaultdict


def observe_forward(model, run, tensors, *, impact="main", bindings=None):
    """run() executes the representative workload. bindings maps runtime keys to disk keys."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    if impact not in ("main", "draft"):
        raise ValueError("impact must identify the forward being observed")
    bindings = bindings or {}
    storage = defaultdict(set)
    records = {}
    for iterator in (model.named_parameters, model.named_buffers):
        for name, parameter in iterator(remove_duplicate=False):
            keys = bindings.get(name, [name] if name in tensors else [])
            if not keys:
                continue
            if any(k not in tensors for k in keys):
                raise ValueError(f"Unknown checkpoint key bound to {name}")
            ident = (parameter.device, parameter.untyped_storage().data_ptr())
            if not ident[1]:
                continue
            storage[ident].update(keys)
            for key in keys:
                record = records.setdefault(key, {"modules": set(), "ops": {}, "impact": impact})
                record["modules"].add(impact + "/" + name.rpartition(".")[0])

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            arguments = [v for v in tree_leaves((args, kwargs)) if isinstance(v, torch.Tensor)]
            # Views share storage. Count actual consumers, not weight transpose/view creation.
            if not any(ret.alias_info is not None for ret in func._schema.returns):
                for arg in arguments:
                    keys = storage.get((arg.device, arg.untyped_storage().data_ptr()), ())
                    for key in keys:
                        op = str(func)
                        events = records[key]["ops"].setdefault(op, {})
                        shape = str([list(v.shape) for v in arguments])
                        events[shape] = events.get(shape, 0) + 1
            return func(*args, **kwargs)

    with torch.inference_mode(), Observe():
        run()
    for record in records.values():
        record["modules"] = sorted(record["modules"])
    return records


def runtime_groups(tensors, observations):
    """Union tied runtime owners; expose unknown and unmapped tensors for investigation."""
    parents = {}
    def root(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    owners = defaultdict(set)
    for section in observations:
        for key, record in section.items():
            if key not in tensors:
                raise ValueError(f"Missing physical tensor {key}")
            owners[key].update(record["modules"])
    for names in owners.values():
        ordered = sorted(names)
        for name in ordered[1:]:
            parents[root(name)] = root(ordered[0])

    groups = {}
    for key, meta in tensors.items():
        names = owners[key]
        group_id = root(min(names)) if names else "unmapped/" + key.rpartition(".")[0]
        group = groups.setdefault(group_id, {"keys": [], "ops": set(), "impacts": set(),
                                             "observations": [], "bytes": 0, "modules": set()})
        group["keys"].append(key)
        group["bytes"] += meta["bytes"]
        group["modules"].update(names)
        for section in observations:
            record = section.get(key)
            if record:
                group["impacts"].add(record["impact"])
                group["ops"].update(record["ops"])
                if record["ops"]:
                    group["observations"].append({"key": key, **record})
    lookup = {"aten.embedding.default", "aten.index_select.default"}
    linear = {"aten.mm.default", "aten.addmm.default", "aten.bmm.default", "aten.linear.default"}
    for g in groups.values():
        ops = g["ops"]
        detected = []
        if ops & lookup:
            detected.append("lookup")
        if ops & linear:
            detected.append("linear")
        g["operation"] = detected[0] if len(detected) == 1 else "unknown"
        g["status"] = ("unmapped" if not g["modules"] else
                       "untriggered" if not ops else "observed")
        for field in ("modules", "impacts", "ops"):
            g[field] = sorted(g[field])
    return groups
