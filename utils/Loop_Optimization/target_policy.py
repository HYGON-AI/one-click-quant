"""Keep checkpoint requirements separate from the hardware used for probes."""

import json
from pathlib import Path


DEVICE_CONFIG = Path(__file__).with_name("config") / "target_devices.json"


def target_profile(target_device=None, *, hardware=None):
    """An explicit deployment target is independent of the profiling machine."""
    profiles = json.loads(DEVICE_CONFIG.read_text())
    if target_device is None:
        target_device = str(hardware).strip().upper()
        if target_device not in profiles:
            return None
    if not isinstance(target_device, str):
        raise ValueError("Expected target_device name")
    name = target_device.strip().upper()
    if name not in profiles:
        raise ValueError(f"Unknown target_device {name!r} in {DEVICE_CONFIG.name}")
    formats = profiles[name]["allowed_low_precision"]
    if not isinstance(formats, list) or set(formats) != {"int4", "int8"} or len(formats) != 2:
        raise ValueError(f"Expected int4 and int8 for {name}")
    return dict(target_device=name, allowed_low_precision=formats)


def resolve_policy(profile, requested=None):
    if requested is not None and requested not in POLICIES:
        raise ValueError("Unknown deployment policy")
    if not profile:
        return requested or "native"
    if requested == "native":
        raise ValueError("native would re-enable MXFP4 for this target")
    return requested or "integer-experts"


def check_original(names, dtypes):
    # The input checkpoint can be MXFP4. Only retained original weights matter.
    for name in names:
        dtype = dtypes.get(name)
        values = dtype if isinstance(dtype, (tuple,list)) else [dtype]
        if not values or any(str(v).strip().upper() not in
                             {"BF16","F16","FP16","F32","FP32","BFLOAT16","FLOAT16","FLOAT32","INT4","INT8"}
                             for v in values):
            raise ValueError(f"Unsupported or unverified original precision for {name}: {dtype}")


def check_manifest(config, profile):
    """Validate references as well as candidates so fallback cannot select MXFP4."""
    if not profile:
        return
    dtypes = config.get("original_dtypes", {})
    for bundle in config["bundles"]:
        if bundle["reference"] == "original":
            check_original(bundle["groups"],dtypes)
        elif bundle["reference"] not in (4,8):
            raise ValueError("Expected integer reference precision")
    check_original(config.get("fixed_original",[]), dtypes)


POLICIES = ("native", "w4-experts", "integer-experts", "w4-only")
EXPERTS = {"routed_experts", "draft_experts"}


def restrict(rows, inventory, policy, profile=None):
    policy = resolve_policy(profile, policy)
    if policy not in POLICIES:
        raise ValueError("Unknown deployment policy")
    if policy == "native":
        return rows
    roles = {g["name"]:g["role"] for g in inventory["groups"]}
    required = {name for name,role in roles.items() if role in EXPERTS}
    if not required or required - rows.keys():
        raise ValueError(f"Missing integer path for {sorted(required - rows.keys())}")
    dtypes = {g["name"]:g.get("dtypes") for g in inventory["groups"]}
    filtered = {}
    for name, options in rows.items():
        if name in required:
            domain = {4,8} if policy == "integer-experts" else {4}
            if 4 not in options:
                raise ValueError(f"Missing W4 implementation for {name}")
        elif policy == "w4-only":
            domain = {"original",4}
        else:
            domain = set(options)
        filtered[name] = {b:v for b,v in options.items() if b in domain}
        if profile:
            bits = {int(f[3:]) for f in profile["allowed_low_precision"]}
            filtered[name] = {b:v for b,v in filtered[name].items() if b in bits or b=="original"}
            if "original" in filtered[name]:
                check_original([name],dtypes)
        if not filtered[name]:
            raise ValueError(f"No eligible bit width left for {name}")
    return filtered


def first_assignment(rows):
    return {name:"original" if "original" in opts else 4 for name,opts in rows.items()}


def validate(rows, assignment):
    if set(rows) != set(assignment) or any(assignment[k] not in options for k,options in rows.items()):
        raise ValueError("Recipe violates target precision constraints")
