"""Rank deployable mixed precision assignments using measured operator costs."""
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .saturation import cost_limit, damage
from .solve_gemm_bits import measure_bundle, read_profiles


def measured_groups(config, root, protected):
    target = config["target"]
    if not all(target.get(k) for k in ("hardware", "engine", "driver", "tp", "workload")):
        raise ValueError("Incomplete device or workload identity")
    profiles = read_profiles(config, root)
    rows = []
    seen, physical, consumed = set(), set(), {}
    for bundle in config["bundles"]:
        names = bundle["groups"]
        if (not isinstance(names, list) or not names or len(set(names)) != len(names)
                or not all(isinstance(name, str) and name.strip() for name in names)
                or seen.intersection(names)):
            raise ValueError("Expected disjoint nonempty physical groups")
        seen.update(names)
        _, times = measure_bundle(bundle, profiles, consumed, physical, root, target,
                                  anchor_precision=bundle["reference"])
        choices = bundle.get("allowed_bits", [4, 8])
        if not isinstance(choices, list) or any(type(bit) is not int or bit not in (4, 8) for bit in choices):
            raise ValueError("Allowed weight bits must be 4 or 8")
        allowed = sorted(set(choices))
        allowed = [bit for bit in allowed if str(bit) in times]
        reference = bundle["reference"]
        if protected.intersection(names) or not allowed:
            if reference != "original":
                raise ValueError("Protected or unsupported groups must retain original precision")
            allowed = []
        if str(reference) not in times or reference not in (4, 8, "original"):
            raise ValueError(f"Missing reference measurement for {names}")
        rows.append({"groups": names, "allowed": allowed, "us": times, "reference": reference})
    if not rows:
        raise ValueError("No operator measurements")
    if seen.intersection(config.get("fixed_original", [])):
        raise ValueError("A fixed module cannot also belong to a measured bundle")
    if not protected <= seen | set(config.get("fixed_original", [])):
        raise ValueError("Protected group missing from measured or fixed inventory")
    return rows


def time_us(rows, bits):
    return math.fsum(row["us"][str(bit)] for row, bit in zip(rows, bits, strict=True))


def fastest(rows, scores, epsilon, excluded):
    """One binary choice per fused unit. Exclude only recipes already evaluated."""
    costs = scores["costs"]
    if len(costs) != len(rows) or scores["method"] not in ("aumann_shapley", "gradient"):
        raise ValueError("Mismatched saturation calibration")
    saturation = scores["method"] == "aumann_shapley"
    limit = cost_limit(scores["c"], epsilon) if saturation else epsilon
    if limit < 0 or math.isnan(limit):
        raise ValueError("Invalid damage bound")
    # A discovered group can keep its original weights, including after a failed W4/W8 trial.
    options = []
    for row in rows:
        values = list(row["allowed"]) or ["original"]
        if row.get("retain_reference") and row["reference"] not in values:
            values.append(row["reference"])
        options.append(values)
    flat = [(i, b) for i, values in enumerate(options) for b in values]

    def risk(i, bit):
        val = 0.0 if bit == "original" else costs[i][str(bit)]
        if not math.isfinite(val) or val < 0:
            raise ValueError("Invalid saturation cost")
        return val

    from scipy.sparse import csr_matrix
    n = len(flat)
    matrix = csr_matrix((np.ones(n), ([i for i, _ in flat], range(n))), shape=(len(rows), n))
    constraints = [LinearConstraint(matrix, 1, 1)]
    objective = np.array([row["us"][str(bit)] for row, bits in zip(rows, options) for bit in bits])
    penalties = np.array([risk(i, b) for i, b in flat])
    if math.isfinite(limit):
        scale = max(penalties.max(), abs(limit), 1e-300)
        constraints.append(LinearConstraint(penalties / scale, -np.inf, limit / scale))
    for previous in excluded:
        if len(previous) != len(rows):
            raise ValueError("Inconsistent exclusion dimension")
        matches = np.array([previous[i] == bit for i, bit in flat], dtype=float)
        constraints.append(LinearConstraint(matches, -np.inf, len(rows)-1))
    result = milp(objective / (abs(objective).max() or 1), integrality=np.ones(n),
                  bounds=Bounds(np.zeros(n), np.ones(n)),
                  constraints=constraints, options={"mip_rel_gap": 0, "time_limit": 120})
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(f"Operator allocation failed: {result.message}")
    bits = [bit for (_, bit), z in zip(flat, result.x) if z > 0.5]
    total = math.fsum(risk(i, bit) for i, bit in enumerate(bits))
    if total > limit and not math.isclose(total, limit, rel_tol=1e-9):
        raise ValueError("Solver exceeded the sensitivity budget")
    return {"bits": bits, "weighted_us": time_us(rows, bits),
            **({"predicted_kl": damage(scores["c"], total)} if saturation else {"gradient_proxy": total}),
            "assignment": {name: bit for row, bit in zip(rows, bits) for name in row["groups"]}}
