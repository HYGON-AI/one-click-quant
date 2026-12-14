"""Low-cost multi-choice allocation. No server starts or task reviews in this module."""
from dataclasses import dataclass
import math
from statistics import median


@dataclass(frozen=True)
class Option:
    bit: int | str
    us: float
    score: float
    local_kl: float

    def __post_init__(self):
        if self.bit not in (4, 8, "original") or self.us <= 0 or not all(
            math.isfinite(x) and x >= 0 for x in (self.us, self.score, self.local_kl)
        ):
            raise ValueError(f"Invalid option: {self}")


def cost(rows, assignment):
    chosen = [options[assignment[key]] for key, options in rows.items()]
    return dict(assignment=dict(assignment), us=math.fsum(x.us for x in chosen),
                sensitivity=math.fsum(x.score for x in chosen),
                local_kl_sum=math.fsum(x.local_kl for x in chosen))


def solve(rows, excluded, limit=math.inf):
    """One option per physical group. Exclude whole recipes, never an entire risk band."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    if not rows or any(not opts for opts in rows.values()) or math.isnan(limit) or limit < 0:
        raise ValueError("Missing deployable choices or invalid limit")
    flat = [(k, v) for k, opts in rows.items() for v in opts.values()]
    constraints = []
    for name in rows:
        constraints.append(LinearConstraint([float(k == name) for k, _ in flat], 1, 1))
    for a in excluded:
        if all(a.get(k) in opts for k, opts in rows.items()):
            constraints.append(LinearConstraint([float(a[k] == v.bit) for k,v in flat],
                                                -np.inf, len(rows)-1))
    if math.isfinite(limit):
        weights = np.array([x.score for _,x in flat])
        scale = max(weights.max(),limit,1e-20)
        constraints.append(LinearConstraint(weights/scale,-np.inf,limit/scale))
    objective = np.array([x.us for _,x in flat])
    result = milp(objective, bounds=Bounds(0,1), constraints=constraints,
                  integrality=np.ones(len(flat)), options={"mip_rel_gap":0,"time_limit":60})
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    chosen = {k:x.bit for (k,x),flag in zip(flat,result.x) if flag > 0.5}
    proposal = cost(rows, chosen)
    if proposal["sensitivity"] > limit and not math.isclose(proposal["sensitivity"],limit,rel_tol=1e-6):
        raise ValueError("MILP exceeded temporary score cap")
    return proposal


def shortlist(rows, current, excluded=(), previous_failure=None, last=False):
    """Sweep proxy budgets without packing. Use KL for tie-breaking and anomaly checks."""
    best = cost(rows,current)
    frontier = solve(rows,excluded)
    if frontier is None or frontier["us"] >= best["us"] - 1e-8:
        return [], None
    ceiling = frontier["sensitivity"]
    anchor = best["sensitivity"]
    if previous_failure is not None:
        anchor = min(ceiling,(anchor + previous_failure)/2)
    bounds = sorted({anchor, ceiling, *(anchor+(ceiling-anchor)*p for p in (0.25,0.5,0.75))})
    pool = {}
    for limit in bounds:
        item = solve(rows,excluded,limit)
        if item and item["us"] < best["us"] - 1e-8:
            pool.setdefault(tuple(sorted(item["assignment"].items())), dict(item,limit=limit))
    # Removing one change at a time also tests interactions with fixed groups.
    for key,bit in current.items():
        if frontier["assignment"][key] != bit:
            trial = dict(frontier["assignment"])
            trial[key] = bit
            if any(trial == x for x in excluded):
                continue
            item = cost(rows,trial)
            if item["us"] < best["us"] - 1e-8:
                pool.setdefault(tuple(sorted(trial.items())),dict(item,limit=item["sensitivity"]))
    choices = sorted(pool.values(),key=lambda x:(x["us"],x["local_kl_sum"],x["sensitivity"]))
    if not choices:
        return [],None
    # Local scores are proxies. Leave one attempt for the fastest unseen recipe.
    if last:
        return choices,choices[0]
    threshold = anchor if previous_failure is not None else (anchor+ceiling)/2
    preferred = [x for x in choices if x["sensitivity"] <= threshold]
    return choices,(preferred or choices)[0]


def repair_order(rows, assignment):
    """Rank W8 repairs by recovered local sensitivity and KL per extra microsecond."""
    candidates = []
    for key, opts in rows.items():
        if assignment.get(key) != 4 or 8 not in opts:
            continue
        a,b = opts[4],opts[8]
        candidates.append((key,max(a.score-b.score,0),max(a.local_kl-b.local_kl,0),b.us-a.us))
    if not candidates:
        return []
    gs, ks = [sum(x[i] for x in candidates) or 1. for i in (1,2)]
    scale = max(median(abs(x[-1]) for x in candidates)*0.05,1e-9)
    return sorted([dict(name=k,gradient_recovered=g,local_kl_recovered=l,delta_us=t,
                        priority=(g/gs+l/ks)/max(t,scale)) for k,g,l,t in candidates],
                  key=lambda x:(-x["priority"],x["name"]))

