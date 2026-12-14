"""Pure decision functions for the raw-checkpoint loop. No service or evaluation calls."""
import math

from .cheap_search import cost, repair_order, shortlist


def meets(teacher, passed, pp, total=164):
    return (passed is not None and 0 <= passed <= total and 0 <= teacher <= total
            and (teacher - passed) * 100 <= pp * total)


def repairs(rows, initial):
    """W4 first. If necessary test one W8 recovery, then larger recovery sets."""
    order = repair_order(rows, initial)
    weight = math.fsum(x["priority"] for x in order)
    plan = []
    if weight > 0:
        for fraction in (0., .5, .8):
            a = dict(initial)
            recovered = 0.
            for x in order:
                a[x["name"]] = 8
                recovered += x["priority"]
                if recovered >= fraction * weight:
                    break
            if a not in plan:
                plan.append(a)
    return order, plan


def propose(rows, incumbent, seen, failure=None, last=False):
    """A cheap MILP sweep, with a single finalist selected per iteration."""
    pool, choice = shortlist(rows, incumbent, seen, previous_failure=failure, last=last)
    if pool and failure is None:
        # Relax through the sweep before paying for a build. Favor a strictly
        # faster endpoint if its local KL is finite and the proxy has not failed.
        choice = pool[0]
    return dict(reference=cost(rows,incumbent), previous_failure=failure, pool=pool, selected=choice)

