"""Aumann–Shapley path attribution and a fitted saturation model for W4A8/W8A8."""
import math

import numpy as np

from .gradient import fake_quant, linear_groups


def damage(ceiling, cost):
    return -ceiling * math.expm1(-cost)


def cost_limit(ceiling, epsilon):
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Expected a positive finite saturation ceiling")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Expected a nonnegative finite KL tolerance")
    if epsilon >= ceiling:
        return math.inf
    return -math.log1p(-epsilon / ceiling)


def linear_forward(model, modules, invoke):
    """For ordinary floating-point Linear layers. invoke(model, batch) returns valid logits."""
    import torch
    from torch.nn import functional as F

    if model.training:
        raise ValueError("Use model.eval() during calibration")
    layers = linear_groups(model, modules)

    def forward(batch, bits, gates):
        handles = []

        def hook(index):
            def interpolate(layer, args, output):
                quant = F.linear(fake_quant(args[0], 8), fake_quant(layer.weight, bits[index]), layer.bias)
                return output + gates[index].to(output.device) * (quant - output)
            return interpolate

        try:
            for i, group in enumerate(layers):
                if bits[i] != "original":
                    for layer in group:
                        handles.append(layer.register_forward_hook(hook(i)))
            return invoke(model, batch)
        finally:
            for handle in handles:
                handle.remove()
    return forward


def _fit_costs(attribution, observed, ceiling):
    """Invert phi_i = c a_i integral(prod_{j!=i}(1-t a_j)) dt."""
    if observed == 0:
        return np.zeros_like(attribution)
    positive = np.maximum(attribution, 0)
    if positive.sum() <= 0:
        raise ValueError("No positive path mass; check path gradients and increase nodes")
    share = positive / positive.sum() * (observed / ceiling)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    nodes = (nodes + 1) / 2
    rates = share.copy()
    for _ in range(500):
        remainder = 1 - nodes[:, None] * rates
        product = np.exp(np.log(remainder).sum(axis=1))
        integral = ((weights * product / 2)[:, None] / remainder).sum(axis=0)
        updated = share / integral
        if not np.all(np.isfinite(updated)) or np.any(updated >= 1):
            raise ValueError("Invalid coverage fit; verify calibration and ceiling")
        if np.allclose(rates, updated, rtol=1e-9, atol=1e-13):
            return -np.log1p(-updated)
        rates = updated
    raise ValueError("Coverage fit did not converge")


def calibrate(forward, batches, reference, allowed, nodes=2):
    """forward(batch, formats, gates) differentiably interpolates searchable groups."""
    import torch
    from torch.nn import functional as F

    if type(nodes) is not int or nodes < 1 or not allowed:
        raise ValueError("Need at least one path node and one decision group")
    n = len(allowed)
    paths = [[bit if bit in group else "original" for group in allowed] for bit in (4, 8)]
    totals = np.zeros((2, 3))
    attribution = np.zeros((2, n))
    reference_sum = 0.0
    tokens = 0
    observed = np.zeros((2, n), dtype=bool)
    for batch in batches:
        with torch.no_grad():
            original = forward(batch, ["original"] * n, torch.zeros(n))
            teacher = original.detach().float().log_softmax(-1)
            if teacher.ndim < 2 or not teacher.numel():
                raise ValueError("Expected nonempty logits for valid calibration tokens")
            tokens += teacher.numel() // teacher.shape[-1]
            del original

        def loss(formats, gates):
            logits = forward(batch, formats, gates).float()
            if logits.shape != teacher.shape:
                raise ValueError("Mismatched calibration logits")
            return F.kl_div(logits.log_softmax(-1), teacher, log_target=True, reduction="sum")

        with torch.no_grad():
            reference_sum += loss(reference, torch.ones(n)).item()
        for j, formats in enumerate(paths):
            if all(bit == "original" for bit in formats):
                continue
            # Two disjoint masks identify the interaction term in the coverage model.
            half = torch.arange(n) % 2
            with torch.no_grad():
                for k, gate in enumerate((torch.ones(n), half.float(), 1 - half.float())):
                    totals[j, k] += loss(formats, gate).item()
            for k in range(nodes):
                gate = torch.full((n,), (k + 0.5) / nodes, requires_grad=True)
                value = loss(formats, gate)
                if not value.requires_grad:
                    raise ValueError("Disconnected path: provide differentiable gates")
                grad, = torch.autograd.grad(value, gate)
                values = grad.detach().cpu().double().numpy()
                observed[j] |= values != 0
                attribution[j] += values / nodes
    if not tokens or not np.isfinite(totals).all() or not np.isfinite(attribution).all():
        raise ValueError("Missing or nonfinite calibration evidence")
    for j, formats in enumerate(paths):
        for i, bit in enumerate(formats):
            if bit != "original" and not observed[j, i]:
                raise ValueError(f"Missing gradient for bundle {i}, W{bit}; verify calibration coverage")
    totals = np.maximum(totals / tokens, 0)
    attribution /= tokens
    reference_kl = max(reference_sum / tokens, 0.0)
    if not math.isfinite(reference_kl):
        raise ValueError("Invalid reference KL")
    # D(A union B) = D(A)+D(B)-D(A)D(B)/c. Fit 1/c by least squares.
    whole, left, right = totals.T
    product = left * right
    denominator = product @ product
    inverse = (product @ (left + right - whole)) / denominator if denominator else 0
    peak = max(float(totals.max()), reference_kl, 1e-12)
    # Weak or contradictory interactions approach the additive limit.
    ceiling = max(peak * 1.01, 1 / inverse) if inverse > 0 else peak * 1e6
    costs = [_fit_costs(attribution[j], whole[j], ceiling) for j in range(2)]
    return {"method": "aumann_shapley", "c": ceiling, "tokens": tokens, "nodes": nodes,
            "reference_kl": reference_kl, "endpoint_and_halves_kl": totals.tolist(),
            "attributions": attribution.tolist(),
            "costs": [{str(bit): float(costs[j][i]) for j, bit in enumerate((4, 8)) if bit in group}
                      for i, group in enumerate(allowed)]}
