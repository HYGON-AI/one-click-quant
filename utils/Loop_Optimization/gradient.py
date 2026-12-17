"""Layer-output gradient sensitivity for symmetric per-channel W4/W8 and dynamic A8."""
import math


def fake_quant(x, bits):
    """Use STE for inputs and detach the quantization error."""
    maximum = 2 ** (bits - 1) - 1
    value = x.detach().float()
    scale = value.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / maximum
    rounded = (value / scale).round().clamp(-maximum, maximum) * scale
    return x + (rounded.to(x.dtype) - x).detach()


def linear_groups(model, modules, *, lookup=False):
    from torch import nn

    layers = [[model.get_submodule(name) for name in names] for names in modules]
    if not all(isinstance(m, (nn.Linear, nn.Embedding) if lookup else nn.Linear) for group in layers for m in group):
        raise ValueError("Fused or packed layers require an engine-specific calibration adapter")
    if len({id(m) for group in layers for m in group}) != sum(map(len, layers)):
        raise ValueError("A tied module must have a single owner")
    return layers


def calibrate_gradient(model, modules, batches, loss_fn, rows):
    """Accumulate sum((d loss/d activation * activation error)**2) at the source model."""
    import torch
    from torch.nn import functional as F

    layers = linear_groups(model, modules, lookup=True)
    if len(layers) != len(rows) or model.training:
        raise ValueError("Expected an eval model and one module list per bundle")
    costs = [{str(bit): 0.0 for bit in row["allowed"]} for row in rows]
    counts = [0] * len(rows)
    handles, outputs, errors = [], [], []

    def hook(i):
        def observe(module, inputs, output):
            if not output.requires_grad:
                output = output.detach().requires_grad_(True)
            with torch.no_grad():
                lookup = isinstance(module, torch.nn.Embedding)
                if lookup and (module.max_norm is not None or rows[i]["allowed"] != [8]):
                    raise ValueError("Lookup requires row INT8 and no in-place norm")
                if not lookup:
                    activation = fake_quant(inputs[0], 8)
                differences = {}
                for bit in rows[i]["allowed"]:
                    if lookup:
                        # Quantize only the rows selected by these indices.
                        quant = fake_quant(output, 8)
                    else:
                        quant = F.linear(activation, fake_quant(module.weight, bit), module.bias)
                    differences[str(bit)] = quant - output
            outputs.append(output)
            errors.append((i, differences))
            return output
        return observe

    try:
        for i, group in enumerate(layers):
            if costs[i]:
                for layer in group:
                    handles.append(layer.register_forward_hook(hook(i)))
        for batch in batches:
            outputs.clear()
            errors.clear()
            loss = loss_fn(model, batch)
            if loss.ndim or not torch.isfinite(loss):
                raise ValueError("Expected a finite scalar calibration loss")
            if not outputs:
                continue
            gradients = torch.autograd.grad(loss, outputs, allow_unused=True)
            for gradient, (i, differences) in zip(gradients, errors):
                if gradient is None:
                    continue
                counts[i] += 1
                for bit, delta in differences.items():
                    term = gradient.detach().float() * delta.float()
                    costs[i][bit] += term.square().sum().item()
    finally:
        for handle in handles:
            handle.remove()
    if any(c and not count for c, count in zip(costs, counts)):
        raise ValueError("Unobserved gradient group; extend calibration or protect it")
    if any(not math.isfinite(v) for cost in costs for v in cost.values()):
        raise ValueError("Nonfinite gradient score")
    return {"method": "gradient", "costs": costs, "observations": counts}


def score_chunks(chunks, rows):
    """Accumulate independent additive probes across streamed subgraphs."""
    costs = [{str(bit): 0.0 for bit in row["allowed"]} for row in rows]
    counts = [0] * len(rows)
    for indices, calibration in chunks:
        if len(indices) != len(set(indices)) or any(type(i) is not int or not 0 <= i < len(rows) for i in indices):
            raise ValueError("Invalid calibration group mapping")
        part = calibrate_gradient(*calibration, [rows[i] for i in indices])
        for i, local, count in zip(indices, part["costs"], part["observations"], strict=True):
            for bit, value in local.items():
                costs[i][bit] += value
            counts[i] += count
        del calibration
    if any(cost and not count for cost, count in zip(costs, counts)):
        raise ValueError("Incomplete calibration coverage")
    return {"method": "gradient", "costs": costs, "observations": counts}
