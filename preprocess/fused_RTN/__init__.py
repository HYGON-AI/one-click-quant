"""Fused preprocess (QuaRot + Flex) -> RTN -> slimquant pack.

Self-contained entry: this package never imports ``preprocess.fused_MOEQuant``.
It reuses only the *shared* preprocess layer (``preprocess.adapters`` /
``preprocess.transforms``) and the MoE-Quant *library* (``utils/MoE-Quant``)
for checkpoint naming + MXFP4/FP8 materialize; every reusable helper that used
to live under ``fused_MOEQuant`` is copied into this package.

Pipeline (weight proxies or externally collected real activation caches):

    for each decoder layer:
        materialize BF16 weights (MXFP4/FP8 -> BF16)
        layer QuaRot  (LN fuse + Hadamard absorb)
        layer Flex    (shared final quantizers, evaluated scales)
        per-module RTN/SSZ (channel-wise INT4 routed experts, INT8 force_int8)
        pack slimquant_w4a8 (nibble int8 + scale/16 for INT4, int8 for INT8)
        transactional shard flush

Collect calibration stages with ``preprocess.collect_acts`` or its layer-wise
hook API. The pack loop itself runs no model forward or GPTQ Hessian pass.
Activation quantisation is declared as dynamic per-token INT8.
"""

__version__ = "0.1.0"
