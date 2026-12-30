"""CPU unit checks. Add --mounts inside the GLM container for real shard checks."""
import sys
import json
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from src import quant_utils, data_utils, gptq
from src.models.glm_moe_dsa_utils import GlmMoeDsaExpertMLP
from src.models.glm_moe_dsa_adapter import GlmMoeDsaAdapter
from pack_quantized_model import pack_weight


def unpack(packed):
    return torch.stack([(packed >> (4*i)) & 15 for i in range(8)], -1).flatten(1).byte()


def channel_pack(code, scale):
    return pack_weight(dict(qweight=code, scale=scale, zero=torch.full_like(scale,8)), 4, True)


class RouterTests(unittest.TestCase):
    def test_mixed_scope(self):
        from types import SimpleNamespace
        from quant import layer_scale_method
        adapter = GlmMoeDsaAdapter(SimpleNamespace())
        args = SimpleNamespace(bits=4, quantization_scale="hmse", router_weighted=True,
                               force_int8=[r"re:.*\.mlp\.shared_experts\..*", r"re:.*\.self_attn\.o_proj$"])
        routed = "model.layers.3.mlp.experts.15.gate_proj"
        self.assertEqual(layer_scale_method(args, adapter, routed), "hmse")
        for name in ("model.layers.3.mlp.shared_experts.gate_proj", "model.layers.1.self_attn.o_proj"):
            self.assertEqual(layer_scale_method(args, adapter, name), "absmax")
        with self.assertRaises(ValueError):
            layer_scale_method(args, adapter, "model.layers.1.mlp.up_proj")
        args.force_int8 = [r"re:.*"]
        with self.assertRaises(ValueError):
            layer_scale_method(args, adapter, routed)
        with self.assertRaises(ValueError):
            gptq.GPTQ(torch.nn.Linear(4, 3), quantization_scale="hmse").quantize(8)

    def test_routing(self):
        layer = torch.nn.Linear(4,3,bias=False)
        h = gptq.GPTQ(layer)
        x = torch.arange(20).float().reshape(5,4)
        w = torch.tensor([1.,.25,.125,.5,.375])
        h.update(x[:3],w[:3])
        h.update(x[3:],w[3:])
        torch.testing.assert_close(h.H, 2/len(x) * ((x.T*w) @ x))
        expert = GlmMoeDsaExpertMLP(4,2,torch.nn.functional.silu,torch.float32)
        seen = []
        for proj in (expert.gate_proj,expert.up_proj,expert.down_proj):
            proj.register_forward_hook(lambda m,x,y: seen.append(m._calibration_route))
        expert(x,w)
        self.assertEqual(len(seen),3)
        self.assertTrue(all(item is w for item in seen))
        self.assertFalse(hasattr(expert.gate_proj,'_calibration_route'))

    def test_stable_route(self):
        from types import SimpleNamespace
        from src.models.glm_moe_dsa_utils import single_group_route
        cfg=SimpleNamespace(n_group=1,topk_group=1,num_experts_per_tok=2,
                            norm_topk_prob=True,routed_scaling_factor=2.5)
        bias=torch.tensor([0.,0.,0.,1.])
        weights,ids=single_group_route(torch.zeros(4,4),bias,cfg)
        self.assertEqual(ids.tolist(),[[3,0]]*4)
        torch.testing.assert_close(weights,torch.full((4,2),1.25))

    def test_hmse(self):
        gen=torch.Generator().manual_seed(123)
        w=torch.randn((16,32),generator=gen)
        d=torch.rand(32,generator=gen)
        s=(w.abs().amax(1,keepdim=True)/7).bfloat16().float()
        scale=quant_utils.hmse_channel_w4(w,d,s,torch.bfloat16)
        def loss(ss):
            q=(w/ss+8.5).floor().clamp(0,15)-8
            return (((q*ss).bfloat16().float()-w).square()*d).sum(1)
        self.assertTrue((loss(scale)<=loss(s)).all())
        self.assertTrue((loss(scale)<loss(s)).any())
        torch.testing.assert_close(scale,scale.bfloat16().float())

    def test_pack(self):
        codes=torch.arange(16).byte().repeat(3,2)
        s=torch.ones((3,1),dtype=torch.bfloat16)
        packed=channel_pack(codes,s)
        self.assertTrue(torch.equal(unpack(packed['weight_packed']),codes))


def check_mounts():
    from transformers import AutoConfig
    cfg=AutoConfig.from_pretrained('/fp8')
    rows=data_utils.load_token_traces('calibration.jsonl',384,8192,cfg.vocab_size)
    print('calibration',len(rows),max(len(row[0]) for row in rows))
    try:
        data_utils.load_token_traces('validation.jsonl',96,8192,cfg.vocab_size)
    except ValueError:
        pass
    else:
        raise AssertionError('validation was admitted for calibration')
    def read(root,key):
        root=Path(root)
        path=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'][key]
        with safe_open(root/path,framework='pt',device='cpu') as f:
            return f.get_tensor(key)
    k='model.layers.3.mlp.experts.0.gate_proj.weight'
    raw={a:read('/fp8',a) for a in [k,k+'_scale']}
    x=GlmMoeDsaAdapter(cfg).materialize_state_dict(raw,[k],torch.bfloat16)[k]
    assert torch.equal(x,(raw[k].float()*raw[k+'_scale'].float()).bfloat16())
    code=read('/int4',k+'_packed')
    scale=read('/int4',k+'_scale')
    shape=read('/int4',k+'_shape')
    packed=channel_pack(unpack(code),scale)
    assert torch.equal(packed['weight_packed'],code)
    assert torch.equal(packed['weight_scale'],scale)
    assert torch.equal(packed['weight_shape'].to(shape.dtype),shape)
    print('channel FP8, INT4 roundtrip',list(x.shape),list(code.shape),scale.dtype)


if __name__=='__main__':
    if '--mounts' in sys.argv:
        sys.argv.remove('--mounts')
        check_mounts()
    unittest.main()
