import unittest

from .cheap_search import Option, solve
from .source_plan import repairs
from .target_policy import restrict, first_assignment, validate


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.inv = {"groups":[dict(name="x",role="routed_experts"),
                              dict(name="y",role="draft_experts"),
                              dict(name="z",role="lm_head")]}
        native = Option("original",1.,0.,0.)
        w4 = Option(4,5.,2.,.1)
        w8 = Option(8,4.,.1,.01)
        self.rows = {"x":{4:w4,8:w8},"y":{"original":native,4:w4,8:w8},
                     "z":{"original":native,8:w8}}

    def test_mxfp4_cannot_win_even_if_faster(self):
        for p in ("w4-experts","integer-experts","w4-only"):
            rows=restrict(self.rows,self.inv,p)
            self.assertNotIn("original",rows["y"])
            self.assertEqual(first_assignment(rows)["y"],4)
            self.assertIn(solve(rows,[])["assignment"]["y"],[4,8] if p=="integer-experts" else [4])
            with self.assertRaises(ValueError):
                validate(rows,dict(x=4,y="original",z="original"))
            for a in repairs(rows,first_assignment(rows))[1]:
                validate(rows,a)
        self.assertIn("original",self.rows["y"])

    def test_w4_only_disables_w8_recovery(self):
        rows=restrict(self.rows,self.inv,"w4-only")
        self.assertEqual(repairs(rows,first_assignment(rows)),([],[]))
        self.assertNotIn(8,rows["z"])
        self.assertIsNone(solve(rows,[first_assignment(rows)]))

    def test_unmapped_draft_is_blocking(self):
        del self.rows["y"]
        with self.assertRaises(ValueError):
            restrict(self.rows,self.inv,"w4-experts")


class TargetConfigTest(unittest.TestCase):
    def test_bw_profiles(self):
        from .target_policy import target_profile, resolve_policy
        data=PolicyTests()
        data.setUp()
        data.inv["groups"][-1]["dtypes"]=["BF16"]
        for name in ("BW1000","bw1100","Bw1300"):
            profile=target_profile(name)
            self.assertEqual(profile["allowed_low_precision"],["int4","int8"])
            self.assertEqual(profile,target_profile(hardware=name))
            policy=resolve_policy(profile)
            self.assertEqual(policy,"integer-experts")
            rows=restrict(data.rows,data.inv,policy,profile)
            self.assertEqual(set(rows["x"]),{4,8})
            self.assertEqual(set(rows["y"]),{4,8})
            self.assertEqual(set(rows["z"]),{"original",8})
            with self.assertRaises(ValueError):
                restrict(data.rows,data.inv,"native",profile)
            self.assertEqual(set(restrict(data.rows,data.inv,"w4-only",profile)["y"]),{4})
        self.assertIsNone(target_profile(hardware="B200"))
        self.assertEqual(resolve_policy(None),"native")
        with self.assertRaises(ValueError):
            target_profile("bw_typo")

    def test_manifest_reference_cannot_hide_fp4(self):
        from .target_policy import check_manifest,target_profile
        profile=target_profile("BW1100")
        m={"bundles":[dict(groups=["head"],reference="original"),
                      dict(groups=["layer"],reference=4)],"fixed_original":["norm"],
           "original_dtypes":{"head":"bf16","norm":"fp32"}}
        check_manifest(m,profile)
        for key in ("norm","head"):
            for invalid in ("MXFP4","fp4","unknown",None):
                with self.assertRaises(ValueError):
                    check_manifest(dict(m,original_dtypes={**m["original_dtypes"],key:invalid}),profile)
