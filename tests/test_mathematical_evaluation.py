import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import brier_reliability, risk_coverage, association_distortion, grouped_error_bootstrap, ppi_interval


class MathematicalEvaluationTests(unittest.TestCase):
    def test_brier_decomposition(self):
        rows=[{"unit_id":str(i),"prediction":p,"human_outcome":y}
              for i,(p,y) in enumerate([(0.25,0),(.25,1),(.75,1),(.75,1)])]
        r=brier_reliability(rows)
        self.assertAlmostEqual(r["brier"],r["reliability"]-r["resolution"]+r["uncertainty"])
        self.assertAlmostEqual(r["brier"],.1875)

    def test_tied_coverage(self):
        rows=[{"unit_id":str(i),"prediction":p,"human_outcome":y}
              for i,(p,y) in enumerate([(.1,.1),(.1,.8),(.2,.8)])]
        r=risk_coverage(rows,.5)
        self.assertEqual(len(r["points"]),3)
        self.assertAlmostEqual(r["points"][1]["coverage"],2/3)
        self.assertEqual(r["points"][1]["risk"],.5)
        self.assertIsNone(r["points"][0]["risk"])

    def test_association(self):
        rows=[{"unit_id":str(i),"human":{"a":i,"b":i},"model":{"a":i,"b":-i}} for i in range(3)]
        r=association_distortion(rows)
        self.assertAlmostEqual(r["mean_absolute_association_gap"],2.)
        self.assertAlmostEqual(r["absolute_association_strength_ratio"],1.)
        rows[0]["model"].pop("b")
        with self.assertRaises(ValueError): association_distortion(rows)

    def test_grouped_bootstrap(self):
        rows=[{"unit_id":str(i),"group_id":str(i//2),"prediction":0,"human_outcome":1} for i in range(4)]
        req={"rows":rows,"design":{"independent_groups_attested":True,"group_definition":"Independent participants"},
             "draws":100,"seed":4}
        self.assertEqual(grouped_error_bootstrap(req)["interval"],[1.,1.])
        self.assertEqual(grouped_error_bootstrap(req),grouped_error_bootstrap(req))

    def test_ppi_zero_weight_baseline(self):
        req={"design":{k:True for k in ["same_target_distribution","independent_iid_samples","real_covariate_frame",
              "real_human_labels","frozen_independent_predictor","weight_predeclared"]},
              "weight":0,
              "unlabeled":[{"unit_id":"u1","prediction":0},{"unit_id":"u2","prediction":1}],
              "labeled":[{"unit_id":"h1","prediction":0,"human_outcome":0},{"unit_id":"h2","prediction":1,"human_outcome":2}]}
        req["design"].update(population="test",estimand="mean",model_version="fixture",provenance="synthetic arithmetic")
        r=ppi_interval(req)
        self.assertEqual(r["interval"],r["human_only_interval"])
        self.assertAlmostEqual(r["interval"][1],2.959963984540054)
