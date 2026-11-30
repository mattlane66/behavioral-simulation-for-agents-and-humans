"""Independent exhaustive SRS reference; no empirical or provider validation."""
import itertools
import statistics
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import run

class FixedFrameDesignTests(unittest.TestCase):
    def fixture(self):
        return {"operation":"fixed_frame_design",
                "design":dict.fromkeys(("complete_frame_attested","srs_without_replacement_attested",
                    "weight_frozen_before_sampling","predictions_frozen_before_sampling"), True),
                "frame":[{"unit_id":str(i),"prediction":p} for i,p in enumerate([1.,4.,2.,8.,5.])],
                "weight":.6}
    def test_exact_sampling_distribution(self):
        ys=[3.,1.,4.,1.,5.]
        req=self.fixture()
        for n in (2,3,4,5):
            estimates=[]; variances=[]
            for sample in itertools.combinations(range(5),n):
                req["labels"]=[{"unit_id":str(i),"human_outcome":ys[i]} for i in sample]
                out=run(req)
                self.assertFalse(out["grade_promotion"])
                r=out["result"]
                estimates.append(r["estimate"]); variances.append(r["estimated_design_variance"])
                self.assertIsNone(r["interval"])
            self.assertAlmostEqual(statistics.mean(estimates),statistics.mean(ys))
            self.assertAlmostEqual(statistics.mean(variances),statistics.pvariance(estimates))
    def test_weight_zero_and_census(self):
        req=self.fixture(); req["weight"]=0
        req["labels"]=[{"unit_id":"0","human_outcome":3},{"unit_id":"1","human_outcome":1}]
        r=run(req)["result"]
        self.assertEqual(r["estimate"],r["human_only_estimate"])
        self.assertAlmostEqual(r["estimated_design_variance"],r["human_only_estimated_design_variance"])
        req["labels"]=[{"unit_id":str(i),"human_outcome":i} for i in range(5)]
        r=run(req)["result"]; self.assertEqual(r["estimate"],2); self.assertEqual(r["estimated_design_variance"],0)
    def test_design_refusal(self):
        req=self.fixture()
        req["labels"]=[{"unit_id":"0","human_outcome":3},{"unit_id":"1","human_outcome":1}]
        req["design"]["weight_frozen_before_sampling"]=False
        with self.assertRaises(ValueError): run(req)
        req["design"]["weight_frozen_before_sampling"]=True
        req["labels"][1]["unit_id"]="0"
        with self.assertRaises(ValueError): run(req)
