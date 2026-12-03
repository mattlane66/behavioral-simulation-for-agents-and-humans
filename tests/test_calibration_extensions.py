import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from calibration_extensions import *


class CalibrationExtensionTests(unittest.TestCase):
    def test_isotonic(self):
        def rows(prefix):
            return [{"unit_id":prefix+str(i),"group_id":prefix+str(i),"score":s,"actual_error":y}
                    for i,(s,y) in enumerate([(0,0),(.2,0),(.8,1),(1,1)])]
        req={"design":{"independent_groups_attested":True,"frozen_scores_attested":True,"real_outcomes_attested":True},
             "calibration":rows("c"),"test":rows("t"),"failure_threshold":.5}
        r=isotonic_error_calibration(req)
        self.assertEqual(r["heldout_calibrated"]["brier"],0)
        self.assertGreater(r["heldout_constant"]["brier"],0)
        req["test"][0]["group_id"]="c0"
        with self.assertRaises(ValueError): isotonic_error_calibration(req)
    def test_eigen(self):
        self.assertAlmostEqual(top_eigen_share([[1,1],[1,1]],0),1)
        self.assertAlmostEqual(top_eigen_share([[1,1],[1,1]],1),.5)
    def test_coefficients(self):
        rows=[{"unit_id":str(i),"features":{"x":i},"human_outcome":2*i+1,"prediction":-i+3} for i in range(4)]
        r=coefficient_distortion({"rows":rows,"features":["x"]})
        self.assertAlmostEqual(r["coefficients"][1]["human"],2)
        self.assertTrue(r["coefficients"][1]["opposite_sign"])
    def test_fixed_frame(self):
        rows=[{"unit_id":str(i),"prediction":i,"human_outcome":i} for i in range(5)]
        r=fixed_frame_replay({"rows":rows,"draws":100,"seed":1,"weight":1,"label_counts":[2]})
        self.assertEqual(r["curves"][0]["rectified"]["rmse"],0)
