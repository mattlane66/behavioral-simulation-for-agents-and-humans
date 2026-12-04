"""Independent topic, cosine, pair-count and class-confusion oracles."""
import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import run

class BisbeeDiagnosticsTests(unittest.TestCase):
    def test_normalized_topic_and_cosine(self):
        q={"operation":"rationale_diagnostics","design":{"topic_basis":"fixture","embedding_basis":"fixture","population":"fixture","provenance":"fixture"},
           "topics":["a","b","absent"],"rows":[{"id":"x","group":"h","score":10,"topic_weights":{"a":.25,"b":.75,"absent":0},"embedding":[1,0]},
           {"id":"y","group":"h","score":30,"topic_weights":{"a":.5,"b":.5,"absent":0},"embedding":[0,1]}],"embedding_pairs":[{"left":"x","right":"y"}]}
        r=run(q)["result"]; self.assertAlmostEqual(r["topics"]["h"]["a"]["normalized_topic_score"],70/3)
        self.assertIsNone(r["topics"]["h"]["absent"]["normalized_topic_score"])
        self.assertEqual(r["embedding_distances"][0]["cosine_distance"],1)
        self.assertEqual(r["embedding_distances"][0]["score_distance"],20)
        q["embedding_pairs"].append({"left":"y","right":"x"})
        with self.assertRaises(ValueError): run(q)

    def test_bt_exact_consistent_odds_and_separation(self):
        q={"operation":"bradley_terry","items":["a","b","c"],"reference":"c",
           "pairs":[{"left":"a","right":"b","left_wins":2,"right_wins":1},
                    {"left":"b","right":"c","left_wins":3,"right_wins":1},
                    {"left":"a","right":"c","left_wins":6,"right_wins":1}]}
        r=run(q)["result"]; self.assertAlmostEqual(r["scores"]["a"],math.log(6),places=6)
        self.assertAlmostEqual(r["scores"]["b"],math.log(3),places=6)
        self.assertEqual(r["n_comparisons"],14)
        for pair in q["pairs"]: pair["right_wins"]=0
        self.assertEqual(run(q)["result"]["status"],"NO_FINITE_MLE")

    def test_weighted_f1_and_empty_cells(self):
        q={"operation":"transfer_f1","classes":["a","b"],"cells":["test","empty"],
           "design":{"heldout_units_attested":True,"class_mapping_frozen":True,"evaluation_cells_frozen":True,
                     "source_revision":"fixture","model_revision":"fixture","split_id":"fixture","contamination_audit_ref":"fixture"},
           "rows":[{"unit_id":str(i),"cell":"test","human_label":y,"prediction":"a"} for i,y in enumerate(["a","a","a","b"])]}
        r=run(q); self.assertFalse(r["grade_promotion"]); x=r["result"]["cells"]
        self.assertAlmostEqual(x[0]["support_weighted_f1"],9/14)
        self.assertAlmostEqual(x[0]["macro_f1_supported_classes"],3/7)
        self.assertEqual(x[0]["confusion"],[[3,0],[1,0]])
        self.assertIsNone(x[1]["support_weighted_f1"])
        self.assertEqual(r["result"]["contamination_status"],"NOT_ESTABLISHED_BY_BOUNDED_AUDIT")

if __name__=="__main__": unittest.main()
