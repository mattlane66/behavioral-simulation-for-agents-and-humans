"""Exact loss values, stable tails and participant split leakage checks."""
import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import run

class TrainingObjectives(unittest.TestCase):
    def test_sft_and_oracle(self):
        q={"operation":"socsci210_training_objectives","mode":"SFT",
           "design":{"model_revision":"fixture","tokenization_basis":"fixture","split_id":"fixture",
                     "provenance":"fixture","sequence_log_probability_attested":True},
           "rows":[{"id":"a","answer_logp":math.log(.5)},{"id":"b","answer_logp":math.log(.25)}]}
        r=run(q); self.assertFalse(r["grade_promotion"]); self.assertAlmostEqual(r["result"]["mean_sequence_loss"],1.5*math.log(2))
        q["mode"]="ORACLE_REASONING_SFT"; q["design"]["reasoning_is_training_target_only"]=True
        for row in q["rows"]: row["reasoning_logp"]=math.log(.5)
        self.assertAlmostEqual(run(q)["result"]["mean_sequence_loss"],2.5*math.log(2))
        q["design"]["reasoning_is_training_target_only"]=False
        with self.assertRaises(ValueError): run(q)

    def test_dpo_exact_probability_and_gradient(self):
        q={"operation":"socsci210_training_objectives","mode":"DPO","beta":1,
           "design":{"model_revision":"fixture","reference_model_revision":"ref","reference_model_frozen":True,
                     "tokenization_basis":"fixture","split_id":"fixture","provenance":"fixture",
                     "sequence_log_probability_attested":True},
           "rows":[{"id":"a","chosen_policy":math.log(.75),"rejected_policy":math.log(.25),
                    "chosen_reference":math.log(.5),"rejected_reference":math.log(.5)}]}
        r=run(q)["result"]["rows"][0]
        self.assertAlmostEqual(r["loss"],-math.log(.75)); self.assertAlmostEqual(r["derivative_log_ratio_contrast"],-.25)
        # Independent central finite difference.
        eps=1e-5; q["rows"][0]["chosen_policy"]+=eps; plus=run(q)["result"]["mean_sequence_loss"]
        q["rows"][0]["chosen_policy"]-=2*eps; minus=run(q)["result"]["mean_sequence_loss"]
        self.assertAlmostEqual((plus-minus)/(2*eps),-.25,places=7)
        q["rows"][0]["chosen_policy"]=-10000
        self.assertTrue(math.isfinite(run(q)["result"]["mean_sequence_loss"]))
        q["rows"][0]["chosen_policy"]=1
        with self.assertRaises(ValueError): run(q)

    def test_training_pairs_exclude_holdout_and_unmatched_cell(self):
        rows=[{"id":str(i),"study_id":"s","participant_id":str(i),"condition_id":c,"outcome_id":"o","response":y,"split":split}
              for i,(c,y,split) in enumerate([("1","yes","TRAIN"),("1","no","TRAIN"),("2","yes","TRAIN"),("1","no","HOLDOUT")])]
        q={"operation":"socsci210_demographic_pairs","seed":1,"rows":rows,
           "design":{"authorized_rows_attested":True,"training_split_frozen":True,"participant_holdout_attested":True,
                     "dataset_revision":"fixture","split_id":"fixture","response_coding_basis":"fixture"}}
        r=run(q)["result"]; self.assertEqual([(x["chosen_row_id"],x["rejected_row_id"]) for x in r["pairs"]],[("0","1"),("1","0")])
        self.assertEqual(r["no_eligible_negative_ids"],["2"])
        rows[-1]["participant_id"]="0"
        with self.assertRaises(ValueError): run(q)

if __name__=="__main__": unittest.main()
