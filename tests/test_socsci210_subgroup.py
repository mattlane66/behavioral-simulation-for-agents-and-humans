"""Independent empirical-CDF integral and aggregation controls."""
import copy
import subprocess
import json
import tempfile
import sys
import unittest
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import run

def fixture():
    # A and B alternate which is poorly predicted. Macro group means tie
    # even while within-cell gaps remain large. Study 2 has one extra cell.
    rows=[]
    for study,cell,errors in (("s1","c1",(0,2)),("s2","c2",(2,0)),("s2","c3",(2,0))):
        for g,err in zip(("A","B"),errors):
            for y in (0,2):
                rows.append({"unit_id":str(len(rows)),"study_id":study,"condition_id":cell,
                             "outcome_id":"o","group":g,"human_outcome":y,
                             "baseline_prediction":y+err,"candidate_prediction":y+1})
    return {"operation":"socsci210_subgroup_parity","groups":["A","B"],"min_group_cell_n":2,
            "design":{"holdout_predictions_attested":True,"common_units_attested":True,
                      "group_definitions_frozen":True,"dataset_revision":"fixture","baseline_model_revision":"b",
                      "candidate_model_revision":"c","split_id":"fixture","provenance":"synthetic","attribute":"fixture"},
            "rows":rows}

def oracle(y,p,width):
    # Integrate the difference of the empirical CDFs on their common grid.
    points=sorted(set(y+p))
    return sum((b-a)*abs(Fraction(sum(v<=a for v in y),len(y))-Fraction(sum(v<=a for v in p),len(p)))
               for a,b in zip(points,points[1:]))/width

class SubgroupTests(unittest.TestCase):
    def test_orders_differ_and_zero_baseline(self):
        r=run(fixture()); x=r["result"]
        self.assertFalse(r["grade_promotion"]); self.assertEqual(r["validation_status"],"NOT_ASSESSED")
        self.assertEqual(x["group_scores"],{"A":{"baseline":.5,"candidate":.5},"B":{"baseline":.5,"candidate":.5}})
        self.assertEqual(x["aggregate_then_gap"]["baseline"],0)
        self.assertIsNone(x["aggregate_then_gap"]["relative_reduction"])
        self.assertEqual(x["gap_then_aggregate"]["baseline"],1)
        self.assertEqual(x["gap_then_aggregate"]["relative_reduction"],1)
        for cell in x["retained_cells"]:
            for g in ("A","B"):
                rows=[r for r in fixture()["rows"] if r["condition_id"]==cell["condition_id"] and r["group"]==g]
                y=[r["human_outcome"] for r in rows]
                for m in ("baseline","candidate"):
                    self.assertAlmostEqual(cell["scores"][g][m],float(oracle(y,[r[m+"_prediction"] for r in rows],2)))

    def test_group_gap_can_fall_while_matched_accuracy_gets_worse(self):
        request = fixture()
        for row in request["rows"]:
            row["candidate_prediction"] = row["human_outcome"] + 4
        result = run(request)["result"]
        self.assertEqual(0, result["gap_then_aggregate"]["candidate"])
        accuracy = result["paired_accuracy"]["normalized_mae"]
        self.assertEqual(.5, accuracy["baseline"])
        self.assertEqual(2, accuracy["candidate"])
        self.assertEqual(1.5, accuracy["absolute_change"])

    def test_support_missing_and_constant(self):
        q=fixture(); q["rows"][0]["group"]=None
        x=run(q)["result"]
        self.assertEqual(x["unknown_group_n"],1); self.assertEqual(x["retained_n_cells"],2)
        self.assertEqual(x["excluded_studies"],["s1"])
        self.assertEqual(x["aggregate_then_gap"]["baseline"],1)
        q["min_group_cell_n"]=3
        self.assertIsNone(run(q)["result"]["group_scores"])
        self.assertEqual(run(q)["result"]["status"],"INSUFFICIENT_COMMON_SUPPORT")
        q=fixture()
        for row in q["rows"]: row["human_outcome"]=1
        self.assertEqual(run(q)["result"]["excluded_cells"][0]["reasons"],["CONSTANT_POOLED_HUMAN_RANGE"])

    def test_failure_controls_and_cli(self):
        for case in ("duplicate","missing_prediction","unknown_label","attestation"):
            q=fixture()
            if case=="duplicate": q["rows"][1]["unit_id"]=q["rows"][0]["unit_id"]
            elif case=="missing_prediction": q["rows"][0].pop("candidate_prediction")
            elif case=="unknown_label": q["rows"][0]["group"]="undeclared"
            else: q["design"]["common_units_attested"]=False
            with self.subTest(case=case),self.assertRaises(ValueError): run(q)
        with tempfile.TemporaryDirectory() as tmp:
            inp=Path(tmp)/"in.json"; out=Path(tmp)/"out.json"; inp.write_text(json.dumps(fixture()))
            subprocess.run([sys.executable,str(ROOT/"behavioral-simulation/scripts/mathematical_evaluation.py"),str(inp),str(out)],check=True)
            self.assertEqual(json.loads(out.read_text()),run(fixture()))

if __name__=="__main__": unittest.main()
