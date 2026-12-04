"""Seeded continuation and exact packet lineage."""
import copy
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"behavioral-simulation"/"scripts"))
from mathematical_evaluation import run

def fixture():
    return {"operation":"social_thread_continuation","execution_basis":"SYNTHETIC_SCENARIO","goal":"Fictional group",
            "rules":["Fictional rules"],"model_configuration":"fixture","personas":[{"id":"a","description":"fictional A"},
             {"id":"b","description":"fictional B"},{"id":"c","description":"fictional C"}],
            "root":{"persona_id":"a","text":"x"*75},"seed":0,"continuation_sd":0,"reply_cap":3,"context_character_budget":100,
            "responses":[]}

class ContinuationTests(unittest.TestCase):
    def test_seeded_replay_and_ancestor_truncation(self):
        q=fixture()
        # Independent seed oracle for first continuation and explicit mean.
        rng=random.Random(0); self.assertEqual(rng.gauss(.65,0),.65); self.assertLess(rng.random(),.65)
        out=run(q); self.assertFalse(out["grade_promotion"]); r=out["result"]
        self.assertEqual(r["stop_reason"],"AWAITING_GENERATED_REPLY")
        self.assertEqual(r["continuation_probability"],.65)
        while r["next_packet"] is not None:
            p=r["next_packet"]; self.assertNotEqual(p["persona_id"],r["thread"][-1]["persona_id"])
            self.assertEqual(p["parent_id"],r["thread"][-1]["id"])
            self.assertLessEqual(sum(len(x["text"]) for x in p["ancestor_context"]),100)
            q["responses"].append({"packet_sha256":p["packet_sha256"],"model_configuration":"fixture",
                                   "text":"y"*75,"response_basis":"SYNTHETIC_FIXTURE"})
            r=run(q)["result"]
        self.assertGreaterEqual(len(r["events"]),1); self.assertEqual(r,run(q)["result"])
        self.assertEqual(r["provider_calls"],0)
        bad=copy.deepcopy(q); bad["responses"][0]["packet_sha256"]="wrong"
        with self.assertRaises(ValueError): run(bad)
        bad=copy.deepcopy(q); bad["responses"].append(bad["responses"][0])
        with self.assertRaises(ValueError): run(bad)

    def test_stop_and_synthetic_boundary(self):
        q=fixture(); q["seed"]=1
        self.assertEqual(run(q)["result"]["stop_reason"],"CONTINUATION_DRAW_STOP")
        q["execution_basis"]="HUMAN_DERIVED"
        with self.assertRaises(ValueError): run(q)

if __name__=="__main__": unittest.main()
