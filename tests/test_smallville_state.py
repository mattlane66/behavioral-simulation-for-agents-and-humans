"""Replayed author-code ranking and analytical grid controls."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run


class SmallvilleStateTests(unittest.TestCase):
    def test_focal_access_carries_into_next_focus_and_reflection_resets(self):
        names = ("old", "middle", "recent")
        request = {
            "operation": "smallville_memory_tick",
            "profile": {"recency_decay": .995, "recency_w": 1, "importance_w": 1, "relevance_w": 1,
                        "importance_trigger_max": 250, "importance_trigger_curr": 1, "importance_ele_n": 5},
            "now_hour": 4, "k": 1,
            "memories": [{"id": name, "kind": "EVENT", "permitted": True, "importance": 1,
                          "embedding_key": name, "last_access_hour": i}
                         for i, name in enumerate(names, 1)],
            "focuses": [{"id": focus, "relevance": dict(zip(names, [0, .917, 1], strict=True))}
                        for focus in ("a", "b")],
            "stored_event_ids": ["recent"],
        }
        receipt = run(request)
        r = receipt["result"]
        self.assertEqual([x["selected"][0]["id"] for x in r["focus_results"]], ["middle", "recent"])
        self.assertEqual(r["last_access_hours"], {"old": 1, "middle": 4, "recent": 4})
        self.assertTrue(r["reflection_due_before_completion"])
        self.assertEqual((r["importance_trigger_curr"], r["importance_ele_n"]), (0, 6))
        self.assertFalse(receipt["grade_promotion"])
        request["reflection_completion_attested"] = True
        r = run(request)["result"]
        self.assertEqual((r["importance_trigger_curr"], r["importance_ele_n"]), (250, 0))

    def test_empty_memory_never_triggers_reflection(self):
        request = {
            "operation": "smallville_memory_tick",
            "profile": {"recency_decay": .99, "recency_w": 1, "importance_w": 1, "relevance_w": 1,
                        "importance_trigger_max": 150, "importance_trigger_curr": 0, "importance_ele_n": 0},
            "now_hour": 4, "k": 1, "memories": [], "focuses": [{"id": "a", "relevance": {}}],
        }
        self.assertFalse(run(request)["result"]["reflection_due_before_completion"])
        request["reflection_completion_attested"] = True
        with self.assertRaisesRegex(ValueError, "due reflection"):
            run(request)

    def test_grid_shortest_path_reconstructs_author_ties(self):
        request = {"operation": "smallville_grid_path", "grid": ["...", ".#.", "..."],
                   "collision": "#", "start": [0, 0], "end": [2, 2]}
        first = run(request)["result"]
        self.assertEqual(first["path"], [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]])
        self.assertEqual(first["distance"], 4)
        request.update(grid=[".#.", ".#.", ".#."], end=[2, 2])
        result = run(request)["result"]
        self.assertEqual((result["status"], result["path"]), ("UNREACHABLE", None))
        request.update(grid=["." * 154], end=[153, 0])
        result = run(request)["result"]
        self.assertEqual((result["status"], result["distance"]), ("AUTHOR_WAVE_CAP_EXCEEDED", 153))
