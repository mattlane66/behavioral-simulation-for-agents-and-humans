"""Enumerate the complete stratified sampling distribution independently."""
import itertools
import statistics
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run


class StratifiedDesignTests(unittest.TestCase):
    def request(self):
        frame = [{"unit_id": str(i), "stratum_id": "a" if i < 3 else "b",
                  "prediction": p} for i, p in enumerate([1, 4, 3, 10, 5, 6, 8])]
        return {"operation": "stratified_frame_design", "frame": frame, "weight": .5,
                "sample_sizes": {"a": 2, "b": 3},
                "design": dict.fromkeys(("complete_frame_attested", "strata_frozen_before_sampling",
                    "sample_sizes_frozen_before_sampling", "independent_stratum_srswor_attested",
                    "weight_frozen_before_sampling", "predictions_frozen_before_sampling"), True)}

    def test_exact_sampling_distribution(self):
        q = self.request()
        y = [2, 8, 4, 11, 6, 0, 10]
        estimates, variances, baselines, baseline_variances = [], [], [], []
        for a, b in itertools.product(itertools.combinations(range(3), 2),
                                      itertools.combinations(range(3, 7), 3)):
            q["labels"] = [{"unit_id": str(i), "human_outcome": y[i]} for i in a + b]
            out = run(q)
            r = out["result"]
            estimates.append(r["estimate"])
            variances.append(r["estimated_design_variance"])
            baselines.append(r["human_only_estimate"])
            baseline_variances.append(r["human_only_estimated_design_variance"])
            self.assertIsNone(r["interval"])
            self.assertFalse(out["grade_promotion"])
        self.assertAlmostEqual(statistics.mean(estimates), statistics.mean(y))
        self.assertAlmostEqual(statistics.mean(variances), statistics.pvariance(estimates))
        self.assertAlmostEqual(statistics.mean(baselines), statistics.mean(y))
        self.assertAlmostEqual(statistics.mean(baseline_variances), statistics.pvariance(baselines))

    def test_census_and_invalid_design(self):
        q = self.request()
        q["sample_sizes"] = {"a": 3, "b": 4}
        q["labels"] = [{"unit_id": str(i), "human_outcome": i} for i in range(7)]
        r = run(q)["result"]
        self.assertTrue(r["census"])
        self.assertEqual(r["estimate"], 3)
        self.assertEqual(r["estimated_design_variance"], 0)
        q["labels"][0]["stratum_id"] = "b"
        with self.assertRaises(ValueError):
            run(q)
        del q["labels"][0]["stratum_id"]
        q["sample_sizes"]["a"] = 2
        with self.assertRaises(ValueError):
            run(q)
        q["sample_sizes"]["a"] = 3
        q["design"]["independent_stratum_srswor_attested"] = False
        with self.assertRaises(ValueError):
            run(q)

    def test_unsampled_and_singleton_non_census(self):
        q = self.request()
        q["sample_sizes"] = {"a": 1, "b": 4}
        q["labels"] = [{"unit_id": str(i), "human_outcome": i} for i in [0, 3, 4, 5, 6]]
        with self.assertRaises(ValueError):
            run(q)
        q["sample_sizes"] = {"a": 0, "b": 4}
        q["labels"].pop(0)
        with self.assertRaises(ValueError):
            run(q)


if __name__ == "__main__":
    unittest.main()
