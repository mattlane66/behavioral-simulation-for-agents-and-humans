"""Independent pairwise-difference oracle for scalar PPI++ (v2, Example 6.1)."""
import math
import sys
import unittest
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run


def request(y, p, u):
    design = dict.fromkeys(("same_target_distribution", "independent_iid_samples",
                           "real_covariate_frame", "real_human_labels",
                           "frozen_independent_predictor", "tuning_rule_predeclared"), True)
    design.update(population="test", estimand="mean", model_version="test",
                  provenance="synthetic arithmetic fixture")
    return {"operation": "ppi_interval", "tuning_mode": "SAME_LABEL_PPI_PLUS_PLUS",
            "design": design, "confidence": .90,
            "labeled": [{"unit_id": f"h{i}", "prediction": b, "human_outcome": a}
                        for i, (a, b) in enumerate(zip(y, p, strict=True))],
            "unlabeled": [{"unit_id": f"u{i}", "prediction": b} for i, b in enumerate(u)]}


def variance(xs):
    return sum((a - b) ** 2 for a, b in combinations(xs, 2)) / len(xs) ** 2


class PowerTuningTests(unittest.TestCase):
    def test_pairwise_oracle(self):
        for y, p, u in [
            ([1, 4, 8], [0, 1, 4], [2, 6, 8, 10]),
            ([4, 2, 0], [0, 1, 2], [0, 1, 2]),
            ([0, 10], [0, 1], [0, 1]),
            ([1, 2, 3], [3, 3, 3], [3, 3]),
        ]:
            with self.subTest(y=y, p=p, u=u):
                out = run(request(y, p, u))
                r = out["result"]
                cov = sum((y[i] - y[j]) * (p[i] - p[j])
                          for i, j in combinations(range(len(y)), 2)) / len(y) ** 2
                pooled = variance(p + u)
                w = cov / ((1 + len(y) / len(u)) * pooled) if pooled else 0
                center = sum(y) / len(y) + w * (sum(u) / len(u) - sum(p) / len(p))
                var = w*w*pooled / len(u) + variance([a-w*b for a, b in zip(y, p)]) / len(y)
                self.assertAlmostEqual(r["weight"], w)
                self.assertAlmostEqual(r["rectified_mean"], center)
                self.assertAlmostEqual(r["estimated_variance"], var)
                self.assertAlmostEqual(r["interval"][1], center + 1.6448536269514722 * math.sqrt(var))
                self.assertFalse(out["grade_promotion"])
                self.assertEqual(out["validation_status"], "NOT_ASSESSED")

    def test_negative_and_greater_than_one_weights(self):
        self.assertLess(run(request([4, 2, 0], [0, 1, 2], [0, 1, 2]))["result"]["weight"], 0)
        self.assertGreater(run(request([0, 10], [0, 1], [0, 1]))["result"]["weight"], 1)

    def test_degenerate_predictions(self):
        r = run(request([1, 2, 3], [3, 3, 3], [3, 3]))["result"]
        self.assertTrue(r["degenerate_pooled_predictions"])
        self.assertEqual(r["interval"], r["human_only_interval"])

    def test_prediction_units_do_not_change_inference(self):
        for scale in (1e-300, 1e-200, 1e-170, 1., 1e170, 1e300, 1e308):
            with self.subTest(scale=scale):
                r = run(request([-1, 1], [-scale, scale], [scale, scale]))["result"]
                self.assertFalse(r["degenerate_pooled_predictions"])
                self.assertAlmostEqual(r["weight"] * scale, 2 / 3)
                self.assertAlmostEqual(r["rectified_mean"], 2 / 3)
                self.assertAlmostEqual(r["estimated_variance"], 2 / 9)

    def test_nearly_equal_large_predictions_keep_ulp_scale_differences(self):
        lo = 1e300
        hi = math.nextafter(lo, math.inf)
        r = run(request([-1, 1], [lo, hi], [hi, hi]))["result"]
        self.assertAlmostEqual(r["rectified_mean"], 2 / 3)
        self.assertAlmostEqual(r["estimated_variance"], 2 / 9)
        self.assertAlmostEqual(r["weight"] * (hi - lo), 4 / 3)

    def test_rejects_mixed_modes_and_unattested_design(self):
        q = request([1, 2], [1, 2], [3, 4])
        q["weight"] = .5
        with self.assertRaises(ValueError):
            run(q)
        del q["weight"]
        q["design"]["independent_iid_samples"] = False
        with self.assertRaises(ValueError):
            run(q)
        q["design"]["independent_iid_samples"] = True
        q["labeled"][0]["unit_id"] = q["unlabeled"][0]["unit_id"]
        with self.assertRaises(ValueError):
            run(q)


if __name__ == "__main__":
    unittest.main()
