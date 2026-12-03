"""Independent source-metric tests for SocSci210 v1 §3.2."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run


def request(cells):
    rows = []
    for study, condition, outcome, human, predicted in cells:
        for y, p in zip(human, predicted, strict=True):
            rows.append({"unit_id": f"u{len(rows)}", "study_id": study,
                         "condition_id": condition, "outcome_id": outcome,
                         "human_outcome": y, "prediction": p})
    return {"operation": "socsci210_evaluate", "rows": rows,
            "design": {"holdout_predictions_attested": True, "dataset_revision": "fixture",
                       "model_revision": "fixture", "split_id": "fixture",
                       "provenance": "synthetic arithmetic only"}}


def cdf_w1(human, predicted):
    points = sorted(set(human + predicted))
    return sum((b - a) * abs(sum(x <= a for x in human) / len(human)
                            - sum(x <= a for x in predicted) / len(predicted))
               for a, b in zip(points, points[1:])) / (max(human) - min(human))


class SocSci210Tests(unittest.TestCase):
    def test_hierarchical_aggregation(self):
        cells = [("a", "1", "1", [0, 2], [2, 0]),
                 ("a", "1", "2", [0, 0, 4, 4], [0, 0, 0, 0]),
                 ("b", "1", "1", [10, 20], [10, 20])]
        result = run(request(cells))
        r = result["result"]
        self.assertAlmostEqual(r["individual_accuracy"], 2 / 3)
        self.assertAlmostEqual(r["distribution_distance"], 1 / 8)
        self.assertEqual((r["n_studies"], r["n_cells"], r["n_responses"]), (2, 3, 8))
        for cell, (_, _, _, h, p) in zip(r["cells"], cells, strict=True):
            self.assertAlmostEqual(cell["normalized_w1"], cdf_w1(h, p))
        self.assertFalse(result["grade_promotion"])
        self.assertEqual(result["validation_status"], "NOT_ASSESSED")

    def test_no_silent_clipping(self):
        r = run(request([("a", "1", "1", [0, 2], [-1, 4])]))["result"]
        self.assertAlmostEqual(r["distribution_distance"], .75)
        self.assertEqual(r["cells"][0]["predictions_outside_observed_range"], 2)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            run(request([("a", "1", "1", [2, 2], [2, 2])]))
        q = request([("a", "1", "1", [0, 2], [0, 2])])
        q["design"]["holdout_predictions_attested"] = False
        with self.assertRaises(ValueError):
            run(q)
        q["design"]["holdout_predictions_attested"] = True
        q["rows"][1]["unit_id"] = q["rows"][0]["unit_id"]
        with self.assertRaises(ValueError):
            run(q)


if __name__ == "__main__":
    unittest.main()


class ReferenceComparators(unittest.TestCase):
    def test_binary_uniform_integral_and_empirical_binomial_expectation(self):
        from evaluation_extensions import socsci210_reference_baselines

        # For two observations {0,1}, the empirical and uniform quantiles
        # produce triangular areas 1/8 + 1/8. Bootstrap counts 0,1,2 have
        # exact probabilities 1/4,1/2,1/4 and distances 1/2,0,1/2.
        request = {"seed": 722, "cells": [
            {"study_id": str(i), "condition_id": "c", "outcome_id": "o",
             "responses": [10, 14]} for i in range(40)]}
        result = socsci210_reference_baselines(request)
        self.assertEqual(result["uniform_individual_accuracy"], .5)
        self.assertEqual(result["uniform_distribution_distance"], .25)
        self.assertAlmostEqual(result["empirical_bootstrap_distance"], .25, delta=.016)
        self.assertEqual(result, socsci210_reference_baselines(request))

    def test_study_macro_and_constant_cell(self):
        from evaluation_extensions import socsci210_reference_baselines

        cells = [
            {"study_id": "a", "condition_id": "c", "outcome_id": "o", "responses": [0, 1]},
            {"study_id": "b", "condition_id": "c", "outcome_id": "o", "responses": [0, 1, .5, .5]},
        ]
        result = socsci210_reference_baselines({"seed": 1, "cells": cells})
        # A has expected uniform accuracy .5. B has .625; study weights are equal.
        self.assertEqual(result["uniform_individual_accuracy"], .5625)
        cells[1]["responses"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "Undefined ground-truth range"):
            socsci210_reference_baselines({"seed": 1, "cells": cells})
