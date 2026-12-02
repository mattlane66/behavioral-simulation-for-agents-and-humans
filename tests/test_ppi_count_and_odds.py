"""Analytical log-link and conditional-odds PPI++ controls."""
import math
from statistics import pvariance
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run
from test_ppi_plus_plus import request


class SourceInferenceTests(unittest.TestCase):
    def test_small_positive_rate_matches_relative_score_tolerance(self):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is required")
        proxy_rate = 2e-8
        q = request([1] * 4, [1] * 4, [proxy_rate] * 2)
        q.pop("tuning_mode")
        q.update(operation="ppi_poisson_regression", features=["intercept"], weight=1)
        for row in q["labeled"] + q["unlabeled"]:
            row["x"] = [1]
        result = run(q)["result"]
        self.assertAlmostEqual(result["coefficients"][0], math.log(proxy_rate), places=9)

    def test_large_finite_counts_match_saturated_group_scores(self):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is required")
        for scale in (1, 10**12, 10**18, 10**25, 10**60, 10**154, 10**200, 10**300):
            with self.subTest(scale=scale):
                q = request([scale, 3 * scale, 4 * scale, 8 * scale], [0] * 4, [0] * 4)
                q.pop("tuning_mode")
                q.update(operation="ppi_poisson_regression", features=["a", "b"], weight=0)
                for rows in (q["labeled"], q["unlabeled"]):
                    for i, row in enumerate(rows):
                        row["x"] = [1, 0] if i < 2 else [0, 1]
                result = run(q)["result"]
                for actual, expected_rate in zip(result["coefficients"], (2 * scale, 6 * scale), strict=True):
                    self.assertAlmostEqual(actual, math.log(expected_rate), places=9)

    def test_count_glm_matches_closed_form_and_empirical_sandwich(self):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is required")
        p, u, y = [2, 2, 3, 5], [6, 8], [1, 3, 2, 6]
        q = request(y, p, u)
        q.pop("tuning_mode")
        q.update(operation="ppi_poisson_regression", features=["intercept"], weight=.5)
        for row in q["labeled"] + q["unlabeled"]:
            row["x"] = [1]
        r = run(q)["result"]
        # The rectified derivative cancels at exp(theta) = 3 + .5(7 - 3).
        self.assertAlmostEqual(r["coefficients"][0], math.log(5), places=11)
        expected = (pvariance([a-.5*b for a,b in zip(y,p)]) / 4
                    + .25*pvariance(p+u)/2) / 25
        self.assertAlmostEqual(r["covariance"][0][0], expected)
        for row in q["labeled"]:
            row["human_outcome"] = 0
        q["weight"] = 0
        with self.assertRaisesRegex(ValueError, "finite interior"):
            run(q)

    def test_conditional_odds_in_direction_one_over_zero(self):
        # Constant predictions within each stratum force the classical means.
        # μ0=1/4, μ1=3/4, log variance=2 * [μ(1-μ)/4] / [μ(1-μ)]².
        q = request([1,0,0,0, 1,1,1,0], [0]*4+[1]*4, [0,0,1,1])
        q["operation"] = "ppi_odds_ratio"
        q["design"]["conditional_independence_given_strata"] = True
        for seq, split in [(q["labeled"], 4), (q["unlabeled"], 2)]:
            for i, row in enumerate(seq):
                row["stratum"] = int(i >= split)
        r = run(q)["result"]
        self.assertAlmostEqual(r["odds_ratio"], 9)
        self.assertAlmostEqual(r["log_odds_variance"], 8 / 3)
        self.assertAlmostEqual(r["log_interval"][1], math.log(9) + 1.6448536269514722 * math.sqrt(8/3))
        q["labeled"][0]["human_outcome"] = 0
        with self.assertRaisesRegex(ValueError, "strictly inside"):
            run(q)

    def test_conditional_odds_soft_scores_preserve_affine_proxy_invariance(self):
        q = request([1, 0, 0, 1, 1, 1, 0, 1], [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 0, 1, 1, 0])
        q["operation"] = "ppi_odds_ratio"
        q["design"]["conditional_independence_given_strata"] = True
        for rows, size in ((q["labeled"], 4), (q["unlabeled"], 3)):
            for idx, row in enumerate(rows):
                row["stratum"] = int(idx >= size)
        hard = run(q)["result"]
        for row in q["labeled"] + q["unlabeled"]:
            row["prediction"] = .125 + .5 * row["prediction"]
        with self.assertRaisesRegex(ValueError, "hard binary"):
            run(q)
        q["prediction_mode"] = "SOFT_PROBABILITY"
        soft = run(q)["result"]
        self.assertIn("SOFT_PROXY_ADAPTATION", soft["method"])
        self.assertAlmostEqual(soft["log_odds_ratio"], hard["log_odds_ratio"])
        self.assertAlmostEqual(soft["log_odds_variance"], hard["log_odds_variance"])
        self.assertNotEqual(soft["strata"][1]["weight"], 0)
        for a, b in zip(hard["strata"], soft["strata"]):
            self.assertAlmostEqual(b["weight"], 2 * a["weight"])
        for invalid in (-.01, 1.01, float("nan")):
            with self.subTest(invalid=invalid):
                q["unlabeled"][0]["prediction"] = invalid
                with self.assertRaises(ValueError):
                    run(q)
        q["prediction_mode"] = "UNKNOWN"
        q["unlabeled"][0]["prediction"] = .5
        with self.assertRaisesRegex(ValueError, "Unknown odds-ratio"):
            run(q)


class UnclippedOneStepTests(unittest.TestCase):
    def test_logistic_and_quadratic_negative_weight_one_step(self):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is required")
        p, u, y = [1, 0, 1, 0], [1, 1, 1, 0], [0, 1, 0, 1]
        q = request(y, p, u)
        q.update(features=["intercept"], tuning_mode="UNCLIPPED_ONE_STEP")
        for row in q["labeled"] + q["unlabeled"]:
            row["x"] = [1]
        # At theta=0 and the negative tune, d(logistic score)=1/4.
        # E_label[(.5-y)(.5-p)]=-.25, Var_pool(p)=15/64.
        # lambda = -.25 / (2 * 15/64) = -8/15.
        q["operation"] = "ppi_logistic_regression"
        r = run(q)["result"]
        self.assertAlmostEqual(r["weight"], -8 / 15)
        self.assertAlmostEqual(r["coefficients"][0], -8 / 15)
        self.assertEqual(r["weight_selection"], "UNCLIPPED_ONE_STEP_FROM_CLASSICAL")
        q["operation"] = "ppi_linear_regression"
        r = run(q)["result"]
        self.assertAlmostEqual(r["coefficients"][0], .5 - 2 / 15)
        q["weight"] = .5
        with self.assertRaisesRegex(ValueError, "fixed weight"):
            run(q)
