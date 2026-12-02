"""Independent analytical controls for PPI++ simultaneous inference."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run
from ppi_joint import joint_confidence_fields
from test_ppi_plus_plus import request


class JointConfidenceTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            import scipy.stats  # noqa: F401
        except ImportError:
            self.skipTest("NumPy and SciPy are required")
        self.np = np

    def test_quadratic_dispatch_matches_two_independent_group_means(self):
        q = request([1, 3, 3, 5], [0] * 4, [0] * 2)
        q.pop("tuning_mode")
        q.update(operation="ppi_linear_regression", features=["a", "b"], weight=0,
                 joint_confidence=True)
        for i, row in enumerate(q["labeled"]):
            row["x"] = [1, 0] if i < 2 else [0, 1]
        for i, row in enumerate(q["unlabeled"]):
            row["x"] = [1 - i, i]
        out = run(q)["result"]
        joint = out["joint_confidence"]
        self.assertEqual(joint["ellipsoid_status"], "AVAILABLE")
        # A chi-square with two degrees of freedom is exponential with mean two.
        self.assertAlmostEqual(joint["ellipsoid"]["mahalanobis_squared_threshold"], -2 * math.log(.1))
        # Four equally weighted observations, group mean 2 or 4, within-group residual ±1.
        lower = joint["ellipsoid"]["correlation_cholesky_lower"]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(lower[i][j], float(i == j))
        expected_radius = 1.959963984540054 / math.sqrt(2)
        for mean, interval in zip((2, 4), joint["bonferroni"]["intervals"], strict=True):
            self.assertAlmostEqual(interval[0], mean - expected_radius)
            self.assertAlmostEqual(interval[1], mean + expected_radius)
        self.assertFalse(out["grade_promotion"])
        q["joint_confidence"] = "true"
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            run(q)

    def test_analytical_correlation_geometry_and_scale(self):
        for scale in (1e-250, 1., 1e250):
            with self.subTest(scale=scale):
                np = self.np
                joint = joint_confidence_fields({"joint_confidence": True}, np.zeros(2),
                                                scale * np.array([[4., 3.], [3., 9.]]), .90, np)
                lower = joint["joint_confidence"]["ellipsoid"]["correlation_cholesky_lower"]
                # Analytic Cholesky for correlation rho=1/2.
                self.assertAlmostEqual(lower[1][0], .5)
                self.assertAlmostEqual(lower[1][1], math.sqrt(3) / 2)

    def test_degenerate_sandwich_boundaries(self):
        np = self.np
        for covariance, status in (([[1., 1.], [1., 1.]], "SINGULAR_OR_ILL_CONDITIONED"),
                                   ([[0., 0.], [0., 1.]], "ZERO_MARGINAL_VARIANCE")):
            joint = joint_confidence_fields({"joint_confidence": True}, np.zeros(2),
                                            np.array(covariance), .90, np)["joint_confidence"]
            self.assertIsNone(joint["ellipsoid"])
            self.assertEqual(joint["ellipsoid_status"], status)
            self.assertEqual(joint["bonferroni"] is None, covariance[0][0] == 0)
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            joint_confidence_fields({"joint_confidence": True}, np.zeros(2),
                                    np.array([[1., 2.], [2., 1.]]), .90, np)
