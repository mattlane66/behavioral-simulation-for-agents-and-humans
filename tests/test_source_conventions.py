"""Hand-derived reference cases for two publication/code discrepancies."""
import math
import pathlib
import statistics
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "behavioral-simulation/scripts"))
from mathematical_evaluation import run


class TestSmallvilleReference(unittest.TestCase):
    def test_rank_order_weights_constant_columns_and_idle_filter(self):
        request = {"operation": "memory_retrieval", "now_hour": 10, "k": 3, "memories": [
            {"id": "new", "embedding_key": "new", "last_access_hour": 9,
             "importance": 5, "relevance": 0, "permitted": True},
            {"id": "old", "embedding_key": "old", "last_access_hour": 1,
             "importance": 5, "relevance": 0, "permitted": True},
            {"id": "idle", "embedding_key": "is idle", "last_access_hour": 3,
             "importance": 1, "relevance": 1, "permitted": True},
            {"id": "excluded", "permitted": False},
        ]}
        result = run(dict(request, convention="SMALLVILLE_REFERENCE_RANK"))["result"]
        self.assertEqual([row["id"] for row in result["selected"]], ["old", "new"])
        self.assertEqual([row["score"] for row in result["selected"]], [3., 2.5])
        del request["memories"][2]
        result = run(request)["result"]
        self.assertEqual([row["id"] for row in result["selected"]], ["new", "old"])
        self.assertEqual([row["score"] for row in result["selected"]], [1., 0.])


class TestQuadraticPPI(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("Install NumPy to exercise quadratic PPI++")
        self.request = {
            "operation": "ppi_linear_regression", "features": ["x"], "weight": .5,
            "design": {**dict.fromkeys(("same_target_distribution", "independent_iid_samples",
                                       "real_covariate_frame", "real_human_labels",
                                       "frozen_independent_predictor", "tuning_rule_predeclared"), True),
                       **dict.fromkeys(("population", "estimand", "model_version", "provenance"), "fixture")},
            "labeled": [{"unit_id": str(i), "x": [x], "human_outcome": y, "prediction": p}
                        for i, (x,y,p) in enumerate([(1,3,1),(2,2,2),(3,4,5)])],
            "unlabeled": [{"unit_id": "u1", "x": [1], "prediction": 4},
                          {"unit_id": "u2", "x": [4], "prediction": 9}],
        }

    def test_rational_derivative_and_empirical_sandwich(self):
        # Derivative of the exact weighted loss is (79/12)*theta - 13.
        theta = Fraction(156, 79)
        def gradient(x, y):
            return x * (x * theta - y)
        label = [gradient(1, 3), gradient(2, 2), gradient(3, 4)]
        pred = [gradient(1, 1), gradient(2, 2), gradient(3, 5)]
        rectified = [y - p / 2 for y,p in zip(label,pred)]
        all_pred = pred + [gradient(1, 4), gradient(4, 9)]

        def variance_direct(values):
            return sum((a - b)**2 for a in values for b in values) / (2 * len(values)**2)

        variance = (variance_direct(rectified) / 3 + variance_direct(all_pred) / 8) / Fraction(14, 3)**2
        result = run(self.request)["result"]
        self.assertAlmostEqual(result["coefficients"][0], float(theta), places=13)
        self.assertAlmostEqual(result["covariance"][0][0], float(variance), places=13)
        z = statistics.NormalDist().inv_cdf(.975)
        self.assertAlmostEqual(result["intervals"][0][0], float(theta) - z * math.sqrt(variance))

    def test_intercept_matches_scalar_when_plugin_in_convex_range(self):
        for row in self.request["labeled"] + self.request["unlabeled"]:
            row["x"] = [1]
        del self.request["weight"]
        scalar = dict(self.request, operation="ppi_interval", tuning_mode="SAME_LABEL_PPI_PLUS_PLUS")
        a, b = run(scalar)["result"], run(self.request)["result"]
        self.assertGreaterEqual(a["weight"], 0)
        self.assertLessEqual(a["weight"], 1)
        self.assertAlmostEqual(b["weight"], a["weight"])
        self.assertAlmostEqual(b["coefficients"][0], a["rectified_mean"])
        self.assertAlmostEqual(b["covariance"][0][0], a["estimated_variance"])

    def test_missing_singular_and_almost_one_confidence(self):
        request = dict(self.request, confidence=math.nextafter(1., 0.))
        self.assertTrue(all(map(math.isfinite, run(request)["result"]["intervals"][0])))
        request["labeled"][0]["x"] = [None]
        with self.assertRaises(ValueError):
            run(request)
        for row in request["labeled"]:
            row["x"] = [0]
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            run(request)


class TestParkDependence(unittest.TestCase):
    def joint(self, h, m):
        left = [pair for pair, count in h.items() for _ in range(count)]
        right = [pair for pair, count in m.items() for _ in range(count)]
        result = run({
            "operation": "joint_distortion",
            "dependence_mode": "PARK_V4_IPF_SMOOTHED_200",
            "rows": [{"unit_id": str(i), "human": list(a), "model": list(b)}
                     for i, (a, b) in enumerate(zip(left, right, strict=True))],
        })
        return result["result"]["dependence"]

    def test_equal_marginals_keep_joint_dependence_error(self):
        human = {("0", "0"): 25, ("0", "1"): 25, ("1", "0"): 25, ("1", "1"): 25}
        model = {("0", "0"): 40, ("0", "1"): 10, ("1", "0"): 10, ("1", "1"): 40}
        result = self.joint(human, model)
        self.assertAlmostEqual(result["dependence_tvd"], .3 / (1 + 4e-9))
        self.assertIsNone(result["issue"])

    def test_independence_remains_after_margin_adjustment(self):
        human = {("0", "0"): 25, ("0", "1"): 25, ("1", "0"): 25, ("1", "1"): 25}
        model = {("0", "0"): 40, ("0", "1"): 40, ("1", "0"): 10, ("1", "1"): 10}
        result = self.joint(human, model)
        self.assertLess(result["dependence_tvd"], 1e-14)
        excluded = self.joint(human, {("0", "0"): 29, ("NEW", "0"): 71})
        self.assertIsNone(excluded["dependence_tvd"])
        self.assertEqual(excluded["model_pairs_on_human_support"], 29)


class TestSocialThreadFork(unittest.TestCase):
    def setUp(self):
        self.thread = [
            {"id": key, "parent_id": parent, "speaker": key, "text": "hypothetical " + key}
            for key, parent in [("root", None), ("same-branch", "root"), ("sibling", "root"),
                                ("selected", "same-branch"), ("descendant", "selected")]
        ]
        self.request = {"operation": "social_thread_fork", "thread": self.thread,
                        "reply_to_id": "selected", "base_reply_persona": "same replier",
                        "variants": [{"id": "a", "kind": "WHAT_IF_INTERVENTION",
                                      "reply_persona": "moderator", "intervention": "invite clarification"},
                                     {"id": "b", "kind": "MULTIVERSE_REPEAT",
                                      "reply_persona": "same replier"}]}

    def test_exact_ancestor_path_and_no_mutation(self):
        import copy
        before = copy.deepcopy(self.request)
        result = run(self.request)["result"]
        self.assertEqual(self.request, before)
        self.assertEqual([x["id"] for x in result["ancestor_context"]], ["root", "same-branch", "selected"])
        self.assertEqual([x["parent_id"] for x in result["alternatives"]], ["selected", "selected"])
        self.assertEqual([x["source_temperature"] for x in result["alternatives"]], [.7, .8])
        self.assertEqual(result["execution_status"], "STRUCTURAL_PLAN_ONLY")

    def test_ancestor_and_intervention_constraints(self):
        self.thread[1]["parent_id"] = "descendant"
        with self.assertRaisesRegex(ValueError, "earlier parents"):
            run(self.request)
        self.thread[1]["parent_id"] = "root"
        self.request["variants"][0].pop("intervention")
        with self.assertRaisesRegex(ValueError, "intervention"):
            run(self.request)


class TestLogisticPPI(unittest.TestCase):
    def setUp(self):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("Install SciPy to exercise logistic PPI++")
        self.request = {
            "operation": "ppi_logistic_regression", "features": ["intercept"], "weight": .5,
            "design": {**dict.fromkeys(("same_target_distribution", "independent_iid_samples",
                                       "real_covariate_frame", "real_human_labels",
                                       "frozen_independent_predictor", "tuning_rule_predeclared"), True),
                       **dict.fromkeys(("population", "estimand", "model_version", "provenance"), "fixture")},
            "labeled": [{"unit_id": str(i), "x": [1], "human_outcome": y, "prediction": p}
                        for i, (y, p) in enumerate([(0,.2),(1,.4),(1,.6),(0,.8)])],
            "unlabeled": [{"unit_id": "u1", "x": [1], "prediction": .6},
                          {"unit_id": "u2", "x": [1], "prediction": .8}],
        }

    def test_intercept_exact_score_and_delta_variance(self):
        # The rectified logistic share is 1/2 + (7/10-1/2)/2.
        share = Fraction(3, 5)
        coef = math.log(float(share / (1 - share)))
        v_proxy = statistics.pvariance([.2, .4, .6, .8, .6, .8]) / 8
        v_resid = statistics.pvariance([-.1, .8, .7, -.4]) / 4
        expected = (v_proxy + v_resid) / float((share * (1 - share))**2)
        result = run(self.request)["result"]
        self.assertAlmostEqual(result["coefficients"][0], coef, places=10)
        self.assertAlmostEqual(result["covariance"][0][0], expected, places=10)

    def test_infeasible_and_unsupported_weights_reject(self):
        for row in self.request["labeled"]:
            row["human_outcome"] = 1
        with self.assertRaisesRegex(ValueError, "finite interior"):
            run(self.request)
        self.request["weight"] = 2
        with self.assertRaisesRegex(ValueError, "weight"):
            run(self.request)

    def test_two_indicator_columns_give_independent_group_optima(self):
        request = dict(self.request, features=["a", "b"], labeled=[
            {"unit_id": f"l{i}", "x": [int(i < 2), int(i >= 2)], "human_outcome": y,
             "prediction": p} for i, (y,p) in enumerate([(0,.2),(1,.4),(0,.5),(1,.9)])],
            unlabeled=[{"unit_id": f"u{i}", "x": [int(i < 2), int(i >= 2)], "prediction": p}
                       for i,p in enumerate([.8,.8,.3,.3])])
        output = run(request)["result"]
        self.assertAlmostEqual(output["coefficients"][0], math.log(3), places=9)
        self.assertAlmostEqual(output["coefficients"][1], math.log(3/7), places=9)
        self.assertAlmostEqual(output["covariance"][0][1], output["covariance"][1][0])
        self.assertTrue(all(v > 0 for v in (output["covariance"][0][0], output["covariance"][1][1])))

    def test_trace_tuning_clips_anticorrelated_proxy_and_keeps_classical_solution(self):
        del self.request["weight"]
        for row in self.request["labeled"]:
            row["prediction"] = 1 - row["human_outcome"]
        output = run(self.request)["result"]
        self.assertLess(output["unclipped_weight"], 0)
        self.assertEqual(output["weight"], 0)
        self.assertAlmostEqual(output["coefficients"][0], 0, places=12)
        self.assertAlmostEqual(output["covariance"][0][0], 1)
