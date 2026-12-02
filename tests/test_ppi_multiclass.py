"""Independent saturated multinomial controls for rectified softmax."""

import math
from pathlib import Path
from statistics import mean
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavioral-simulation" / "scripts"))
from mathematical_evaluation import run
from test_ppi_plus_plus import request


def packet(y, p, u, **options):
    q = request(y, p, u)
    q.pop("tuning_mode")
    q.update(operation="ppi_multiclass_regression", classes=["A", "B", "C"], features=["int"], **options)
    for row in q["labeled"] + q["unlabeled"]:
        row["x"] = [1]
    return q


def saturated(y, p, u, weight):
    return [mean(t == k for t in y) + weight * (mean(t == k for t in u) - mean(t == k for t in p))
            for k in "ABC"]


def log_ratio_influence(probabilities, value):
    base = int(value == "C") / probabilities[2]
    return [int(value == "A") / probabilities[0] - base, int(value == "B") / probabilities[1] - base]


def empirical_cov(cols):
    return [[mean(x*y for x, y in zip(a, b, strict=True)) - mean(a)*mean(b)
             for b in cols] for a in cols]


class MulticlassTests(unittest.TestCase):
    def setUp(self):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is required")

    def check_covariance(self, result, y, p, u, prob, weight):
        labeled = [log_ratio_influence(prob, value) for value in y]
        proxy = [log_ratio_influence(prob, value) for value in p+u]
        corrected = [[a-weight*b for a, b in zip(left, right, strict=True)]
                     for left, right in zip(labeled, proxy[:len(y)], strict=True)]
        v1 = empirical_cov(list(zip(*corrected, strict=True)))
        v2 = empirical_cov(list(zip(*proxy, strict=True)))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(result["covariance"][i][j],
                                       v1[i][j]/len(y) + weight**2*v2[i][j]/len(u), places=8)

    def test_saturated_intercept_frozen_hard_and_soft_labels(self):
        y, p, u = "AAABBBCC", "ABBBCCCC", "AAAABBC"
        weight = .4
        q = packet(y, p, u, weight=weight, joint_confidence=True)
        result = run(q)["result"]
        probs = saturated(y, p, u, weight)
        self.assertEqual(result["reference_class"], "C")
        for actual, expected in zip(result["coefficients"], probs[:2], strict=True):
            self.assertAlmostEqual(actual, math.log(expected / probs[2]), places=8)
        self.check_covariance(result, y, p, u, probs, weight)
        self.assertFalse(result["grade_promotion"])
        self.assertEqual(result["joint_confidence"]["ellipsoid_status"], "AVAILABLE")
        for row in q["labeled"] + q["unlabeled"]:
            row["prediction"] = [int(row["prediction"] == c) for c in "ABC"]
        self.assertEqual(run(q)["result"], result)
        q["labeled"][0]["prediction"] = [0, .3, .7]
        q["unlabeled"][0]["prediction"] = [.6, .2, .2]
        updated = [v + weight * (d_u/len(u) - d_p/len(y)) for v, d_u, d_p in
                   zip(probs, [-.4, .2, .2], [-1, .3, .7], strict=True)]
        for a, b in zip(run(q)["result"]["coefficients"], updated[:2], strict=True):
            self.assertAlmostEqual(a, math.log(b / updated[2]), places=8)

    def test_signed_weight_one_step_negative_control(self):
        y, p, u = "AAABBBCC", "BBBCCCAA", "AABCCCCC"
        prob = saturated(y, p, u, 0)
        ys = list(zip(*(log_ratio_influence(prob, v) for v in y), strict=True))
        ps = list(zip(*(log_ratio_influence(prob, v) for v in p), strict=True))
        pool = list(zip(*(log_ratio_influence(prob, v) for v in p+u), strict=True))
        cov_trace = sum(mean(a*b for a,b in zip(l,r,strict=True)) - mean(l)*mean(r)
                        for l,r in zip(ys,ps,strict=True))
        pool_trace = sum(mean(v*v for v in col)-mean(col)**2 for col in pool)
        expected_weight = cov_trace / ((1+len(y)/len(u))*pool_trace)
        self.assertLess(expected_weight, 0)
        result = run(packet(y, p, u, tuning_mode="UNCLIPPED_ONE_STEP"))["result"]
        self.assertAlmostEqual(result["weight"], expected_weight)
        direction = [mean(log_ratio_influence(prob, v)[j] for v in u)
                     - mean(log_ratio_influence(prob, v)[j] for v in p) for j in range(2)]
        eta = [math.log(prob[j]/prob[2])+expected_weight*direction[j] for j in range(2)]
        denom = 1 + sum(math.exp(x) for x in eta)
        for actual, value in zip(result["coefficients"], eta, strict=True):
            self.assertAlmostEqual(actual, value)
        self.check_covariance(result, y, p, u, [*(math.exp(x)/denom for x in eta), 1/denom], expected_weight)
        clipped = run(packet(y, p, u))["result"]
        self.assertEqual(clipped["weight"], 0)

    def test_two_feature_conditional_scores_and_boundaries(self):
        y, p, u = "AABCABCC", "ABBCAACC", "ABBCABCC"
        q = packet(y, p, u, weight=.5)
        q["features"] = ["group_1", "group_2"]
        for rows in (q["labeled"], q["unlabeled"]):
            for i, row in enumerate(rows):
                row["x"] = [1, 0] if i < 4 else [0, 1]
        out = run(q)["result"]
        expected = [saturated(y[i:i+4], p[i:i+4], u[i:i+4], .5) for i in (0,4)]
        for i, value in enumerate(out["coefficients"]):
            group, k = i % 2, i // 2
            self.assertAlmostEqual(value, math.log(expected[group][k] / expected[group][2]))
        q["weight"] = 0
        q["labeled"][3]["human_outcome"] = "B"
        with self.assertRaisesRegex(ValueError, "finite interior solution"):
            run(q)
        q["labeled"][0]["prediction"] = [0., .3, .8]
        with self.assertRaisesRegex(ValueError, "sum to one"):
            run(q)
