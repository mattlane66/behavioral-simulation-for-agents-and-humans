"""Unweighted, independent-sample quadratic-loss PPI++, paper convention."""
from __future__ import annotations

import math
from statistics import NormalDist

from mathematical_evaluation import number
from ppi_joint import joint_confidence_fields


def regression_inputs(request, np, *, outcome=number, prediction=number):
    design = request["design"]
    for field in ("same_target_distribution", "independent_iid_samples", "real_covariate_frame",
                  "real_human_labels", "frozen_independent_predictor", "tuning_rule_predeclared"):
        if design.get(field) is not True:
            raise ValueError("Missing design attestation: " + field)
    for field in ("population", "estimand", "model_version", "provenance"):
        if not isinstance(design.get(field), str) or not design[field].strip():
            raise ValueError("Missing design metadata: " + field)
    confidence = number(request.get("confidence", .95))
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie in (0,1)")
    names = request["features"]
    if (not isinstance(names, list) or not 1 <= len(names) <= 64
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Declare 1–64 unique feature names, including any intercept column")
    d = len(names)
    seen = set()

    def unpack(rows, labeled):
        if not isinstance(rows, list) or len(rows) < (max(2, d + 1) if labeled else 2):
            raise ValueError("Insufficient rows for prediction-powered regression")
        x, p, y = [], [], []
        for row in rows:
            key = row["unit_id"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("Samples must have unique disjoint unit IDs")
            seen.add(key)
            if not isinstance(row["x"], list) or len(row["x"]) != d:
                raise ValueError("Every row needs a complete feature vector")
            x.append([number(value) for value in row["x"]])
            p.append(prediction(row["prediction"]))
            if labeled:
                y.append(outcome(row["human_outcome"]))
        return np.asarray(x), np.asarray(p), np.asarray(y)

    x, p, y = unpack(request["labeled"], True)
    xu, pu, _ = unpack(request["unlabeled"], False)
    return names, confidence, x, p, y, xu, pu


def one_step_requested(request):
    mode = request.get("tuning_mode", "CLIPPED_TRACE")
    if mode not in ("CLIPPED_TRACE", "UNCLIPPED_ONE_STEP"):
        raise ValueError("Unknown regression PPI++ tuning mode")
    if mode == "UNCLIPPED_ONE_STEP" and "weight" in request:
        raise ValueError("One-step trace tuning cannot also take a fixed weight")
    return mode == "UNCLIPPED_ONE_STEP"


def ppi_linear_regression(request):
    """PPI++ v2 §3 (5), Algorithm 2 and §6.2 (8), for quadratic loss."""
    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("The quadratic PPI++ operation requires NumPy") from error

    names, confidence, x, p, y, xu, pu = regression_inputs(request, np)
    one_step = one_step_requested(request)
    n, N = len(x), len(xu)
    # The column scaling is a numerical reparameterization. Undo it before
    # Euclidean trace tuning because the estimand's units define that trace.
    scale = np.max(np.abs(x), axis=0)
    if np.any(scale == 0):
        raise ValueError("Labeled design is rank deficient")
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        try:
            x, xu = x / scale, xu / scale
            h, hu = x.T @ x / n, xu.T @ xu / N
            if np.linalg.cond(h) >= 1 / math.sqrt(np.finfo(float).eps):
                raise ValueError("Labeled design is singular or ill-conditioned")
            classical = np.linalg.lstsq(x, y, rcond=None)[0]

            def influence(rows, residual):
                solved = np.linalg.solve(h, (rows * residual[:, None]).T).T
                return solved / scale

            def center(values):
                return values - values.mean(axis=0)

            raw_weight = None
            if "weight" in request:
                weight = number(request["weight"])
                if not 0 <= weight <= 1:
                    raise ValueError("Fixed quadratic weight must lie in [0,1]")
                convention = "FIXED_WEIGHT"
            else:
                iy = center(influence(x, x @ classical - y))
                ip = influence(x, x @ classical - p)
                pooled = center(np.concatenate((ip, influence(xu, xu @ classical - pu))))
                denominator = (1 + n / N) * np.mean(np.sum(pooled**2, axis=1))
                raw_weight = float(np.mean(np.sum(iy * center(ip), axis=1)) / denominator
                                   if denominator else 0)
                if not math.isfinite(raw_weight):
                    raise ValueError("Nonfinite quadratic power estimate")
                if one_step:
                    weight, convention = raw_weight, "UNCLIPPED_ONE_STEP_FROM_CLASSICAL"
                else:
                    weight, convention = min(1., max(0., raw_weight)), "CLIPPED_TRACE_PLUGIN_AT_CLASSICAL"
            rectified_h = (1 - weight) * h + weight * hu
            if np.linalg.cond(rectified_h) >= 1 / math.sqrt(np.finfo(float).eps):
                raise ValueError("Rectified objective is singular or ill-conditioned")
            rhs = x.T @ (y - weight * p) / n + weight * (xu.T @ pu / N)
            if one_step:
                theta = classical - np.linalg.solve(rectified_h, rectified_h @ classical - rhs)
            else:
                theta = np.linalg.solve(rectified_h, rhs)
            iy = influence(x, x @ theta - y)
            ip = influence(x, x @ theta - p)
            iu = influence(xu, xu @ theta - pu)
            rectified = center(iy - weight * ip)
            pooled = center(np.concatenate((ip, iu)))
            covariance = rectified.T @ rectified / n**2 + weight**2 * (pooled.T @ pooled) / ((n + N) * N)
            coefficient = theta / scale
            z = -NormalDist().inv_cdf((1 - confidence) / 2)
            variance = np.diag(covariance)
            radii = z * np.sqrt(variance)
            intervals = np.column_stack((coefficient - radii, coefficient + radii))
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError("Quadratic PPI++ requires numerically finite, identified moments") from error
    if not all(np.all(np.isfinite(value)) for value in (coefficient, covariance, intervals)):
        raise ValueError("Nonfinite quadratic PPI++ output")
    return {"method": "PPI_PLUS_PLUS_QUADRATIC_PAPER_V2", "weight_selection": convention,
            "weight": weight, "unclipped_weight": raw_weight, "features": names,
            "coefficients": coefficient.tolist(), "covariance": covariance.tolist(),
            "intervals": [interval if v > 0 else None
                          for interval, v in zip(intervals.tolist(), variance, strict=True)],
            "confidence": confidence, "n_human": n, "n_unlabeled": N,
            "design_attested_not_verified": True, "grade_promotion": False,
            **joint_confidence_fields(request, coefficient, covariance, confidence, np)}
