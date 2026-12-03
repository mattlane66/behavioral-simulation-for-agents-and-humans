"""Logistic prediction-powered inference under v2 Algorithm 1."""

import math
from statistics import NormalDist

from mathematical_evaluation import number
from ppi_joint import joint_confidence_fields
from ppi_linear import one_step_requested, regression_inputs


def ppi_logistic_regression(request):
    """Fixed or clipped trace weight, logistic loss and pooled GLM Hessian."""
    try:
        import numpy as np
        from scipy.optimize import linprog, minimize
        from scipy.special import expit
        from scipy.sparse import eye, hstack, vstack
    except ImportError as error:
        raise ValueError("Logistic PPI++ requires NumPy and SciPy") from error

    names, confidence, x, p, y, xu, pu = regression_inputs(request, np)
    if not (np.all((y == 0) | (y == 1)) and np.all((0 <= p) & (p <= 1))
            and np.all((0 <= pu) & (pu <= 1))):
        raise ValueError("Binary labels and predictions in [0,1] are required")
    one_step = one_step_requested(request)
    n, N = len(y), len(pu)
    if n + N > 20_000:
        raise ValueError("Logistic identification check is bounded to 20,000 sample rows")
    scale = np.max(np.abs(x), axis=0)
    if np.any(scale == 0):
        raise ValueError("Labeled design is rank deficient")
    x, xu = x / scale, xu / scale
    both = np.concatenate((x, xu))
    if not np.all(np.isfinite(both)):
        raise ValueError("Nonfinite scaled design")
    zero = np.zeros(len(names))
    human_linear = x.T @ y / n
    correction_linear = xu.T @ pu / N - x.T @ p / n
    pool_weights = np.full(n + N, 1 / (n + N))
    max_condition = 1 / math.sqrt(np.finfo(float).eps)

    def center(values):
        return values - values.mean(axis=0)

    def hessian(design, coefficient, weights):
        eta = design @ coefficient
        probabilities = expit(eta) * expit(-eta)
        return design.T @ (design * (probabilities * weights)[:, None])

    def fit(weight):
        linear = human_linear + weight * correction_linear
        weights = np.concatenate((np.full(n, (1 - weight) / n), np.full(N, weight / N)))
        positive = weights > 0
        z, w = both[positive], weights[positive]
        if np.linalg.cond(z.T @ (z * w[:, None])) >= max_condition:
            raise ValueError("Rectified logistic objective is singular or ill-conditioned")

        # A finite minimizer exists in the identified design when the target
        # sufficient statistic is in the relative interior of its feasible set.
        # Maximize the slack t in t <= q_i <= 1-t, X'Wq = linear.
        m = len(w)
        unit = np.ones((m, 1))
        sides = vstack((hstack((eye(m), unit)), hstack((-eye(m), unit))), format="csr")
        feasibility = linprog(np.r_[np.zeros(m), -1.], A_ub=sides,
                               b_ub=np.r_[np.ones(m), np.zeros(m)],
                               A_eq=np.column_stack(((z * w[:, None]).T, zero)),
                               b_eq=linear, bounds=(0, 1), method="highs")
        if not feasibility.success or feasibility.x[-1] <= 1e-8:
            raise ValueError("Logistic loss has no well-identified finite interior solution")

        def objective(coefficient):
            return float(w @ np.logaddexp(0., z @ coefficient) - linear @ coefficient)

        def score(coefficient):
            return z.T @ (w * expit(z @ coefficient)) - linear

        fitted = minimize(objective, zero, jac=score, hess=lambda t: hessian(z, t, w),
                          method="trust-exact", options={"gtol": 1e-11, "maxiter": 300})
        theta = fitted.x
        residual = score(theta)
        if np.max(np.abs(residual)) <= 1e-7:
            # At machine precision, a loss-based stopping rule can stall while
            # the score still resolves a useful correction.
            local_hessian = hessian(z, theta, w)
            if np.linalg.cond(local_hessian) < max_condition:
                polished = theta - np.linalg.solve(local_hessian, residual)
                if np.max(np.abs(score(polished))) < np.max(np.abs(residual)):
                    theta = polished
        if not np.all(np.isfinite(theta)) or np.max(np.abs(score(theta))) > 1e-8:
            raise ValueError("Logistic solver did not reach the stated score tolerance")
        return theta

    def influences(theta, *, use_pooled_hessian=True):
        if use_pooled_hessian:
            h = hessian(both, theta, pool_weights)
        else:
            h = hessian(x, theta, np.full(n, 1 / n))
        if np.linalg.cond(h) >= max_condition:
            raise ValueError("Pooled logistic Hessian is singular or ill-conditioned")

        def mapped(design, values):
            score = design * (expit(design @ theta) - values)[:, None]
            return np.linalg.solve(h, score.T).T / scale

        iy = mapped(x, y)
        ip = mapped(x, p)
        iu = mapped(xu, pu)
        return iy, ip, center(np.concatenate((ip, iu)))

    raw_weight = None
    if "weight" in request:
        weight = number(request["weight"])
        if not 0 <= weight <= 1:
            raise ValueError("Fixed logistic weight must lie in [0,1]")
        convention = "FIXED_WEIGHT"
    else:
        classical = fit(0)
        iy, ip, pooled = influences(classical, use_pooled_hessian=False)
        denominator = (1 + n / N) * np.mean(np.sum(pooled**2, axis=1))
        raw_weight = float(np.mean(np.sum(center(iy) * center(ip), axis=1)) / denominator
                           if denominator else 0)
        if not math.isfinite(raw_weight):
            raise ValueError("Nonfinite logistic power estimate")
        if one_step:
            weight, convention = raw_weight, "UNCLIPPED_ONE_STEP_FROM_CLASSICAL"
        else:
            weight, convention = min(1., max(0., raw_weight)), "CLIPPED_TRACE_PLUGIN_AT_CLASSICAL"
    if one_step:
        weights = np.concatenate((np.full(n, (1 - weight) / n), np.full(N, weight / N)))
        mu = expit(both @ classical)
        score = both.T @ (weights * mu) - (human_linear + weight * correction_linear)
        curvature = hessian(both, classical, weights)
        if not np.all(np.isfinite(curvature)) or np.linalg.cond(curvature) >= max_condition:
            raise ValueError("The one-step rectified Hessian is singular or ill-conditioned")
        theta = classical - np.linalg.solve(curvature, score)
    else:
        theta = fit(weight)
    iy, ip, pooled = influences(theta)
    residual = center(iy - weight * ip)
    covariance = residual.T @ residual / n**2 + weight**2 * (pooled.T @ pooled) / ((n + N) * N)
    coefficient = theta / scale
    variance = np.diag(covariance)
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    radii = z * np.sqrt(variance)
    interval = np.column_stack((coefficient - radii, coefficient + radii))
    if not all(np.all(np.isfinite(value)) for value in (coefficient, covariance, interval)):
        raise ValueError("Nonfinite logistic PPI++ output")
    return {"method": "PPI_PLUS_PLUS_LOGISTIC_ALGORITHM_1_V2", "weight_selection": convention,
            "weight": weight, "unclipped_weight": raw_weight, "features": names,
            "coefficients": coefficient.tolist(), "covariance": covariance.tolist(),
            "intervals": [bounds if v > 0 else None for bounds, v in
                          zip(interval.tolist(), variance, strict=True)],
            "confidence": confidence, "n_human": n, "n_unlabeled": N,
            "design_attested_not_verified": True, "grade_promotion": False,
            **joint_confidence_fields(request, coefficient, covariance, confidence, np)}
