"""Poisson log-link PPI++ under the canonical likelihood and v2 Algorithm 1."""

import math
from statistics import NormalDist

from mathematical_evaluation import number
from ppi_joint import joint_confidence_fields
from ppi_linear import one_step_requested, regression_inputs


def ppi_poisson_regression(request):
    """Fit the rectified canonical Poisson loss for counts and count proxies."""
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError as error:
        raise ValueError("Poisson PPI++ requires NumPy and SciPy") from error

    names, confidence, x, p, y, xu, pu = regression_inputs(request, np)
    if np.any(y < 0) or np.any(y != np.floor(y)) or np.any(p < 0) or np.any(pu < 0):
        raise ValueError("Use nonnegative observed integer counts and nonnegative count predictions")
    one_step = one_step_requested(request)
    n, m = len(y), len(pu)
    if n + m > 20_000:
        raise ValueError("Poisson identification check is bounded to 20,000 sample rows")
    scale = np.max(np.abs(x), axis=0)
    if np.any(scale == 0):
        raise ValueError("Labeled design is rank deficient")
    x, xu = x / scale, xu / scale
    both = np.concatenate((x, xu))
    if not np.all(np.isfinite(both)):
        raise ValueError("Nonfinite scaled design")
    max_condition = 1 / math.sqrt(np.finfo(float).eps)
    unlabeled_proxy_stat = xu.T @ (pu / m)

    def sufficient_stat(weight):
        return x.T @ (y / n - weight * (p / n)) + weight * unlabeled_proxy_stat

    def center(values):
        return values - values.mean(axis=0)

    def hessian(z, rate_weights):
        matrix = z.T @ (z * rate_weights[:, None])
        if not np.all(np.isfinite(matrix)) or np.linalg.cond(matrix) >= max_condition:
            raise ValueError("Poisson Hessian is singular or ill-conditioned")
        return matrix

    def rates(z, theta):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(z @ theta)

    def fit(weight):
        linear = sufficient_stat(weight)
        weights = np.concatenate((np.full(n, (1 - weight) / n), np.full(m, weight / m)))
        positive = weights > 0
        z, w = both[positive], weights[positive]
        hessian(z, w)
        if not np.all(np.isfinite(linear)):
            raise ValueError("Nonfinite Poisson sufficient statistic")
        # A finite identified optimum needs a sufficient statistic in the
        # relative interior of the positively weighted design cone.
        design = (z * w[:, None]).T
        statistic_scale = max(1., float(np.max(np.abs(linear))))
        lp = linprog(np.r_[np.zeros(len(w)), -1.], A_eq=np.column_stack((design, design.sum(1))),
                     b_eq=linear / statistic_scale,
                     bounds=[(0, None)] * len(w) + [(0, 1)], method="highs")
        if not lp.success or lp.x[-1] <= 1e-8:
            raise ValueError("Poisson loss has no well-identified finite interior solution")
        theta = np.zeros(len(names))
        scaled_linear = linear / statistic_scale
        objective = float(w.sum()) / statistic_scale

        def converged(score, weighted_rates):
            # Use a scale per feature so large groups do not mask small scores.
            score_scale = np.maximum(np.abs(linear), np.abs(z).T @ weighted_rates)
            return (np.all(np.isfinite(score_scale))
                    and np.all(np.abs(score) <= 1e-10 * score_scale))

        # Near the finite float limit, separate groups may need alternating
        # bounded log-rate steps before a full Newton step becomes possible.
        for _ in range(256):
            weighted_rates = w * rates(z, theta)
            score = z.T @ weighted_rates - linear
            if converged(score, weighted_rates):
                return theta
            direction = np.linalg.solve(hessian(z, weighted_rates), score)
            # Bound the initial change in log rate before ordinary backtracking.
            largest_log_step = float(np.max(np.abs(z @ direction)))
            step = direction * (8. / largest_log_step) if largest_log_step > 8. else direction
            scaled_score = score / statistic_scale
            for _ in range(40):
                trial = theta - step
                trial_rates = rates(z, trial)
                if np.all(np.isfinite(trial_rates)):
                    next_rates = w * trial_rates
                    value = np.sum(next_rates / statistic_scale) - scaled_linear @ trial
                    next_score = z.T @ next_rates - linear
                    if math.isfinite(value) and (converged(next_score, next_rates)
                                                or value <= objective - 1e-4 * (scaled_score @ step)):
                        theta, objective = trial, value
                        break
                step = .5 * step
            else:
                raise ValueError("Poisson optimizer could not find a finite descent step")
        raise ValueError("Poisson solver did not reach the stated score tolerance")

    def influences(theta, *, use_pooled_hessian=True):
        design = both if use_pooled_hessian else x
        curvature = hessian(design, rates(design, theta) / len(design))

        def mapped(z, values):
            scores = z * (rates(z, theta) - values)[:, None]
            return np.linalg.solve(curvature, scores.T).T / scale

        iy, ip, iu = mapped(x, y), mapped(x, p), mapped(xu, pu)
        return iy, ip, center(np.concatenate((ip, iu)))

    raw_weight = None
    if "weight" in request:
        weight = number(request["weight"])
        if not 0 <= weight <= 1:
            raise ValueError("Fixed Poisson weight must lie in [0,1]")
        convention = "FIXED_WEIGHT"
    else:
        classical = fit(0)
        iy, ip, pooled = influences(classical, use_pooled_hessian=False)
        denominator = (1 + n / m) * np.mean(np.sum(pooled**2, axis=1))
        raw_weight = float(np.mean(np.sum(center(iy) * center(ip), axis=1)) / denominator
                           if denominator else 0)
        if not math.isfinite(raw_weight):
            raise ValueError("Nonfinite Poisson power estimate")
        if one_step:
            weight, convention = raw_weight, "UNCLIPPED_ONE_STEP_FROM_CLASSICAL"
        else:
            weight, convention = min(1., max(0., raw_weight)), "CLIPPED_TRACE_PLUGIN_AT_CLASSICAL"
    if one_step:
        weights = np.concatenate((np.full(n, (1 - weight) / n), np.full(m, weight / m)))
        mu = rates(both, classical)
        score = both.T @ (weights * mu) - sufficient_stat(weight)
        curvature = hessian(both, weights * mu)
        if not np.all(np.isfinite(curvature)) or np.linalg.cond(curvature) >= max_condition:
            raise ValueError("The one-step rectified Hessian is singular or ill-conditioned")
        theta = classical - np.linalg.solve(curvature, score)
    else:
        theta = fit(weight)
    iy, ip, pooled = influences(theta)
    residual = center(iy - weight * ip)
    covariance = residual.T @ residual / n**2 + weight**2 * (pooled.T @ pooled) / ((n + m) * m)
    coefficient = theta / scale
    variance = np.diag(covariance)
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    radii = z * np.sqrt(variance)
    intervals = np.column_stack((coefficient - radii, coefficient + radii))
    if not all(np.all(np.isfinite(value)) for value in (coefficient, covariance, intervals)):
        raise ValueError("Nonfinite Poisson PPI++ output")
    return {"method": "PPI_PLUS_PLUS_POISSON_CANONICAL_LOG_LINK_ALGORITHM_1",
            "weight_selection": convention, "weight": weight, "unclipped_weight": raw_weight,
            "features": names, "coefficients": coefficient.tolist(), "covariance": covariance.tolist(),
            "intervals": [bounds if v > 0 else None for bounds, v in zip(intervals.tolist(), variance, strict=True)],
            "confidence": confidence, "n_human": n, "n_unlabeled": m,
            "design_attested_not_verified": True, "grade_promotion": False,
            **joint_confidence_fields(request, coefficient, covariance, confidence, np)}
