"""Prediction-powered reference-class softmax from PPI++ v2 Eq. (6)."""

import math
from statistics import NormalDist

from mathematical_evaluation import number
from ppi_joint import joint_confidence_fields
from ppi_linear import one_step_requested, regression_inputs


def ppi_multiclass_regression(request):
    """Use class-major coefficients with the last declared outcome as reference."""
    try:
        import numpy as np
        from scipy.optimize import linprog, minimize
        from scipy.sparse import coo_matrix, eye, hstack
        from scipy.special import logsumexp
    except ImportError as error:
        raise ValueError("Multiclass PPI++ requires NumPy and SciPy") from error

    classes = request.get("classes")
    if (not isinstance(classes, list) or not 3 <= len(classes) <= 16
            or any(not isinstance(value, str) or not value.strip() for value in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError("Declare 3–16 unique ordered classes with the reference class last")
    k = len(classes)
    encoded = {value: tuple(int(i == j) for j in range(k - 1)) for i, value in enumerate(classes)}

    def outcome(value):
        if not isinstance(value, str) or value not in encoded:
            raise ValueError("Observed outcome must be one declared class")
        return encoded[value]

    def prediction(value):
        if isinstance(value, str):
            return outcome(value)
        if not isinstance(value, list) or len(value) != k:
            raise ValueError("Predictions require a class or one probability per declared class")
        values = [number(v) for v in value]
        total = math.fsum(values)
        if any(not 0 <= v <= 1 for v in values) or abs(total - 1) > 1e-12:
            raise ValueError("Predicted class probabilities must sum to one")
        return [v / total for v in values[:-1]]

    names, confidence, x, p, y, xu, pu = regression_inputs(request, np, outcome=outcome, prediction=prediction)
    one_step = one_step_requested(request)
    n, m = len(y), len(pu)
    d, q = len(names), (k - 1) * len(names)
    if q > 64 or (n + m) * k > 20_000:
        raise ValueError("Use at most 64 free parameters and 20,000 sample-row by class cells")
    both = np.concatenate((x, xu))
    scale = np.max(np.abs(both), axis=0)
    if np.any(scale == 0):
        raise ValueError("Multiclass design is rank deficient")
    both = both / scale
    x, xu = both[:n], both[n:]
    scales = np.tile(scale, k - 1)
    condition_limit = 1 / math.sqrt(np.finfo(float).eps)
    observed = (y.T @ x / n).ravel()
    correction = (pu.T @ xu / m - p.T @ x / n).ravel()

    def center(values):
        return values - values.mean(axis=0)

    def softmax(z, theta):
        logits = np.column_stack((z @ theta.reshape(k - 1, d).T, np.zeros(len(z))))
        normalizer = logsumexp(logits, axis=1)
        return np.exp(logits[:, :-1] - normalizer[:, None]), normalizer

    def curvature(z, weights, mu):
        class_cov = np.eye(k - 1)[None, :, :] * mu[:, :, None] - mu[:, :, None] * mu[:, None, :]
        return np.einsum("n,nij,na,nb->iajb", weights, class_cov, z, z, optimize=True).reshape(q, q)

    def weights_for(weight):
        return np.r_[np.full(n, (1 - weight) / n), np.full(m, weight / m)]

    def fit(weight):
        statistic = observed + weight * correction
        weights = weights_for(weight)
        positive = weights > 0
        z, w = both[positive], weights[positive]
        if np.linalg.cond(z.T @ (w[:, None] * z)) >= condition_limit:
            raise ValueError("Rectified multiclass design is singular or ill-conditioned")
        # A finite minimizer requires the target to be realizable by strictly
        # positive per-row probabilities in the weighted sufficient-statistic polytope.
        size = len(z)
        row_ids = np.repeat(np.arange(size), k)
        cols = np.arange(size * k).reshape(size, k)
        left = coo_matrix((np.ones(size * k), (row_ids, cols.ravel())), shape=(size + q, size * k))
        i, j, a = np.indices((size, k - 1, d))
        statistics = coo_matrix(((z * w[:, None])[i, a].ravel(),
                                 ((size + j * d + a).ravel(), cols[i, j].ravel())), shape=left.shape)
        constraints = hstack((left + statistics, np.zeros((size + q, 1))), format="csr")
        bounds = hstack((-eye(size * k), np.ones((size * k, 1))), format="csr")
        interior = linprog(np.r_[np.zeros(size * k), -1.], A_ub=bounds, b_ub=np.zeros(size * k),
                           A_eq=constraints, b_eq=np.r_[np.ones(size), statistic], bounds=(0, 1), method="highs")
        if not interior.success or interior.x[-1] <= 1e-8:
            raise ValueError("Multiclass loss has no well-identified finite interior solution")

        def loss(theta):
            return w @ softmax(z, theta)[1] - statistic @ theta

        def score(theta):
            mu = softmax(z, theta)[0]
            return (mu.T @ (w[:, None] * z)).ravel() - statistic

        fitted = minimize(loss, np.zeros(q), jac=score, hess=lambda t: curvature(z, w, softmax(z, t)[0]),
                          method="trust-exact", options={"gtol": 1e-11, "maxiter": 200}).x
        residual = score(fitted)
        if np.max(np.abs(residual)) <= 1e-7:
            h = curvature(z, w, softmax(z, fitted)[0])
            if np.linalg.cond(h) < condition_limit:
                polished = fitted - np.linalg.solve(h, residual)
                if np.max(np.abs(score(polished))) < np.max(np.abs(residual)):
                    fitted = polished
        if not np.all(np.isfinite(fitted)) or np.max(np.abs(score(fitted))) > 1e-8:
            raise ValueError("Multiclass solver did not reach the stated score tolerance")
        return fitted

    def influences(theta, pooled=True):
        mu = softmax(both, theta)[0]
        z, mu_h = (both, mu) if pooled else (x, mu[:n])
        h = curvature(z, np.full(len(z), 1 / len(z)), mu_h)
        if not np.all(np.isfinite(h)) or np.linalg.cond(h) >= condition_limit:
            raise ValueError("Multiclass Hessian is singular or ill-conditioned")

        def mapped(z, delta):
            score = (delta[:, :, None] * z[:, None, :]).reshape(len(z), q)
            return np.linalg.solve(h, score.T).T / scales

        iy, ip, iu = mapped(x, mu[:n] - y), mapped(x, mu[:n] - p), mapped(xu, mu[n:] - pu)
        return iy, ip, center(np.concatenate((ip, iu)))

    raw_weight = None
    if "weight" in request:
        weight = number(request["weight"])
        if not 0 <= weight <= 1:
            raise ValueError("Fixed multiclass weight must lie in [0,1]")
        convention = "FIXED_WEIGHT"
    else:
        classical = fit(0)
        iy, ip, pooled = influences(classical, pooled=False)
        denominator = (1 + n / m) * np.mean(np.sum(pooled**2, axis=1))
        raw_weight = float(np.mean(np.sum(center(iy) * center(ip), axis=1)) / denominator if denominator else 0)
        if not math.isfinite(raw_weight):
            raise ValueError("Nonfinite multiclass power estimate")
        if one_step:
            weight, convention = raw_weight, "UNCLIPPED_ONE_STEP_FROM_CLASSICAL"
        else:
            weight, convention = min(1., max(0., raw_weight)), "CLIPPED_TRACE_PLUGIN_AT_CLASSICAL"
    if one_step:
        mu = softmax(both, classical)[0]
        weights = weights_for(weight)
        score = (mu.T @ (weights[:, None] * both)).ravel() - (observed + weight * correction)
        h = curvature(both, weights, mu)
        if not np.all(np.isfinite(h)) or np.linalg.cond(h) >= condition_limit:
            raise ValueError("The one-step rectified Hessian is singular or ill-conditioned")
        theta = classical - np.linalg.solve(h, score)
    else:
        theta = fit(weight)
    iy, ip, pooled = influences(theta)
    residual = center(iy - weight * ip)
    covariance = residual.T @ residual / n**2 + weight**2 * (pooled.T @ pooled) / ((n + m) * m)
    coefficient = theta / scales
    variance = np.diag(covariance)
    radii = -NormalDist().inv_cdf((1 - confidence) / 2) * np.sqrt(variance)
    intervals = np.column_stack((coefficient - radii, coefficient + radii))
    if not all(np.all(np.isfinite(value)) for value in (coefficient, covariance, intervals)):
        raise ValueError("Nonfinite multiclass PPI++ output")
    return {"method": "PPI_PLUS_PLUS_MULTICLASS_REFERENCE_CLASS_ALGORITHM_1_V2",
            "weight_selection": convention, "weight": weight, "unclipped_weight": raw_weight,
            "features": names, "class_order": classes, "reference_class": classes[-1],
            "coefficient_order": [{"class": label, "feature": name} for label in classes[:-1] for name in names],
            "coefficients": coefficient.tolist(), "covariance": covariance.tolist(),
            "intervals": [bounds if v > 0 else None for bounds, v in zip(intervals.tolist(), variance, strict=True)],
            "confidence": confidence, "n_human": n, "n_unlabeled": m,
            "design_attested_not_verified": True, "grade_promotion": False,
            **joint_confidence_fields(request, coefficient, covariance, confidence, np)}
