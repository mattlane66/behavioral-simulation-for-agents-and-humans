"""Simultaneous confidence sets from PPI++ v2 §4, following Corollary 3."""

import math
from statistics import NormalDist


def joint_confidence_fields(request, coefficient, covariance, confidence, np):
    """Use the estimator covariance (already divided by the labeled size)."""
    enabled = request.get("joint_confidence", False)
    if type(enabled) is not bool:
        raise ValueError("joint_confidence must be boolean")
    if not enabled:
        return {}
    try:
        from scipy.stats import chi2
    except ImportError as error:
        raise ValueError("Joint PPI++ confidence sets require SciPy") from error

    dimension = len(coefficient)
    alpha = 1 - confidence
    variances = np.diag(covariance)
    if np.any(variances < 0):
        raise ValueError("Joint confidence requires nonnegative marginal variances")
    result = {"confidence": confidence, "dimension": dimension, "ellipsoid": None,
              "bonferroni": None, "ellipsoid_status": "ZERO_MARGINAL_VARIANCE"}
    if np.any(variances == 0):
        return {"joint_confidence": result}

    scales = np.sqrt(variances)
    correlation = (covariance / scales[:, None]) / scales[None, :]
    correlation = .5 * correlation + .5 * correlation.T
    if not np.all(np.isfinite(correlation)):
        raise ValueError("Nonfinite joint confidence correlation")
    eigenvalues = np.linalg.eigvalsh(correlation)
    tolerance = 8 * np.finfo(float).eps * dimension
    if eigenvalues[0] < -tolerance:
        raise ValueError("Joint confidence covariance is not positive semidefinite")

    z = -NormalDist().inv_cdf(alpha / (2 * dimension))
    radii = z * scales
    bounds = np.column_stack((coefficient - radii, coefficient + radii))
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Nonfinite joint confidence bounds")
    result["bonferroni"] = {"critical_value": z, "intervals": bounds.tolist()}
    result["ellipsoid_status"] = "SINGULAR_OR_ILL_CONDITIONED"
    if eigenvalues[0] > tolerance:
        critical = float(chi2.isf(alpha, dimension))
        if not math.isfinite(critical) or critical <= 0:
            raise ValueError("Invalid chi-square threshold for joint confidence")
        result["ellipsoid"] = {"mahalanobis_squared_threshold": critical,
                               "marginal_scales": scales.tolist(),
                               "correlation_cholesky_lower": np.linalg.cholesky(correlation).tolist()}
        result["ellipsoid_status"] = "AVAILABLE"
    return {"joint_confidence": result}
