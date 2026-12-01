"""Binary conditional odds-ratio PPI++ using Appendix C of arXiv:2311.01453v2."""

import math
from statistics import NormalDist

from mathematical_evaluation import ppi_plus_plus_mean
from scarce_evidence import _rows


def ppi_odds_ratio(request):
    """Tune two conditional means and construct the Appendix C delta interval."""
    labeled, unlabeled = request["labeled"], request["unlabeled"]
    hi, p, y = _rows(labeled, True)
    ui, u, _ = _rows(unlabeled)
    if hi & ui:
        raise ValueError("Labeled and unlabeled units overlap")
    if any(v not in (0, 1) for v in p + y + u):
        raise ValueError("Appendix C requires binary outcomes and hard binary predictions")
    if any(type(r.get("stratum")) is not int or r["stratum"] not in (0, 1) for r in labeled + unlabeled):
        raise ValueError("Every unit must have an observed binary integer stratum")
    if request["design"].get("conditional_independence_given_strata") is not True:
        raise ValueError("Attest independent samples conditional on observed strata")
    estimates = []
    for stratum in (0, 1):
        block = {**request, "labeled": [r for r in labeled if r["stratum"] == stratum],
                 "unlabeled": [r for r in unlabeled if r["stratum"] == stratum]}
        result = ppi_plus_plus_mean(block)
        rate = result["rectified_mean"]
        if not 0 < rate < 1:
            raise ValueError(f"Stratum {stratum} rectified rate must lie strictly inside (0,1)")
        estimates.append({"stratum": stratum, "rate": rate, "weight": result["weight"],
                          "n_human": result["n_human"], "n_unlabeled": result["n_real_covariate_units"],
                          "variance": result["estimated_variance"]})
    logits = [math.log(row["rate"]) - math.log1p(-row["rate"]) for row in estimates]
    center = logits[1] - logits[0]
    variance = sum(row["variance"] / (row["rate"] * (1 - row["rate"])) ** 2 for row in estimates)
    if not math.isfinite(variance):
        raise ValueError("Appendix C variance is nonfinite")
    confidence = result["confidence"]
    radius = -NormalDist().inv_cdf((1 - confidence) / 2) * math.sqrt(variance)
    interval = [center - radius, center + radius] if variance > 0 else None

    def exponentiate(value):
        try:
            result = math.exp(value)
        except OverflowError:
            return None
        return result if result > 0 else None

    return {"method": "PPI_PLUS_PLUS_CONDITIONAL_ODDS_RATIO_APPENDIX_C",
            "strata": estimates, "log_odds_ratio": center, "log_odds_variance": variance,
            "odds_ratio": exponentiate(center), "confidence": confidence,
            "log_interval": interval, "odds_interval": [exponentiate(x) for x in interval] if interval else None,
            "design_attested_not_verified": True, "grade_promotion": False}
