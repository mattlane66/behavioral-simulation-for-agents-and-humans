"""Deterministic descriptive validation and conditional i.i.d. PPI inference.

No result is human evidence or promotion of a simulation grade. Design and
holdout independence are researcher attestations, not facts verified by code.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path
from scarce_evidence import _rows, rectify_mean


def number(x):
    if type(x) not in (int,float) or not math.isfinite(x):
        raise ValueError("Expected finite number")
    return float(x)


def paired(rows):
    if not isinstance(rows,list) or len(rows)<2:
        raise ValueError("At least two matched rows required")
    ids=set()
    out=[]
    for r in rows:
        key=r["unit_id"]
        if not isinstance(key,str) or not key or key in ids:
            raise ValueError("Unique matched unit IDs required")
        ids.add(key)
        out.append((number(r["prediction"]),number(r["human_outcome"])))
    return out


def ppi_plus_plus_mean(request):
    """Scalar same-label PPI++, Angelopoulos et al. v2 Example 6.1 and Algorithm 2.

    Empirical moments use divisor m, not m-1. The predictor must be frozen
    independently of both samples; the tuning rule, not its value, is frozen.
    """
    design = request["design"]
    for field in ("same_target_distribution", "independent_iid_samples",
                  "real_covariate_frame", "real_human_labels",
                  "frozen_independent_predictor", "tuning_rule_predeclared"):
        if design.get(field) is not True:
            raise ValueError("Missing design attestation: " + field)
    for field in ("population", "estimand", "model_version", "provenance"):
        if not isinstance(design.get(field), str) or not design[field].strip():
            raise ValueError("Missing design metadata: " + field)
    if "weight" in request or "tuning" in request:
        raise ValueError("Same-label tuning cannot also take a fixed weight or pilot")
    ui, u, _ = _rows(request["unlabeled"])
    hi, p, y = _rows(request["labeled"], True)
    if ui & hi:
        raise ValueError("Labeled and unlabeled units overlap")
    confidence = number(request.get("confidence", .95))
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie in (0,1)")
    n, N = len(y), len(u)
    low, high = min(min(p), min(u)), max(max(p), max(u))
    degenerate = low == high
    weight = 0.
    if degenerate:
        estimate, variance = st.mean(y), st.pvariance(y) / n
    else:
        # Prediction location and scale cancel from the rectifier and its
        # variance. Work in a bounded coordinate system before taking moments.
        scale = high - low
        if math.isfinite(scale):
            pn = [(value - low) / scale for value in p]
            un = [(value - low) / scale for value in u]
        else:
            scale = max(-low, high)
            pn = [value / scale for value in p]
            un = [value / scale for value in u]
        pooled_var = st.pvariance(pn + un)
        covariance = st.covariance(y, pn) * ((n - 1) / n)
        normalized_weight = covariance / ((1 + n / N) * pooled_var)
        weight = normalized_weight / scale
        residual = [a - normalized_weight * b for a, b in zip(y, pn, strict=True)]
        estimate = st.mean(y) + normalized_weight * (st.mean(un) - st.mean(pn))
        proxy_se = normalized_weight * math.sqrt(pooled_var / N)
        variance = proxy_se * proxy_se + st.pvariance(residual) / n
    baseline = st.pvariance(y) / n
    if not all(math.isfinite(x) for x in (weight, estimate, variance, baseline)):
        raise ValueError("Nonfinite PPI++ output")
    z = -st.NormalDist().inv_cdf((1 - confidence) / 2)

    def interval(mean, var):
        if var <= 0:
            return None
        radius = z * math.sqrt(var)
        return [mean - radius, mean + radius]

    return {"evidence_type": "SIMULATED_ESTIMATE",
            "estimate_basis": "MODEL_ASSISTED_STATISTICAL_ESTIMATE",
            "method": "PPI_PLUS_PLUS_SCALAR_MEAN",
            "weight_selection": "SAME_LABEL_UNCONSTRAINED_PLUGIN",
            "weight": weight, "n_human": n, "n_real_covariate_units": N,
            "human_only_mean": st.mean(y), "raw_prediction_mean": st.mean(u),
            "rectified_mean": estimate, "estimated_variance": variance,
            "human_only_estimated_variance": baseline,
            "confidence": confidence, "interval": interval(estimate, variance),
            "human_only_interval": interval(st.mean(y), baseline),
            "interval_method": "ASYMPTOTIC_NORMAL_SAME_LABEL_PLUGIN",
            "moment_convention": "EMPIRICAL_DIVISOR_M",
            "degenerate_pooled_predictions": degenerate,
            "design_attested_not_verified": True, "grade_promotion": False,
            "limitations": [
                "Independent i.i.d. same-target samples; frozen independent predictor.",
                "Asymptotic inference, not finite-sample unbiasedness or guaranteed gain.",
                "Not valid for finite-population, clustered, weighted or adaptive sampling.",
                "Constant predictions fall back to the human-only estimate."]}


def ppi_interval(request):
    """Asymptotic normal CI, conditional on fixed or independently tuned weight."""
    if request.get("tuning_mode") == "SAME_LABEL_PPI_PLUS_PLUS":
        return ppi_plus_plus_mean(request)
    if "tuning_mode" in request:
        raise ValueError("Unknown PPI tuning mode")
    confidence=number(request.get("confidence",.95))
    if not 0<confidence<1:
        raise ValueError("Confidence must lie in (0,1)")
    result=rectify_mean(request)
    def interval(mean,var):
        if var<=0 or not math.isfinite(var):
            return None
        radius=-st.NormalDist().inv_cdf((1-confidence)/2)*math.sqrt(var)
        return [mean-radius,mean+radius]
    return {**result,"confidence":confidence,
            "interval":interval(result["rectified_mean"],result["estimated_variance"]),
            "human_only_interval":interval(result["human_only_mean"],result["human_only_estimated_variance"]),
            "interval_method":"ASYMPTOTIC_NORMAL_CONDITIONAL_ON_FIXED_WEIGHT",
            "limitations":["Independent i.i.d. same-target samples and finite variances required.",
                           "Small or degenerate samples can give unreliable or unavailable intervals.",
                           "No coverage guarantee for weighted, clustered, finite-population or adaptive designs."]}


def brier_reliability(rows):
    """Binary Brier score and exact forecast-group decomposition.

    Groups use identical stated forecast probabilities; sparse continuous forecasts
    may overstate apparent resolution. This is not a fitted calibrator.
    """
    pairs=paired(rows)
    groups=defaultdict(list)
    for p,y in pairs:
        if not 0<=p<=1 or y not in (0.,1.):
            raise ValueError("Binary labels and probabilities in [0,1] required")
        groups[p].append(y)
    n=len(pairs)
    base=st.mean(y for _,y in pairs)
    bins=[{"probability":p,"n":len(ys),"observed_rate":st.mean(ys)}
          for p,ys in sorted(groups.items())]
    reliability=math.fsum(b["n"]/n*(b["probability"]-b["observed_rate"])**2 for b in bins)
    resolution=math.fsum(b["n"]/n*(b["observed_rate"]-base)**2 for b in bins)
    uncertainty=base*(1-base)
    return {"n":n,"base_rate":base,"brier":st.mean((p-y)**2 for p,y in pairs),
            "reliability":reliability,"resolution":resolution,"uncertainty":uncertainty,
            "groups":bins,"grouping":"EXACT_FORECAST_VALUES",
            "note":"Descriptive on supplied rows; use independent holdout and sufficient group counts."}


def risk_coverage(rows, threshold):
    """Accept increasingly permissive predicted-error thresholds; ties enter together."""
    pairs=paired(rows)
    threshold=number(threshold)
    if not 0<=threshold<=1 or any(not 0<=v<=1 for pair in pairs for v in pair):
        raise ValueError("Errors and decision threshold must be in [0,1]")
    by_score=defaultdict(list)
    for p,y in pairs:
        by_score[p].append(y)
    n=len(pairs)
    count=bad=0
    total=0.
    points=[{"max_predicted_error":None,"coverage":0.,"accepted":0,"risk":None,"mean_actual_error":None}]
    for score,ys in sorted(by_score.items()):
        count+=len(ys)
        bad+=sum(y>=threshold for y in ys)
        total+=math.fsum(ys)
        points.append({"max_predicted_error":score,"coverage":count/n,"accepted":count,
                       "risk":bad/count,"mean_actual_error":total/count})
    return {"n":n,"decision_error_threshold":threshold,"points":points,
            "rule":"accept predicted error <= cutoff; actual error >= threshold is failure"}


def ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i])
    result=[0.]*len(values)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]: j+=1
        for k in order[i:j]: result[k]=(i+1+j)/2
        i=j
    return result


def association_distortion(rows):
    """Matched numeric item profiles; adaptation of Park v4 structural diagnostics."""
    if not isinstance(rows,list) or len(rows)<3:
        raise ValueError("At least three matched profiles required")
    ids=set()
    human=[]
    model=[]
    items=None
    for row in rows:
        key=row["unit_id"]
        h,p=row["human"],row["model"]
        if not isinstance(key,str) or not key or key in ids:
            raise ValueError("Unique unit IDs required")
        ids.add(key)
        if not isinstance(h,dict) or not isinstance(p,dict) or set(h)!=set(p):
            raise ValueError("Matched item dictionaries required")
        if items is None: items=sorted(h)
        if set(h)!=set(items) or len(items)<2:
            raise ValueError("Complete aligned items; missingness must be handled externally")
        human.append([number(h[i]) for i in items])
        model.append([number(p[i]) for i in items])
    hcols=list(zip(*human))
    pcols=list(zip(*model))
    def corr(x,y):
        return st.correlation(ranks(x),ranks(y)) if len(set(x))>1 and len(set(y))>1 else None
    relations=[]
    for i in range(len(items)):
        for j in range(i+1,len(items)):
            h,p=corr(hcols[i],hcols[j]),corr(pcols[i],pcols[j])
            relations.append({"items":[items[i],items[j]],"human_spearman":h,"model_spearman":p,
                              "absolute_gap":abs(h-p) if h is not None and p is not None else None})
    valid=[r for r in relations if r["absolute_gap"] is not None]
    h_strength=st.mean(abs(r["human_spearman"]) for r in valid) if valid else None
    p_strength=st.mean(abs(r["model_spearman"]) for r in valid) if valid else None
    return {"n":len(rows),"relations":relations,"valid_relations":len(valid),
            "undefined_relations":len(relations)-len(valid),
            "mean_absolute_association_gap":st.mean(r["absolute_gap"] for r in valid) if valid else None,
            "absolute_association_strength_ratio":p_strength/h_strength if h_strength else None,
            "human_mean_absolute_association":h_strength,"model_mean_absolute_association":p_strength}


def grouped_error_bootstrap(request):
    """Percentile interval for row-weighted MAE; resample independent groups together."""
    rows=request["rows"]
    design=request["design"]
    if design.get("independent_groups_attested") is not True or not isinstance(design.get("group_definition"),str) or not design["group_definition"].strip():
        raise ValueError("Declare and attest independent sampling groups")
    pairs=paired(rows)
    groups=defaultdict(list)
    for row,(p,y) in zip(rows,pairs,strict=True):
        key=row["group_id"]
        if not isinstance(key,str) or not key: raise ValueError("Explicit group ID required")
        groups[key].append(abs(p-y))
    if len(groups)<2: raise ValueError("At least two independent groups required")
    draws=request["draws"]
    seed=request["seed"]
    confidence=number(request.get("confidence",.95))
    if type(draws) is not int or not 100<=draws<=20000 or type(seed) is not int or not 0<confidence<1:
        raise ValueError("Declare seed, 100–20000 draws and confidence in (0,1)")
    summaries=[(math.fsum(v),len(v)) for _,v in sorted(groups.items())]
    rng=random.Random(seed)
    estimates=[]
    for _ in range(draws):
        sample=rng.choices(summaries,k=len(summaries))
        estimates.append(math.fsum(s for s,_ in sample)/sum(n for _,n in sample))
    estimates.sort()
    def quantile(p):
        i=p*(len(estimates)-1)
        lo=math.floor(i)
        hi=math.ceil(i)
        return estimates[lo]+(i-lo)*(estimates[hi]-estimates[lo])
    tail=(1-confidence)/2
    return {"n_rows":len(rows),"n_groups":len(groups),"row_weighted_mae":st.mean(abs(p-y) for p,y in pairs),
            "interval":[quantile(tail),quantile(1-tail)],"confidence":confidence,
            "draws":draws,"seed":seed,"method":"GROUP_PERCENTILE_BOOTSTRAP",
            "note":"Independence attested, not proven; few groups or nonrepresentative sampling undermine inference."}


def run(request):
    op=request["operation"]
    if op=="ppi_interval": out=ppi_interval(request)
    elif op=="ppi_linear_regression":
        from ppi_linear import ppi_linear_regression
        out=ppi_linear_regression(request)
    elif op=="ppi_logistic_regression":
        from ppi_logistic import ppi_logistic_regression
        out=ppi_logistic_regression(request)
    elif op=="ppi_poisson_regression":
        from ppi_poisson import ppi_poisson_regression
        out=ppi_poisson_regression(request)
    elif op=="ppi_multiclass_regression":
        from ppi_multiclass import ppi_multiclass_regression
        out=ppi_multiclass_regression(request)
    elif op=="ppi_odds_ratio":
        from ppi_odds import ppi_odds_ratio
        out=ppi_odds_ratio(request)
    elif op in ("smallville_memory_tick", "smallville_grid_path"):
        from smallville_state import smallville_grid_path, smallville_memory_tick
        out = {"smallville_memory_tick": smallville_memory_tick,
               "smallville_grid_path": smallville_grid_path}[op](request)
    elif op=="brier_reliability": out=brier_reliability(request["rows"])
    elif op=="risk_coverage": out=risk_coverage(request["rows"],request["threshold"])
    elif op=="association_distortion": out=association_distortion(request["rows"])
    elif op=="grouped_error_bootstrap": out=grouped_error_bootstrap(request)
    else:
        from evaluation_extensions import OPERATIONS as metrics
        from agent_primitives import OPERATIONS as agents
        from calibration_extensions import OPERATIONS as calibration
        ops={**metrics,**agents,**calibration}
        if op not in ops: raise ValueError("Unknown evaluation operation")
        out=ops[op](request)
    return {"operation":op,"validation_status":"NOT_ASSESSED","grade_promotion":False,"result":out}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=run(json.loads(args.input.read_text(encoding="utf-8")))
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__": main()
