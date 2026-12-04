"""Source-inspired evaluation kernels. No empirical grade promotion."""
from __future__ import annotations
import math
import random
import statistics as st
from collections import Counter, defaultdict
from itertools import accumulate
from mathematical_evaluation import number, paired


def ordinal_w1(a,b,low,high):
    if not a or not b or high<=low: raise ValueError("Invalid scale or empty group")
    if any(not low<=x<=high for x in a+b): raise ValueError("Out of range")
    points=sorted(set(a+b))
    ca,cb=Counter(a),Counter(b)
    pa=pb=total=0.
    for x,y in zip(points,points[1:]):
        pa+=ca[x]/len(a); pb+=cb[x]/len(b)
        total+=abs(pa-pb)*(y-x)
    return total


def item_distortion(request):
    """Complete paired item records; explicit numeric scales and item aggregation."""
    rows=request["rows"]
    scales=request["scales"]
    if not scales or len(rows)<2: raise ValueError("Need declared items and paired participants")
    keys=set(scales)
    ids=set()
    by_item={}
    for row in rows:
        key=row["unit_id"]
        if not isinstance(key,str) or not key or key in ids: raise ValueError("Unique participant IDs")
        ids.add(key)
        if set(row["human"])!=keys or set(row["model"])!=keys:
            raise ValueError("Complete aligned items; missingness not silently imputed")
    for item in sorted(keys):
        lo,hi=map(number,scales[item])
        h=[number(r["human"][item]) for r in rows]; p=[number(r["model"][item]) for r in rows]
        w=ordinal_w1(h,p,lo,hi)
        hs,ps=st.stdev(h),st.stdev(p)
        by_item[item]={"glass_delta":(st.mean(p)-st.mean(h))/hs if hs else None,
                       "sd_ratio":ps/hs if hs else None,"wasserstein":w,
                       "normalized_wasserstein":w/(hi-lo),"human_mean":st.mean(h),"model_mean":st.mean(p)}
    ds=[abs(r["glass_delta"]) for r in by_item.values() if r["glass_delta"] is not None]
    rs=[r["sd_ratio"] for r in by_item.values() if r["sd_ratio"] is not None]
    return {"items":by_item,"n":len(rows),"mean_absolute_glass_delta":st.mean(ds) if ds else None,
            "median_sd_ratio":st.median(rs) if rs else None,
            "median_normalized_wasserstein":st.median(r["normalized_wasserstein"] for r in by_item.values()),
            "undefined_standardized_items":len(keys)-len(ds)}


def retest_accuracy(request):
    """Per-person raw and retest-relative accuracy; undefined zero denominators retained."""
    rows=request["rows"]
    seen=set(); raw=[]; retest=[]; ratios=[]
    for r in rows:
        key=r["unit_id"]
        if not isinstance(key,str) or not key or key in seen: raise ValueError("Unique IDs")
        seen.add(key)
        h,p,t=r["human"],r["model"],r["retest"]
        if not isinstance(h,list) or not h or len(h)!=len(p) or len(h)!=len(t):
            raise ValueError("Aligned nonempty item responses required")
        if any(v is None or isinstance(v,(dict,list)) for v in h+p+t):
            raise ValueError("Missing or non-scalar response")
        a=sum(x==y for x,y in zip(h,p))/len(h)
        b=sum(x==y for x,y in zip(h,t))/len(h)
        raw.append(a); retest.append(b)
        if b>0: ratios.append(a/b)
    if not raw: raise ValueError("No participants")
    return {"n":len(raw),"mean_person_raw_accuracy":st.mean(raw),"mean_person_retest":st.mean(retest),
            "mean_person_retest_ratio":st.mean(ratios) if ratios else None,"undefined_ratios":len(raw)-len(ratios),
            "note":"Unclipped ratios; source-specific recoding/clipping must be separately matched."}


def subgroup_error(request):
    """Declared outcome bounds, study-level means and group error disparities."""
    rows=request["rows"]; pairs=paired(rows)
    groups=defaultdict(list); studies=defaultdict(list)
    for r,(p,y) in zip(rows,pairs,strict=True):
        lo,hi=map(number,r["bounds"])
        if hi<=lo or not lo<=p<=hi or not lo<=y<=hi: raise ValueError("Invalid declared response range")
        g,s=r["group_id"],r["study_id"]
        if not all(isinstance(x,str) and x for x in (g,s)): raise ValueError("Group and study required")
        error=abs(p-y)/(hi-lo)
        groups[g].append(error); studies[s].append(error)
    stats={g:{"n":len(v),"normalized_mae":st.mean(v)} for g,v in sorted(groups.items())}
    vals=[r["normalized_mae"] for r in stats.values()]
    return {"groups":stats,"group_max_min_error":max(vals)-min(vals),
            "study_macro_normalized_mae":st.mean(st.mean(v) for v in studies.values()),
            "n_studies":len(studies),"note":"Descriptive subgroup performance, not causal fairness or representative inference."}


def empirical_sampling_baseline(request):
    """Same-size empirical resampling W1 comparator with a fixed seed."""
    vals=[number(x) for x in request["reference"]]; lo,hi=map(number,request["bounds"])
    n,draws,seed=request["sample_size"],request["draws"],request["seed"]
    if type(n) is not int or n<1 or type(draws) is not int or not 1<=draws<=20000 or type(seed) is not int:
        raise ValueError("Declare sample size, bounded draws and seed")
    if not vals or hi<=lo or any(not lo<=v<=hi for v in vals): raise ValueError("Invalid reference")
    rng=random.Random(seed)
    d=[ordinal_w1(vals,rng.choices(vals,k=n),lo,hi) for _ in range(draws)]
    return {"mean_w1":st.mean(d),"normalized_mean_w1":st.mean(d)/(hi-lo),"draws":draws,"seed":seed,
            "note":"Empirical resampling comparator, not an unattainable upper bound."}


def intervention_effect(request):
    """Matched-arm or paired within-unit effects; no causal claim from an attestation."""
    design=request["design"]
    if design not in ("INDEPENDENT_ARMS","PAIRED"):
        raise ValueError("Unsupported design")
    binary=request.get("binary",False)
    if type(binary) is not bool: raise ValueError("binary must be boolean")
    def vals(rows):
        pairs=paired(rows)
        if binary and any(x not in (0.,1.) for pair in pairs for x in pair):
            raise ValueError("Binary outcomes must be 0/1")
        return [y for p,y in pairs],[p for p,y in pairs]
    control,treat=request["control"],request["treatment"]
    hc,pc=vals(control); ht,pt=vals(treat)
    cids=[r["unit_id"] for r in control]; tids=[r["unit_id"] for r in treat]
    if design=="PAIRED" and cids!=tids: raise ValueError("Paired rows must share ordered IDs")
    if design=="INDEPENDENT_ARMS" and set(cids)&set(tids): raise ValueError("Arms overlap")
    def effect(c,t):
        raw=st.mean(t)-st.mean(c)
        if binary: return raw,2*(math.asin(math.sqrt(st.mean(t)))-math.asin(math.sqrt(st.mean(c))))
        if design=="PAIRED":
            sd=st.stdev([a-b for a,b in zip(t,c)])
        else:
            sd=math.sqrt(((len(c)-1)*st.variance(c)+(len(t)-1)*st.variance(t))/(len(c)+len(t)-2))
        return raw,raw/sd if sd else None
    h,hs=effect(hc,ht); p,ps=effect(pc,pt)
    return {"human_raw_effect":h,"model_raw_effect":p,"raw_effect_gap":p-h,
            "human_standardized_effect":hs,"model_standardized_effect":ps,
            "standardized_effect_ratio":ps/hs if hs not in (None,0) and ps is not None else None,
            "note":"Descriptive effects under declared design; causal identification and near-zero ratio stability require review."}


def park_v4_joint_dependence(human, model):
    """Smoothed 200-step IPF on joint support, following Park v4's public code."""
    left = sorted({a for a, _ in human})
    right = sorted({b for _, b in human})
    if len(left) * len(right) > 10_000:
        raise ValueError("Joint dependence comparison exceeds 10,000 cells")
    n_human = human.total()
    n_model = sum(model[a,b] for a in left for b in right)
    if n_model < 30:
        return {"dependence_tvd": None, "model_pairs_on_human_support": n_model,
                "issue": "FEWER_THAN_30_MODEL_PAIRS_ON_HUMAN_SUPPORT"}
    h = [[human[a,b] / n_human for b in right] for a in left]
    adjusted = [[model[a,b] / n_model + 1e-9 for b in right] for a in left]
    r = [math.fsum(row) for row in h]
    c = [math.fsum(col) for col in zip(*h)]
    for _ in range(200):
        for i, row in enumerate(adjusted):
            scale = r[i] / math.fsum(row)
            adjusted[i] = [value * scale for value in row]
        scales = [target / math.fsum(col) for target, col in zip(c, zip(*adjusted), strict=True)]
        adjusted = [[value * scale for value, scale in zip(row, scales, strict=True)]
                    for row in adjusted]
    error = max(abs(target - math.fsum(margin))
                for target, margin in zip(r + c, adjusted + list(zip(*adjusted)), strict=True))
    converged = error <= 1e-8
    tvd = 0.5 * math.fsum(abs(fit - observed)
                          for fit_row, h_row in zip(adjusted, h, strict=True)
                          for fit, observed in zip(fit_row, h_row, strict=True))
    return {"dependence_tvd": tvd if converged else None,
            "model_pairs_on_human_support": n_model, "human_pairs": n_human,
            "model_pairs_excluded": model.total() - n_model, "iterations": 200,
            "pseudocount_pmf": 1e-9, "max_margin_error": error,
            "issue": None if converged else "MARGIN_TOLERANCE_NOT_MET"}


def joint_distortion(request):
    """Compare two-item joint PMFs versus matching marginals."""
    mode = request.get("dependence_mode")
    if mode not in (None, "PARK_V4_IPF_SMOOTHED_200"):
        raise ValueError("Unknown joint dependence convention")
    rows=request["rows"]; ids=set(); h=Counter(); p=Counter()
    for r in rows:
        key=r["unit_id"]
        if not isinstance(key,str) or not key or key in ids: raise ValueError("Unique unit IDs")
        ids.add(key)
        a,b=r["human"],r["model"]
        if len(a)!=2 or len(b)!=2 or any(not isinstance(x,str) or not x for x in a+b):
            raise ValueError("Two declared categorical items")
        h[tuple(a)]+=1; p[tuple(b)]+=1
    n=len(ids)
    if not n: raise ValueError("No records")
    joint=sum(abs(h[k]-p[k]) for k in h.keys()|p.keys())/(2*n)
    margins=[]
    for i in (0,1):
        a,b=Counter(),Counter()
        for k,v in h.items(): a[k[i]]+=v
        for k,v in p.items(): b[k[i]]+=v
        margins.append(sum(abs(a[k]-b[k]) for k in a.keys()|b.keys())/(2*n))
    output = {"n":n,"joint_tvd":joint,"marginal_tvd":margins}
    if mode:
        output["dependence"] = {"method": mode, **park_v4_joint_dependence(h, p)}
    return output


def measurement_artifacts(request):
    """Repeated model draws compared with human between-person spread and heaping."""
    rows=request["rows"]; ids=set(); hs=[]; within=[]; all_draws=[]
    step=number(request["heaping_step"])
    if step<=0: raise ValueError("Positive heaping step")
    for r in rows:
        key=r["unit_id"]
        if not isinstance(key,str) or not key or key in ids: raise ValueError("Unique IDs")
        ids.add(key); hs.append(number(r["human"]))
        draws=[number(x) for x in r["draws"]]
        if len(draws)<2: raise ValueError("At least two model draws per profile")
        all_draws.extend(draws); within.append(st.variance(draws))
    if len(hs)<2: raise ValueError("Need two profiles")
    def heap(x): return sum(math.isclose(v/step,round(v/step),rel_tol=0,abs_tol=1e-8) for v in x)/len(x)
    return {"human_between_variance":st.variance(hs),"mean_model_within_variance":st.mean(within),
            "human_heaping_rate":heap(hs),"draw_heaping_rate":heap(all_draws),
            "note":"Draw variation is not posterior uncertainty or prediction error."}


def ppi_allocation(request):
    """Planning variance for fixed lambda, independent i.i.d. samples, pilot moments."""
    vp,vr,lam=map(number,(request["prediction_variance"],request["residual_variance"],request["weight"]))
    ch,cu,budget=map(number,(request["human_cost"],request["unlabeled_cost"],request["budget"]))
    if min(vp,vr)<0 or not 0<=lam<=1 or min(ch,cu,budget)<=0 or budget/ch>100000:
        raise ValueError("Invalid or unbounded allocation inputs")
    best=None
    for nh in range(2,math.floor(budget/ch)+1):
        nu=math.floor((budget-nh*ch)/cu)
        if nu<2: continue
        variance=lam**2*vp/nu+vr/nh
        candidate=(variance,-nh,nu)
        if best is None or candidate<best: best=candidate
    if best is None: raise ValueError("Budget cannot support two samples")
    return {"n_human":-best[1],"n_unlabeled":best[2],"planned_variance":best[0],
            "note":"Conditional planning calculation using supplied pilot moments and fixed weight; not achieved precision."}


def socsci210_evaluate(request):
    """SocSci210 v1 §3.2: response accuracy and cell/study macro W1.

    Ground-truth cell range is the paper's stated normalization. Equal-size
    paired empirical distributions have W1 equal to mean sorted-pair distance.
    Constant cells are rejected explicitly because the source formula is undefined.
    """
    design = request["design"]
    if design.get("holdout_predictions_attested") is not True:
        raise ValueError("Held-out predictions must be attested")
    for field in ("dataset_revision", "model_revision", "split_id", "provenance"):
        if not isinstance(design.get(field), str) or not design[field].strip():
            raise ValueError("Missing design metadata: " + field)
    rows = request["rows"]
    values = paired(rows)
    cells = defaultdict(list)
    for row, (p, y) in zip(rows, values, strict=True):
        key = tuple(row[name] for name in ("study_id", "condition_id", "outcome_id"))
        if any(not isinstance(v, str) or not v.strip() for v in key):
            raise ValueError("Explicit study, condition and outcome IDs required")
        cells[key].append((p, y))
    study_errors = defaultdict(list)
    study_w1 = defaultdict(list)
    cell_results = []
    for (study, condition, outcome), pairs in sorted(cells.items()):
        predictions, human = map(list, zip(*pairs))
        lo, hi = min(human), max(human)
        width = hi - lo
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Undefined ground-truth range for cell " + repr((study, condition, outcome)))
        errors = [abs(p - y) / width for p, y in pairs]
        w1 = st.mean(abs(p - y) / width for p, y in
                     zip(sorted(predictions), sorted(human), strict=True))
        if not all(math.isfinite(x) for x in (*errors, w1)):
            raise ValueError("Nonfinite normalized distance")
        study_errors[study].extend(errors)
        study_w1[study].append(w1)
        cell_results.append({"study_id": study, "condition_id": condition,
                             "outcome_id": outcome, "n": len(pairs),
                             "human_min": lo, "human_max": hi,
                             "normalized_mae": st.mean(errors), "normalized_w1": w1,
                             "predictions_outside_observed_range":
                                 sum(not lo <= p <= hi for p in predictions)})
    studies = [{"study_id": s, "n_responses": len(study_errors[s]),
                "n_cells": len(study_w1[s]), "individual_accuracy": 1 - st.mean(study_errors[s]),
                "distribution_distance": st.mean(study_w1[s])} for s in sorted(study_errors)]
    return {"method": "SOCSCI210_V1_SECTION_3_2_METRICS",
            "individual_accuracy": st.mean(s["individual_accuracy"] for s in studies),
            "distribution_distance": st.mean(s["distribution_distance"] for s in studies),
            "n_studies": len(studies), "n_cells": len(cell_results), "n_responses": len(rows),
            "studies": studies, "cells": cell_results, "design_attested_not_verified": True,
            "note": "No clipping; predictions beyond observed extrema flagged. Constant cells rejected. "
                    "Source splits and model training are not verified by this operation."}


def socsci210_reference_baselines(request):
    """SocSci210 proceedings §5.2: empirical bootstrap and continuous uniform."""
    seed = request["seed"]
    if type(seed) is not int:
        raise ValueError("Declare an integer bootstrap seed")
    cells = request["cells"]
    if (not isinstance(cells, list) or not cells
            or sum(len(row["responses"]) for row in cells) > 1_000_000):
        raise ValueError("Provide nonempty cells with at most 1,000,000 total responses")
    seen = set()
    grouped = defaultdict(list)
    for row in cells:
        key = tuple(row[name] for name in ("study_id", "condition_id", "outcome_id"))
        if any(not isinstance(v, str) or not v.strip() for v in key) or key in seen:
            raise ValueError("Explicit unique study, condition and outcome IDs required")
        seen.add(key)
        human = row["responses"]
        if not isinstance(human, list) or len(human) < 2:
            raise ValueError("Each cell needs at least two observed responses")
        grouped[key[0]].append((key, [number(x) for x in human]))

    def cell_scores(key, human, rng):
        n = len(human)
        low, high = min(human), max(human)
        width = high - low
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Undefined ground-truth range for cell " + repr(key))
        frequencies = Counter((value - low) / width for value in human)
        values, counts = zip(*sorted(frequencies.items()), strict=True)
        cumulative = list(accumulate(counts))
        widths = [b - a for a,b in zip(values, values[1:])]
        bootstrap = []
        for _ in range(100):
            draws = Counter(rng.choices(values, cum_weights=cumulative, k=n))
            running = list(accumulate(draws[value] for value in values))
            bootstrap.append(math.fsum(abs(a - b) / n * gap for a,b,gap in
                                       zip(cumulative, running, widths)))
        uniform_w1 = 0.
        start = 0
        for value, stop in zip(values, cumulative, strict=True):
            # Integrate absolute quantile difference over [start/n, stop/n].
            a, b = start / n - value, stop / n - value
            uniform_w1 += (b * abs(b) - a * abs(a)) / 2
            start = stop
        uniform_mae = math.fsum(c * (v*v + (1-v)**2) / 2
                               for v,c in zip(values, counts, strict=True)) / n
        return {"condition_id": key[1], "outcome_id": key[2], "n": n,
                "uniform_w1": uniform_w1, "uniform_expected_mae": uniform_mae,
                "empirical_bootstrap_mean_w1": st.mean(bootstrap)}

    rng = random.Random(seed)
    studies = []
    for study, items in sorted(grouped.items()):
        outcomes = [cell_scores(key, human, rng) for key, human in sorted(items)]
        n = sum(row["n"] for row in outcomes)
        accuracy = 1 - math.fsum(r["n"] * r["uniform_expected_mae"] for r in outcomes) / n
        studies.append({"study_id": study, "n_responses": n, "cells": outcomes,
                        "uniform_individual_accuracy": accuracy,
                        "uniform_distribution_distance": st.mean(r["uniform_w1"] for r in outcomes),
                        "empirical_bootstrap_distance": st.mean(r["empirical_bootstrap_mean_w1"]
                                                                for r in outcomes)})
    return {"method": "SOCSCI210_PROCEEDINGS_SECTION_5_2_REFERENCE_COMPARATORS",
            "draws_per_cell": 100, "seed": seed, "studies": studies,
            **{field: st.mean(study[field] for study in studies)
               for field in ("uniform_individual_accuracy", "uniform_distribution_distance",
                             "empirical_bootstrap_distance")},
            "note": "Continuous uniform expectations and seeded within-cell bootstrap. "
                    "These are reference comparators; original parsing and model replay are separate."}


from socsci210_subgroup import socsci210_subgroup_parity
from bisbee_diagnostics import rationale_diagnostics, bradley_terry, transfer_f1
from socsci210_training import socsci210_training_objectives, socsci210_demographic_pairs

OPERATIONS={"socsci210_training_objectives":socsci210_training_objectives,"socsci210_demographic_pairs":socsci210_demographic_pairs,
            "rationale_diagnostics":rationale_diagnostics,"bradley_terry":bradley_terry,"transfer_f1":transfer_f1,
            "socsci210_subgroup_parity":socsci210_subgroup_parity,
            "socsci210_reference_baselines":socsci210_reference_baselines,
            "socsci210_evaluate":socsci210_evaluate,"item_distortion":item_distortion,"retest_accuracy":retest_accuracy,"subgroup_error":subgroup_error,
            "empirical_sampling_baseline":empirical_sampling_baseline,"intervention_effect":intervention_effect,
            "joint_distortion":joint_distortion,"measurement_artifacts":measurement_artifacts,"ppi_allocation":ppi_allocation}
