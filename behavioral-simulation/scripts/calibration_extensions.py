"""Held-out calibration, structural distortion and fixed-frame estimator replay."""
from __future__ import annotations
import bisect
import math
import random
import statistics as st
from collections import defaultdict
from mathematical_evaluation import number, brier_reliability, risk_coverage, ranks


def isotonic_error_calibration(request):
    """Fit monotone failure probabilities on calibration groups; evaluate disjoint groups."""
    design=request["design"]
    if any(design.get(k) is not True for k in ("independent_groups_attested","frozen_scores_attested","real_outcomes_attested")):
        raise ValueError("Frozen scores, independent groups and actual outcomes required")
    threshold=number(request["failure_threshold"])
    if not 0<=threshold<=1: raise ValueError("Failure threshold must lie in [0,1]")
    ids=set()
    def parse(rows):
        if not isinstance(rows,list) or len(rows)<2: raise ValueError("Need at least two rows per split")
        groups=set(); out=[]
        for r in rows:
            key,group=r["unit_id"],r["group_id"]
            if not isinstance(key,str) or not key or key in ids or not isinstance(group,str) or not group:
                raise ValueError("Unique row IDs and explicit groups required")
            ids.add(key); groups.add(group)
            score,error=number(r["score"]),number(r["actual_error"])
            if not 0<=score<=1 or not 0<=error<=1: raise ValueError("Scores/errors must lie in [0,1]")
            out.append((key,score,int(error>=threshold),error))
        if len(groups)<2: raise ValueError("Need multiple independent groups per split")
        return out,groups
    cal,cg=parse(request["calibration"]); test,tg=parse(request["test"])
    if cg&tg: raise ValueError("Calibration/test groups overlap")
    if len({x[2] for x in cal})<2: raise ValueError("Calibration must contain successes and failures")
    grouped=defaultdict(list)
    for _,score,y,_ in cal: grouped[score].append(y)
    # Pool adjacent violators with equal row weights and exact-score ties.
    blocks=[]
    for score,ys in sorted(grouped.items()):
        blocks.append([score,score,sum(ys),len(ys)])
        while len(blocks)>1 and blocks[-2][2]/blocks[-2][3]>blocks[-1][2]/blocks[-1][3]:
            a,b=blocks[-2:]; blocks[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
    upper=[b[1] for b in blocks]
    base=st.mean(x[2] for x in cal)
    out=[]; raw=[]; constant=[]; risks=[]; unsupported=0
    for key,s,y,error in test:
        if s<min(grouped) or s>max(grouped): unsupported+=1
        idx=min(bisect.bisect_left(upper,s),len(blocks)-1)
        p=blocks[idx][2]/blocks[idx][3]
        out.append({"unit_id":key,"prediction":p,"human_outcome":y})
        raw.append({"unit_id":key,"prediction":s,"human_outcome":y})
        constant.append({"unit_id":key,"prediction":base,"human_outcome":y})
        risks.append({"unit_id":key,"prediction":p,"human_outcome":error})
    return {"calibration_rows":len(cal),"test_rows":len(test),"calibration_groups":len(cg),"test_groups":len(tg),
            "blocks":[{"lower":b[0],"upper":b[1],"failure_probability":b[2]/b[3],"n":b[3]} for b in blocks],
            "heldout_calibrated":brier_reliability(out),"heldout_raw":brier_reliability(raw),
            "heldout_constant":brier_reliability(constant),"risk_coverage":risk_coverage(risks,threshold),
            "test_outside_calibration_range":unsupported,
            "note":"Stepwise monotone adaptation with endpoint extension, not Simile proprietary model. No automatic grade promotion."}


def top_eigen_share(matrix,shrink):
    """Symmetric Jacobi eigensolver on a declared shrinkage correlation matrix."""
    n=len(matrix)
    a=[[((1-shrink)*matrix[i][j]+(shrink if i==j else 0)) for j in range(n)] for i in range(n)]
    for _ in range(100*n*n):
        p,q=max(((i,j) for i in range(n) for j in range(i+1,n)),key=lambda ij:abs(a[ij[0]][ij[1]]))
        if abs(a[p][q])<1e-10: break
        theta=.5*math.atan2(2*a[p][q],a[q][q]-a[p][p])
        c,s=math.cos(theta),math.sin(theta)
        app,aqq,apq=a[p][p],a[q][q],a[p][q]
        for k in range(n):
            if k in (p,q): continue
            x,y=a[k][p],a[k][q]
            a[k][p]=a[p][k]=c*x-s*y
            a[k][q]=a[q][k]=s*x+c*y
        a[p][p]=c*c*app-2*c*s*apq+s*s*aqq
        a[q][q]=s*s*app+2*c*s*apq+c*c*aqq
        a[p][q]=a[q][p]=0.
    else: raise ValueError("Eigenvalue iteration did not converge")
    return max(a[i][i] for i in range(n))/n


def dimensional_distortion(request):
    """Complete matched profiles, common variable items, explicit ridge shrinkage."""
    rows=request["rows"]; shrink=number(request["shrinkage"])
    if not 0<=shrink<=1 or len(rows)<3: raise ValueError("Invalid shrinkage or small sample")
    keys=sorted(rows[0]["human"])
    if not 2<=len(keys)<=40: raise ValueError("2–40 declared items")
    ids=set(); human=[]; model=[]; ideology=[]
    for r in rows:
        key=r["unit_id"]
        if not isinstance(key,str) or not key or key in ids: raise ValueError("Unique IDs")
        ids.add(key)
        if set(r["human"])!=set(keys) or set(r["model"])!=set(keys):
            raise ValueError("Aligned complete items required")
        human.append([number(r["human"][k]) for k in keys])
        model.append([number(r["model"][k]) for k in keys])
        if "covariate" in r: ideology.append(number(r["covariate"]))
    if ideology and len(ideology)!=len(rows): raise ValueError("Partial covariate not supported")
    hc=list(zip(*human)); pc=list(zip(*model))
    included=[i for i in range(len(keys)) if len(set(hc[i]))>1 and len(set(pc[i]))>1]
    if len(included)<2: raise ValueError("Need two nonconstant items in both sources")
    def matrix(cols):
        return [[st.correlation(ranks(cols[i]),ranks(cols[j])) for j in included] for i in included]
    h,p=top_eigen_share(matrix(hc),shrink),top_eigen_share(matrix(pc),shrink)
    def covar(cols):
        if not ideology or len(set(ideology))<2: return None
        return st.mean(abs(st.correlation(cols[i],ideology)) for i in included)
    return {"items":[keys[i] for i in included],"excluded_constant_items":[k for i,k in enumerate(keys) if i not in included],
            "shrinkage":shrink,"human_first_eigen_share":h,"model_first_eigen_share":p,
            "share_difference":p-h,"human_mean_absolute_covariate_pearson":covar(hc),
            "model_mean_absolute_covariate_pearson":covar(pc),
            "note":"Declared Spearman matrix with identity shrinkage; adaptation, not Park source-specific regularization."}


def coefficient_distortion(request):
    """Matched numeric outcomes with common design; OLS via modified Gram–Schmidt."""
    rows=request["rows"]; features=request["features"]
    if not isinstance(features,list) or not features or len(set(features))!=len(features) or len(features)>20:
        raise ValueError("Declare 1–20 unique numeric predictors")
    ids=set(); x=[]; h=[]; p=[]
    for r in rows:
        key=r["unit_id"]
        if not isinstance(key,str) or not key or key in ids or set(r["features"])!=set(features):
            raise ValueError("Unique IDs and same feature columns")
        ids.add(key); x.append([number(r["features"][k]) for k in features])
        h.append(number(r["human_outcome"])); p.append(number(r["prediction"]))
    if len(rows)<=len(features)+1: raise ValueError("Insufficient degrees of freedom")
    cols=list(zip(*x)); means=[st.mean(c) for c in cols]; sds=[st.stdev(c) for c in cols]
    if any(sd==0 for sd in sds): raise ValueError("Constant predictor")
    v=[[1.]*len(rows)]+[[(z-m)/sd for z in col] for col,m,sd in zip(cols,means,sds)]
    k=len(v); q=[]; r=[[0.]*k for _ in range(k)]
    for j,col in enumerate(v):
        a=list(col)
        for i,b in enumerate(q):
            r[i][j]=math.fsum(u*w for u,w in zip(a,b))
            a=[u-r[i][j]*w for u,w in zip(a,b)]
        norm=math.hypot(*a)
        if norm<1e-8: raise ValueError("Rank-deficient/ill-conditioned design")
        r[j][j]=norm; q.append([u/norm for u in a])
    def fit(y):
        rhs=[math.fsum(a*b for a,b in zip(col,y)) for col in q]
        beta=[0.]*k
        for i in reversed(range(k)):
            beta[i]=(rhs[i]-math.fsum(r[i][j]*beta[j] for j in range(i+1,k)))/r[i][i]
        raw=[b/s for b,s in zip(beta[1:],sds)]
        return [beta[0]-sum(b*m for b,m in zip(raw,means))]+raw
    bh,bp=fit(h),fit(p)
    return {"n":len(rows),"coefficients":[{"feature":key,"human":a,"model":b,"difference":b-a,
               "opposite_sign":a*b<0} for key,a,b in zip(["INTERCEPT",*features],bh,bp)],
            "note":"Common complete-case linear design; descriptive coefficients, not causal inference or original Bisbee regression replication."}


def fixed_frame_replay(request):
    """Finite known-outcome benchmark; no i.i.d. CI reused for sampling without replacement."""
    rows=request["rows"]; seen=set(); pred=[]; human=[]
    for r in rows:
        k=r["unit_id"]
        if not isinstance(k,str) or not k or k in seen: raise ValueError("Unique known frame IDs")
        seen.add(k); pred.append(number(r["prediction"])); human.append(number(r["human_outcome"]))
    draws,seed=request["draws"],request["seed"]; weight=number(request["weight"])
    if type(draws) is not int or not 1<=draws<=20000 or type(seed) is not int or not 0<=weight<=1:
        raise ValueError("Bounded draws, seed and fixed weight required")
    n=len(rows); truth=st.mean(human); full_pred=st.mean(pred); rng=random.Random(seed)
    results=[]
    for labels in request["label_counts"]:
        if type(labels) is not int or not 1<=labels<n: raise ValueError("Label count must be 1..n-1")
        hs=[]; ps=[]
        for _ in range(draws):
            sample=rng.sample(range(n),labels)
            hm=st.mean(human[i] for i in sample)
            pm=weight*full_pred+st.mean(human[i]-weight*pred[i] for i in sample)
            hs.append(hm-truth); ps.append(pm-truth)
        def error(e): return {"bias":st.mean(e),"rmse":math.sqrt(st.mean(v*v for v in e))}
        results.append({"label_count":labels,"human_only":error(hs),"rectified":error(ps)})
    return {"frame_n":n,"frame_mean":truth,"raw_prediction_mean":full_pred,"curves":results,
            "weight":weight,"draws":draws,"seed":seed,
            "note":"Retrospective fixed frame benchmark with frozen predictor and common random splits. No population CI."}


def fixed_frame_design(request):
    """Fixed-weight difference estimator, simple random sampling without replacement."""
    design=request["design"]
    for field in ("complete_frame_attested","srs_without_replacement_attested",
                  "weight_frozen_before_sampling","predictions_frozen_before_sampling"):
        if design.get(field) is not True:
            raise ValueError("Missing design attestation: "+field)
    rows=request["frame"]
    if not isinstance(rows,list) or not rows:
        raise ValueError("Nonempty fixed frame required")
    predictions={}
    for row in rows:
        key=row["unit_id"]
        if not isinstance(key,str) or not key or key in predictions:
            raise ValueError("Unique frame unit IDs required")
        predictions[key]=number(row["prediction"])
    labels=request["labels"]
    if not isinstance(labels,list) or not labels:
        raise ValueError("Nonempty labeled sample required")
    w=number(request["weight"])
    if not 0<=w<=1: raise ValueError("Fixed weight must be in [0,1]")
    seen=set(); residuals=[]; outcomes=[]
    for row in labels:
        key=row["unit_id"]
        if not isinstance(key,str) or key not in predictions or key in seen:
            raise ValueError("Labels must be unique members of the fixed frame")
        seen.add(key); y=number(row["human_outcome"])
        outcomes.append(y); residuals.append(y-w*predictions[key])
    n,N=len(labels),len(rows)
    if n<2 and n<N: raise ValueError("At least two labels required to estimate variance")
    fpc=1-n/N
    estimate=st.mean(outcomes) if n==N else w*st.mean(predictions.values())+st.mean(residuals)
    variance=fpc*st.variance(residuals)/n if n<N else 0.
    human_variance=fpc*st.variance(outcomes)/n if n<N else 0.
    return {"frame_n":N,"label_n":n,"weight":w,"finite_population_correction":fpc,
            "estimate":estimate,"estimated_design_variance":variance,
            "estimated_design_se":math.sqrt(variance),
            "human_only_estimate":st.mean(outcomes),
            "human_only_estimated_design_variance":human_variance,
            "method":"FIXED_WEIGHT_SRSWOR_DIFFERENCE_ESTIMATOR",
            "census":n==N,"interval":None,
            "note":"Design-unbiased point and variance estimators under attested fixed-frame SRS. "
                   "No confidence interval or coverage claim. Zero sample residual variance need not mean zero uncertainty. "
                   "No adaptive weight, clustered, stratified, or unequal-probability inference."}


def stratified_frame_design(request):
    """Fixed-weight difference estimator, independent SRSWOR in frozen strata."""
    design = request["design"]
    for field in ("complete_frame_attested", "strata_frozen_before_sampling",
                  "sample_sizes_frozen_before_sampling",
                  "independent_stratum_srswor_attested",
                  "weight_frozen_before_sampling", "predictions_frozen_before_sampling"):
        if design.get(field) is not True:
            raise ValueError("Missing design attestation: " + field)
    rows, labels = request["frame"], request["labels"]
    if not isinstance(rows, list) or not rows or not isinstance(labels, list) or not labels:
        raise ValueError("Nonempty frame and labels required")
    frames, samples, membership = defaultdict(list), defaultdict(list), {}
    for row in rows:
        key, h = row["unit_id"], row["stratum_id"]
        if not isinstance(key, str) or not key or key in membership:
            raise ValueError("Unique frame unit IDs required")
        if not isinstance(h, str) or not h.strip():
            raise ValueError("Explicit nonempty stratum ID required")
        membership[key] = h
        frames[h].append(row)
    declared = request["sample_sizes"]
    if not isinstance(declared, dict) or set(declared) != set(frames):
        raise ValueError("Declare fixed sample size for every stratum")
    seen = set()
    for row in labels:
        key = row["unit_id"]
        if not isinstance(key, str) or key not in membership or key in seen:
            raise ValueError("Labels must be unique members of the fixed frame")
        seen.add(key)
        h = membership[key]
        if "stratum_id" in row and row["stratum_id"] != h:
            raise ValueError("Label stratum disagrees with frozen frame")
        samples[h].append(row)
    strata = []
    N = len(rows)
    for h in sorted(frames):
        nh, Nh = declared[h], len(frames[h])
        if type(nh) is not int or not 1 <= nh <= Nh or nh != len(samples[h]):
            raise ValueError("Declared stratum sample size must match labels")
        local = fixed_frame_design({
            "design": dict.fromkeys(("complete_frame_attested",
                "srs_without_replacement_attested", "weight_frozen_before_sampling",
                "predictions_frozen_before_sampling"), True),
            "frame": frames[h], "labels": samples[h], "weight": request["weight"]})
        fraction = Nh / N
        strata.append({"stratum_id": h, "population_fraction": fraction, **local})
    estimate = math.fsum(s["population_fraction"] * s["estimate"] for s in strata)
    variance = math.fsum(s["population_fraction"] ** 2 * s["estimated_design_variance"]
                        for s in strata)
    baseline = math.fsum(s["population_fraction"] * s["human_only_estimate"] for s in strata)
    baseline_variance = math.fsum(s["population_fraction"] ** 2
                                 * s["human_only_estimated_design_variance"] for s in strata)
    if len(labels) == N:
        estimate = baseline = st.mean(number(row["human_outcome"]) for row in labels)
    if not all(math.isfinite(x) for x in (estimate, variance, baseline, baseline_variance)):
        raise ValueError("Nonfinite stratified design estimate")
    return {"method": "FIXED_WEIGHT_STRATIFIED_SRSWOR_DIFFERENCE_ESTIMATOR",
            "frame_n": N, "label_n": len(labels), "weight": request["weight"],
            "estimate": estimate, "estimated_design_variance": variance,
            "estimated_design_se": math.sqrt(variance),
            "human_only_estimate": baseline,
            "human_only_estimated_design_variance": baseline_variance,
            "strata": strata, "census": len(labels) == N, "interval": None,
            "design_attested_not_verified": True,
            "note": "Population-size-weighted independent stratum estimators. "
                    "No cluster, adaptive, or within-stratum unequal-probability inference. "
                    "No confidence interval or empirical validity claim."}


from probability_design import bernoulli_cluster_frame_design

OPERATIONS={"bernoulli_cluster_frame_design":bernoulli_cluster_frame_design,"stratified_frame_design":stratified_frame_design,"isotonic_error_calibration":isotonic_error_calibration,"dimensional_distortion":dimensional_distortion,
            "coefficient_distortion":coefficient_distortion,"fixed_frame_replay":fixed_frame_replay,"fixed_frame_design":fixed_frame_design}
