"""Finite-frame unequal inclusion probabilities with frozen auxiliary predictions.

Independent Bernoulli sampling of clusters; singleton clusters give Poisson
unit sampling. Design unbiased point and variance estimators, not iid PPI.
"""
import math
from collections import defaultdict


def bernoulli_cluster_frame_design(request):
    design=request.get("design",{})
    for k in ("complete_frame_attested","independent_cluster_bernoulli_attested","probabilities_frozen_before_sampling",
              "predictions_frozen_before_sampling","weight_frozen_before_sampling","all_selected_cluster_labels_observed_attested"):
        if design.get(k) is not True: raise ValueError("Missing design attestation: "+k)
    def number(x):
        try:
            if type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e100:
                raise ValueError("Finite bounded numbers required")
        except OverflowError as e: raise ValueError("Finite bounded numbers required") from e
        return float(x)
    def name(x): return isinstance(x,str) and bool(x.strip())
    w=number(request.get("weight"))
    if not 0<=w<=1: raise ValueError("Fixed weight must be in [0,1]")
    rows=request.get("frame")
    if not isinstance(rows,list) or not 1<=len(rows)<=1000000: raise ValueError("Bounded nonempty frame required")
    pred={}; membership={}; clusters=defaultdict(list)
    for row in rows:
        unit=row.get("unit_id"); group=row.get("cluster_id")
        if not name(unit) or unit in pred or not name(group): raise ValueError("Unique units and explicit cluster IDs")
        pred[unit]=number(row.get("prediction")); membership[unit]=group; clusters[group].append(unit)
    probabilities=request.get("cluster_inclusion_probabilities")
    if not isinstance(probabilities,dict) or set(probabilities)!=set(clusters): raise ValueError("Declare probability for every cluster")
    p={k:number(v) for k,v in probabilities.items()}
    if any(not 1e-8<=v<=1 for v in p.values()): raise ValueError("Positive bounded inclusion probabilities required")
    selected=request.get("selected_clusters")
    if not isinstance(selected,list) or any(not name(k) or k not in clusters for k in selected) or len(set(selected))!=len(selected):
        raise ValueError("Declare unique selected clusters")
    if any(v==1 and k not in selected for k,v in p.items()):
        raise ValueError("Certainty clusters must be observed")
    labels=request.get("labels")
    if not isinstance(labels,list): raise ValueError("Explicit label list required, including empty realization")
    observed={}
    for row in labels:
        key=row.get("unit_id")
        if not isinstance(key,str) or key in observed or key not in pred: raise ValueError("Unique observed frame IDs")
        observed[key]=number(row.get("human_outcome"))
    if set(observed)!={i for k in selected for i in clusters[k]}:
        raise ValueError("All and only selected cluster labels required")
    n=len(rows)
    def calc(weight):
        baseline=weight*math.fsum(pred.values())/n
        correction=[]; variance=[]
        for k in sorted(selected):
            residual=math.fsum(observed[i]-weight*pred[i] for i in clusters[k])/n
            correction.append(residual/p[k])
            variance.append((1-p[k])*(residual/p[k])**2)
        return baseline+math.fsum(correction),math.fsum(variance)
    point,var=calc(w); human,hvar=calc(0)
    if not all(math.isfinite(x) for x in (point,var,human,hvar)): raise ValueError("Nonfinite estimate")
    return {"method":"FIXED_WEIGHT_INDEPENDENT_BERNOULLI_CLUSTER_DIFFERENCE",
            "frame_n":n,"cluster_n":len(clusters),"selected_cluster_n":len(selected),"label_n":len(observed),
            "expected_label_n":math.fsum(p[k]*len(v) for k,v in clusters.items()),
            "weight":w,"estimate":point,"estimated_design_variance":var,"estimated_design_se":math.sqrt(var),
            "human_only_estimate":human,"human_only_estimated_design_variance":hvar,
            "status":"EMPTY_SAMPLE_REALIZATION" if not observed else "OBSERVED_SAMPLE",
            "interval":None,"design_attested_not_verified":True,
            "note":"Known finite frame. Independent Bernoulli cluster inclusion with frozen weight/predictions; all selected cluster labels required. Empty draws retained, zero estimated variance is not proof of certainty. No CI, adaptive stopping or correlated inclusion claim."}
