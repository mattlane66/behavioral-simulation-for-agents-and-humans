"""Common-support subgroup fidelity audit; SocSci210 §5.6, explicit adaptations.

Both models must predict the same observed units. Equal study weights, then
equal condition/outcome cell weights. Common pooled human range, not a
subgroup-specific range. Descriptive only, not a fairness certification.
"""
import math
from collections import defaultdict, Counter
from statistics import mean


def socsci210_subgroup_parity(request):
    design=request.get("design",{})
    for k in ("holdout_predictions_attested","common_units_attested","group_definitions_frozen"):
        if design.get(k) is not True:
            raise ValueError("Missing design attestation: "+k)
    def name(x): return isinstance(x,str) and bool(x.strip())
    for k in ("dataset_revision","baseline_model_revision","candidate_model_revision","split_id","provenance","attribute"):
        if not name(design.get(k)): raise ValueError("Missing design metadata: "+k)
    if design["baseline_model_revision"]==design["candidate_model_revision"]:
        raise ValueError("Declare distinct model revisions")
    groups=request.get("groups")
    if not isinstance(groups,list) or not 2<=len(groups)<=100 or not all(name(x) for x in groups) or len(set(groups))!=len(groups):
        raise ValueError("Declare at least two unique eligible group labels")
    min_n=request.get("min_group_cell_n")
    if type(min_n) is not int or min_n<2: raise ValueError("Declare minimum subgroup cell support >=2")
    rows=request.get("rows")
    if not isinstance(rows,list) or not 2<=len(rows)<=1000000: raise ValueError("Bounded paired rows required")
    def finite(x):
        try:
            if type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e100:
                raise ValueError("Finite bounded response required")
        except OverflowError as e: raise ValueError("Finite bounded response required") from e
        return float(x)
    cells=defaultdict(list); seen=set()
    for row in rows:
        ident=row.get("unit_id")
        key=tuple(row.get(k) for k in ("study_id","condition_id","outcome_id"))
        if not name(ident) or ident in seen or not all(name(k) for k in key):
            raise ValueError("Unique matched response IDs and explicit cell IDs required")
        seen.add(ident)
        group=row.get("group")
        if group is not None and group not in groups: raise ValueError("Undeclared group; use explicit null for unknown")
        cells[key].append((group,finite(row.get("human_outcome")),finite(row.get("baseline_prediction")),finite(row.get("candidate_prediction"))))
    study=defaultdict(list); excluded=[]; retained=[]; unknown_total=0
    for key, items in sorted(cells.items()):
        by=defaultdict(list); unknown=0
        for g,y,b,c in items:
            if g is None: unknown+=1
            else: by[g].append((y,b,c))
        unknown_total+=unknown
        counts={g:len(by[g]) for g in groups}
        # Pooled range includes all observed responses in this cell, even
        # unknown group membership; its definition cannot depend on the model.
        lo=min(v[1] for v in items); hi=max(v[1] for v in items); width=hi-lo
        cell={"study_id":key[0],"condition_id":key[1],"outcome_id":key[2],
              "group_counts":counts,"unknown_group_n":unknown,"human_min":lo,"human_max":hi}
        reasons=[]
        if width<=0: reasons.append("CONSTANT_POOLED_HUMAN_RANGE")
        if any(n<min_n for n in counts.values()): reasons.append("INSUFFICIENT_COMMON_GROUP_SUPPORT")
        if reasons:
            excluded.append({**cell,"reasons":reasons}); continue
        scores={}
        for g in groups:
            y,b,c=map(sorted,zip(*by[g]))
            scores[g]={m:mean(abs(a-v)/width for a,v in zip(y,p,strict=True))
                       for m,p in (("baseline",b),("candidate",c))}
        if not all(math.isfinite(v) for s in scores.values() for v in s.values()): raise ValueError("Nonfinite normalized distance")
        def gap(m): return max(s[m] for s in scores.values())-min(s[m] for s in scores.values())
        # A lower disparity can result from making every group equally wrong.
        observed = [row for row in items if row[0] is not None]
        accuracy = {model: mean(abs(row[column] - row[1]) / width for row in observed)
                    for model, column in (("baseline", 2), ("candidate", 3))}
        item={**cell,"scores":scores,"gaps":{m:gap(m) for m in ("baseline","candidate")},
              "paired_normalized_mae": accuracy}
        retained.append(item); study[key[0]].append(item)
    base={"method":"SOCSCI210_COMMON_SUPPORT_SUBGROUP_AUDIT","attribute":design["attribute"],
          "groups":groups,"min_group_cell_n":min_n,"n_responses":len(rows),"unknown_group_n":unknown_total,
          "n_cells":len(cells),"retained_n_cells":len(retained),"excluded_n_cells":len(excluded),
          "n_studies":len(study),"excluded_studies":sorted({k[0] for k in cells}-set(study)),
          "normalization":"POOLED_OBSERVED_CELL_RANGE","cell_weighting":"EQUAL_CELLS_WITHIN_EQUAL_STUDIES",
          "retained_cells":retained,"excluded_cells":excluded,
          "limitation":"Matched holdout attested, not proven. Common support may select a nonrepresentative subset. No clipping, no causal or fairness claim; original Figure 5 support and aggregation unresolved."}
    if not retained:
        return {**base,"paired_accuracy":None,"status":"INSUFFICIENT_COMMON_SUPPORT","group_scores":None,"aggregate_then_gap":None,"gap_then_aggregate":None}
    models=("baseline","candidate")
    scores={g:{m:mean(mean(cell["scores"][g][m] for cell in cs) for cs in study.values())
               for m in models} for g in groups}
    def compare(b,c):
        return {"baseline":b,"candidate":c,"absolute_change":c-b,
                "relative_reduction":(b-c)/b if b>0 else None}
    agg={m:max(s[m] for s in scores.values())-min(s[m] for s in scores.values()) for m in models}
    cellagg={m:mean(mean(c["gaps"][m] for c in cs) for cs in study.values()) for m in models}
    raw_accuracy = {model: mean(mean(cell["paired_normalized_mae"][model] for cell in cs)
                                for cs in study.values()) for model in models}
    return {**base,"status":"DESCRIPTIVE_COMMON_SUPPORT","group_scores":scores,
            "paired_accuracy":{"normalized_mae":compare(raw_accuracy["baseline"],raw_accuracy["candidate"]),
                               "weighting":"EQUAL_STUDIES_THEN_CELLS_THEN_KNOWN_GROUP_UNITS"},
            "aggregate_then_gap":compare(agg["baseline"],agg["candidate"]),
            "gap_then_aggregate":compare(cellagg["baseline"],cellagg["candidate"])}
