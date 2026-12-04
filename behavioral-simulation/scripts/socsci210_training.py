"""SocSci210 v2 §4 Eq. (1), Eq. (2) and demographic pair construction.

Loss audit uses supplied sequence log probabilities, not model training.
Pair construction is a frozen local convention on explicitly authorized rows.
"""
import math
import random
from collections import defaultdict


def text(x,n=2000):
    return isinstance(x,str) and bool(x.strip()) and len(x)<=n


def numeric(x):
    try:
        if type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e100:
            raise ValueError("Finite bounded numbers required")
    except OverflowError as e: raise ValueError("Finite bounded numbers required") from e
    return float(x)


def socsci210_training_objectives(request):
    mode=request.get("mode")
    if mode not in {"SFT","ORACLE_REASONING_SFT","DPO"}:
        raise ValueError("Declare source objective")
    design=request.get("design",{})
    for k in ("model_revision","tokenization_basis","split_id","provenance"):
        if not text(design.get(k)): raise ValueError("Declare "+k)
    if design.get("sequence_log_probability_attested") is not True:
        raise ValueError("Supply conditional sequence log probabilities, not per-token means")
    if mode=="DPO" and (not text(design.get("reference_model_revision")) or design.get("reference_model_frozen") is not True):
        raise ValueError("Declare frozen reference model")
    if mode=="ORACLE_REASONING_SFT" and design.get("reasoning_is_training_target_only") is not True:
        raise ValueError("Oracle reasoning must be training target, never holdout context")
    rows=request.get("rows")
    if not isinstance(rows,list) or not 1<=len(rows)<=1000000:
        raise ValueError("Bounded nonempty objective rows required")
    beta=numeric(request.get("beta")) if mode=="DPO" else None
    if mode=="DPO" and not 0<beta<=100:
        raise ValueError("Positive bounded preference temperature required")
    def logp(x):
        v=numeric(x)
        if v>0: raise ValueError("Conditional log probability must be nonpositive")
        return v
    def softplus(x): return max(x,0)+math.log1p(math.exp(-abs(x)))
    seen=set(); result=[]
    for row in rows:
        key=row.get("id")
        if not text(key,200) or key in seen: raise ValueError("Unique row IDs required")
        seen.add(key)
        if mode=="DPO":
            a,b,c,d=[logp(row.get(k)) for k in ("chosen_policy","rejected_policy","chosen_reference","rejected_reference")]
            margin=beta*((a-c)-(b-d))
            loss=softplus(-margin)
            # Derivative wrt the unscaled log-ratio contrast; stable tails.
            sig_neg=math.exp(-max(margin,0))/(1+math.exp(-abs(margin)))
            result.append({"id":key,"loss":loss,"scaled_margin":margin,"derivative_log_ratio_contrast":-beta*sig_neg})
        else:
            answer=logp(row.get("answer_logp"))
            rationale=logp(row.get("reasoning_logp")) if mode=="ORACLE_REASONING_SFT" else 0.
            if mode=="SFT" and "reasoning_logp" in row:
                raise ValueError("Plain SFT cannot silently include oracle reasoning")
            result.append({"id":key,"loss":-(answer+rationale),"answer_nll":-answer,"reasoning_nll":-rationale})
    return {"method":"SOCSCI210_V2_SECTION_4_OBJECTIVE_AUDIT","mode":mode,"beta":beta,
            "n":len(rows),"mean_sequence_loss":math.fsum(r["loss"] for r in result)/len(rows),
            "rows":result,"limitation":"Eq. (1)/(2) arithmetic on supplied log probabilities. No optimizer, tokenizer, training, checkpoint inference, original response replay or scientific grade established."}


def socsci210_demographic_pairs(request):
    design=request.get("design",{})
    for k in ("authorized_rows_attested","training_split_frozen","participant_holdout_attested"):
        if design.get(k) is not True: raise ValueError("Missing design attestation: "+k)
    for k in ("dataset_revision","split_id","response_coding_basis"):
        if not text(design.get(k)): raise ValueError("Declare "+k)
    seed=request.get("seed")
    if type(seed) is not int: raise ValueError("Explicit seed required")
    rows=request.get("rows")
    if not isinstance(rows,list) or not 2<=len(rows)<=20000: raise ValueError("Bounded rows required")
    seen=set(); memberships={}; train=[]; held=0; cells=defaultdict(list)
    for row in rows:
        fields=[row.get(k) for k in ("id","study_id","participant_id","condition_id","outcome_id","response")]
        if not all(text(x) for x in fields) or fields[0] in seen: raise ValueError("Unique row IDs and explicit source fields required")
        key,study,person,condition,outcome,response=fields
        seen.add(key); split=row.get("split")
        if split not in {"TRAIN","HOLDOUT"}: raise ValueError("Declare training/holdout")
        prev=memberships.setdefault((study,person),split)
        if prev!=split: raise ValueError("Participant overlap between training and holdout")
        if split=="HOLDOUT":
            held+=1; continue
        train.append(row); cells[study,condition,outcome].append(row)
    if not train or not held: raise ValueError("Both training and holdout rows required")
    rng=random.Random(seed); out=[]; skipped=[]
    # Stable ordered training pool; draw once uniformly from rows of other
    # participants with the same cell and a different response.
    if sum(len(group)**2 for group in cells.values())>10000000:
        raise ValueError("Bound candidate pair enumeration")
    for pos in sorted(train,key=lambda r:r["id"]):
        eligible=sorted([row for row in cells[pos["study_id"],pos["condition_id"],pos["outcome_id"]]
                         if row["participant_id"]!=pos["participant_id"] and row["response"]!=pos["response"]],
                        key=lambda r:r["id"])
        if not eligible:
            skipped.append(pos["id"]); continue
        neg=rng.choice(eligible)
        out.append({"prompt_row_id":pos["id"],"chosen_row_id":pos["id"],"rejected_row_id":neg["id"],
                    "eligible_negative_n":len(eligible)})
    return {"method":"SOCSCI210_DEMOGRAPHIC_PAIR_CONSTRUCTION_LOCAL","training_n":len(train),"holdout_n":held,
            "seed":seed,"pairs":out,"no_eligible_negative_ids":skipped,
            "limitation":"Uniform local row sampling within same study/condition/outcome, distinct participant and different declared response. No holdout row contributes pairs. Does not recreate author sampling seed, preprocessing, pair count or condition/outcome contrast schemes."}
