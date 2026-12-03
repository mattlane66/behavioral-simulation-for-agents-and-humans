"""Explicit local Bisbee SI diagnostics, not the original archived analysis.

Normalized topic-score means, declared embedding cosine distances, pairwise
Bradley–Terry with finite MLE only, and matched support-weighted F1.
"""
import math
from collections import defaultdict, Counter


def finite(x):
    try:
        if type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e100:
            raise ValueError("Finite bounded number required")
    except OverflowError as e: raise ValueError("Finite bounded number required") from e
    return float(x)


def name(x): return isinstance(x,str) and bool(x.strip())


def rationale_diagnostics(request):
    design=request.get("design",{})
    for k in ("topic_basis","embedding_basis","population","provenance"):
        if not name(design.get(k)): raise ValueError("Declare "+k)
    topics=request.get("topics"); rows=request.get("rows"); pairs=request.get("embedding_pairs")
    if not isinstance(topics,list) or not 1<=len(topics)<=100 or not all(name(x) for x in topics) or len(set(topics))!=len(topics):
        raise ValueError("Unique topic IDs required")
    if not isinstance(rows,list) or not 2<=len(rows)<=10000 or not isinstance(pairs,list) or len(pairs)>20000:
        raise ValueError("Bounded rationale rows and explicit comparison pairs required")
    entries={}; groups=defaultdict(list); dim=None
    for row in rows:
        key=row.get("id"); group=row.get("group"); values=row.get("topic_weights"); vector=row.get("embedding")
        if not name(key) or key in entries or not name(group) or not isinstance(values,dict) or set(values)!=set(topics):
            raise ValueError("Unique rationale IDs, group and topic weights required")
        w=[finite(values[k]) for k in topics]
        if min(w)<0 or not math.isclose(math.fsum(w),1,abs_tol=1e-8,rel_tol=0):
            raise ValueError("Topic mixture must sum to one")
        if not isinstance(vector,list) or not 1<=len(vector)<=4096 or (dim is not None and len(vector)!=dim):
            raise ValueError("Complete aligned embeddings required")
        dim=len(vector); v=[finite(x) for x in vector]; norm=math.hypot(*v)
        if norm==0: raise ValueError("Zero embedding norm")
        entry=(group,finite(row.get("score")),w,[x/norm for x in v]); entries[key]=entry; groups[group].append(entry)
    summaries={}
    for group,items in sorted(groups.items()):
        summaries[group]={}
        for j,t in enumerate(topics):
            mass=math.fsum(item[2][j] for item in items)
            numerator=math.fsum(item[2][j]*item[1] for item in items)
            summaries[group][t]={"topic_mass":mass,"mean_topic_probability":mass/len(items),
                                 "normalized_topic_score":numerator/mass if mass else None}
    seen=set(); distances=[]
    for pair in pairs:
        a,b=pair.get("left"),pair.get("right")
        if not isinstance(a,str) or not isinstance(b,str) or a not in entries or b not in entries or a==b or tuple(sorted((a,b))) in seen:
            raise ValueError("Unique explicit unordered comparison pairs required")
        seen.add(tuple(sorted((a,b))))
        x,y=entries[a],entries[b]; cosine=max(-1,min(1,math.fsum(u*v for u,v in zip(x[3],y[3],strict=True))))
        distances.append({"left":a,"right":b,"score_distance":abs(x[1]-y[1]),"cosine_distance":1-cosine,
                          "same_group":x[0]==y[0]})
    return {"method":"BISBEE_LOCAL_RATIONALE_DIAGNOSTICS","n":len(rows),"topics":summaries,
            "embedding_pair_n":len(distances),"embedding_distances":distances,
            "limitation":"Uses explicit supplied topic mixtures and embedding pairs. No topic fitting, embedding model, archived Fig. 11 filtering or population inference."}


def bradley_terry(request):
    """Finite unregularized Bradley–Terry MLE, one explicit reference item."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    items=request.get("items"); ref=request.get("reference"); rows=request.get("pairs")
    if not isinstance(items,list) or not 2<=len(items)<=100 or not all(name(i) for i in items) or len(set(items))!=len(items) or ref not in items:
        raise ValueError("Declare distinct items and reference")
    if not isinstance(rows,list) or not 1<=len(rows)<=10000: raise ValueError("Bounded observed pair counts required")
    # Strong connectivity of directed wins is necessary and sufficient for
    # a finite MLE in the standard no-tie Bradley–Terry model.
    wins={i:set() for i in items}; seen=set(); records=[]
    for row in rows:
        a,b=row.get("left"),row.get("right"); aw,bw=row.get("left_wins"),row.get("right_wins")
        if a not in wins or b not in wins or a==b or tuple(sorted((a,b))) in seen or any(type(v) is not int or v<0 or v>1000000 for v in (aw,bw)) or aw+bw==0:
            raise ValueError("Unique unordered pairs and nonnegative bounded observed win counts required")
        seen.add(tuple(sorted((a,b))))
        if aw: wins[a].add(b)
        if bw: wins[b].add(a)
        records.append((a,b,aw,bw))
    def reach(graph):
        visited={ref}; queue=[ref]
        while queue:
            for v in graph[queue.pop()]-visited:
                visited.add(v); queue.append(v)
        return visited
    reverse={i:{j for j in items if i in wins[j]} for i in items}
    if reach(wins)!=set(items) or reach(reverse)!=set(items):
        return {"method":"BRADLEY_TERRY_FIXED_REFERENCE","status":"NO_FINITE_MLE","scores":None,
                "note":"Disconnected or separated directed comparison graph; no fabricated finite estimates."}
    free=[i for i in items if i!=ref]; x=np.zeros((len(records),len(free)))
    aw=np.array([r[2] for r in records],dtype=float); bw=np.array([r[3] for r in records],dtype=float)
    total=aw+bw
    for i,(a,b,_,_) in enumerate(records):
        if a!=ref: x[i,free.index(a)]=1
        if b!=ref: x[i,free.index(b)]=-1
    def loss(beta):
        d=x@beta
        return float(np.sum(aw*np.logaddexp(0,-d)+bw*np.logaddexp(0,d)))
    def grad(beta): return x.T@(total*expit(x@beta)-aw)
    def hessian(beta):
        p=expit(x@beta); return x.T@((total*p*(1-p))[:,None]*x)
    fit=minimize(loss,np.zeros(len(free)),jac=grad,hess=hessian,method="trust-exact",
                 options={"gtol":1e-9,"maxiter":1000})
    residual=float(np.max(np.abs(grad(fit.x))))
    if residual>1e-7*max(1.,float(total.sum())) or not np.isfinite(fit.x).all():
        raise ValueError("Bradley–Terry optimization failed score-equation check")
    scores={ref:0.,**{k:float(v) for k,v in zip(free,fit.x,strict=True)}}
    return {"method":"BRADLEY_TERRY_FIXED_REFERENCE","status":"FINITE_MLE",
            "scores":scores,"pair_probabilities":[{"left":a,"right":b,"left_probability":float(expit(scores[a]-scores[b]))} for a,b,_,_ in records],
            "n_comparisons":int(total.sum()),"max_absolute_score_residual":residual,
            "note":"Observed pair-count conditional likelihood, no ties; no independence or population validation implied."}


def transfer_f1(request):
    """Local matched classification comparison by predeclared transfer cells."""
    design=request.get("design",{})
    for key in ("heldout_units_attested","class_mapping_frozen","evaluation_cells_frozen"):
        if design.get(key) is not True: raise ValueError("Missing transfer design attestation")
    for key in ("source_revision","model_revision","split_id","contamination_audit_ref"):
        if not name(design.get(key)): raise ValueError("Declare "+key)
    classes=request.get("classes"); cells=request.get("cells"); rows=request.get("rows")
    if not isinstance(classes,list) or not 2<=len(classes)<=100 or not all(name(c) for c in classes) or len(set(classes))!=len(classes):
        raise ValueError("Declare classes")
    if not isinstance(cells,list) or not 1<=len(cells)<=1000 or not all(name(c) for c in cells) or len(set(cells))!=len(cells):
        raise ValueError("Declare frozen transfer cells")
    if not isinstance(rows,list) or not 1<=len(rows)<=1000000: raise ValueError("Bounded rows required")
    grouped=defaultdict(Counter); seen=set()
    for r in rows:
        key=r.get("unit_id"); cell=r.get("cell"); y=r.get("human_label"); p=r.get("prediction")
        if not name(key) or cell not in cells or (cell,key) in seen or y not in classes or p not in classes:
            raise ValueError("Unique unit per cell with frozen class mapping required")
        seen.add((cell,key)); grouped[cell][y,p]+=1
    out=[]
    for cell in cells:
        counts=grouped[cell]; n=sum(counts.values()); per=[]
        for c in classes:
            support=sum(counts[c,k] for k in classes); tp=counts[c,c]
            fp=sum(counts[k,c] for k in classes if k!=c); fn=support-tp
            per.append({"class":c,"support":support,"tp":tp,"fp":fp,"fn":fn,
                        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None})
        supported=[r for r in per if r["support"]]
        out.append({"cell":cell,"n":n,"class_metrics":per,
                    "support_weighted_f1":sum(r["support"]*r["f1"] for r in supported)/n if n else None,
                    "macro_f1_supported_classes":sum(r["f1"] for r in supported)/len(supported) if supported else None,
                    "majority_support":max(r["support"] for r in per)/n if n else None,
                    "confusion":[[counts[a,b] for b in classes] for a in classes]})
    return {"method":"BISBEE_LOCAL_TRANSFER_F1","classes":classes,"cells":out,
            "contamination_status":"NOT_ESTABLISHED_BY_BOUNDED_AUDIT",
            "note":"Support-weighted F1 can hide minority failures. Empty cells retained. Heldout and contamination attestations are not proof of absence from model training."}
