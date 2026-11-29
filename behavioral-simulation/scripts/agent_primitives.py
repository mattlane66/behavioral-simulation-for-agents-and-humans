"""Explicit seeded agent-event and memory primitives; synthetic scenarios only."""
from __future__ import annotations
import math
import random
from collections import defaultdict
from mathematical_evaluation import number


def memory_retrieval(request):
    """Paper-style elapsed-hour recency, relevance and importance min-max scoring."""
    now=number(request["now_hour"]); decay=number(request.get("decay",.995))
    weights=[number(x) for x in request.get("weights",[1,1,1])]
    k=request["k"]; rows=request["memories"]
    if not 0<decay<=1 or len(weights)!=3 or min(weights)<0 or not any(weights) or type(k) is not int or k<1:
        raise ValueError("Invalid retrieval parameters")
    ids=set(); entries=[]
    for row in rows:
        key=row["id"]
        if not isinstance(key,str) or not key or key in ids: raise ValueError("Unique memory IDs")
        ids.add(key)
        if row.get("permitted") is not True: continue
        age=now-number(row["last_access_hour"])
        importance=number(row["importance"]); relevance=number(row["relevance"])
        if age<0 or not -1<=relevance<=1: raise ValueError("Invalid elapsed time or cosine")
        entries.append((key,(decay**age,importance,relevance)))
    if not entries: return {"selected":[],"method":"ELAPSED_HOUR_MINMAX_ADAPTATION"}
    bounds=[(min(v[i] for _,v in entries),max(v[i] for _,v in entries)) for i in range(3)]
    result=[]
    for key,v in entries:
        normalized=[(x-lo)/(hi-lo) if hi>lo else 0. for x,(lo,hi) in zip(v,bounds)]
        result.append({"id":key,"score":sum(w*x for w,x in zip(weights,normalized)),"components":normalized})
    return {"selected":sorted(result,key=lambda r:(-r["score"],r["id"]))[:k],
            "method":"ELAPSED_HOUR_MINMAX_ADAPTATION","note":"No reflection or language-model memory claim."}


def branch_diffusion(request):
    """Paired seeded synchronous adoption branches with common random numbers.

    States are simulated. No population interpretation without a validated model.
    """
    nodes=request["nodes"]; edges=request["edges"]; steps=request["steps"]; seed=request["seed"]
    if not isinstance(nodes,list) or not nodes or any(not isinstance(n,str) or not n for n in nodes) or len(set(nodes))!=len(nodes):
        raise ValueError("Unique explicit node IDs")
    if type(steps) is not int or not 1<=steps<=1000 or len(nodes)*steps>200000 or type(seed) is not int:
        raise ValueError("Bounded steps/nodes and seed")
    nodes=sorted(nodes); adj=defaultdict(set)
    for a,b in edges:
        if a not in nodes or b not in nodes or a==b: raise ValueError("Invalid edge")
        adj[b].add(a)
    initial=set(request["initial_adopters"])
    if not initial<=set(nodes): raise ValueError("Unknown initial adopter")
    rng=random.Random(seed)
    draws=[{n:(rng.random(),rng.random()) for n in nodes} for _ in range(steps)]
    results={}; branch_ids=set()
    for branch in request["branches"]:
        key=branch["id"]
        if not isinstance(key,str) or not key or key in branch_ids: raise ValueError("Unique branch IDs")
        branch_ids.add(key)
        p,q,r=map(number,(branch["transmission"],branch["independent_adoption"],branch["abandonment"]))
        if any(not 0<=x<=1 for x in (p,q,r)): raise ValueError("Probabilities must be in [0,1]")
        active=set(initial); trace=[]
        for t in range(steps):
            next_active=set(active); events=[]
            for n in nodes:
                u,v=draws[t][n]
                if n in active:
                    if v<r: next_active.remove(n); events.append({"node":n,"event":"ABANDON"})
                else:
                    exposed=sorted(adj[n]&active)
                    independent=u<q
                    transmitted=v<1-(1-p)**len(exposed)
                    if independent or transmitted:
                        next_active.add(n)
                        events.append({"node":n,"event":"ADOPT","exposed":exposed,
                                       "mechanism":"BOTH" if independent and transmitted else "INDEPENDENT" if independent else "EXPOSURE"})
            active=next_active
            trace.append({"step":t+1,"active":sorted(active),"events":events})
        results[key]=trace
    return {"seed":seed,"initial":sorted(initial),"branches":results,
            "note":"Conditional scenario with imposed probabilities, common random numbers and synchronous updates; not predicted human behavior."}


OPERATIONS={"memory_retrieval":memory_retrieval,"branch_diffusion":branch_diffusion}
