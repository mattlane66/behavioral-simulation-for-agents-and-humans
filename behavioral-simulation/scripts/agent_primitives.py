"""Explicit seeded agent-event and memory primitives; synthetic scenarios only."""
from __future__ import annotations
import math
import random
from collections import defaultdict
from mathematical_evaluation import number


def memory_retrieval(request):
    """Rank permitted memories using a named paper or Smallville convention."""
    convention = request.get("convention", "ELAPSED_HOUR_MINMAX_ADAPTATION")
    if convention not in ("ELAPSED_HOUR_MINMAX_ADAPTATION", "SMALLVILLE_REFERENCE_RANK"):
        raise ValueError("Unknown memory retrieval convention")
    reference = convention == "SMALLVILLE_REFERENCE_RANK"
    now=number(request["now_hour"]); decay=number(request.get("decay", .99 if reference else .995))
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
        if reference:
            key_text = row.get("embedding_key")
            if not isinstance(key_text, str):
                raise ValueError("Smallville reference requires each permitted embedding key")
            if "idle" in key_text:
                continue
        accessed = number(row["last_access_hour"])
        age=now-accessed
        importance=number(row["importance"]); relevance=number(row["relevance"])
        if age<0 or not -1<=relevance<=1: raise ValueError("Invalid elapsed time or cosine")
        entries.append((key, accessed, importance, relevance))
    if not entries: return {"selected":[],"method":convention}
    if reference:
        # Stable ascending access order is what the pinned code does, even
        # though it gives older entries larger recency terms for decay < 1.
        entries.sort(key=lambda entry: entry[1])
        weights = [weight * multiplier for weight, multiplier in zip(weights, (.5, 2, 3))]
    values = [
        (key, (decay ** (rank if reference else now - accessed), importance, relevance))
        for rank, (key, accessed, importance, relevance) in enumerate(entries, 1)
    ]
    midpoint = .5 if reference else 0.
    bounds=[(min(v[i] for _,v in values),max(v[i] for _,v in values)) for i in range(3)]
    result=[]
    for key,v in values:
        normalized=[(x-lo)/(hi-lo) if hi>lo else midpoint for x,(lo,hi) in zip(v,bounds)]
        result.append({"id":key,"score":sum(w*x for w,x in zip(weights,normalized)),"components":normalized})
    if reference:
        result.sort(key=lambda row: -row["score"])
    else:
        result.sort(key=lambda row: (-row["score"], row["id"]))
    return {"selected": result[:k], "method": convention,
            "note": "Stateless scoring on supplied vectors and permitted rows. No reflection or model execution."}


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


def social_thread_fork(request):
    """Prepare Social Simulacra's utterance-level forks from a frozen ancestor path."""
    rows = request["thread"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 500:
        raise ValueError("Provide 1–500 chronological utterances")
    indexed = {}
    for entry in rows:
        key, parent = entry["id"], entry["parent_id"]
        if (not isinstance(key, str) or not key or key in indexed
                or (not indexed and parent is not None)
                or (indexed and (not isinstance(parent, str) or parent not in indexed))):
            raise ValueError("Use one root and unique IDs with earlier parents")
        if any(not isinstance(entry[field], str) or not entry[field].strip() for field in ("speaker", "text")):
            raise ValueError("Every utterance needs speaker and text")
        indexed[key] = {field: entry[field] for field in ("id", "parent_id", "speaker", "text")}
    selected = request["reply_to_id"]
    if not isinstance(selected, str) or selected not in indexed:
        raise ValueError("Choose an existing utterance as the fork point")

    context = []
    cursor = selected
    while cursor is not None:
        utterance = indexed[cursor]
        context.append(utterance)
        cursor = utterance["parent_id"]
    context.reverse()

    variants = request["variants"]
    if not isinstance(variants, list) or not 1 <= len(variants) <= 32:
        raise ValueError("Provide 1–32 explicit fork alternatives")
    identities = set()
    alternatives = []
    for variant in variants:
        key = variant["id"]
        kind = variant["kind"]
        persona = variant["reply_persona"]
        if not isinstance(key, str) or not key or key in identities:
            raise ValueError("Fork alternatives need unique IDs")
        if kind not in ("WHAT_IF_PERSONA", "WHAT_IF_INTERVENTION", "MULTIVERSE_REPEAT"):
            raise ValueError("Unknown utterance fork procedure")
        if not isinstance(persona, str) or not persona.strip():
            raise ValueError("Declare the next persona for each alternative")
        if kind == "MULTIVERSE_REPEAT" and persona != request.get("base_reply_persona"):
            raise ValueError("A Multiverse repeat must preserve the declared base reply persona")
        intervention = variant.get("intervention")
        has_intervention = isinstance(intervention, str) and bool(intervention.strip())
        if (kind == "WHAT_IF_INTERVENTION" and not has_intervention
                or kind != "WHAT_IF_INTERVENTION" and intervention is not None):
            raise ValueError("Name the intervention only for an intervention alternative")
        identities.add(key)
        alternatives.append({"id": key, "kind": kind, "reply_persona": persona,
                             "intervention": intervention, "parent_id": selected,
                             "source_temperature": .8 if kind == "MULTIVERSE_REPEAT" else .7})
    return {"procedure": "SOCIAL_SIMULACRA_UTTERANCE_FORK_PLAN",
            "ancestor_context": context, "alternatives": alternatives,
            "execution_status": "STRUCTURAL_PLAN_ONLY",
            "note": "The immutable shared context contains only the selected utterance and its ancestors. "
                    "The plan leaves text generation to a separately configured simulation."}


from social_continuation import social_thread_continuation

OPERATIONS={"social_thread_continuation":social_thread_continuation,"memory_retrieval":memory_retrieval,"branch_diffusion":branch_diffusion,
            "social_thread_fork":social_thread_fork}
