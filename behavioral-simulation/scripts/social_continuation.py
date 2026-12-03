"""Social Simulacra §4.2.3 control-flow adaptation; local replay only.

Generate exact next-reply packets and consume supplied generated responses.
No model/provider call, real-user representation, or scientific grade promotion.
"""
import hashlib
import json
import math
import random


def digest(value):
    return "sha256:"+hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                    separators=(",",":"),allow_nan=False).encode()).hexdigest()


def social_thread_continuation(request):
    if request.get("execution_basis")!="SYNTHETIC_SCENARIO":
        raise ValueError("Social thread is a synthetic scenario only")
    def text(x,limit):
        return isinstance(x,str) and bool(x.strip()) and len(x)<=limit
    if not text(request.get("goal"),1000) or not text(request.get("model_configuration"),500):
        raise ValueError("Declare synthetic community goal and frozen model configuration")
    rules=request.get("rules")
    if not isinstance(rules,list) or len(rules)>20 or any(not text(x,500) for x in rules):
        raise ValueError("Explicit bounded community rules")
    personas=request.get("personas")
    if not isinstance(personas,list) or not 2<=len(personas)<=100:
        raise ValueError("Declare 2–100 fictional personas")
    by={}
    for p in personas:
        k=p.get("id")
        if not text(k,100) or k in by or not text(p.get("description"),500):
            raise ValueError("Distinct fictional persona IDs and descriptions required")
        by[k]=p["description"]
    seed=request.get("seed"); sd=request.get("continuation_sd"); cap=request.get("reply_cap"); budget=request.get("context_character_budget")
    if type(seed) is not int or type(sd) not in (int,float) or not math.isfinite(sd) or not 0<=sd<=1 or type(cap) is not int or not 1<=cap<=9 or type(budget) is not int or not 100<=budget<=20000:
        raise ValueError("Declare seed, Gaussian SD, reply cap and bounded context budget")
    root=request.get("root",{})
    if root.get("persona_id") not in by or not text(root.get("text"),budget):
        raise ValueError("Supply fictional root by declared persona")
    responses=request.get("responses",[])
    if not isinstance(responses,list) or len(responses)>cap:
        raise ValueError("Bounded generated response receipts")
    # Explicit local conventions: clip Gaussian tails and cap at exactly
    # reply_cap. Character budget, not source GPT-3 tokenization. Linear chain.
    rng=random.Random(seed)
    raw=rng.gauss(.65,sd); probability=max(0.,min(1.,raw))
    chain=[{"id":"U0","parent_id":None,"persona_id":root["persona_id"],"text":root["text"]}]
    used={root["persona_id"]}; events=[]; pending=None; reason=None
    for step in range(1,cap+1):
        coin=rng.random()
        if coin>=probability:
            reason="CONTINUATION_DRAW_STOP"; break
        new=[k for k in sorted(by) if k not in used]
        prior=[k for k in sorted(used) if k!=chain[-1]["persona_id"]]
        choose_new=rng.random()<.5
        choices=new if choose_new else prior
        fallback=False
        if not choices:
            choices=prior if choose_new else new; fallback=True
        if not choices:
            reason="NO_ELIGIBLE_ALTERNATE_PERSONA"; break
        persona=rng.choice(choices)
        context=list(chain)
        while sum(len(row["text"]) for row in context)>budget and len(context)>1:
            context.pop(0)
        if sum(len(row["text"]) for row in context)>budget:
            raise ValueError("Latest utterance exceeds context budget")
        packet={"goal":request["goal"],"rules":rules,"model_configuration":request["model_configuration"],
                "parent_id":chain[-1]["id"],"persona_id":persona,"persona_description":by[persona],
                "ancestor_context":context,"temperature":.7,"closing_tag":"</comment>",
                "execution_basis":"SYNTHETIC_SCENARIO"}
        pending={**packet,"packet_sha256":digest(packet)}
        if step>len(responses):
            reason="AWAITING_GENERATED_REPLY"; break
        response=responses[step-1]
        if response.get("packet_sha256")!=pending["packet_sha256"] or response.get("model_configuration")!=request["model_configuration"] or not text(response.get("text"),budget):
            raise ValueError("Generated response differs from exact reply packet or configuration")
        if response.get("response_basis") not in {"SYNTHETIC_FIXTURE","EXTERNALLY_GENERATED_TEXT"}:
            raise ValueError("Declare response basis")
        chain.append({"id":f"U{step}","parent_id":packet["parent_id"],"persona_id":persona,"text":response["text"]})
        used.add(persona)
        events.append({"step":step,"packet_sha256":pending["packet_sha256"],"response_sha256":digest(response),
                       "persona_choice":"FRESH" if persona in new else "PRIOR","fallback":fallback,
                       "response_basis":response["response_basis"]})
        pending=None
    else:
        reason="REPLY_CAP"
    if len(events)!=len(responses):
        raise ValueError("Supplied response after termination or before matching packet")
    return {"method":"SOCIAL_SIMULACRA_LOCAL_CONTINUATION_REPLAY","execution_basis":"SYNTHETIC_SCENARIO",
            "raw_gaussian":raw,"continuation_probability":probability,"seed":seed,"continuation_sd":sd,
            "reply_cap":cap,"thread":chain,"events":events,"next_packet":pending,"stop_reason":reason,
            "provider_calls":0,"note":"Explicit local Gaussian SD, clipped tails, exact reply cap, linear ancestor path and character-budget policy; author settings and tokenizer unknown. Supplied generated text remains a scenario, not an observed event."}
