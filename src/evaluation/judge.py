"""LLM-as-judge for reply quality.

Five dimensions, each 1-5, each with explicit anchors. The anchors are not
decoration: the whole value of the human-agreement study depends on the human
and the judge reading the same scale, and "rate helpfulness 1-5" without
anchors guarantees they will not.

The judge is told to score strictly and to punish invented policy hardest. A
judge that is generous about confident fabrication is worse than no judge,
because it launders hallucination into a number.
"""

import json

SYSTEM = (
    "You are a strict evaluator of customer support replies. You penalise "
    "invented policy, unsupported commitments, and replies that ignore what the "
    "customer actually asked. You reply with JSON only."
)

PROMPT = """Score this draft reply to a Tesco customer.

CONVERSATION:
{conversation}

WHAT THE CUSTOMER ASKED (predicted intent): {intent}

EVIDENCE AVAILABLE — real past Tesco replies the drafter was given:
{evidence}

DRAFT REPLY UNDER EVALUATION:
{reply}

Score each dimension 1-5 using these anchors. Be strict; 5 is rare.

groundedness — does it stay inside the evidence?
  5 = every claim traceable to the evidence
  3 = mostly supported, one detail not in the evidence
  1 = invents policy, timelines, or amounts

correctness — is it factually right for this situation?
  5 = accurate and appropriate
  3 = defensible but generic
  1 = wrong, or contradicts the evidence

helpfulness — does it move the customer's problem forward?
  5 = resolves it or gives a concrete next step
  3 = acknowledges but is vague
  1 = non-answer

actionability — does the customer know what to do next?
  5 = explicit, specific next step
  3 = implied next step
  1 = none

tone — is it appropriate for a frustrated customer?
  5 = warm, human, appropriately brief
  3 = flat but polite
  1 = cold, robotic, or inappropriately cheerful

Reply with JSON only:
{{"groundedness": 1-5, "correctness": 1-5, "helpfulness": 1-5,
  "actionability": 1-5, "tone": 1-5, "reason": "one or two sentences"}}"""

DIMENSIONS = ["groundedness", "correctness", "helpfulness", "actionability", "tone"]


def build_prompt(case: dict, intent: str, evidence: list[dict], reply: str) -> str:
    convo = "\n".join(
        f"{'Customer' if t['speaker'] == 'customer' else 'Tesco'}: {t['text']}"
        for t in case.get("context", [])[-6:]
    )
    if evidence:
        ev = "\n".join(
            f"[{e.get('case_id', '?')}] customer: {e.get('customer_message', '')[:200]}\n"
            f"    Tesco replied: {e.get('agent_reply', '')[:300]}"
            for e in evidence
        )
    else:
        ev = "(no evidence was retrieved)"
    return PROMPT.format(
        conversation=convo or f"Customer: {case['message']}",
        intent=intent,
        evidence=ev,
        reply=reply,
    )


def parse_scores(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        start, end = text.find("{"), text.rfind("}")
        if start < 0:
            return None
        text = text[start : end + 1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < 0:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    out = {}
    for dim in DIMENSIONS:
        try:
            out[dim] = int(round(float(payload[dim])))
        except (KeyError, TypeError, ValueError):
            return None
        if not 1 <= out[dim] <= 5:
            return None
    out["reason"] = str(payload.get("reason") or "")[:400]
    out["mean"] = sum(out[d] for d in DIMENSIONS) / len(DIMENSIONS)
    return out


def judge_reply(llm, case: dict, intent: str, evidence: list[dict], reply: str,
                max_tokens: int = 2500) -> dict | None:
    raw = llm.complete(
        build_prompt(case, intent, evidence, reply), system=SYSTEM, max_tokens=max_tokens
    )
    return parse_scores(raw)
