"""Grounded reply drafting.

The failure this is built to prevent is the confident invented policy: telling
a customer their refund lands in 5 working days because that sounds plausible,
when nothing in Tesco's actual history says so. Nine-year-old tweets are not a
policy document, but they ARE evidence of how this team actually responds, and
that is all the generator is allowed to use.

So the prompt has one job: make declining the easy path. If the retrieved
evidence does not cover the situation, the model is told to say a human will
follow up rather than fill the gap. `sufficient_evidence` is reported and
scored, which turns "is it grounded" from a vibe into a number.
"""

import json

SYSTEM = (
    "You draft replies for Tesco's UK Twitter support team. You write like the "
    "agents in the evidence do: brief, warm, first-name if known, no corporate "
    "filler. You never invent policy. You reply with JSON only."
)

PROMPT = """A customer has contacted Tesco support. Draft the reply.

PREDICTED INTENT: {intent}

CONVERSATION SO FAR:
{conversation}

EVIDENCE — real replies Tesco agents sent to similar customers:
{evidence}

Write the reply, then report honestly on whether the evidence actually covered it.

Rules:
- Use only what the EVIDENCE supports. Do not invent timelines, amounts,
  compensation, policy, or commitments that are not in it.
- If the evidence does not cover this situation, set sufficient_evidence to
  false, and write a short holding reply that asks for what is missing or says
  a colleague will follow up. Do not guess.
- Never promise a specific refund, delivery date, or sum unless the evidence
  states it.
- Keep it under 280 characters, the way the historical replies are.
- Do not use hashtags. Plain sentences.

Reply with JSON only:
{{"reply": "...", "sufficient_evidence": true, "used_evidence": ["<id>", ...], "notes": "one short sentence"}}"""


def format_conversation(case: dict, max_turns: int = 6) -> str:
    lines = []
    for turn in case.get("context", [])[-max_turns:]:
        who = "Customer" if turn["speaker"] == "customer" else "Tesco"
        lines.append(f"{who}: {turn['text']}")
    return "\n".join(lines) or f"Customer: {case['message']}"


def format_evidence(hits: list[dict]) -> str:
    if not hits:
        return "(nothing relevant found in Tesco's reply history)"
    blocks = []
    for hit in hits:
        blocks.append(
            f"[{hit['case_id']}] (similarity {hit['similarity']:.2f})\n"
            f"  customer: {hit['customer_message'][:220]}\n"
            f"  Tesco replied: {hit['agent_reply'][:320]}"
        )
    return "\n".join(blocks)


def build_prompt(case: dict, intent: str, hits: list[dict]) -> str:
    return PROMPT.format(
        intent=intent,
        conversation=format_conversation(case),
        evidence=format_evidence(hits),
    )


def parse_reply(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < 0:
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

    reply = (payload.get("reply") or "").strip()
    if not reply:
        return None
    return {
        "reply": reply,
        "sufficient_evidence": bool(payload.get("sufficient_evidence", False)),
        "used_evidence": [
            str(x) for x in (payload.get("used_evidence") or []) if isinstance(x, (str, int))
        ],
        "notes": str(payload.get("notes") or "")[:200],
    }


def generate(llm, case: dict, intent: str, hits: list[dict], max_tokens: int = 2500) -> dict | None:
    raw = llm.complete(build_prompt(case, intent, hits), system=SYSTEM, max_tokens=max_tokens)
    return parse_reply(raw)


DECLINE = {
    "reply": None,
    "sufficient_evidence": False,
    "used_evidence": [],
    "notes": "no reply drafted; case routed to a human",
}
