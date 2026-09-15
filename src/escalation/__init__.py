"""Auto-handle vs escalate.

The asymmetry here is the whole design. Escalating something routine costs a
human a few minutes. Auto-handling something that should have gone to a person
can mean a customer with an allergic reaction gets a cheerful template about
delivery slots. So the policy is deliberately trigger-happy: any single signal
is enough to escalate, and the reason is always reported so a reviewer can see
which one fired.

This is a rules layer sitting on top of the model, not another classifier.
Every input is something already computed and independently inspectable, which
is what makes the decisions auditable.
"""

import re

AUTO = "AUTO_HANDLE"
ESCALATE = "ESCALATE"

# Frustration markers. Crude on purpose -- a lexicon is deterministic and
# cannot drift the way a second model call would.
FRUSTRATION = {
    "disgusting", "appalling", "unacceptable", "furious", "angry", "outrageous",
    "ridiculous", "joke", "useless", "terrible", "awful", "worst", "vile",
    "disgrace", "shocking", "pathetic", "rubbish", "fuming", "livid",
    "never again", "sick of", "fed up", "appalled", "insulting", "unbelievable",
}

# Escalated on sight regardless of how confident the classifier is. These are
# the ones where a wrong auto-reply is not just unhelpful, it is harmful.
ALWAYS_ESCALATE_INTENTS = {"payment_billing"}


class EscalationPolicy:
    def __init__(self, config: dict):
        self.min_confidence = config["min_intent_confidence"]
        self.min_similarity = config["min_retrieval_similarity"]
        self.repeat_threshold = config["repeat_contact_threshold"]
        self.risk_terms = [t.lower() for t in config["high_risk_terms"]]

    def decide(
        self,
        case: dict,
        intent: str,
        confidence: float,
        retrieval_similarity: float,
    ) -> dict:
        reasons = []

        if confidence < self.min_confidence:
            reasons.append(
                f"intent confidence {confidence:.2f} is below the "
                f"{self.min_confidence:.2f} threshold"
            )

        if intent in ALWAYS_ESCALATE_INTENTS:
            reasons.append(
                f"'{intent}' involves money or payment details and is never "
                "auto-answered"
            )

        if retrieval_similarity < self.min_similarity:
            reasons.append(
                f"no historical reply scored above {self.min_similarity:.2f} "
                f"similarity (best was {retrieval_similarity:.2f}), so there is "
                "nothing to ground a reply on"
            )

        hit = self._risk_terms_in(case)
        if hit:
            reasons.append(
                f"message contains safety or legal language ({', '.join(hit[:3])})"
            )

        repeats = self._repeat_contacts(case)
        if repeats >= self.repeat_threshold:
            reasons.append(
                f"customer has raised this {repeats} times in this thread "
                "without resolution"
            )

        frustrated = self._frustration(case)
        if frustrated:
            reasons.append(
                f"customer language is strongly negative ({', '.join(frustrated[:3])})"
            )

        decision = ESCALATE if reasons else AUTO
        return {
            "decision": decision,
            "reasons": reasons,
            "reason": "; ".join(reasons) if reasons else None,
        }

    def _risk_terms_in(self, case: dict) -> list[str]:
        text = self._thread_text(case).lower()
        return [term for term in self.risk_terms if term in text]

    def _repeat_contacts(self, case: dict) -> int:
        """Customer turns before this one. A proxy for 'still not fixed'."""
        return int(case.get("n_prior_customer_turns", 0))

    def _frustration(self, case: dict) -> list[str]:
        """Only the incoming message, not the whole thread.

        Scanning the whole thread would escalate almost everything, because
        agents quote the complaint back ("I'm sorry your order was disgusting").
        """
        text = case["message"].lower()
        hits = [w for w in FRUSTRATION if w in text]
        # shouting: more than one exclamation and some capitals
        if text.count("!") >= 2 and re.search(r"[A-Z]{3,}", case["message"]):
            hits.append("shouting")
        return hits

    def _thread_text(self, case: dict) -> str:
        """Every word in the thread, incoming message included.

        Context normally already ends with the message, but not every caller
        builds it that way (the CLI and the demo don't), and a safety term the
        customer just typed is exactly the one that must not be missed.
        """
        parts = [t["text"] for t in case.get("context", [])]
        parts.append(case.get("message", ""))
        return " ".join(parts)
