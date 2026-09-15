"""End-to-end: conversation in, decision out.

    case -> classify -> retrieve -> escalate? -> draft -> result

Ordering is deliberate. Retrieval runs before escalation because "we found
nothing similar in 16k historical replies" is itself a reason to escalate, and
that signal has to exist before the decision is made.
"""

from src.escalation import AUTO
from src.generation.reply import DECLINE, generate
from src.retrieval.index import max_similarity


class SupportAgent:
    def __init__(self, classifier, retriever, policy, llm, generation_config: dict):
        self.classifier = classifier
        self.retriever = retriever
        self.policy = policy
        self.llm = llm
        self.max_tokens = generation_config["max_tokens"]

    def handle(self, case: dict) -> dict:
        intent, confidence = self.classifier.predict_with_confidence([case])[0]

        hits = self.retriever.search(case, same_intent=intent)
        similarity = max_similarity(hits)

        verdict = self.policy.decide(case, intent, confidence, similarity)

        result = {
            "case_id": case["case_id"],
            "conversation_id": case["conversation_id"],
            "message": case["message"],
            "intent": intent,
            "intent_confidence": round(confidence, 4),
            "retrieval_similarity": round(similarity, 4),
            "decision": verdict["decision"],
            "reason": verdict["reason"],
            "reasons": verdict["reasons"],
            "evidence": [
                {"case_id": h["case_id"], "similarity": round(h["similarity"], 4)}
                for h in hits
            ],
            "reply": None,
            "grounded": None,
            "reply_for": "human_review" if verdict["decision"] != AUTO else "customer",
        }

        draft = generate(self.llm, case, intent, hits, max_tokens=self.max_tokens)
        if draft is None:
            draft = DECLINE
        result["reply"] = draft["reply"]
        result["grounded"] = draft["sufficient_evidence"]
        result["evidence_used"] = draft["used_evidence"]
        result["generation_notes"] = draft["notes"]
        return result
