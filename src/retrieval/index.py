"""Retrieval over historical agent replies.

This is the grounding step: before the agent drafts anything, find what Tesco
actually said to similar customers in the past. Whatever comes back is the only
thing the generator is allowed to treat as fact.

No vector database. The corpus is ~16k short documents; a sparse TF-IDF dot
product over that is single-digit milliseconds, adds no dependency, and is
deterministic, which a FAISS index with a tuned embedding model would not be.
If the corpus ever grows past ~1M rows this is the thing to replace.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Words that appear in nearly every reply and therefore carry no signal about
# which reply is relevant.
EXTRA_STOPWORDS = {
    "tesco", "hi", "hello", "thanks", "thank", "please", "sorry", "kind",
    "regards", "ty", "dmu", "dm", "help", "helpful", "get", "got", "would",
    "could", "can", "will", "know", "like", "just", "let", "us", "via",
}


class Retriever:
    def __init__(self, cases: list[dict], top_k: int = 5):
        self.top_k = top_k
        self.cases = cases
        self.vectorizer = TfidfVectorizer(
            stop_words=list(EXTRA_STOPWORDS),
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w']+\b",
        )
        docs = [self._document(c) for c in cases]
        self.matrix = self.vectorizer.fit_transform(docs)

    @staticmethod
    def _document(case: dict) -> str:
        """What gets indexed for a historical case.

        Both sides of the exchange: the customer's words so a query matches,
        and the agent's words because that is the content being retrieved.
        """
        return f"{case['message']} {case['gold_reply']}"

    @staticmethod
    def query_text(case: dict, history_turns: int = 3) -> str:
        """The incoming message plus recent context.

        A follow-up like "still nothing" retrieves garbage on its own; with the
        preceding turns attached it lands in the right neighbourhood.
        """
        tail = case.get("context", [])[-history_turns:]
        return " ".join(t["text"] for t in tail) or case["message"]

    def search(
        self,
        case: dict,
        k: int | None = None,
        same_intent: str | None = None,
    ) -> list[dict]:
        k = k or self.top_k
        query = self.vectorizer.transform([self.query_text(case)])
        scores = linear_kernel(query, self.matrix).ravel()

        # Never let a case retrieve its own thread -- that is the answer sheet.
        mask = np.array(
            [c["conversation_id"] != case["conversation_id"] for c in self.cases]
        )
        if same_intent is not None:
            intent_mask = np.array(
                [c.get("intent") == same_intent for c in self.cases]
            )
            # only fall back to the whole index if the intent slice is empty
            if intent_mask.any():
                mask &= intent_mask

        scores = np.where(mask, scores, -1.0)
        order = np.argsort(-scores)[:k]

        return [
            {
                "case_id": self.cases[i]["case_id"],
                "conversation_id": self.cases[i]["conversation_id"],
                "similarity": float(scores[i]),
                "customer_message": self.cases[i]["message"],
                "agent_reply": self.cases[i]["gold_reply"],
            }
            for i in order
            if scores[i] > 0
        ]


def max_similarity(hits: list[dict]) -> float:
    return hits[0]["similarity"] if hits else 0.0
