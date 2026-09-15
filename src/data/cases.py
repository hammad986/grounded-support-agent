"""Threads -> conversation records -> decision cases.

A *case* is one customer message that actually got an agent reply, together
with everything said before it in that thread. That is the unit the agent
operates on: given the conversation so far, classify intent, draft a reply,
decide escalate.

Emitting one row per conversation would throw away most of the data. A
four-turn thread contains two separate customer asks, and the second one only
makes sense in the context of the first. So a thread yields one case per
inbound message that was answered.

Caveat this creates: cases from one thread are not independent. Splitting
must be grouped by conversation_id or the same thread leaks across train and
test.
"""

import pandas as pd

from .cleaning import normalise, same_speaker_runs


def build_conversations(df: pd.DataFrame, brand: str) -> list[dict]:
    """df must already carry a `comp` column from thread_labels()."""
    mine = df.loc[df["author_id"] == brand, "comp"].unique()
    sub = df[df["comp"].isin(mine)].sort_values(["comp", "created_at"], kind="stable")

    out = []
    for comp, group in sub.groupby("comp", sort=False):
        turns = []
        for row in group.itertuples():
            cleaned = normalise(row.text)
            turns.append(
                {
                    "speaker": "customer" if row.inbound else "agent",
                    "at": row.created_at.isoformat(),
                    **cleaned,
                }
            )
        turns = same_speaker_runs(turns)
        out.append(
            {
                "conversation_id": f"t{comp}",
                "brand": brand,
                "started_at": turns[0]["at"],
                "n_turns": len(turns),
                "turns": turns,
            }
        )
    return out


def extract_cases(conv: dict) -> list[dict]:
    """Every customer message in the thread that has an agent reply after it."""
    turns = conv["turns"]
    cases = []
    for i, turn in enumerate(turns):
        if turn["speaker"] != "customer":
            continue
        if i + 1 >= len(turns) or turns[i + 1]["speaker"] != "agent":
            continue

        history = turns[: i + 1]
        prior = [t for t in turns[:i] if t["speaker"] == "customer"]
        cases.append(
            {
                "case_id": f"{conv['conversation_id']}_m{i}",
                "conversation_id": conv["conversation_id"],
                "brand": conv["brand"],
                "message": turn["text"],
                "message_raw": turn["raw_text"],
                "at": turn["at"],
                "conversation_started_at": conv["started_at"],
                "context": [
                    {"speaker": t["speaker"], "text": t["text"], "had_url": t["had_url"]}
                    for t in history
                ],
                "gold_reply": turns[i + 1]["text"],
                "gold_reply_raw": turns[i + 1]["raw_text"],
                "had_url": turn["had_url"],
                "turn_index": i,
                "is_first_message": i == 0,
                "n_prior_customer_turns": len(prior),
            }
        )
    return cases


def case_from_message(text: str, history: list[dict] | None = None) -> dict:
    """Build a case from an ad-hoc message, for the CLI and the demo.

    Goes through the same normalisation as the corpus so what you see in the
    demo is what the classifier was trained on.
    """
    cleaned = normalise(text)
    turns = []
    for i, turn in enumerate(history or []):
        speaker = turn.get("speaker", "customer" if i % 2 == 0 else "agent")
        turns.append(
            {
                "speaker": speaker,
                "at": turn.get("at", ""),
                **normalise(turn.get("text", "")),
            }
        )
    turns.append({"speaker": "customer", "at": "", **cleaned})
    return {
        "case_id": "adhoc",
        "conversation_id": "adhoc",
        "brand": "Tesco",
        "message": cleaned["text"],
        "message_raw": cleaned["raw_text"],
        "context": [
            {"speaker": t["speaker"], "text": t["text"], "had_url": t["had_url"]}
            for t in turns
        ],
        "gold_reply": "",
        "gold_reply_raw": "",
        "had_url": cleaned["had_url"],
        "turn_index": len(turns) - 1,
        "is_first_message": len(turns) == 1,
        "n_prior_customer_turns": sum(
            1 for t in turns[:-1] if t["speaker"] == "customer"
        ),
    }


def rejection_reason(
    conv: dict, min_turns: int = 2, max_turns: int = 40
) -> str | None:
    """Why a thread is unusable, or None if it is fine.

    Deliberately loose. Over-filtering here is the easy mistake: it looks like
    quality control but it quietly removes exactly the messy, hard cases the
    failure analysis needs. Only things that are unambiguously broken are cut.
    """
    if conv["n_turns"] < min_turns:
        return "too_short"
    if conv["n_turns"] > max_turns:
        return "thread_too_long"
    if not any(t["speaker"] == "agent" for t in conv["turns"]):
        return "no_agent_turn"
    if any(t["is_non_latin"] for t in conv["turns"]):
        return "non_latin"
    if not any(t["speaker"] == "customer" and t["text"] for t in conv["turns"]):
        return "empty_customer_text"
    return None
