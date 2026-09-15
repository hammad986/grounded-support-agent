"""Human review app -- the two sheets that need a person, in one place.

    python -m streamlit run scripts/review.py

Tab 1: confirm or correct the intent + escalation label for each golden case.
Tab 2: score the 50 drafted replies on the judge's own rubric, blind.

This exists because 200 rows in a spreadsheet is genuinely slow: the context
column is a wall of text and the LLM's own guess is easy to just accept. Here
each case gets one screen, the guess is shown as a claim to be checked rather
than an answer to be approved, and every keystroke is written straight back to
the CSV so the session can be closed and resumed at any point.

Nothing here is automated on purpose. A machine-checked golden set measures
agreement with the machine, which is the one thing it must not do.
"""

import csv
from pathlib import Path

import streamlit as st

from src.evaluation.judge import DIMENSIONS
from src.intents.taxonomy import Taxonomy

GOLDEN = Path("data/golden/golden_review.csv")
AUDIT = Path("data/golden/human_audit.csv")

# The judge's anchors, verbatim from src/evaluation/judge.py. The whole value of
# the agreement study is that human and judge read the same scale, so the human
# has to see the same words the judge was given.
ANCHORS = {
    "groundedness": "5 every claim traceable to the evidence · 3 one detail unsupported · 1 invents policy",
    "correctness": "5 accurate and appropriate · 3 defensible but generic · 1 wrong or contradicts evidence",
    "helpfulness": "5 resolves it or gives a concrete next step · 3 acknowledges, vague · 1 non-answer",
    "actionability": "5 explicit specific next step · 3 implied step · 1 none",
    "tone": "5 warm, human, brief · 3 flat but polite · 1 cold or inappropriately cheerful",
}


def load(path: Path) -> tuple[list[dict], list[str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader), list(reader.fieldnames)


def save(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sheet(path: Path, key: str):
    """Rows + fieldnames held in session state so edits survive a rerun."""
    if key not in st.session_state:
        if not path.exists():
            st.error(f"{path} not found — run `python scripts/evaluate.py` first.")
            st.stop()
        rows, fields = load(path)
        st.session_state[key] = rows
        st.session_state[f"{key}_fields"] = fields
    return st.session_state[key], st.session_state[f"{key}_fields"]


def context_block(raw: str) -> None:
    """The context column is `speaker: text || speaker: text`. Render it as turns."""
    for turn in [t.strip() for t in raw.split("||") if t.strip()]:
        who, _, text = turn.partition(":")
        label = "Customer" if who.strip().upper().startswith("C") else "Tesco"
        st.markdown(f"**{label}:** {text.strip()}")


def goto(rows_len: int, key: str, new: int) -> None:
    st.session_state[key] = max(0, min(rows_len - 1, new))
    st.rerun()


def nav(rows_len: int, key: str) -> int:
    """Back / Next / jump-to. Returns the 0-based index to render."""
    if key not in st.session_state:
        st.session_state[key] = 0

    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("← Back", key=f"{key}_b", use_container_width=True):
        goto(rows_len, key, st.session_state[key] - 1)
    if c2.button("Next →", key=f"{key}_n", use_container_width=True):
        goto(rows_len, key, st.session_state[key] + 1)

    # Deliberately keyless. A keyed widget owns its own state, and writing the
    # index from a button then trips Streamlit's "cannot modify after the widget
    # is instantiated" guard. Without a key the widget's identity is derived from
    # `value`, so it re-initialises whenever the index moves and follows the
    # buttons -- while a value the user types still sticks, because then `value`
    # is unchanged and so is the identity.
    jump = c3.number_input("jump to #", 1, rows_len, value=st.session_state[key] + 1)
    st.session_state[key] = int(jump) - 1
    return st.session_state[key]


# --- tab 1: intent + escalation -------------------------------------------

def intent_review() -> None:
    rows, fields = sheet(GOLDEN, "golden")
    tax = Taxonomy()
    labels = list(tax)

    done = sum(1 for r in rows if str(r.get("HUMAN_INTENT") or "").strip())
    st.progress(done / len(rows), text=f"{done} of {len(rows)} reviewed")

    with st.expander("How to label — the two rules that decide the hard cases"):
        st.markdown(
            "- **Label by what the customer is ASKING FOR, not the underlying "
            "cause.** A mouldy sandwich with *\"I want my money back\"* is "
            "`refund_request`; the same sandwich with no ask is `product_quality`.\n"
            "- **Sarcasm is not praise.** *\"Thanks for ruining my Sunday\"* is a "
            "complaint — label the underlying problem.\n"
            "- **Escalate = yes** if a human should have seen this and the "
            "auto-reply would be wrong or harmful. Money, safety, legal, an "
            "angry customer on their third attempt.\n"
            "- The LLM's guess is a *suggestion*. Your job is to disagree with it "
            "when it is wrong — that disagreement rate is the number the report needs."
        )

    i = nav(len(rows), "gi")
    row = rows[i]

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"### Case {i + 1} — `{row['case_id']}`")
        st.markdown(f"**Message**  \n{row['message']}")
        if row.get("context"):
            st.markdown("**Context**")
            context_block(row["context"])
    with right:
        conf = float(row.get("llm_confidence") or 0)
        st.markdown("**The LLM guessed**")
        st.markdown(f"### `{row['llm_intent']}`")
        st.caption(f"confidence {conf:.2f}"
                   + ("  ← low, worth a close look" if conf < 0.6 else ""))
        if row.get("agent_reply"):
            st.markdown("**Tesco actually replied**")
            st.caption(row["agent_reply"][:600])

    st.divider()
    current = (row.get("HUMAN_INTENT") or "").strip()
    if current:
        st.success(f"Currently labelled `{current}`"
                   + (" — escalated" if row.get("HUMAN_ESCALATE") == "true" else ""))

    escalate = st.radio(
        "Should this reach a human?",
        ["no", "yes"],
        index=1 if row.get("HUMAN_ESCALATE") in ("true", "yes") else 0,
        horizontal=True,
        key=f"esc_{i}",
    )
    st.caption(
        "If the bot had auto-replied to this, would that be fine — or does a "
        "human need to see it? The sheet's starting values are a machine guess "
        "(`yes` wherever the thread ends on an unanswered customer turn), which "
        "is a different question. Set each one deliberately."
    )
    note = st.text_input("Note (optional)", value=row.get("HUMAN_NOTES", ""), key=f"note_{i}")

    st.markdown("**Pick the intent** — this saves and advances")
    cols = st.columns(4)
    for n, label in enumerate(labels):
        if cols[n % 4].button(label, key=f"btn_{i}_{label}", use_container_width=True):
            rows[i]["HUMAN_INTENT"] = label
            rows[i]["HUMAN_ESCALATE"] = escalate
            rows[i]["HUMAN_NOTES"] = note
            save(GOLDEN, rows, fields)
            goto(len(rows), "gi", i + 1)


# --- tab 2: reply scoring --------------------------------------------------

def audit_review() -> None:
    rows, fields = sheet(AUDIT, "audit")
    # str() because the sliders write ints into session state while the CSV
    # round-trips them as text -- the same cell is a str on load and an int
    # after the first save.
    done = sum(1 for r in rows if str(r.get("HUMAN_groundedness") or "").strip())
    st.progress(done / len(rows), text=f"{done} of {len(rows)} scored")

    st.caption(
        "The judge's own scores are deliberately absent — score what you read, not "
        "what you expect. These 50 replies are the ones the agreement study "
        "compares against."
    )

    i = nav(len(rows), "ai")
    row = rows[i]

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"### Reply {i + 1} — `{row['case_id']}`")
        st.markdown("**Customer message**")
        st.info(row["customer_message"])
    with right:
        st.markdown("**Draft reply under evaluation**")
        st.success(row["draft_reply"])

    st.divider()
    scores = {}
    cols = st.columns(5)
    for n, dim in enumerate(DIMENSIONS):
        with cols[n]:
            st.markdown(f"**{dim}**")
            st.caption(ANCHORS[dim])
            existing = str(row.get(f"HUMAN_{dim}") or "").strip()
            scores[dim] = st.slider(
                dim, 1, 5, int(existing) if existing.isdigit() else 3,
                key=f"sl_{i}_{dim}", label_visibility="collapsed",
            )

    note = st.text_input("Note (optional)", value=row.get("HUMAN_NOTES", ""), key=f"an_{i}")
    if st.button("Save & next", type="primary"):
        for dim, value in scores.items():
            rows[i][f"HUMAN_{dim}"] = value
        rows[i]["HUMAN_NOTES"] = note
        save(AUDIT, rows, fields)
        goto(len(rows), "ai", i + 1)


def main() -> None:
    st.set_page_config(page_title="Golden set review", page_icon="📝", layout="wide")
    st.title("Golden set review")
    st.caption(
        "The two sheets a person has to fill in. Everything else in the pipeline is "
        "automated; these two are the measurement, and automating them would make "
        "them worthless."
    )
    tab1, tab2 = st.tabs(["1 · Intent + escalation (200 cases)", "2 · Reply scoring (50 replies)"])
    with tab1:
        intent_review()
    with tab2:
        audit_review()


if __name__ == "__main__":
    main()
