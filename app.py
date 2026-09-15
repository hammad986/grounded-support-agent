"""Streamlit demo.

    streamlit run app.py

Deliberately thin: it calls the same SupportAgent the CLI and the evaluation
harness call. A demo that reimplements the pipeline is a demo that lies about
what the pipeline does.
"""

import json
from pathlib import Path

import joblib
import streamlit as st
import yaml

from src.agent import SupportAgent
from src.data.cases import case_from_message
from src.escalation import AUTO, EscalationPolicy
from src.llm.client import LLM, LLMError
from src.retrieval.index import Retriever

CONFIG = Path("configs/model.yaml")
MODEL = Path("outputs/model/intent_classifier.joblib")
CASES = Path("data/processed/cases.jsonl")

EXAMPLES = [
    "My delivery was due between 7 and 8pm and it still hasn't turned up. This is the third time.",
    "Found mould on the grapes I bought yesterday, absolutely disgusting",
    "How long does a refund take to show on my card?",
    "is this gravy vegan? can't tell from the label",
    "big thanks to the staff at the Beckton store, really helpful today",
]


@st.cache_resource(show_spinner="loading agent...")
def load_agent():
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    bundle = joblib.load(MODEL)
    corpus = [json.loads(line) for line in CASES.open(encoding="utf-8")]
    return SupportAgent(
        bundle["models"][bundle["selected"]],
        Retriever(corpus, top_k=settings["retrieval"]["top_k"]),
        EscalationPolicy(settings["escalation"]),
        LLM(),
        settings["generation"],
    ), settings


st.set_page_config(page_title="Tesco support agent", page_icon="🛒", layout="wide")
st.title("Tesco support agent")
st.caption(
    "Classify intent, draft a grounded reply, decide whether a human should take it. "
    "Grounded in real historical replies from the Customer Support on Twitter dataset."
)

if not MODEL.exists():
    st.error("No trained model. Run `python scripts/train.py` first.")
    st.stop()

try:
    agent, settings = load_agent()
except LLMError as exc:
    st.error(f"LLM not configured: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("Try one")
    for example in EXAMPLES:
        if st.button(example[:58] + ("..." if len(example) > 58 else ""), use_container_width=True):
            st.session_state["message"] = example

message = st.text_area(
    "Customer message",
    value=st.session_state.get("message", ""),
    height=110,
    placeholder="e.g. my click and collect order still isn't ready",
)

if st.button("Analyse", type="primary") and message.strip():
    case = case_from_message(message)
    with st.spinner("thinking..."):
        result = agent.handle(case)

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Decision")
        if result["decision"] == AUTO:
            st.success(f"**AUTO-HANDLE** — {result['intent']}")
        else:
            st.warning("**ESCALATE TO HUMAN**")

        st.metric("intent", result["intent"])
        st.metric("intent confidence", f"{result['intent_confidence']:.0%}")
        st.metric("best evidence similarity", f"{result['retrieval_similarity']:.2f}")

        if result["reasons"]:
            st.markdown("**Why it escalated**")
            for reason in result["reasons"]:
                st.markdown(f"- {reason}")

        reply_ok = result["grounded"]
        st.markdown(
            f"Evidence sufficient for a grounded reply: "
            f"{'yes' if reply_ok else '**no**'}"
        )

    with right:
        st.subheader("Draft reply" if result["decision"] == AUTO else "Draft for the human")
        if result["reply"]:
            st.info(result["reply"])
        else:
            st.warning("No reply drafted — not enough evidence to ground one.")
        st.caption(f"intended for: {result['reply_for']}")

    st.subheader(f"Evidence ({len(result['evidence'])} historical replies retrieved)")
    if not result["evidence"]:
        st.write("Nothing similar found in Tesco's reply history.")
    for item in result["evidence"]:
        with st.expander(f"{item['case_id']} — similarity {item['similarity']:.2f}"):
            st.write("see data/processed/cases.jsonl for the full exchange")

    with st.expander("Raw result JSON"):
        st.json(result)
