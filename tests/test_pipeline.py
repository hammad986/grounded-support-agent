"""Tests for the parts where a silent bug produces plausible-looking numbers.

Nothing here touches the network. Anything that would need an API call is
tested through its pure parser instead.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.cases import case_from_message, extract_cases, rejection_reason
from src.data.cleaning import normalise, same_speaker_runs
from src.data.conversations import thread_labels
from src.escalation import AUTO, ESCALATE, EscalationPolicy
from src.evaluation.judge import parse_scores
from src.evaluation.metrics import agreement, escalation_metrics, intent_metrics
from src.generation.reply import parse_reply
from src.intents.labelling import parse_batch
from src.intents.taxonomy import Taxonomy


def frame(rows):
    df = pd.DataFrame(
        rows,
        columns=["tweet_id", "author_id", "inbound", "created_at", "text",
                 "in_response_to_tweet_id"],
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


@pytest.fixture
def policy():
    return EscalationPolicy(
        {
            "min_intent_confidence": 0.45,
            "min_retrieval_similarity": 0.18,
            "repeat_contact_threshold": 3,
            "high_risk_terms": ["allergy", "solicitor"],
        }
    )


# --- conversation reconstruction -----------------------------------------

def test_thread_labels_group_a_reply_chain():
    # 1 <- 2 <- 3 all one thread; 4 is its own
    df = frame(
        [
            (1, "cust", True, "2020-01-01", "hi", None),
            (2, "Tesco", False, "2020-01-01", "hello", 1),
            (3, "cust", True, "2020-01-01", "still broken", 2),
            (4, "cust", True, "2020-01-01", "unrelated", None),
        ]
    )
    labels = thread_labels(df)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]


def test_thread_labels_tolerate_dangling_parents():
    # parent 999 was never captured in the dump
    df = frame([(10, "cust", True, "2020-01-01", "orphan", 999)])
    assert thread_labels(df).tolist() == [0]


# --- cleaning -------------------------------------------------------------

def test_normalise_keeps_raw_and_flags_url():
    out = normalise("Hi @Tesco my order is late https://t.co/abc")
    assert out["raw_text"] == "Hi @Tesco my order is late https://t.co/abc"
    assert "@Tesco" not in out["text"]
    assert "https" not in out["text"]
    assert out["had_url"] is True
    assert out["n_mentions"] == 1


def test_normalise_unifies_smart_quotes():
    # the whole point: otherwise "don't" and "don’t" become different features
    assert normalise("I don’t know")["text"] == normalise("I don't know")["text"]


def test_normalise_flags_non_latin():
    assert normalise("これはテスト")["is_non_latin"] is True
    assert normalise("hello there 😀")["is_non_latin"] is False


def test_same_speaker_runs_merge_numbered_replies():
    turns = [
        {"speaker": "agent", "text": "part one 1/2", "raw_text": "a", "had_url": False},
        {"speaker": "agent", "text": "part two 2/2", "raw_text": "b", "had_url": False},
        {"speaker": "customer", "text": "ok", "raw_text": "c", "had_url": False},
    ]
    merged = same_speaker_runs(turns)
    assert len(merged) == 2
    assert "part one" in merged[0]["text"] and "part two" in merged[0]["text"]


# --- case extraction ------------------------------------------------------

def conv(turns):
    return {
        "conversation_id": "t1",
        "brand": "Tesco",
        "started_at": "2020-01-01T00:00:00+00:00",
        "n_turns": len(turns),
        "turns": turns,
    }


def turn(speaker, text):
    return {
        "speaker": speaker, "text": text, "raw_text": text,
        "had_url": False, "n_mentions": 0, "is_non_latin": False, "at": "",
    }


def test_extract_cases_only_counts_answered_messages():
    c = conv([turn("customer", "a"), turn("agent", "b"), turn("customer", "c")])
    cases = extract_cases(c)
    assert len(cases) == 1
    assert cases[0]["message"] == "a"
    assert cases[0]["gold_reply"] == "b"
    assert cases[0]["is_first_message"] is True


def test_extract_cases_records_prior_contact_count():
    c = conv([
        turn("customer", "a"), turn("agent", "b"),
        turn("customer", "c"), turn("agent", "d"),
    ])
    second = extract_cases(c)[1]
    assert second["n_prior_customer_turns"] == 1
    assert len(second["context"]) == 3


def test_rejection_reason_flags_broken_threads():
    assert rejection_reason(conv([turn("customer", "only one")])) == "too_short"
    assert rejection_reason(conv([turn("customer", "a"), turn("customer", "b")])) == "no_agent_turn"
    bad = conv([turn("customer", "a"), turn("agent", "b")])
    bad["turns"][0]["is_non_latin"] = True
    assert rejection_reason(bad) == "non_latin"


def test_case_from_message_uses_same_normalisation():
    case = case_from_message("Hi @Tesco my order is late")
    assert "@Tesco" not in case["message"]
    assert case["conversation_id"] == "adhoc"


# --- taxonomy -------------------------------------------------------------

def test_taxonomy_loads_and_is_consistent():
    tax = Taxonomy()
    assert 8 <= len(tax) <= 12
    assert set(tax.order) == set(tax.labels)
    assert "other" in tax.labels
    assert tax.definition("refund_request")


# --- parsing (the silent-failure surface) ---------------------------------

def test_parse_batch_rejects_misnumbered_ids():
    tax = Taxonomy()
    good = '{"labels": [{"id": 1, "intent": "other", "confidence": 0.9}]}'
    assert parse_batch(good, 1, tax) is not None
    wrong_id = '{"labels": [{"id": 7, "intent": "other", "confidence": 0.9}]}'
    assert parse_batch(wrong_id, 1, tax) is None


def test_parse_batch_rejects_wrong_count_and_unknown_label():
    tax = Taxonomy()
    assert parse_batch('{"labels": []}', 1, tax) is None
    assert parse_batch(
        '{"labels": [{"id": 1, "intent": "not_a_label", "confidence": 0.9}]}', 1, tax
    ) is None


def test_parse_batch_handles_fenced_json():
    tax = Taxonomy()
    fenced = '```json\n{"labels": [{"id": 1, "intent": "other", "confidence": 0.5}]}\n```'
    assert parse_batch(fenced, 1, tax) == [{"intent": "other", "confidence": 0.5}]


def test_parse_reply_rejects_empty():
    assert parse_reply('{"reply": "", "sufficient_evidence": true}') is None
    ok = parse_reply('{"reply": "Sorry about that.", "sufficient_evidence": true}')
    assert ok["reply"] == "Sorry about that."


def test_parse_scores_rejects_out_of_range():
    assert parse_scores(
        '{"groundedness": 9, "correctness": 3, "helpfulness": 3, "actionability": 3, "tone": 3}'
    ) is None
    good = parse_scores(
        '{"groundedness": 4, "correctness": 5, "helpfulness": 4, '
        '"actionability": 5, "tone": 4, "reason": "fine"}'
    )
    assert good["mean"] == pytest.approx(4.4)


# --- escalation -----------------------------------------------------------

def test_low_confidence_escalates(policy):
    out = policy.decide({"context": [], "message": "hi"}, "other", 0.20, 0.9)
    assert out["decision"] == ESCALATE
    assert "confidence" in out["reason"]


def test_missing_evidence_escalates(policy):
    out = policy.decide({"context": [], "message": "hi"}, "other", 0.95, 0.01)
    assert out["decision"] == ESCALATE
    assert "ground a reply on" in out["reason"]


def test_payment_billing_always_escalates(policy):
    out = policy.decide({"context": [], "message": "charged twice"}, "payment_billing", 0.99, 0.9)
    assert out["decision"] == ESCALATE
    assert any("money" in r for r in out["reasons"])


def test_safety_language_escalates(policy):
    case = {"context": [], "message": "my son has a nut allergy and ate this"}
    out = policy.decide(case, "product_quality", 0.99, 0.9)
    assert out["decision"] == ESCALATE
    assert any("safety" in r for r in out["reasons"])


def test_clean_case_auto_handles(policy):
    case = {"context": [], "message": "where is my click and collect order", "n_prior_customer_turns": 0}
    out = policy.decide(case, "online_order_problem", 0.88, 0.62)
    assert out["decision"] == AUTO
    assert out["reason"] is None


def test_repeat_contact_escalates(policy):
    case = {"context": [], "message": "any update", "n_prior_customer_turns": 3}
    out = policy.decide(case, "delivery_problem", 0.9, 0.7)
    assert out["decision"] == ESCALATE
    assert any("3 times" in r for r in out["reasons"])


def test_every_escalation_states_a_reason(policy):
    """Auditability is a requirement, not a nicety."""
    out = policy.decide({"context": [], "message": "x"}, "other", 0.1, 0.0)
    assert out["decision"] == ESCALATE
    assert out["reason"] and out["reasons"]


# --- metrics --------------------------------------------------------------

def test_false_auto_handle_rate_is_the_dangerous_error():
    # 3 should have escalated, system auto-handled 1 of them
    m = escalation_metrics([True, True, True, False], [True, False, False, False])
    assert m["false_negative"] == 2
    assert m["false_auto_handle_rate"] == pytest.approx(2 / 3)
    assert m["over_escalation_rate"] == 0.0


def test_intent_metrics_macro_f1_punishes_ignoring_a_rare_class():
    y_true = ["common"] * 10 + ["rare"]
    y_pred = ["common"] * 11
    m = intent_metrics(y_true, y_pred, ["common", "rare"])
    assert m["accuracy"] == pytest.approx(10 / 11)
    # accuracy looks fine, macro F1 exposes the failure
    assert m["macro_f1"] < 0.55


def test_agreement_detects_systematic_judge_optimism():
    human = [1.0, 2.0, 3.0, 4.0, 5.0]
    shifted = [2.0, 3.0, 4.0, 5.0, 5.0]
    out = agreement(human, shifted)
    assert out["pearson"] > 0.9      # moves together...
    assert out["mean_bias"] > 0.5    # ...but is systematically generous
