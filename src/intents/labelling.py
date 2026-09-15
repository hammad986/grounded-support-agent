"""LLM labelling of intent.

Two jobs share this module: weak-labelling a training pool, and pre-labelling
candidates for the golden set. Both go through the same prompt so a label means
the same thing in both places.

Batching exists purely for throughput. A batch that comes back with the wrong
number of labels, an unknown label, or misnumbered ids is discarded rather than
guessed at -- misaligned labels are silent poison, and the caller retries those
cases one at a time.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from .taxonomy import Taxonomy

SYSTEM = (
    "You label customer support messages sent to Tesco's UK Twitter support "
    "account. You output only JSON. You never invent labels outside the given list."
)

HEADER = """Label each customer message with exactly one intent from this list.

{labels}

Rules:
- Label by what the customer is ASKING FOR, not by the underlying cause. A
  mouldy sandwich with "I want my money back" is refund_request; the same
  sandwich with no ask is product_quality.
- Sarcastic thanks ("thanks for ruining my Sunday") is NOT feedback_praise.
  Label the underlying problem.
- short follow-ups like "still nothing" are labelled using the CONTEXT line.
- Use "other" only when nothing else fits.

Messages:
{items}

Reply with JSON only, no prose:
{{"labels": [{{"id": 1, "intent": "<label>", "confidence": 0.0-1.0}}, ...]}}
One entry per message, ids exactly as given."""


def format_context(case: dict, max_turns: int = 3) -> str:
    history = case.get("context", [])[:-1]
    if not history:
        return "first message in the thread"
    bits = []
    for turn in history[-max_turns:]:
        who = "customer" if turn["speaker"] == "customer" else "agent"
        bits.append(f"{who}: {turn['text'][:160]}")
    return " | ".join(bits)


def build_prompt(cases: list[dict], taxonomy: Taxonomy) -> str:
    items = []
    for i, case in enumerate(cases, start=1):
        items.append(
            f'[{i}] MESSAGE: "{case["message"][:400]}"\n'
            f'    CONTEXT: {format_context(case)}'
        )
    return HEADER.format(
        labels=taxonomy.as_prompt_block(), items="\n".join(items)
    )


def parse_batch(raw: str, n_expected: int, taxonomy: Taxonomy) -> list[dict] | None:
    """None means the batch is unusable and the caller should fall back."""
    text = raw.strip()
    if text.startswith("```"):
        start, end = text.find("{"), text.rfind("}")
        text = text[start : end + 1]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    rows = payload.get("labels")
    if not isinstance(rows, list) or len(rows) != n_expected:
        return None

    out = []
    for expected_id, row in enumerate(rows, start=1):
        if row.get("id") != expected_id:
            return None
        if row.get("intent") not in taxonomy.labels:
            return None
        try:
            confidence = float(row.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        out.append(
            {"intent": row["intent"], "confidence": min(max(confidence, 0.0), 1.0)}
        )
    return out


def label_batch(llm, cases: list[dict], taxonomy: Taxonomy) -> list[dict] | None:
    # Budget is dominated by hidden reasoning, roughly 600 tokens per message
    # and highly variable. Under-funding it does not truncate the answer, it
    # returns nothing but the thinking block, so this is deliberately generous.
    raw = llm.complete(
        build_prompt(cases, taxonomy),
        system=SYSTEM,
        max_tokens=500 + 900 * len(cases),
    )
    return parse_batch(raw, len(cases), taxonomy)


def label_cases(
    llm, cases: list[dict], taxonomy: Taxonomy, batch_size: int = 5, workers: int = 6
) -> tuple[list[dict], list[dict]]:
    """Returns (labelled, failed). Labelled rows carry the case_id."""
    batches = [
        cases[i : i + batch_size] for i in range(0, len(cases), batch_size)
    ]

    def run(batch):
        try:
            return label_batch(llm, batch, taxonomy)
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, batches))

    labelled, retry = [], []
    for batch, result in zip(batches, results):
        if result is None:
            retry.extend(batch)
            continue
        for case, row in zip(batch, result):
            labelled.append({**row, "case_id": case["case_id"]})

    # Batches that failed parsing get a second pass one case at a time. Worth
    # it -- a batch is all-or-nothing, so a single bad row costs ten labels.
    # This pass runs concurrent too: done serially it was the slowest part of
    # the whole labelling run by a wide margin.
    failed = []
    if retry:
        def retry_one(case):
            try:
                single = label_batch(llm, [case], taxonomy)
            except Exception:  # noqa: BLE001
                return None
            return {**single[0], "case_id": case["case_id"]} if single else None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for case, row in zip(retry, pool.map(retry_one, retry)):
                if row:
                    labelled.append(row)
                else:
                    failed.append(case)

    return labelled, failed
