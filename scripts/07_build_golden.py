"""Step 6: build the golden evaluation set.

200 examples, sampled four ways because a purely random draw would be almost
all common intents and would quietly make macro F1 meaningless:

  150  stratified by LLM-predicted intent, so rare intents are represented
   30  lowest-confidence labels -- the genuinely ambiguous ones
   20  longest threads -- the cases where context actually matters

The labels written out here are LLM pre-labels, not ground truth. scripts/
07_review_golden.py turns them into a correction sheet; the verified file is
what evaluate.py reads. Anything the human changes is counted and reported.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from src.intents.taxonomy import Taxonomy

CASES = Path("data/processed/cases.jsonl")
CONVS = Path("data/processed/conversations.jsonl")
POOL = Path("data/processed/pool_labels.jsonl")
GOLDEN_DIR = Path("data/golden")
CONFIG = Path("configs/model.yaml")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def unresolved_hint(conv: dict) -> str:
    """Suggestion only. True = the thread ends on a customer turn.

    Deliberately an *outcome* observable, not a rule that resembles the
    escalation policy. If the suggestion were computed the same way the policy
    decides, the policy would score well against it by construction and the
    metric would be worthless. `starts_with_customer` is just "nobody answered
    the last thing they said", which the policy never looks at.
    """
    return "true" if conv["turns"][-1]["speaker"] == "customer" else "false"


def render_context(case: dict, limit: int = 6) -> str:
    parts = []
    for turn in case["context"][:-1][-limit:]:
        who = "C" if turn["speaker"] == "customer" else "T"
        parts.append(f"{who}: {turn['text'][:180]}")
    return " || ".join(parts) if parts else "(first message)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else settings["seed"]
    size = settings["data"]["golden_size"]

    taxonomy = Taxonomy()
    cases = {c["case_id"]: c for c in read_jsonl(CASES)}
    convs = {c["conversation_id"]: c for c in read_jsonl(CONVS)}
    pool = [r for r in read_jsonl(POOL) if r["case_id"] in cases]
    print(f"pool: {len(pool):,} labelled cases")

    rng = random.Random(seed)
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for row in pool:
        by_intent[row["intent"]].append(row)

    n_stratified = int(size * 0.75)
    n_ambiguous = int(size * 0.15)
    n_long = size - n_stratified - n_ambiguous

    # Proportional allocation with a floor, so a 1.7%-of-corpus intent still
    # gets enough examples for its per-class F1 to mean anything. The trim loop
    # is load-bearing: a plain proportional pass overshoots the budget, and
    # filling greedily in dict order starves whichever rare class happens to
    # sort last (it gave refund_request zero examples the first time).
    floor = 8
    total = len(pool)
    targets = {
        label: max(floor, round(n_stratified * len(rows) / total))
        for label, rows in by_intent.items()
    }
    while sum(targets.values()) > n_stratified:
        biggest = max(targets, key=lambda label: targets[label])
        if targets[biggest] <= floor:
            break
        targets[biggest] -= 1

    picked: list[dict] = []
    used: set[str] = set()

    for label, rows in by_intent.items():
        want = min(targets[label], len(rows))
        if want <= 0:
            continue
        for row in rng.sample(rows, want):
            picked.append(row)
            used.add(row["case_id"])

    ambiguous = sorted(
        (r for r in pool if r["case_id"] not in used),
        key=lambda r: r["label_confidence"],
    )[:n_ambiguous]
    for row in ambiguous:
        picked.append(row)
        used.add(row["case_id"])

    long_threads = sorted(
        (r for r in pool if r["case_id"] not in used),
        key=lambda r: -cases[r["case_id"]]["turn_index"],
    )[:n_long]
    for row in long_threads:
        picked.append(row)
        used.add(row["case_id"])

    picked = picked[:size]
    print(f"sampled {len(picked)}: {n_stratified} stratified, "
          f"{len(ambiguous)} ambiguous, {len(long_threads)} long-thread")

    spread = Counter(r["intent"] for r in picked)
    print("golden spread:")
    for label in taxonomy:
        print(f"  {label:24} {spread.get(label, 0):3}")

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    fields = [
        "case_id", "conversation_id", "message", "context",
        "llm_intent", "llm_confidence", "thread_ends_on_customer",
        "HUMAN_INTENT", "HUMAN_ESCALATE", "HUMAN_NOTES",
        "agent_reply",
    ]
    sheet = GOLDEN_DIR / "golden_review.csv"
    endings = {"true": 0, "false": 0}
    with sheet.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in sorted(picked, key=lambda r: r["intent"]):
            case = cases[row["case_id"]]
            hint = unresolved_hint(convs[case["conversation_id"]])
            endings[hint] += 1
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "conversation_id": case["conversation_id"],
                    "message": case["message"],
                    "context": render_context(case),
                    # Pre-filled so the reviewer corrects rather than starts
                    # cold. Clearing these to force a blind pass is the
                    # interesting variant if there is time.
                    "llm_intent": row["intent"],
                    "llm_confidence": f"{row['label_confidence']:.2f}",
                    "thread_ends_on_customer": hint,
                    "HUMAN_INTENT": row["intent"],
                    "HUMAN_ESCALATE": hint,
                    "HUMAN_NOTES": "",
                    "agent_reply": case["gold_reply"][:400],
                }
            )
    print(f"\nthread-ends-on-customer suggestion: {endings}")
    print(f"wrote {sheet}")

    (GOLDEN_DIR / "golden_case_ids.json").write_text(
        json.dumps(sorted(r["case_id"] for r in picked), indent=2), encoding="utf-8"
    )
    print(f"wrote {GOLDEN_DIR / 'golden_case_ids.json'}")


if __name__ == "__main__":
    main()
