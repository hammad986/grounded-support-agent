"""Step 6b: turn the reviewed sheet into the golden set.

Reads data/golden/golden_review.csv after a human has been through it and
writes data/golden/golden.jsonl. Also reports how often the human overrode the
LLM pre-label, which is the number that tells you how much the rest of the
evaluation can be trusted: if the labeller is wrong 30% of the time, a
classifier trained on its labels is learning the wrong thing.

Run with --accept-unreviewed to take the pre-labels as-is. That is a legitimate
shortcut but it must be stated in the report, and this script says so.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.intents.taxonomy import Taxonomy

GOLDEN_DIR = Path("data/golden")
SHEET = GOLDEN_DIR / "golden_review.csv"
OUT = GOLDEN_DIR / "golden.jsonl"
STATS = GOLDEN_DIR / "golden_label_stats.json"

TRUE = {"true", "yes", "y", "1", "t"}
FALSE = {"false", "no", "n", "0", "f", ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--accept-unreviewed",
        action="store_true",
        help="take LLM pre-labels as final without human correction",
    )
    args = ap.parse_args()

    if not SHEET.exists():
        raise SystemExit(f"missing {SHEET} — run scripts/07_build_golden.py first")

    taxonomy = Taxonomy()
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    print(f"read {len(rows)} rows from {SHEET}")

    records, problems = [], []
    corrections = Counter()
    escalate_counts = Counter()

    for row in rows:
        case_id = row["case_id"]
        intent = (row.get("HUMAN_INTENT") or row.get("llm_intent") or "").strip()
        if intent not in taxonomy.labels:
            problems.append(f"{case_id}: unknown intent {intent!r}")
            continue

        raw_esc = (row.get("HUMAN_ESCALATE") or "").strip().lower()
        if raw_esc in TRUE:
            escalate = True
        elif raw_esc in FALSE:
            escalate = False
        else:
            problems.append(f"{case_id}: unparseable HUMAN_ESCALATE {raw_esc!r}")
            continue

        if intent != (row.get("llm_intent") or "").strip():
            corrections[f"{row['llm_intent']} -> {intent}"] += 1
        escalate_counts[escalate] += 1

        records.append(
            {
                "case_id": case_id,
                "conversation_id": row["conversation_id"],
                "message": row["message"],
                "llm_intent": row["llm_intent"],
                "intent": intent,
                "escalate": escalate,
                "notes": row.get("HUMAN_NOTES", ""),
                "label_source": "llm_prelabel" if args.accept_unreviewed else "human_verified",
            }
        )

    if problems:
        print(f"\n{len(problems)} rows skipped:")
        for line in problems[:10]:
            print("  ", line)

    n_corrected = sum(corrections.values())
    stats = {
        "n": len(records),
        "corrected_by_human": n_corrected,
        "correction_rate": n_corrected / max(len(records), 1),
        "corrections": dict(corrections.most_common()),
        "escalate_true": escalate_counts[True],
        "escalate_false": escalate_counts[False],
        "label_source": "llm_prelabel" if args.accept_unreviewed else "human_verified",
    }

    with OUT.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\nwrote {OUT} ({len(records)} records)")
    print(f"human corrections to the LLM pre-label: {n_corrected} "
          f"({stats['correction_rate']:.1%})")
    if n_corrected:
        for pair, n in corrections.most_common(8):
            print(f"   {pair}: {n}")
    print(f"escalate: {escalate_counts[True]} true / {escalate_counts[False]} false")
    if args.accept_unreviewed:
        print("\nWARNING: labels are LLM pre-labels. Say so in the report.")
    print(f"wrote {STATS}")


if __name__ == "__main__":
    main()
