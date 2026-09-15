"""Step 4: weak-label a training pool.

There is no labelled training data in this dataset, so the training set is
LLM-labelled and the golden set is the hand-verified one. Keeping those two
separate is the whole point -- see DECISIONS.md #7. The cost of this is that
the classifier is partly learning to imitate the labeller, which is stated
plainly in the report's limitations.

Run `--limit 20` first to smoke-test the prompt before spending the full run.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from src.intents.labelling import label_cases
from src.intents.taxonomy import Taxonomy
from src.llm.client import LLM

CASES = Path("data/processed/cases.jsonl")
OUT = Path("data/processed/pool_labels.jsonl")
CONFIG = Path("configs/model.yaml")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pool_size = settings["data"]["pool_size"]

    with CASES.open(encoding="utf-8") as fh:
        cases = [json.loads(line) for line in fh]

    rng = random.Random(args.seed)
    rng.shuffle(cases)
    cases = cases[: pool_size if args.limit is None else args.limit]
    print(f"labelling {len(cases):,} cases")

    taxonomy = Taxonomy()
    llm = LLM()
    labelled, failed = label_cases(
        llm, cases, taxonomy, batch_size=args.batch_size, workers=args.workers
    )

    print(f"labelled {len(labelled):,}, failed {len(failed):,}")
    print(llm.stats())

    counts = Counter(row["intent"] for row in labelled)
    total = sum(counts.values()) or 1
    print("\nintent distribution:")
    for label in taxonomy:
        n = counts.get(label, 0)
        print(f"  {label:24} {n:5,}  {n / total:6.1%}")

    low = sum(1 for row in labelled if row["confidence"] < 0.6)
    print(f"\nconfidence < 0.6: {low:,} ({low / max(len(labelled), 1):.1%})")

    by_id = {case["case_id"]: case for case in cases}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for row in labelled:
            case = by_id[row["case_id"]]
            fh.write(
                json.dumps(
                    {
                        "case_id": row["case_id"],
                        "conversation_id": case["conversation_id"],
                        "intent": row["intent"],
                        "label_confidence": row["confidence"],
                        "label_source": "llm",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
