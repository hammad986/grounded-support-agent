"""Step 5: train the intent classifier against two baselines.

Everything here is scored on a dev split carved out of the LLM-labelled pool,
grouped by conversation so that two cases from the same thread cannot land on
opposite sides. Cases from one thread are not independent -- a thread's second
message is a near-paraphrase of its first -- and an ungrouped split leaks and
inflates the score.

The golden set is never touched here. It is read once, by scripts/evaluate.py.
"""

import json
import random
from collections import Counter
from pathlib import Path

import joblib
import yaml
from sklearn.model_selection import GroupShuffleSplit

from src.intents.classifier import (
    IntentClassifier,
    KeywordBaseline,
    MajorityBaseline,
    message_only,
    with_context,
)
from src.evaluation.metrics import intent_metrics
from src.intents.taxonomy import Taxonomy

CASES = Path("data/processed/cases.jsonl")
POOL = Path("data/processed/pool_labels.jsonl")
GOLDEN_IDS = Path("data/golden/golden_case_ids.json")
MODEL_OUT = Path("outputs/model")
METRICS_OUT = Path("outputs/metrics.json")
CONFIG = Path("configs/model.yaml")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_training_set() -> tuple[list[dict], list[str], list[str]]:
    cases = {c["case_id"]: c for c in read_jsonl(CASES)}
    pool = read_jsonl(POOL)

    held_out = set()
    if GOLDEN_IDS.exists():
        held_out = set(json.loads(GOLDEN_IDS.read_text(encoding="utf-8")))
        print(f"excluding {len(held_out)} golden cases from training")

    rows = [r for r in pool if r["case_id"] in cases and r["case_id"] not in held_out]
    return (
        [cases[r["case_id"]] for r in rows],
        [r["intent"] for r in rows],
        [cases[r["case_id"]]["conversation_id"] for r in rows],
    )


def main() -> None:
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = settings["seed"]
    taxonomy = Taxonomy()

    cases, labels, groups = load_training_set()
    print(f"training pool: {len(cases):,} cases")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, dev_idx = next(splitter.split(cases, labels, groups))

    train_cases = [cases[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    dev_cases = [cases[i] for i in dev_idx]
    dev_labels = [labels[i] for i in dev_idx]
    print(f"train {len(train_cases):,} / dev {len(dev_cases):,}")

    overlap = set(groups[i] for i in train_idx) & set(groups[i] for i in dev_idx)
    assert not overlap, f"conversation leakage: {len(overlap)} threads in both splits"

    counts = Counter(train_labels)
    print("train label spread:", dict(counts.most_common()))

    results = {}
    models = {}

    print("\n--- majority class ---")
    majority = MajorityBaseline().fit(train_cases, train_labels)
    results["majority"] = intent_metrics(
        dev_labels, majority.predict(dev_cases), list(taxonomy)
    )
    print(f"  accuracy {results['majority']['accuracy']:.3f}  "
          f"macro F1 {results['majority']['macro_f1']:.3f}")

    print("\n--- keyword overlap ---")
    keyword = KeywordBaseline(taxonomy.example_map()).fit(train_cases, train_labels)
    results["keyword"] = intent_metrics(
        dev_labels, keyword.predict(dev_cases), list(taxonomy)
    )
    print(f"  accuracy {results['keyword']['accuracy']:.3f}  "
          f"macro F1 {results['keyword']['macro_f1']:.3f}")

    for name, builder in [
        ("tfidf_message_only", message_only),
        ("tfidf_with_context", with_context),
    ]:
        print(f"\n--- {name} ---")
        model = IntentClassifier(settings["classifier"], text_builder=builder)
        model.fit(train_cases, train_labels)
        preds = model.predict(dev_cases)
        results[name] = intent_metrics(dev_labels, preds, list(taxonomy))
        models[name] = model
        print(f"  accuracy {results[name]['accuracy']:.3f}  "
              f"macro F1 {results[name]['macro_f1']:.3f}  "
              f"weighted F1 {results[name]['weighted_f1']:.3f}")

    best_name = max(
        ["tfidf_message_only", "tfidf_with_context"],
        key=lambda n: results[n]["macro_f1"],
    )
    print(f"\ncontext helps: {results['tfidf_with_context']['macro_f1'] > results['tfidf_message_only']['macro_f1']}")
    print(f"selected: {best_name}")

    MODEL_OUT.mkdir(parents=True, exist_ok=True)

    # Persist every fitted model, not just the winner: evaluate.py scores them
    # all on the golden set and refitting there would be both slower and a
    # chance for the two scripts to disagree about what was trained.
    joblib.dump(
        {
            "majority": majority,
            "keyword": keyword,
            "models": models,
            "selected": best_name,
            "labels": list(taxonomy),
        },
        MODEL_OUT / "intent_classifier.joblib",
    )
    print(f"wrote {MODEL_OUT / 'intent_classifier.joblib'}")

    # Merged into whatever evaluate.py has already written rather than
    # overwriting it, so `make train` after `make evaluate` does not wipe the
    # golden-set numbers off the end of the report.
    payload = {
        "dev": results,
        "selected": best_name,
        "n_train": len(train_cases),
        "n_dev": len(dev_cases),
        "train_label_counts": dict(counts),
    }
    existing = {}
    if METRICS_OUT.exists():
        existing = json.loads(METRICS_OUT.read_text(encoding="utf-8"))
    existing.pop("dev_split", None)  # superseded by "dev"
    existing.update(payload)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"wrote {METRICS_OUT}")


if __name__ == "__main__":
    main()
