"""Step 7: evaluate on the golden set and write every number the report cites.

Reads:
  data/golden/golden.jsonl      hand-verified intent + escalation labels
  outputs/model/                fitted classifiers from train.py
  data/processed/cases.jsonl    conversation context

Writes:
  outputs/predictions.jsonl     per-case agent output, the artefact to inspect
  outputs/metrics.json          everything the README and report quote
  outputs/figures/confusion_matrix.png
  data/golden/human_audit.csv   blind sheet for the judge-agreement study

Everything LLM-backed is cached, so a second run is seconds. `--fresh` forces
new API calls; `--no-judge` skips the judge to iterate on the rest.
"""

import argparse
import csv
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.agent import SupportAgent
from src.escalation import AUTO, ESCALATE, EscalationPolicy
from src.evaluation.judge import DIMENSIONS, judge_reply
from src.evaluation.metrics import escalation_metrics, intent_metrics
from src.intents.taxonomy import Taxonomy
from src.llm.client import LLM
from src.retrieval.index import Retriever

CASES = Path("data/processed/cases.jsonl")
GOLDEN = Path("data/golden/golden.jsonl")
MODEL = Path("outputs/model/intent_classifier.joblib")
CONFIG = Path("configs/model.yaml")
PREDICTIONS = Path("outputs/predictions.jsonl")
METRICS = Path("outputs/metrics.json")
FIGURE = Path("outputs/figures/confusion_matrix.png")
AUDIT = Path("data/golden/human_audit.csv")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def plot_confusion(matrix: list[list[int]], labels: list[str]) -> None:
    arr = np.array(matrix)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("golden label")
    ax.set_title("Intent confusion (golden set)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if arr[i, j]:
                ax.text(
                    j, i, str(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > arr.max() / 2 else "black",
                    fontsize=8,
                )
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=110)
    plt.close(fig)
    print(f"wrote {FIGURE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="bypass the LLM cache")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = settings["seed"]
    taxonomy = Taxonomy()

    golden = read_jsonl(GOLDEN)
    cases = {c["case_id"]: c for c in read_jsonl(CASES)}
    golden_cases = [cases[g["case_id"]] for g in golden]
    print(f"golden set: {len(golden_cases)} cases")

    y_true_intent = [g["intent"] for g in golden]
    y_true_escalate = [g["escalate"] for g in golden]

    bundle = joblib.load(MODEL)
    models = bundle["models"]
    selected = bundle["selected"]
    print(f"selected classifier: {selected}")

    metrics: dict = {
        "golden_size": len(golden_cases),
        "selected_classifier": selected,
        "golden_label_source": golden[0]["label_source"],
    }

    # ---- baselines on the golden set -------------------------------------
    baselines = {"majority": bundle["majority"], "keyword": bundle["keyword"], **models}
    metrics["intent"] = {}
    for name, model in baselines.items():
        preds = model.predict(golden_cases)
        metrics["intent"][name] = intent_metrics(y_true_intent, preds, list(taxonomy))
        m = metrics["intent"][name]
        print(f"  {name:22} acc {m['accuracy']:.3f}  macroF1 {m['macro_f1']:.3f}")

    system_preds = models[selected].predict(golden_cases)
    plot_confusion(metrics["intent"][selected]["confusion_matrix"], list(taxonomy))

    # ---- full agent over the golden set ----------------------------------
    llm = LLM()
    retriever = Retriever(read_jsonl(CASES), top_k=settings["retrieval"]["top_k"])
    policy = EscalationPolicy(settings["escalation"])
    agent = SupportAgent(models[selected], retriever, policy, llm, settings["generation"])

    print(f"\nrunning agent over {len(golden_cases)} cases...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(agent.handle, golden_cases))
    print(llm.stats())

    with PREDICTIONS.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {PREDICTIONS}")

    # ---- intent / escalation metrics -------------------------------------
    metrics["intent"]["agent"] = intent_metrics(
        y_true_intent, [r["intent"] for r in results], list(taxonomy)
    )
    metrics["escalation"] = escalation_metrics(
        y_true_escalate, [r["decision"] == ESCALATE for r in results]
    )
    esc = metrics["escalation"]
    print(
        f"\nescalation: F1 {esc['f1']:.3f}  precision {esc['precision']:.3f}  "
        f"recall {esc['recall']:.3f}"
    )
    print(f"  FALSE AUTO-HANDLE RATE {esc['false_auto_handle_rate']:.3f}")

    # A trivial always-escalate system, as the reference point for that number.
    metrics["escalation_always"] = escalation_metrics(y_true_escalate, [True] * len(results))

    metrics["grounded"] = {
        "sufficient_evidence_rate": float(
            np.mean([bool(r["grounded"]) for r in results])
        ),
        "mean_retrieval_similarity": float(
            np.mean([r["retrieval_similarity"] for r in results])
        ),
        "no_similarity_found": int(
            sum(1 for r in results if r["retrieval_similarity"] == 0.0)
        ),
    }
    print(f"\nevidence judged sufficient: "
          f"{metrics['grounded']['sufficient_evidence_rate']:.1%}")

    decision_counts = Counter(r["decision"] for r in results)
    metrics["decisions"] = dict(decision_counts)
    print(f"decisions: {dict(decision_counts)}")

    # ---- LLM judge --------------------------------------------------------
    if not args.no_judge:
        judge_llm = LLM(model=settings.get("judge", {}).get("model")
                        or __import__("os").environ.get("LLM_JUDGE_MODEL", "glm-5.3"))
        print(f"\njudging with {judge_llm.model}...")

        # Judge only where a reply was actually drafted; scoring an empty
        # refusal tells you nothing about reply quality.
        to_judge = [r for r in results if r["reply"]]
        index = {r["case_id"]: c for r, c in zip(results, golden_cases)}

        def run_judge(row):
            case = index[row["case_id"]]
            evidence = [
                {"case_id": e["case_id"], "customer_message": "", "agent_reply": ""}
                for e in row["evidence"]
            ]
            # pull the real evidence text back out of the retriever so the
            # judge sees exactly what the generator saw
            hits = retriever.search(case, same_intent=row["intent"])
            return judge_reply(
                judge_llm, case, row["intent"], hits, row["reply"],
                max_tokens=settings["judge"]["max_tokens"],
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            scores = list(pool.map(run_judge, to_judge))

        scored = [(r, s) for r, s in zip(to_judge, scores) if s]
        print(f"judged {len(scored)}/{len(to_judge)}  ({judge_llm.stats()})")

        if scored:
            metrics["judge"] = {
                "model": judge_llm.model,
                "n": len(scored),
                "means": {
                    dim: float(np.mean([s[dim] for _, s in scored]))
                    for dim in DIMENSIONS
                },
                "overall_mean": float(np.mean([s["mean"] for _, s in scored])),
                "low_groundedness_rate": float(
                    np.mean([s["groundedness"] <= 2 for _, s in scored])
                ),
                "failed_to_parse": len(to_judge) - len(scored),
            }
            for dim, value in metrics["judge"]["means"].items():
                print(f"  {dim:16} {value:.2f}")
            print(f"  overall          {metrics['judge']['overall_mean']:.2f}")

            with (Path("outputs") / "judge_results.jsonl").open("w", encoding="utf-8") as fh:
                for row, score in scored:
                    fh.write(json.dumps({"case_id": row["case_id"], **score},
                                        ensure_ascii=False) + "\n")

            # Blind sheet: reply + context, no judge scores anywhere on it.
            # Human scores already on it are carried across, because this file
            # is the one artefact here that cannot be regenerated -- re-running
            # evaluate after someone has spent an hour scoring must not wipe
            # that work. The sample is seeded, so the ids line up.
            scored_before = {}
            if AUDIT.exists():
                with AUDIT.open(encoding="utf-8", newline="") as fh:
                    for old in csv.DictReader(fh):
                        if str(old.get("HUMAN_groundedness") or "").strip():
                            scored_before[old["case_id"]] = old

            rng = random.Random(seed)
            audit_size = min(settings["data"]["human_audit_size"], len(scored))
            sample = rng.sample(scored, audit_size)
            AUDIT.parent.mkdir(parents=True, exist_ok=True)
            with AUDIT.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    ["case_id", "customer_message", "draft_reply"]
                    + [f"HUMAN_{d}" for d in DIMENSIONS] + ["HUMAN_NOTES"]
                )
                for row, _ in sample:
                    case = index[row["case_id"]]
                    kept = scored_before.get(row["case_id"], {})
                    writer.writerow(
                        [row["case_id"], case["message"], row["reply"]]
                        + [kept.get(f"HUMAN_{d}", "") for d in DIMENSIONS]
                        + [kept.get("HUMAN_NOTES", "")]
                    )
            carried = len(scored_before)
            print(f"wrote {AUDIT} ({audit_size} rows, judge scores withheld"
                  + (f", {carried} existing human scores carried over" if carried else "")
                  + ")")

    METRICS.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if METRICS.exists():
        existing = json.loads(METRICS.read_text(encoding="utf-8"))
    existing["eval"] = metrics
    METRICS.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nwrote {METRICS}")


if __name__ == "__main__":
    main()
