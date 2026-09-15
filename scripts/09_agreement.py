"""Step 8: LLM judge vs human agreement.

The judge is only a measurement instrument if it agrees with a human on the
same material. This joins the blind audit sheet (filled in by hand) against the
judge's scores and reports how well they line up.

A high Pearson r is not sufficient on its own. Two raters can correlate
strongly while one is systematically a point more generous, which is why the
mean bias and the quadratic weighted kappa are reported alongside it.

    python scripts/09_agreement.py --dry-run     # check the sheet parses
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.evaluation.judge import DIMENSIONS
from src.evaluation.metrics import agreement

AUDIT = Path("data/golden/human_audit.csv")
JUDGE = Path("outputs/judge_results.jsonl")
METRICS = Path("outputs/metrics.json")


def load_human(path: Path) -> dict[str, dict[str, float]]:
    out, problems = {}, []
    for row in csv.DictReader(path.open(encoding="utf-8")):
        scores = {}
        for dim in DIMENSIONS:
            raw = (row.get(f"HUMAN_{dim}") or "").strip()
            if not raw:
                continue
            try:
                scores[dim] = float(raw)
            except ValueError:
                problems.append(f"{row.get('case_id')}: {dim}={raw!r} not a number")
        if scores:
            out[row["case_id"]] = scores
    if problems:
        print(f"{len(problems)} unparseable cells (ignored):")
        for line in problems[:5]:
            print("  ", line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not AUDIT.exists():
        raise SystemExit(f"missing {AUDIT} — run scripts/evaluate.py first")

    human = load_human(AUDIT)
    print(f"human scores: {len(human)} cases")

    if not human:
        raise SystemExit(
            "no human scores found. Open data/golden/human_audit.csv and fill in the "
            "HUMAN_* columns."
        )

    judged = {}
    if JUDGE.exists():
        for line in JUDGE.open(encoding="utf-8"):
            row = json.loads(line)
            judged[row["case_id"]] = row

    paired_h, paired_j, per_dim = [], [], {d: ([], []) for d in DIMENSIONS}

    for case_id, scores in human.items():
        dims = [d for d in DIMENSIONS if d in scores]
        if not dims:
            continue
        h_mean = float(np.mean([scores[d] for d in dims]))
        paired_h.append(h_mean)
        j = judged.get(case_id)
        paired_j.append(float(j["mean"]) if j else np.nan)

        if j:
            for d in dims:
                per_dim[d][0].append(scores[d])
                per_dim[d][1].append(float(j[d]))

    usable = [(h, j) for h, j in zip(paired_h, paired_j) if not np.isnan(j)]
    print(f"paired with judge scores: {len(usable)}")

    if args.dry_run:
        print("dry run; nothing written")
        return
    if len(usable) < 3:
        raise SystemExit("need at least 3 paired scores")

    overall = agreement([h for h, _ in usable], [j for _, j in usable])
    result = {"overall": overall, "per_dimension": {}}
    for dim, (hs, js) in per_dim.items():
        if len(hs) >= 3 and not any(np.isnan(js)):
            result["per_dimension"][dim] = agreement(hs, js)

    payload = {
        "n": overall["n"],
        "pearson": overall["pearson"],
        "spearman": overall["spearman"],
        "cohen_kappa": overall["cohen_kappa"],
        "quadratic_weighted_kappa": overall["quadratic_weighted_kappa"],
        "exact_agreement": overall["exact_agreement"],
        "within_one_point": overall["within_one_point"],
        "mean_human": overall["mean_human"],
        "mean_judge": overall["mean_judge"],
        "mean_bias": overall["mean_bias"],
        "per_dimension": result["per_dimension"],
    }

    existing = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    existing["agreement"] = payload
    METRICS.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(f"\noverall: r={overall['pearson']:.3f}  rho={overall['spearman']:.3f}  "
          f"kappa={overall['cohen_kappa']:.3f}  qwk={overall['quadratic_weighted_kappa']:.3f}")
    print(f"human mean {overall['mean_human']:.2f} vs judge {overall['mean_judge']:.2f} "
          f"(bias {overall['mean_bias']:+.2f})")
    print(f"within one point: {overall['within_one_point']:.1%}")
    print(f"wrote {METRICS}")


if __name__ == "__main__":
    main()
