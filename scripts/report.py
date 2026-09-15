"""Step 9: render reports/results.md from outputs/metrics.json.

Every number in the report is generated here rather than typed, so the report
cannot drift from the artefacts it claims to describe. If you edit
outputs/metrics.json by hand, this file will happily reproduce your edit.
"""

import json
from pathlib import Path

METRICS = Path("outputs/metrics.json")
OUT = Path("reports/results.md")

PRETTY = {
    "majority": "Majority class (trivial)",
    "keyword": "Keyword overlap (simple)",
    "tfidf_message_only": "TF-IDF + LR, message only",
    "tfidf_with_context": "TF-IDF + LR, + context",
    "agent": "**Agent (selected)**",
}


def main() -> None:
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    ev = data["eval"]
    dev = data.get("dev", {})

    lines = ["# Results", ""]
    lines += [
        f"Golden set: **{ev['golden_size']} hand-verified cases**. "
        f"Labels: `{ev['golden_label_source']}`. "
        f"Classifier: `{ev['selected_classifier']}`.",
        "",
        "## Intent classification",
        "",
        "| model | accuracy | macro F1 | weighted F1 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in PRETTY.items():
        if key not in ev["intent"]:
            continue
        m = ev["intent"][key]
        lines.append(
            f"| {label} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['weighted_f1']:.3f} |"
        )
    lines.append("")

    best = ev["intent"][ev["selected_classifier"]]
    majority = ev["intent"]["majority"]
    lines += [
        f"The gap that matters is macro F1, not accuracy. The trivial baseline "
        f"scores {majority['accuracy']:.3f} accuracy by always answering "
        f"`{max(majority['per_class'], key=lambda k: majority['per_class'][k]['support'])}` "
        f"— respectable-looking, and useless. Macro F1 drops it to "
        f"{majority['macro_f1']:.3f}, which is the honest number.",
        "",
        "### Per-class (agent)",
        "",
        "| intent | precision | recall | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, m in sorted(
        best["per_class"].items(), key=lambda kv: kv[1]["support"], reverse=True
    ):
        lines.append(
            f"| `{label}` | {m['precision']:.2f} | {m['recall']:.2f} | "
            f"{m['f1']:.2f} | {m['support']} |"
        )
    lines += ["", "![confusion matrix](../outputs/figures/confusion_matrix.png)", ""]

    esc = ev["escalation"]
    always = ev["escalation_always"]
    lines += [
        "## Escalation",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| escalation precision | {esc['precision']:.3f} |",
        f"| escalation recall | {esc['recall']:.3f} |",
        f"| escalation F1 | {esc['f1']:.3f} |",
        f"| true positives (correctly escalated) | {esc['true_positive']} |",
        f"| false positives (needlessly escalated) | {esc['false_positive']} |",
        f"| false negatives (should have escalated) | {esc['false_negative']} |",
        f"| true negatives (correctly auto-handled) | {esc['true_negative']} |",
        "",
        f"**False auto-handle rate: {esc['false_auto_handle_rate']:.3f}** — of the "
        f"cases that should have reached a human, this share was answered by the "
        "system instead. This is the error with a real cost attached, and it is "
        "deliberately not averaged into the F1 above.",
        "",
        f"For scale, `always escalate` scores {always['recall']:.2f} recall and "
        f"{always['false_auto_handle_rate']:.3f} false auto-handle rate, at the "
        f"price of a {always['over_escalation_rate']:.2f} over-escalation rate — "
        "it routes 100% of traffic to a human, which is the same as having no "
        "system. The useful comparison is not the F1, it is the trade between "
        f"our {esc['false_auto_handle_rate']:.3f} and our "
        f"{esc['over_escalation_rate']:.3f}.",
        "",
        f"Decisions: {ev['decisions']}",
        "",
        "## Grounding",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| evidence judged sufficient by the drafter | "
        f"{ev['grounded']['sufficient_evidence_rate']:.1%} |",
        f"| mean best-retrieval similarity | "
        f"{ev['grounded']['mean_retrieval_similarity']:.3f} |",
        f"| cases with no retrieval hit at all | "
        f"{ev['grounded']['no_similarity_found']} |",
        "",
    ]

    if "judge" in ev:
        j = ev["judge"]
        lines += [
            f"## Reply quality (LLM judge: `{j['model']}`, n={j['n']})",
            "",
            "| dimension | mean (1-5) |",
            "|---|---:|",
        ]
        for dim, value in j["means"].items():
            lines.append(f"| {dim} | {value:.2f} |")
        lines += [
            f"| **overall** | **{j['overall_mean']:.2f}** |",
            "",
            f"Replies scoring 2 or below on groundedness: "
            f"{j['low_groundedness_rate']:.1%}. That is the share where the "
            "drafter either invented something or was honest about thin evidence.",
            "",
        ]
        if j.get("failed_to_parse"):
            lines += [
                f"_{j['failed_to_parse']} judge responses could not be parsed and "
                "are excluded rather than defaulted._",
                "",
            ]

    agree = data.get("agreement")
    if agree:
        lines += [
            "## Judge vs human agreement",
            "",
            f"n = {agree['n']} replies, scored blind by a human on the same 1-5 rubric.",
            "",
            "| statistic | value |",
            "|---|---:|",
            f"| Pearson r | {agree['pearson']:.3f} |",
            f"| Spearman rho | {agree['spearman']:.3f} |",
            f"| Cohen's kappa | {agree['cohen_kappa']:.3f} |",
            f"| quadratic weighted kappa | {agree['quadratic_weighted_kappa']:.3f} |",
            f"| exact agreement | {agree['exact_agreement']:.1%} |",
            f"| within one point | {agree['within_one_point']:.1%} |",
            f"| judge mean | {agree['mean_judge']:.2f} |",
            f"| human mean | {agree['mean_human']:.2f} |",
            f"| judge bias | {agree['mean_bias']:+.2f} |",
            "",
        ]
        per_dim = agree.get("per_dimension") or {}
        if per_dim:
            lines += [
                "### Per dimension",
                "",
                "| dimension | Pearson r | kappa | human | judge | bias |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for dim, s in per_dim.items():
                lines.append(
                    f"| {dim} | {s['pearson']:+.3f} | {s['cohen_kappa']:+.3f} | "
                    f"{s['mean_human']:.2f} | {s['mean_judge']:.2f} | "
                    f"{s['mean_bias']:+.2f} |"
                )
            lines.append("")

        # If the judge does not track the human, the judge's mean is not the
        # reply-quality figure -- the human's is. That is worth saying outright
        # rather than leaving the reader to work out which column to trust.
        lines += [
            f"**If a reply-quality number is wanted, the human column is the one "
            f"to quote: {agree['mean_human']:.2f}/5 overall** across the five "
            "dimensions on these 50 replies. It is a single annotator on a small "
            "sample, so it is a weak estimate — but it is the only set of scores "
            "here produced by something that reads the replies. The judge's "
            f"{agree['mean_judge']:.2f} is not an estimate of the same quantity.",
            "",
        ]

        # The verdict is computed, not asserted, so this paragraph cannot drift
        # from the table above it.
        kappa = agree["cohen_kappa"]
        bias = agree["mean_bias"]
        worst = min(per_dim.items(), key=lambda kv: kv[1]["pearson"]) if per_dim else None
        if kappa < 0.20:
            verdict = (
                f"**The judge does not agree with the human.** Cohen's kappa of "
                f"{kappa:.3f} is chance-level agreement, and a Pearson r of "
                f"{agree['pearson']:.3f} means the two ratings barely move "
                "together at all. It is also "
                f"{'more' if bias > 0 else 'less'} generous by "
                f"{abs(bias):.2f} points on average."
            )
        elif kappa < 0.40:
            verdict = (
                f"**Agreement is weak** (kappa {kappa:.3f}). The judge is a rough "
                "signal, not a measurement instrument."
            )
        else:
            verdict = (
                f"**The judge agrees with the human reasonably well** "
                f"(kappa {kappa:.3f})."
            )
        lines += [verdict, ""]
        if worst:
            dim, s = worst
            lines += [
                f"The weakest dimension by correlation is `{dim}`: r = "
                f"{s['pearson']:+.3f}, bias {s['mean_bias']:+.2f}.",
                "",
            ]
        # The whole project rests on the grounding claim, so what the study
        # found about that one dimension gets said outright rather than left
        # for the reader to spot in the table.
        g = per_dim.get("groundedness")
        if g and g["pearson"] < 0.20:
            lines += [
                f"**`groundedness` specifically** — the dimension this project is "
                f"built on — correlates with the human at r = {g['pearson']:+.3f} "
                f"and the judge is {g['mean_bias']:+.2f} more generous on it "
                f"({g['mean_judge']:.2f} against the human's {g['mean_human']:.2f}). "
                "The judge's groundedness mean is not corroborated by a human, so "
                "it cannot be quoted as a measure of grounding.",
                "",
            ]
    else:
        lines += [
            "## Judge vs human agreement",
            "",
            "Not yet run. Fill in `data/golden/human_audit.csv` with 1-5 scores, "
            "then run `python scripts/09_agreement.py`.",
            "",
        ]

    if dev:
        lines += [
            "## Dev split (LLM labels, for model selection only)",
            "",
            "| model | accuracy | macro F1 |",
            "|---|---:|---:|",
        ]
        for key, label in PRETTY.items():
            if key in dev:
                lines.append(
                    f"| {label} | {dev[key]['accuracy']:.3f} | {dev[key]['macro_f1']:.3f} |"
                )
        lines += [
            "",
            f"Trained on {data['n_train']:,} cases, validated on {data['n_dev']:,}, "
            "split by conversation so no thread appears on both sides.",
            "",
        ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
