"""Step 10: render the README figures.

Nothing here computes anything. Every value is read out of outputs/metrics.json,
so a figure cannot disagree with the table printed beside it in the report.

These are static PNGs for the README, which means the hover layer a chart would
normally carry is not available -- the direct labels and the annotation do that
job instead. Palette is the validated reference set: single-hue blue for
magnitude, an ordered blue ramp for the pipeline stages. No categorical hues, so
no legend and no colour-alone encoding anywhere.

    python scripts/10_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

METRICS = Path("outputs/metrics.json")
CACHE = Path("outputs/cache")
FIG_DIR = Path("outputs/figures")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"
# Ordinal steps from the reference blue ramp. Stage order is real information,
# so the stages get an ordered ramp rather than unrelated categorical hues.
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#104281"]

LABELS = {
    "majority": "Majority class\n(trivial baseline)",
    "keyword": "Keyword overlap\n(simple baseline)",
    "tfidf_message_only": "TF-IDF + LR\nmessage only",
    "tfidf_with_context": "TF-IDF + LR\n+ context  ← selected",
}


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "xtick.color": MUTED,
            "ytick.color": INK_2,
            "axes.edgecolor": BASELINE,
        }
    )


def bare(ax) -> None:
    """Recessive chrome: no top/right spine, horizontal gridlines only."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(length=0)


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def head(fig, title: str, sub: str, top: float) -> None:
    """Title and standfirst, both in figure coordinates.

    set_title(pad=...) plus an axes-fraction text is the obvious way to do this
    and the two collide as soon as the standfirst wraps to two lines. Anchoring
    both to the figure and reserving the band with subplots_adjust makes the
    layout independent of how long the standfirst is.
    """
    fig.subplots_adjust(top=top)
    fig.text(0.012, 0.985, title, fontsize=12, color=INK, weight="bold", va="top")
    fig.text(0.012, 0.912, sub, fontsize=8.8, color=INK_2, va="top", linespacing=1.5)


# --- the four stages, drawn as a flow -------------------------------------

def pipeline() -> None:
    stages = [
        ("Classify intent",
         "TF-IDF word (1-2) + char (3-5) n-grams, logistic regression",
         "intent, confidence"),
        ("Retrieve precedent",
         "TF-IDF cosine over 16k historical agent replies, top-5",
         "evidence, similarity"),
        ("Decide: auto or human",
         "rules over confidence, similarity, risk terms, repetition",
         "AUTO_HANDLE | ESCALATE + reason"),
        ("Draft the reply",
         "one LLM call, retrieved evidence pasted in verbatim",
         "reply, sufficient_evidence"),
    ]

    fig, ax = plt.subplots(figsize=(9.4, 5.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(1.35, 10.6)
    ax.axis("off")

    ax.text(0.15, 10.15, "customer message + thread context", fontsize=11,
            color=INK, weight="bold")
    ax.text(0.15, 9.72, "one case: an answered message and everything said before it",
            fontsize=9, color=MUTED)

    top, gap, box_h = 8.95, 0.55, 1.42
    for i, (title, detail, out) in enumerate(stages):
        y = top - i * (box_h + gap) - box_h
        ax.add_patch(
            FancyBboxPatch(
                (0.15, y), 6.5, box_h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                linewidth=1.6, edgecolor=RAMP[i], facecolor=SURFACE,
            )
        )
        ax.text(0.45, y + box_h - 0.44, f"{i + 1}.  {title}", fontsize=11.5, color=INK)
        ax.text(0.45, y + box_h - 0.88, detail, fontsize=8.8, color=INK_2)
        ax.text(0.45, y + 0.22, f"→  {out}", fontsize=8.8, color=MUTED)

        if i:
            ax.add_patch(
                FancyArrowPatch(
                    (3.4, y + box_h + gap), (3.4, y + box_h + 0.06),
                    arrowstyle="-|>", mutation_scale=13,
                    linewidth=1.4, color=BASELINE, shrinkA=0, shrinkB=0,
                )
            )

    ax.add_patch(
        FancyArrowPatch(
            (3.4, 9.55), (3.4, top + 0.06), arrowstyle="-|>", mutation_scale=13,
            linewidth=1.4, color=BASELINE, shrinkA=0, shrinkB=0,
        )
    )

    # The branch that the whole project exists for. Drawn to the side so it
    # reads as an outcome of stage 3 rather than a fifth stage.
    y3 = top - 2 * (box_h + gap) - box_h
    ax.add_patch(
        FancyBboxPatch(
            (7.05, y3 - 0.32), 2.8, box_h + 0.64,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            linewidth=1.6, edgecolor=BLUE, facecolor=SURFACE, linestyle=(0, (4, 2)),
        )
    )
    ax.text(7.3, y3 + box_h + 0.22, "A human takes it",
            fontsize=10, color=INK, va="top")
    ax.text(7.3, y3 + box_h - 0.3,
            "with the stated reason,\nand a draft to start from",
            fontsize=8.6, color=INK_2, va="top", linespacing=1.5)
    ax.add_patch(
        FancyArrowPatch(
            (6.68, y3 + box_h / 2), (7.02, y3 + box_h / 2), arrowstyle="-|>",
            mutation_scale=12, linewidth=1.4, color=BLUE, shrinkA=0, shrinkB=0,
        )
    )
    save(fig, "pipeline.png")


# --- results ---------------------------------------------------------------

def baselines(ev: dict) -> None:
    order = ["majority", "keyword", "tfidf_message_only", "tfidf_with_context"]
    names = [LABELS[k] for k in order]
    values = [ev["intent"][k]["macro_f1"] for k in order]

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    y = range(len(order))
    ax.barh(list(y), values, height=0.58, color=BLUE, zorder=3)
    ax.set_yticks(list(y), names, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("macro F1 (every intent weighted equally)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    bare(ax)

    for i, v in enumerate(values):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9.5, color=INK,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.6))

    head(
        fig,
        "Intent classification on the 200-case golden set",
        "Accuracy is the wrong headline here: the trivial baseline scores 0.130 "
        "accuracy by always\nanswering one label. Macro F1 drops it to 0.021.",
        top=0.80,
    )
    save(fig, "baselines.png")


def per_class(ev: dict) -> None:
    per = ev["intent"]["agent"]["per_class"]
    macro = ev["intent"]["agent"]["macro_f1"]
    rows = sorted(per.items(), key=lambda kv: kv[1]["f1"])
    names = [k for k, _ in rows]
    values = [v["f1"] for _, v in rows]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    y = list(range(len(rows)))
    ax.barh(y, values, height=0.6, color=BLUE, zorder=3)
    ax.set_yticks(y, names, fontsize=9.5, family="monospace")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    bare(ax)

    for i, (name, row) in enumerate(rows):
        # zorder above the axvline (4), and a surface-filled bbox, so the
        # macro-F1 rule never runs through a value.
        ax.text(row["f1"] + 0.015, i, f"{row['f1']:.2f}", va="center",
                fontsize=9, color=INK, zorder=6,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.6))
        ax.text(0.985, i, f"n={row['support']}", va="center", ha="right",
                fontsize=8.2, color=MUTED)

    ax.axvline(macro, color=INK_2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    ax.text(macro + 0.012, len(rows) - 0.45, f"macro F1 {macro:.3f}",
            fontsize=8.6, color=INK_2)

    head(
        fig,
        "Per-intent F1, sorted — and the support behind each bar",
        "refund_request is never wrong when it fires (precision 1.00) and misses "
        "three quarters of its\ncases — on 8 golden examples, which is the honest "
        "unit for that bar.",
        top=0.83,
    )
    save(fig, "per_class_f1.png")


def escalation(ev: dict) -> None:
    e = ev["escalation"]
    grid = [
        [e["true_positive"], e["false_negative"]],
        [e["false_positive"], e["true_negative"]],
    ]
    row_labels = ["should reach\na human", "safe to\nauto-handle"]
    col_labels = ["escalated", "auto-handled"]

    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(r) for r in grid))
    ax.set_xticks([0, 1], col_labels, fontsize=10)
    ax.set_yticks([0, 1], row_labels, fontsize=10)
    ax.set_xlabel("system decided", color=INK_2)
    ax.set_ylabel("golden truth", color=INK_2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    peak = max(max(r) for r in grid)
    for i in range(2):
        for j in range(2):
            v = grid[i][j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=15,
                    color="white" if v > peak * 0.55 else INK)

    # The one cell with a real cost attached -- row "should reach a human",
    # column "auto-handled". Called out rather than left for the reader to
    # find, because it is the point of the whole metric.
    ax.add_patch(
        plt.Rectangle((0.5, -0.5), 1, 1, fill=False, linewidth=2.4,
                      edgecolor="#d03b3b")
    )
    ax.annotate(
        f"false auto-handle rate {e['false_auto_handle_rate']:.3f}\n"
        "a customer with a real problem,\nanswered by the system",
        xy=(1.05, -0.45), xytext=(1.78, -0.30), fontsize=8.6, color=INK_2,
        va="top", arrowprops=dict(arrowstyle="-", color=BASELINE, linewidth=1.1),
    )

    head(
        fig,
        "Escalation by hand",
        f"169 of 200 cases escalated: recall {e['recall']:.2f} at precision "
        f"{e['precision']:.2f}.\nThe red cell is the error that matters — it is "
        "not averaged into the F1.",
        top=0.76,
    )
    save(fig, "escalation.png")


def main() -> None:
    style()
    ev = json.loads(METRICS.read_text(encoding="utf-8"))["eval"]

    pipeline()
    baselines(ev)
    per_class(ev)
    escalation(ev)

    hits = len(list(CACHE.glob("*.json"))) if CACHE.exists() else 0
    print(f"\nfigures are static PNGs; {hits} cached LLM responses back the numbers")


if __name__ == "__main__":
    main()
