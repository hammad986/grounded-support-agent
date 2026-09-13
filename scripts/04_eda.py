"""Step 2: describe the corpus. Everything here feeds reports/eda.md."""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

CASES = Path("data/processed/cases.jsonl")
CONVS = Path("data/processed/conversations.jsonl")
FIG_DIR = Path("outputs/figures")
REPORT = Path("reports/eda.md")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def pct(series, q):
    return float(np.percentile(series, q))


def main() -> None:
    cases = read_jsonl(CASES)
    convs = read_jsonl(CONVS)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    lengths = np.array([len(c["message"]) for c in cases])
    words = np.array([len(c["message"].split()) for c in cases])
    turns = np.array([c["n_turns"] for c in convs])

    lines = ["# Exploratory Data Analysis", ""]
    lines += [f"Corpus: **{len(convs):,} conversations**, **{len(cases):,} cases**.", ""]

    lines += ["## Customer message length (characters)", ""]
    lines += ["| stats | value |", "|---|---:|"]
    for name, value in [
        ("mean", lengths.mean()),
        ("median", np.median(lengths)),
        ("p25", pct(lengths, 25)),
        ("p75", pct(lengths, 75)),
        ("p95", pct(lengths, 95)),
        ("max", lengths.max()),
    ]:
        lines.append(f"| {name} | {value:,.1f} |")
    lines += ["", f"Median **{np.median(words):.0f} words**. Twitter's 140-char cap "
                  "in this era is visible: the distribution is hard-truncated, and "
                  "a long tail of very short messages (\"dmu\", \"help\") is expected.", ""]

    lines += ["## Conversation length (turns)", ""]
    lines += ["| turns | conversations | share |", "|---:|---:|---:|"]
    for n in range(2, 9):
        count = int((turns == n).sum())
        lines.append(f"| {n} | {count:,} | {count / len(turns):.1%} |")
    lines.append(f"| 9+ | {int((turns >= 9).sum()):,} | {(turns >= 9).mean():.1%} |")
    lines += ["", f"mean {turns.mean():.2f}, median {np.median(turns):.0f}, "
                  f"max {turns.max()}", "",
              "Turn counts run even (2, 4, 6...) because consecutive turns by the "
              "same speaker are merged during cleaning, so the thread strictly "
              "alternates. An odd count means the thread ends on an unanswered "
              "customer message.", ""]

    lines += ["## Customer vs agent", ""]
    agent_lens = np.array([len(c["gold_reply"]) for c in cases])
    lines += [
        "| | customer | agent |",
        "|---|---:|---:|",
        f"| messages | {len(cases):,} | {len(cases):,} |",
        f"| median chars | {np.median(lengths):.0f} | {np.median(agent_lens):.0f} |",
        f"| mean chars | {lengths.mean():.1f} | {agent_lens.mean():.1f} |",
        f"| share containing a URL | {np.mean([c['had_url'] for c in cases]):.1%} | "
        f"{np.mean(['http' in c['gold_reply_raw'] for c in cases]):.1%} |",
        "",
        "Agent replies are longer than customer messages, which is the opposite of "
        "what you would guess. The reason is that Tesco agents ask a clarifying "
        "question and then restate the customer's details back at them.",
        "",
    ]

    first = [c for c in cases if c["is_first_message"]]
    lines += [
        "## Case position in thread", "",
        f"- opening message of a thread: {len(first):,} ({len(first) / len(cases):.1%})",
        f"- follow-up message: {len(cases) - len(first):,} "
        f"({1 - len(first) / len(cases):.1%})",
        "",
        "A third of all cases are follow-ups rather than opening messages. That is "
        "the argument for feeding conversation context into the classifier rather "
        "than classifying the last message in isolation — a bare \"still not "
        "arrived\" is unclassifiable on its own.",
        "",
    ]

    lines += ["## Most common terms in customer messages", ""]
    vectorizer = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=25,
        max_features=40000,
        # the default pattern treats the apostrophe as a separator, so "don't"
        # shows up as "don" + "t" and "I've" as "I" + "ve"
        token_pattern=r"(?u)\b\w[\w']+\b",
    )
    matrix = vectorizer.fit_transform(c["message"] for c in cases)
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    vocab = np.array(vectorizer.get_feature_names_out())
    for term, count in sorted(zip(vocab, counts), key=lambda p: -p[1])[:35]:
        lines.append(f"- `{term}` — {int(count):,}")
    lines.append("")

    # domain stopwords we want to keep out of the theme list
    lines += ["## Temporal", ""]
    dates = pd.to_datetime([c["at"] for c in cases], utc=True, format="mixed")
    lines += [
        f"- first case: {dates.min().date()}",
        f"- last case: {dates.max().date()}",
        f"- busiest month: {dates.tz_localize(None).to_period('M').value_counts().idxmax()}",
        "",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(lengths, bins=60, color="#3b6ea5")
    axes[0].set_title("customer message length")
    axes[0].set_xlabel("characters")
    axes[1].hist(turns, bins=range(2, 25), color="#3b6ea5")
    axes[1].set_title("turns per conversation")
    axes[1].set_xlabel("turns")
    axes[2].plot(np.sort(dates.values), np.arange(len(dates)), color="#3b6ea5")
    axes[2].set_title("cases over time")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "corpus_overview.png", dpi=110)
    print(f"wrote {FIG_DIR / 'corpus_overview.png'}")

    lines += ["![corpus overview](../outputs/figures/corpus_overview.png)", ""]

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
