"""Step 1 of the pipeline: raw dump -> conversations.jsonl + cases.jsonl.

Two ways in. If data/raw/tesco_tweets.csv is present (it is committed to the
repo) it is read directly, which is the path the README documents and the one
that keeps reproduction fast. If only the full Kaggle dump is present, the
Tesco threads are carved out of it first and written to that same file.

The carve-out is closed under the thread relation — every tweet sharing a
thread with a Tesco tweet is exported — so re-running thread reconstruction on
the subset gives exactly the same threads as running it on all 2.8M rows.
"""

import json
from collections import Counter
from pathlib import Path

from src.data.cases import build_conversations, extract_cases, rejection_reason
from src.data.conversations import load_raw, thread_labels

BRAND = "Tesco"
FULL_DUMP = Path("data/raw/twcs.csv")
SUBSET = Path("data/raw/tesco_tweets.csv")
OUT_DIR = Path("data/processed")


def load_brand_frame():
    if SUBSET.exists():
        print(f"reading committed subset {SUBSET}")
        return load_raw(SUBSET)

    if not FULL_DUMP.exists():
        raise SystemExit(
            f"need either {SUBSET} or {FULL_DUMP} — neither found"
        )

    print(f"carving {BRAND} out of {FULL_DUMP} (one-off)")
    df = load_raw(FULL_DUMP)
    df["comp"] = thread_labels(df)
    comps = df.loc[df["author_id"] == BRAND, "comp"].unique()
    df = df[df["comp"].isin(comps)].drop(columns="comp")
    df.to_csv(SUBSET, index=False)
    print(f"wrote {SUBSET} ({len(df):,} tweets, {SUBSET.stat().st_size / 1e6:.1f} MB)")
    return load_raw(SUBSET)


def main() -> None:
    df = load_brand_frame()
    df["comp"] = thread_labels(df)
    print(f"{len(df):,} tweets, {df['comp'].nunique():,} threads")

    convs = build_conversations(df, BRAND)
    print(f"built {len(convs):,} conversation records")

    reasons = Counter()
    kept = []
    for conv in convs:
        why = rejection_reason(conv)
        if why:
            reasons[why] += 1
        else:
            kept.append(conv)
    print(f"kept {len(kept):,}, dropped {sum(reasons.values()):,}: {dict(reasons)}")

    cases = [case for conv in kept for case in extract_cases(conv)]
    print(f"{len(cases):,} cases")

    # A customer message repeated verbatim across many threads is almost always
    # a template or a bot, not a support request worth training on.
    seen = Counter(c["message"] for c in cases)
    dupes = {m for m, n in seen.items() if n > 5 and len(m) < 80}
    cases = [c for c in cases if c["message"] not in dupes]
    print(f"{len(cases):,} cases after dropping {len(dupes):,} repeated short messages")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "conversations.jsonl", kept)
    write_jsonl(OUT_DIR / "cases.jsonl", cases)

    summary = {
        "brand": BRAND,
        "tweets": len(df),
        "threads": int(df["comp"].nunique()),
        "conversations_kept": len(kept),
        "conversations_dropped": dict(reasons),
        "cases": len(cases),
        "cases_first_message": sum(c["is_first_message"] for c in cases),
    }
    (OUT_DIR / "preprocess_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
