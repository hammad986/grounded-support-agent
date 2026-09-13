"""Per-brand conversation stats, used to pick the brand we actually build for.

Runs in one pass: thread labels first, then map each thread to its support
handle. A thread occasionally contains two handles (customer @-mentions a
competitor), so we take the most frequent non-numeric author and drop the rest.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.conversations import load_raw, thread_labels

OUT = Path("data/processed/brand_statistics.csv")
SHORTLIST = [
    "AmazonHelp", "AppleSupport", "Uber_Support", "SpotifyCares", "Delta",
    "AmericanAir", "comcastcares", "TMobileHelp", "British_Airways", "Tesco",
    "UPSHelp", "Ask_Spectrum", "hulu_support", "XboxSupport", "sprintcare",
    "VerizonSupport", "AskPayPal", "AskLyft", "SouthwestAir", "VirginTrains",
]

# Japanese, CJK, Cyrillic, Arabic, Thai — anything that means the message is
# not English. Emoji are deliberately excluded so they don't trigger this.
NON_LATIN = re.compile(r"[぀-ヿ㐀-䶿一-鿿Ѐ-ӿ؀-ۿ฀-๿]")


def main() -> None:
    df = load_raw()
    print(f"loaded {len(df):,} tweets")

    df["comp"] = thread_labels(df)
    n_threads = df["comp"].nunique()
    sizes = df.groupby("comp", sort=False).size()
    print(f"{n_threads:,} threads  median={sizes.median():.0f}  mean={sizes.mean():.2f}  max={sizes.max()}")
    print(f"threads > 50 turns: {(sizes > 50).sum():,}")

    numeric = df["author_id"].str.fullmatch(r"\d+", na=False)
    handles = df.loc[~numeric, ["comp", "author_id"]].drop_duplicates()
    # one handle per thread: the one that posts most in it. A plain groupby
    # agg(lambda ...) here is O(threads) python calls and took 7 minutes.
    counts = handles.groupby(["comp", "author_id"], sort=False).size().rename("n").reset_index()
    comp_brand = (
        counts.sort_values("n")
        .drop_duplicates("comp", keep="last")
        .set_index("comp")["author_id"]
    )
    df["brand"] = df["comp"].map(comp_brand)
    print(f"non-numeric handles: {comp_brand.nunique():,}")

    df = df[df["brand"].notna()].copy()
    df["is_agent"] = ~df["inbound"]
    df["chars"] = df["text"].str.len()
    df["has_url"] = df["text"].str.contains("http", regex=False, na=False)
    df["non_latin"] = df["text"].str.contains(NON_LATIN, na=False, regex=True)

    agent = df[df["is_agent"]]
    cust = df[~df["is_agent"]]

    stats = df.groupby("brand").agg(conversations=("comp", "nunique"), total_turns=("comp", "size"))
    stats["customer_turns"] = cust.groupby("brand").size()
    stats["agent_turns"] = agent.groupby("brand").size()
    stats["mean_turns"] = (stats["total_turns"] / stats["conversations"]).round(2)
    multi = df.groupby(["brand", "comp"]).size().ge(3).groupby("brand").mean()
    stats["multi_turn_frac"] = multi.round(3)
    stats["agent_chars_median"] = agent.groupby("brand")["chars"].median()
    stats["agent_url_frac"] = agent.groupby("brand")["has_url"].mean().round(3)
    stats["cust_chars_median"] = cust.groupby("brand")["chars"].median()
    stats["cust_nonlatin_frac"] = cust.groupby("brand")["non_latin"].mean().round(4)

    stats = stats.sort_values("conversations", ascending=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(OUT)
    print(f"\nwrote {OUT}")

    short = stats.loc[stats.index.intersection(SHORTLIST)].sort_values("conversations", ascending=False)
    print("\n=== shortlist ===")
    print(short.to_string())

    print("\n=== full top 30 ===")
    print(stats.head(30).to_string())


if __name__ == "__main__":
    main()
