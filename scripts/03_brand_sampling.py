"""Print sample threads for a brand. Used to eyeball intent spread before committing."""

import argparse

import numpy as np
import pandas as pd

from src.data.conversations import load_raw, thread_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("brand")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_raw()
    df["comp"] = thread_labels(df)

    my_comps = df.loc[df["author_id"] == args.brand, "comp"].unique()
    print(f"{args.brand}: {len(my_comps):,} threads\n")

    rng = np.random.default_rng(args.seed)
    picked = rng.choice(my_comps, size=min(args.n, len(my_comps)), replace=False)
    sub = df[df["comp"].isin(picked)].sort_values(["comp", "created_at"])

    for comp, thread in sub.groupby("comp", sort=False):
        print(f"--- thread {comp} ({len(thread)} turns) ---")
        for _, row in thread.iterrows():
            who = "customer" if row["inbound"] else args.brand
            print(f"  [{who}] {row['text']}")
        print()


if __name__ == "__main__":
    main()
