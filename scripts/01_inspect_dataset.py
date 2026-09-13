"""Quick look at the raw TWCS dump before anything else runs."""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw/twcs.csv")


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"missing {RAW.resolve()} — grab twcs.csv from Kaggle first")

    df = pd.read_csv(RAW)
    print(f"rows={len(df):,}  cols={len(df.columns)}")
    print(list(df.columns))
    print(df.head())
    print(df.dtypes)
    print("\nnulls:\n", df.isna().sum())
    print("\ninbound:\n", df["inbound"].value_counts(dropna=False))

    created = pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce")
    print(f"\ndate range: {created.min()} -> {created.max()}")
    print(f"unparseable timestamps: {created.isna().sum()}")
    print(f"unique authors: {df['author_id'].nunique():,}")

    # Customer ids are numeric in this dump; brand handles are not.
    handles = df.loc[~df["author_id"].str.fullmatch(r"\d+", na=False), "author_id"]
    print(f"non-numeric (brand-ish) authors: {handles.nunique():,}")

    outbound = df.loc[~df["inbound"], "author_id"].value_counts()
    print("\ntop outbound handles:")
    print(outbound.head(25).to_string())


if __name__ == "__main__":
    main()
