"""Turn the flat tweet dump into reply threads.

A tweet's `in_response_to_tweet_id` points at whatever it was replying to, so
every tweet has at most one parent and the whole dump is a forest. Two tweets
belong to the same support conversation iff they land in the same tree, which
is just connected components over those parent edges.

`response_tweet_id` is deliberately ignored. It is the same edge set written
from the other end, and in this dump it is frequently a comma-separated list,
which would only add duplicate edges.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

RAW = Path("data/raw/twcs.csv")

# The dump's own timestamp format. Subsets we write back out use ISO instead,
# so fall through to pandas' parser if the strict format matches nothing.
STAMP_FMT = "%a %b %d %H:%M:%S %z %Y"

USECOLS = [
    "tweet_id",
    "author_id",
    "inbound",
    "created_at",
    "text",
    "in_response_to_tweet_id",
]


def load_raw(path: Path | str = RAW) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing {path.resolve()}")

    df = pd.read_csv(
        path,
        usecols=USECOLS,
        dtype={
            "tweet_id": "int64",
            "author_id": "string",
            "inbound": "boolean",
            "created_at": "string",
            "text": "string",
            "in_response_to_tweet_id": "float64",
        },
    )
    stamps = pd.to_datetime(
        df["created_at"], format=STAMP_FMT, errors="coerce", utc=True
    )
    if stamps.isna().all():
        stamps = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df["created_at"] = stamps
    return df


def thread_labels(df: pd.DataFrame) -> np.ndarray:
    """Component id per row. Rows sharing an id are one conversation."""
    n = len(df)
    position = pd.Series(np.arange(n, dtype=np.int64), index=df["tweet_id"].to_numpy())

    parents = df["in_response_to_tweet_id"].to_numpy()
    known = ~np.isnan(parents)

    parent_pos = np.full(n, -1, dtype=np.int64)
    parent_pos[known] = (
        position.reindex(parents[known].astype(np.int64)).fillna(-1).to_numpy().astype(np.int64)
    )

    child = np.flatnonzero(parent_pos >= 0)
    if child.size == 0:
        return np.arange(n, dtype=np.int32)

    edges = coo_matrix(
        (np.ones(child.size, dtype=np.int8), (child, parent_pos[child])), shape=(n, n)
    )
    # directed=False symmetrises internally, so one direction of edges is enough
    _, labels = connected_components(edges, directed=False)
    return labels.astype(np.int32)


def brand_handles(df: pd.DataFrame) -> pd.Series:
    """Authors that are not numeric user ids — i.e. the support accounts."""
    mask = ~df["author_id"].str.fullmatch(r"\d+", na=False)
    return df.loc[mask, "author_id"]


def conversation_frame(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """One row per conversation, with the counts needed to judge a brand."""
    work = pd.DataFrame(
        {
            "comp": labels,
            "inbound": df["inbound"].to_numpy(),
            "author": df["author_id"].to_numpy(),
            "text": df["text"].to_numpy(),
        }
    )
    grouped = work.groupby("comp", sort=False)
    out = grouped.agg(turns=("inbound", "size"), customer_turns=("inbound", "sum"))
    out["customer_turns"] = out["customer_turns"].astype(np.int32)
    out["agent_turns"] = (out["turns"] - out["customer_turns"]).astype(np.int32)

    fresh = pd.DataFrame(
        {"comp": labels, "author": df["author_id"].to_numpy()}
    ).drop_duplicates()
    # how many distinct handles show up inside a thread
    out["n_authors"] = fresh.groupby("comp", sort=False).size()

    return out.reset_index()
