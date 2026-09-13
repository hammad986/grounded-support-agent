"""Step 3: find out what people actually contact Tesco about.

This does not produce the taxonomy. It produces the evidence for it. Clusters
over TF-IDF give a rough map of the space; the intent list in
configs/intents.yaml is then written by hand from what these clusters show,
merging ones that are the same thing said differently and splitting ones that
are genuinely two different asks.

Run it, read reports/intent_discovery.md, then write intents.yaml.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

CASES = Path("data/processed/cases.jsonl")
REPORT = Path("reports/intent_discovery.md")
K = 20
SEED = 42


def main() -> None:
    with CASES.open(encoding="utf-8") as fh:
        cases = [json.loads(line) for line in fh]

    # opening messages only: they state the problem. Follow-ups like "still
    # nothing" carry almost no lexical signal and just blur the clusters.
    opening = [c for c in cases if c["is_first_message"]]
    print(f"{len(opening):,} opening messages (from {len(cases):,} cases)")

    texts = [c["message"] for c in opening]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=10,
        max_features=60000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w']+\b",
    )
    matrix = vectorizer.fit_transform(texts)
    print(f"tf-idf matrix: {matrix.shape}")

    km = KMeans(n_clusters=K, random_state=SEED, n_init=10)
    labels = km.fit_predict(matrix)

    terms = np.array(vectorizer.get_feature_names_out())
    order = np.argsort(-np.asarray(matrix.sum(axis=0)).ravel())
    overall = set(terms[order[:300]])  # terms everyone uses, useless for telling clusters apart

    rng = np.random.default_rng(SEED)
    lines = [
        "# Intent discovery",
        "",
        f"KMeans k={K} over TF-IDF of {len(opening):,} opening customer messages. "
        "This is a map, not the taxonomy — see `configs/intents.yaml` for the "
        "hand-written version and the merge/split calls.",
        "",
    ]

    sizes = Counter(labels.tolist())
    for cluster in range(K):
        idx = np.flatnonzero(labels == cluster)
        centroid = np.asarray(km.cluster_centers_[cluster]).ravel()

        # distinctive terms: high in this centroid, not merely common overall
        top = np.argsort(-centroid)
        picked = [terms[i] for i in top if terms[i] not in overall][:14]

        lines += [f"## cluster {cluster} — {len(idx):,} messages ({len(idx)/len(opening):.1%})", ""]
        lines += ["terms: " + ", ".join(f"`{t}`" for t in picked), ""]
        for j in rng.choice(idx, size=min(6, len(idx)), replace=False):
            lines.append(f"- {texts[j][:220]}")
        lines.append("")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT}")
    print("cluster sizes:", sorted(sizes.values(), reverse=True))


if __name__ == "__main__":
    main()
