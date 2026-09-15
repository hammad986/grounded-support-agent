"""Intent classification.

Two views of the input, because it is an open question rather than a settled
one: classify the incoming message alone, or attach the preceding agent turn.
"We're sorry your delivery is late" + "still nothing" is classifiable; "still
nothing" alone is not. Whichever wins on the golden set is the one the agent
uses, and scripts/train.py reports both.

Word and character n-grams are unioned. Word n-grams carry the meaning; char
n-grams survive the abbreviations and misspellings that are the norm here
("dmu", "pls", "tommorow", "clubcardd").
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def message_only(case: dict) -> str:
    return case["message"]


def with_context(case: dict, history: int = 2) -> str:
    """Incoming message plus the turns immediately before it."""
    tail = case.get("context", [])[:-1][-history:]
    parts = [t["text"] for t in tail]
    parts.append(case["message"])
    return " ".join(p for p in parts if p)


class IntentClassifier:
    def __init__(self, config: dict, text_builder=message_only):
        self.text_builder = text_builder
        word = TfidfVectorizer(
            ngram_range=tuple(config["word_ngram"]),
            min_df=config["word_min_df"],
            max_features=config["max_features_word"],
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w']+\b",
        )
        char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(config["char_ngram"]),
            min_df=config["char_min_df"],
            max_features=config["max_features_char"],
            sublinear_tf=True,
        )
        self.pipeline = Pipeline(
            [
                ("features", FeatureUnion([("word", word), ("char", char)])),
                (
                    "clf",
                    LogisticRegression(
                        C=config["C"],
                        class_weight=config["class_weight"],
                        max_iter=config["max_iter"],
                    ),
                ),
            ]
        )

    def fit(self, cases: list[dict], labels: list[str]) -> "IntentClassifier":
        self.pipeline.fit([self.text_builder(c) for c in cases], labels)
        return self

    def predict(self, cases: list[dict]) -> list[str]:
        return list(self.pipeline.predict([self.text_builder(c) for c in cases]))

    def predict_with_confidence(self, cases: list[dict]) -> list[tuple[str, float]]:
        texts = [self.text_builder(c) for c in cases]
        proba = self.pipeline.predict_proba(texts)
        classes = self.pipeline.classes_
        out = []
        for row in proba:
            i = int(row.argmax())
            out.append((str(classes[i]), float(row[i])))
        return out


class MajorityBaseline:
    """Predicts the most frequent training label. The floor, not a strawman.

    Worth reporting because accuracy alone is a trap on this corpus: the most
    common single intent is a large slice of the data, so a model that has
    learned nothing still posts a respectable-looking accuracy. That gap is
    the whole argument for macro F1.
    """

    def __init__(self):
        self.label = None

    def fit(self, cases: list[dict], labels: list[str]) -> "MajorityBaseline":
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        if not counts:
            raise ValueError("no training labels")
        self.label = max(counts, key=counts.get)
        return self

    def predict(self, cases: list[dict]) -> list[str]:
        return [self.label] * len(cases)

    def predict_with_confidence(self, cases: list[dict]) -> list[tuple[str, float]]:
        return [(self.label, 1.0)] * len(cases)


class KeywordBaseline:
    """Nearest-class-by-keyword overlap. The 'simple' baseline the brief asks for.

    No learning at all: score each label by how many of its seed examples'
    words appear in the message. If the fancy model cannot beat this, the
    fancy model is not earning its keep.
    """

    def __init__(self, examples: dict[str, list[str]], min_overlap: float = 0.34):
        self.min_overlap = min_overlap
        self.vocab: dict[str, set[str]] = {
            label: {w for text in texts for w in _tokens(text)}
            for label, texts in examples.items()
        }
        self.label = None

    def fit(self, cases: list[dict], labels: list[str]) -> "KeywordBaseline":
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        self.label = max(counts, key=counts.get) if counts else "other"
        return self

    def _score(self, text: str) -> tuple[str, float]:
        words = _tokens(text)
        if not words:
            return self.label, 0.0
        best, best_score = self.label, 0.0
        for label, terms in self.vocab.items():
            if not terms:
                continue
            overlap = len(words & terms) / max(len(terms), 1)
            if overlap > best_score:
                best, best_score = label, overlap
        return best, best_score

    def predict(self, cases: list[dict]) -> list[str]:
        return [self._score(c["message"])[0] for c in cases]

    def predict_with_confidence(self, cases: list[dict]) -> list[tuple[str, float]]:
        return [self._score(c["message"]) for c in cases]


def _tokens(text: str) -> set[str]:
    return {w for w in text.lower().split() if len(w) > 2}
