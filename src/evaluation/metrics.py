"""Metrics.

Macro F1 is the headline for intent, not accuracy. The most common intent is a
large slice of this corpus, so accuracy rewards a model that has learned the
prior and nothing else -- which is exactly what the majority baseline does, and
exactly what macro F1 exposes by weighting every class equally.

For escalation the headline is not F1. It is the false auto-handle rate: of the
cases that a human should have seen, how many did the system answer itself.
That is the error with a real cost attached, and averaging it into an F1 hides
it.
"""

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def intent_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def escalation_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    """Positive class is ESCALATE -- i.e. 'should go to a human'."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)

    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "n": int(y_true.size),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        # The one that matters: should have reached a human, answered by the bot.
        "false_auto_handle_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        # The cheap error: wasted human time.
        "over_escalation_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "auto_handle_rate": float(tn / (tn + fp)) if (tn + fp) else 0.0,
    }


def agreement(human: list[float], judge: list[float]) -> dict:
    """Judge-vs-human agreement on a 1-5 rubric.

    Reports correlation AND kappa. Correlation tells you the two move together;
    kappa tells you whether they actually agree on a level, which is the thing
    you need before trusting the judge as a measurement instrument. A judge can
    correlate at 0.8 while being systematically one point generous, and only
    the kappa catches that.
    """
    human_arr = np.asarray(human, dtype=float)
    judge_arr = np.asarray(judge, dtype=float)
    if human_arr.size < 3:
        return {"n": int(human_arr.size), "note": "too few paired scores"}

    # kappa needs integer categories; the rubric is 1-5 so round to that.
    h_int = np.clip(np.round(human_arr), 1, 5).astype(int)
    j_int = np.clip(np.round(judge_arr), 1, 5).astype(int)

    return {
        "n": int(human_arr.size),
        "pearson": float(stats.pearsonr(human_arr, judge_arr).statistic),
        "spearman": float(stats.spearmanr(human_arr, judge_arr).statistic),
        "mean_human": float(human_arr.mean()),
        "mean_judge": float(judge_arr.mean()),
        "mean_bias": float(judge_arr.mean() - human_arr.mean()),
        "cohen_kappa": float(cohen_kappa_score(h_int, j_int)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(h_int, j_int, weights="quadratic")
        ),
        "within_one_point": float((np.abs(h_int - j_int) <= 1).mean()),
        "exact_agreement": float((h_int == j_int).mean()),
    }


def cohen_kappa_labels(human: list[str], judge: list[str]) -> float:
    return float(cohen_kappa_score(human, judge))
