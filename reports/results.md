# Results

Golden set: **200 hand-verified cases**. Labels: `human_verified`. Classifier: `tfidf_with_context`.

## Intent classification

| model | accuracy | macro F1 | weighted F1 |
|---|---:|---:|---:|
| Majority class (trivial) | 0.140 | 0.022 | 0.034 |
| Keyword overlap (simple) | 0.110 | 0.095 | 0.124 |
| TF-IDF + LR, message only | 0.355 | 0.309 | 0.350 |
| TF-IDF + LR, + context | 0.390 | 0.354 | 0.394 |
| **Agent (selected)** | 0.390 | 0.354 | 0.394 |

The gap that matters is macro F1, not accuracy. The trivial baseline scores 0.140 accuracy by always answering `other` — respectable-looking, and useless. Macro F1 drops it to 0.022, which is the honest number.

### Per-class (agent)

| intent | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| `other` | 0.53 | 0.28 | 0.37 | 60 |
| `product_quality` | 0.48 | 0.50 | 0.49 | 28 |
| `store_service` | 0.52 | 0.59 | 0.55 | 27 |
| `feedback_praise` | 0.31 | 0.18 | 0.23 | 22 |
| `delivery_problem` | 0.50 | 0.69 | 0.58 | 13 |
| `stock_availability` | 0.10 | 0.25 | 0.15 | 12 |
| `online_order_problem` | 0.50 | 0.58 | 0.54 | 12 |
| `product_information` | 0.29 | 0.50 | 0.37 | 10 |
| `refund_request` | 1.00 | 0.25 | 0.40 | 8 |
| `payment_billing` | 0.00 | 0.00 | 0.00 | 7 |
| `clubcard_loyalty` | 0.12 | 1.00 | 0.22 | 1 |

![confusion matrix](../outputs/figures/confusion_matrix.png)

## Escalation

| metric | value |
|---|---:|
| escalation precision | 0.254 |
| escalation recall | 0.811 |
| escalation F1 | 0.387 |
| true positives (correctly escalated) | 43 |
| false positives (needlessly escalated) | 126 |
| false negatives (should have escalated) | 10 |
| true negatives (correctly auto-handled) | 21 |

**False auto-handle rate: 0.189** — of the cases that should have reached a human, this share was answered by the system instead. This is the error with a real cost attached, and it is deliberately not averaged into the F1 above.

For scale, `always escalate` scores 1.00 recall and 0.000 false auto-handle rate, at the price of a 1.00 over-escalation rate — it routes 100% of traffic to a human, which is the same as having no system. The useful comparison is not the F1, it is the trade between our 0.189 and our 0.857.

Decisions: {'ESCALATE': 169, 'AUTO_HANDLE': 31}

## Grounding

| metric | value |
|---|---:|
| evidence judged sufficient by the drafter | 51.5% |
| mean best-retrieval similarity | 0.197 |
| cases with no retrieval hit at all | 0 |

## Reply quality (LLM judge: `glm-5.3`, n=108)

| dimension | mean (1-5) |
|---|---:|
| groundedness | 4.64 |
| correctness | 4.20 |
| helpfulness | 3.65 |
| actionability | 3.89 |
| tone | 4.19 |
| **overall** | **4.11** |

Replies scoring 2 or below on groundedness: 1.9%. That is the share where the drafter either invented something or was honest about thin evidence.

_78 judge responses could not be parsed and are excluded rather than defaulted._

## Judge vs human agreement

n = 50 replies, scored blind by a human on the same 1-5 rubric.

| statistic | value |
|---|---:|
| Pearson r | 0.052 |
| Spearman rho | 0.099 |
| Cohen's kappa | 0.020 |
| quadratic weighted kappa | 0.147 |
| exact agreement | 42.0% |
| within one point | 92.0% |
| judge mean | 4.17 |
| human mean | 3.84 |
| judge bias | +0.32 |

### Per dimension

| dimension | Pearson r | kappa | human | judge | bias |
|---|---:|---:|---:|---:|---:|
| groundedness | -0.002 | +0.048 | 3.76 | 4.58 | +0.82 |
| correctness | -0.011 | +0.034 | 3.72 | 4.34 | +0.62 |
| helpfulness | +0.054 | +0.111 | 3.86 | 3.70 | -0.16 |
| actionability | +0.543 | +0.283 | 3.90 | 3.92 | +0.02 |
| tone | -0.093 | +0.117 | 3.98 | 4.30 | +0.32 |

**If a reply-quality number is wanted, the human column is the one to quote: 3.84/5 overall** across the five dimensions on these 50 replies. It is a single annotator on a small sample, so it is a weak estimate — but it is the only set of scores here produced by something that reads the replies. The judge's 4.17 is not an estimate of the same quantity.

**The judge does not agree with the human.** Cohen's kappa of 0.020 is chance-level agreement, and a Pearson r of 0.052 means the two ratings barely move together at all. It is also more generous by 0.32 points on average.

The weakest dimension by correlation is `tone`: r = -0.093, bias +0.32.

**`groundedness` specifically** — the dimension this project is built on — correlates with the human at r = -0.002 and the judge is +0.82 more generous on it (4.58 against the human's 3.76). The judge's groundedness mean is not corroborated by a human, so it cannot be quoted as a measure of grounding.

## Dev split (LLM labels, for model selection only)

| model | accuracy | macro F1 |
|---|---:|---:|
| Majority class (trivial) | 0.234 | 0.034 |
| Keyword overlap (simple) | 0.167 | 0.163 |
| TF-IDF + LR, message only | 0.521 | 0.459 |
| TF-IDF + LR, + context | 0.616 | 0.562 |

Trained on 1,428 cases, validated on 359, split by conversation so no thread appears on both sides.
