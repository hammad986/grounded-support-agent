# Hiver SDE Intern — Report

**System:** a grounded support agent for **Tesco**, built from the *Customer
Support on Twitter* dataset.
**Headline:** intent macro F1 **0.354** on 200 hand-verified cases · false
auto-handle rate **0.189** · judge-vs-human agreement **κ = 0.020**.
**Repo:** runnable end to end in under 15 minutes — see §7.

> **Read §5 first.** Every number here was verified by hand, and every one got
> worse when it was. The intent score fell from 0.627 to 0.354, the safety
> number rose from 0.143 to 0.189, and the reply-quality score turned out not to
> be a measurement at all. That pattern is the finding.

Long-form code walkthrough: [`docs/walkthrough.md`](../docs/walkthrough.md).
Decision log: [`DECISIONS.md`](../DECISIONS.md). Auto-generated tables:
[`results.md`](results.md).

---

## 1. Problem framing

### What "good" means for this brand

Tesco's Twitter support is **high volume, low complexity, and unusually
textual**. That last part decided the brand. The obvious picks have far more
traffic — AmazonHelp 82k threads, AppleSupport 81k — but the share of their
historical agent replies that are *nothing but a link* is 41% and 75%. UPSHelp
is 85%. **Tesco is 8%.** The brief asks for replies grounded in how the brand
historically resolved similar issues; if three-quarters of the history is *"go
here"*, there is nothing to ground on. Tesco's 16.7k threads are ~8× what the
pipeline consumes, so volume was never the binding constraint.

So "good" is three things, and **none of them is accuracy**:

1. **The right intent**, measured by macro F1 rather than accuracy. The most
   common intent is a big slice of this corpus, so a model that learned only the
   prior still posts respectable-looking accuracy; macro F1 weights every class
   equally and exposes that.
2. **A grounded reply, or an admission.** A reply that invents policy is worse
   than no reply, because it is confidently wrong at scale.
3. **Honest escalation.** The costly error is the **false auto-handle**: a case
   that should have reached a human, answered by the system instead.

### What I chose not to build

- **Not a chatbot.** No path generates a customer-facing reply without retrieved
  evidence, and none answers without first consulting the escalation policy.
- **No LLM in the classifier.** A per-message call is ~2s, costs money, and is
  non-deterministic; a linear model over word+char n-grams is milliseconds and
  competitive here, because support messages are short and lexically distinctive
  ("cockroach", "clubcard", "click and collect").
- **No vector database.** At ~16k short documents a sparse TF-IDF dot product is
  single-digit milliseconds, adds no dependency, and — unlike an embedding model
  — does not change its answers when the embedding version changes.
- **No learned escalation model.** The brief requires a *stated reason*; a
  classifier returns a number with no explanation.
- **No sentiment label, no multi-label.** "Angry" cuts across every intent, so a
  `complaint` sibling of `delivery_problem` would force two labels per message
  and destroy annotator agreement.
- **Banking77 was not used** — banking intents do not transfer to grocery retail.

---

## 2. The system

```
message + thread context
   └─► classify intent        TF-IDF (word 1-2 ∪ char 3-5) + logistic regression
   └─► retrieve evidence      TF-IDF cosine over 16k historical agent replies, top-5
   └─► escalation decision    rules over confidence / similarity / risk / repetition
   └─► draft reply            one LLM call, evidence pasted in verbatim
```

Two ordering decisions matter. **Retrieval runs before escalation**, because
"we searched 16,000 replies and found nothing similar" is itself a reason to
escalate. **Escalation runs before drafting but drafting always runs** — an
escalated case still gets a draft, addressed to the human, so the agent is
faster rather than replaced.

**11 intents**, derived by KMeans over TF-IDF on 16,586 opening messages rather
than chosen upfront ([`intent_discovery.md`](intent_discovery.md)), definitions
in [`configs/intents.yaml`](../configs/intents.yaml). **Grounding** lets the
drafter use only what the retrieved evidence supports, and requires it to
declare `sufficient_evidence: false` rather than invent timelines, amounts or
policy.

---

## 3. Results

### Intent classification — 200 hand-verified cases

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| **Trivial** — majority class | 0.140 | 0.022 | 0.034 |
| **Simple** — keyword overlap | 0.110 | 0.095 | 0.124 |
| TF-IDF + LR, message only | 0.355 | 0.309 | 0.350 |
| **TF-IDF + LR, + context** *(selected)* | **0.390** | **0.354** | **0.394** |

The trivial baseline scores **0.140 accuracy by always answering `other`** —
which sounds like a system and is a constant. Macro F1 collapses it to 0.022,
which is the honest number. The selected model clears both baselines by a wide
margin on macro F1, so it is doing real work rather than memorising the prior.

The largest modelling win was **feeding the two preceding turns into the
classifier** (0.309 → 0.354), tested rather than assumed. A third of all cases
are follow-ups; a bare *"still nothing"* is unclassifiable alone.

### Per-intent

| Intent | P | R | F1 | n |
|---|---:|---:|---:|---:|
| `delivery_problem` | 0.50 | 0.69 | **0.58** | 13 |
| `store_service` | 0.52 | 0.59 | 0.55 | 27 |
| `online_order_problem` | 0.50 | 0.58 | 0.54 | 12 |
| `product_quality` | 0.48 | 0.50 | 0.49 | 28 |
| `refund_request` | **1.00** | 0.25 | 0.40 | 8 |
| `other` | 0.53 | 0.28 | 0.37 | 60 |
| `product_information` | 0.29 | 0.50 | 0.37 | 10 |
| `feedback_praise` | 0.31 | 0.18 | 0.23 | 22 |
| `clubcard_loyalty` | 0.12 | 1.00 | 0.22 | 1 |
| `stock_availability` | 0.10 | 0.25 | 0.15 | 12 |
| `payment_billing` | **0.00** | **0.00** | **0.00** | 7 |

![Confusion matrix](../outputs/figures/confusion_matrix.png)

`other` is the largest class (30%) and the model gets **recall 0.28** on it — the
misses are systematic (16 went to `stock_availability`, 6 to `feedback_praise`,
6 to `store_service`). `payment_billing` scores 0.00 on all seven. And
`refund_request` is 1.00 precision, 0.25 recall — on eight examples, one case
moves it by 0.12.

### Escalation

| Metric | Value |
|---|---:|
| Escalation precision | 0.254 |
| Escalation recall | 0.811 |
| Escalation F1 | 0.387 |
| **False auto-handle rate** | **0.189** |
| Over-escalation rate | 0.857 |
| Decisions | 169 ESCALATE / 31 AUTO_HANDLE |

169 of 200 cases escalate. Recall 0.811 is close to meaningless at precision
0.254 — the system routes 86% of traffic to a human, most of the way to the
`always escalate` baseline that routes 100%.

**Hand-labelling the escalation column made this number worse, and that is the
result.** Against the machine's pre-fill the false auto-handle rate read 0.143;
with the decisions set by hand it is **0.189** — 10 cases that needed a human
were answered by the system. §4.1 diagnoses it.

### Grounding and reply quality

| Metric | Value |
|---|---:|
| Evidence judged sufficient by the drafter | 51.5% |
| Reply quality, LLM judge (`glm-5.3`, n=108) | 4.11 / 5 — **not a measurement** |
| Reply quality, **human** (n=50) | **3.84 / 5** |
| **Judge vs human agreement (Cohen's κ)** | **0.020** |

**51.5% is the honest headline for this stage** — roughly half the time the
system says it does not have enough to go on, which is the behaviour that was
asked for. A system reporting 95% here would be the suspicious one.

**The 4.11 is not a measurement.** I had 50 replies scored blind by a human on
the judge's own rubric, and the judge does not agree with them — κ **0.020**,
r **0.052**, both chance-level. On `groundedness`, the dimension this project is
built on, correlation is **r = −0.002** with the judge **+0.82** more generous
(4.58 against the human's 3.76). The judge never returned a 1 and gave a 5 twice
as often as the human. Only `actionability` holds up (r = +0.543). **So reply
quality is reported as the human's 3.84, or as unmeasured — not as the judge's
4.11.** §5 has the rest.

---

## 4. Failure analysis — top 5

Case ids index [`outputs/predictions.jsonl`](../outputs/predictions.jsonl).

### 4.1 Over-escalation from a miscalibrated similarity floor
**126 of 200 false positives.** Mean best-retrieval similarity across the golden
set is **0.197**; the escalation floor is **0.18**. The threshold sits below the
middle of the distribution, so it fires on 105 of 200 cases *by construction*.
The confidence threshold (< 0.45) fires 131 times for the same reason.

**Hypothesis:** both were picked by intuition before the corpus was measured.
**Fix — and not the obvious one:** *not* lowering them until fewer cases
escalate, which would be tuning on the test set. Recompute each as a percentile
of the **training** split's distribution.

### 4.2 `other` is not a class a single message can teach
**30% of the golden set, recall 0.28.** The misses are systematic: 16 `other`
cases predicted `stock_availability`, 6 `feedback_praise`, 6 `store_service`, 5
`product_quality`.

**Hypothesis:** `other` has no vocabulary — it is defined by *absence*, and a
bag-of-n-grams can only learn words that are present. The model has also never
been given the option to abstain, so it always names something. **Fix:** treat
this as an abstention problem rather than an 11th class — a confidence threshold
that returns `other` below it, plus a matching escalation trigger. `other` alone
is 30% of the set, so this is the single change most likely to move macro F1.

### 4.3 `payment_billing` fails completely (F1 0.00)
All seven missed, and the boundaries are genuinely hard:

- `t8421_m0` — *"is there any way I can 'top up' my club card with cash?"* →
  predicted `clubcard_loyalty`.
- `t4680_m0` — *"any reason why your petrol pumps pre set £££ doesn't work??"* →
  predicted `store_service`.

**Hypothesis:** the class is defined as "money problems that are *not* a refund
ask" — a residual of a residual, structurally like `other`. Two of these are
arguably clubcard or store-service questions the taxonomy forced into a money
bucket. **Fix:** merge or sharpen the boundary; with 7 eval examples the model
has no signal.

### 4.4 Sarcasm and tone (`feedback_praise`, F1 0.23)
Six went to `other`, five to `product_quality`. The class is defined by tone, not
topic, and tone has no distinctive vocabulary.

**Hypothesis:** structurally beyond a linear bag-of-ngrams model — predicted in
`configs/intents.yaml` before any results existed. **Fix:** the hybrid — an LLM
re-labels only low-confidence `feedback_praise`. This is the one failure mode a
better model of the same family cannot fix.

### 4.5 False auto-handle, and drafts that silently vanish
**10 false auto-handles.** Two matter:

- `t691_m0` — auto-handled **and the drafter produced no reply at all**. No
  human saw it and no answer was sent. The worst cell in the matrix.
- `t16611_m2` — similarity **0.1859** against a floor of **0.18**. The decision
  turned on a margin of 0.006.

Separately, **14 of 200 cases produced no reply** (unparseable model output); 13
were escalations where a human got a routed ticket with no draft attached.

**Hypothesis:** the policy escalates *before* generation is known to have
succeeded, and an empty draft is not a signal at all. **Fix:** make an empty
draft a **hard escalation trigger** — free, deterministic, and it closes this
hole and the 14 silent failures together.

---

## 5. What is misleading about my headline number?

> **"The system achieves 0.354 macro F1 on intent classification."**

**It is measured against labels I hand-verified myself, and the first number I
got was 0.627.**

The first evaluation used the LLM pre-labels the golden set was built with. On
those, macro F1 was **0.627**. I then worked through all 200 cases by hand and
**disagreed with the pre-label on 88 of them — 44%**. Re-running against the
corrections gives **0.354**.

| Split | Labels | Macro F1 |
|---|---|---:|
| Dev (359 cases) | LLM-generated | 0.562 |
| **Golden (200 cases)** | **hand-verified** | **0.354** |

**Same model, same features, same training data.** Only the labels changed. The
classifier and the labeller were making the same mistakes, so evaluating on the
labeller's labels flattered the classifier. **0.208 of the 0.562 was agreement
with the labeller, not accuracy.**

**The same happened to escalation, in the other direction.** Against the
machine's pre-fill the false auto-handle rate read 0.143; once the 200 decisions
were set by hand it is **0.189 — worse**. The pre-fill marked a case "escalate"
only when a thread ended on an unanswered turn, which under-counted genuine ones.

**And a third check removed a number entirely.** Scoring 50 replies blind showed
the judge agrees with a human at κ 0.020, so the 4.11/5 reply-quality figure is
the judge's opinion, not a measurement. Only `actionability` correlates.

The pattern across all three: **every time I verified something properly, the
number got worse or disappeared** — 0.627 → 0.354, 0.143 → 0.189, and 4.11 → not
a number. That is what this section of the brief is for, and it is the most
useful thing in the submission.

Everything else still wrong with the headline:

- **It is a ceiling, not an estimate.** The ~1,800 *training* labels are still
  machine-written and were never checked, so a better-evaluated version of this
  model could read lower again.
- **It does not mean 35.4% of customers get a correct reply.** Intent
  classification is one stage of four, and an error here is not recoverable
  downstream.
- **200 cases, per-class support 1–60.** `clubcard_loyalty`'s 0.22 rests on
  **one** example; `refund_request`'s 0.40 on eight.
- **78 of 186 judge responses failed to parse and were excluded**, not
  defaulted — a 42% loss, plausibly biased toward replies the judge found easiest
  to describe.

**The number that would worry a reviewer most is not the F1.** It is **0.189
false auto-handle** — 10 cases that needed a human, answered by the system. The
honest reading: *the pipeline works end to end and beats both baselines, but the
supervision is weak, the escalation thresholds are miscalibrated, and reply
quality is not currently measurable.*

---

## 6. What I'd do with one more week

**Day 1 — Re-label the training pool.** Highest-value work by a distance.
Hand-verifying 200 evaluation labels moved macro F1 from 0.627 to 0.354; the
1,800 *training* labels are still machine-written, by a labeller measured wrong
44% of the time on the hard cases. A few hundred human-labelled training
examples, or an active-learning pass over the pool's lowest-confidence cases, is
worth more than any modelling change below.

**Day 2 — Recalibrate the escalation thresholds** as percentiles of the training
split (§4.1). The policy routes 86% of traffic to humans.

**Day 3 — Turn `other` into abstention** (§4.2). 30% of the set, recall 0.28.

**Day 4 — Close the safety hole and the parse loss.** Make an empty draft a hard
escalation trigger (§4.5) and fix the judge's 42% unparseable rate.

**Day 5 — Rebuild the judge.** The agreement study failed: κ 0.020, +0.82
generosity on groundedness. Re-running it on another model would repeat the
mistake. What is needed is a rubric a human can reproduce — anchored examples
*per score level*, calibrated against the 50 human scores already collected
until κ clears ~0.4. Until then reply quality is unmeasured and should be
reported as such.

**Day 6 — Hybrid classifier for tone-shaped intents** (§4.4). Route only
low-confidence and `feedback_praise` cases to an LLM — the one failure mode a
better n-gram model structurally cannot fix, at the cost of LLM latency on ~10%
of traffic.

**Day 7 — Report the error budget by stage** so the next round of work goes
where it pays.

**Explicitly not on the list:** a nicer UI, more intents, or a bigger classifier.

---

## 7. Reproducing this

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/preprocess.py && python scripts/train.py
python scripts/evaluate.py && python scripts/report.py && python scripts/10_figures.py
python -m pytest tests/ -q        # 26 tests
```

**Measured end to end: 62 seconds.** Every LLM call is content-addressed to a
committed cache and the LLM-labelled pool is committed, so `evaluate.py` is
seconds rather than the ~45 minutes a cold run costs. The 13 MB Tesco subset is
committed and closed under the thread relation, so **no Kaggle download is
needed**. Spot-check the agent with `python scripts/run_agent.py "..."` or
`python -m streamlit run app.py`.

---

## Appendix — evaluation-set methodology

**Sampling.** 200 cases drawn from 24,959 in four strata: 150 stratified by
predicted intent, 30 lowest-confidence, 20 longest threads. Excluded from
training by id, with an assertion that no conversation appears on both sides.

**Labelling.** Pre-labelled by the model that labelled the training pool, then
**reviewed case by case by hand** in `scripts/review.py` — one screen per case,
showing the message, the thread context, the LLM's guess and confidence, and
what Tesco actually replied.

**Result:** **88 intent labels (44%)** and **56 escalation decisions** were
corrected. The escalation half is the more instructive: the pre-fill marked a
case "escalate" when the thread happened to end on an unanswered turn — a
*signal*, not a judgement — which both flagged routine messages ("Ok...thanks")
and missed genuine ones. Setting all 200 by hand moved the false auto-handle
rate from 0.143 to **0.189**. Correcting the labels made the headline safety
number worse, because the old one was measuring against the wrong answer key.

The golden set is deliberately *hard* — 30 of the 200 were drawn precisely
because the labeller was least confident, and 20 because the thread was long. 44%
is therefore an upper bound on the labeller's error over the corpus, not an
estimate of it.

**Judge rubric.** Five dimensions — groundedness, correctness, helpfulness,
actionability, tone — each 1–5 with explicit anchors, scored by `glm-5.3`, a
different model family from the `deepseek-v4-flash` generator. 50 replies were
then scored **blind by a human** on the same rubric and joined by
`scripts/09_agreement.py`. **The judge failed the study**: κ 0.020, r 0.052, mean
bias +0.32, `groundedness` bias +0.82. Only `actionability` correlates (r =
+0.543). Full tables in [`results.md`](results.md). This is the answer to the
brief's ask for *evidence of how well your judge agrees with a human*: it does
not, so reply quality is reported as the human's 3.84 or as unmeasured.

**Citation.** *Customer Support on Twitter*, Thought Vector / Kaggle
(`thoughtvector/customer-support-on-twitter`), CC BY-NC-SA 4.0. Used here for
non-commercial research. No other datasets or third-party code were borrowed.
