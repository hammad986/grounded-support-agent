# Hiver SDE Intern — Grounded Support Agent

![python](https://img.shields.io/badge/python-3.11%2B-2a78d6?logo=python&logoColor=white)
![tests](https://img.shields.io/badge/tests-26%20passing-1baf7a)
![reproduce](https://img.shields.io/badge/reproduces%20in-under%2015%20min-2a78d6)
![dataset](https://img.shields.io/badge/dataset-CC%20BY--NC--SA%204.0-898781)

A support agent for **Tesco**, built from the *Customer Support on Twitter*
dataset. Given a customer message it classifies the intent, retrieves how Tesco
actually resolved similar cases, drafts a reply grounded in that history, and
decides whether a human should take it instead.

> **The interesting part is the refusal.** The agent is allowed to say *"I don't
> have enough to go on"* rather than invent an answer, and every escalation
> carries a stated reason. Roughly half the time it takes that exit.

**Headline:** intent macro F1 **0.354** on 200 hand-verified cases, against a
**0.022** majority-class floor · **0.189** false auto-handle rate ·
judge-vs-human agreement **κ = 0.020**.

> **Every number got worse when I verified it, and that is the finding.**
> The intent score started at 0.627 and fell to 0.354 when the golden labels
> were hand-checked. The false auto-handle rate rose from 0.143 to 0.189 when
> the escalation labels were. And the reply-quality score turned out not to be a
> measurement at all — the LLM judge agrees with a human at chance level.
> [Report §5](reports/report.md) has the detail; it is the most useful thing in
> this repo.

---

## How it works

![Pipeline](outputs/figures/pipeline.png)

Two ordering decisions matter. **Retrieval runs before escalation**, because
"we searched 16,000 historical replies and found nothing similar" is itself a
reason to escalate. **Escalation runs before drafting but drafting always
runs** — an escalated case still gets a draft, addressed to the human, so the
agent is faster rather than replaced.

**11 intents**, derived by clustering the corpus rather than chosen upfront
([`intent_discovery.md`](reports/intent_discovery.md), rules in
[`configs/intents.yaml`](configs/intents.yaml)).

---

## Results

### Intent classification — 200 hand-verified cases

![Baselines](outputs/figures/baselines.png)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Majority class *(trivial baseline)* | 0.140 | 0.022 | 0.034 |
| Keyword overlap *(simple baseline)* | 0.110 | 0.095 | 0.124 |
| TF-IDF + LR, message only | 0.355 | 0.309 | 0.350 |
| **TF-IDF + LR, + context** *(selected)* | **0.390** | **0.354** | **0.394** |

The trivial baseline scores **0.140 accuracy by always answering one label** —
which sounds like a system and is a constant. Macro F1 collapses it to 0.022,
which is why it, and not accuracy, is the headline. The selected model clears
both baselines by a wide margin, so it is doing real work.

The largest modelling win was **feeding the two preceding turns into the
classifier** (0.309 → 0.354), tested rather than assumed. A third of all cases
are follow-ups; a bare *"still nothing"* is unclassifiable alone.

### Why the number moved: label quality, measured

| Split | Labels | Macro F1 |
|---|---|---:|
| Dev (359 cases) | LLM-generated | 0.562 |
| **Golden (200 cases)** | **hand-verified** | **0.354** |

Same model, same features, same training data. The only thing that changed is
who wrote the labels. **The 0.208 gap is agreement with the labeller, not
accuracy** — and hand-checking found the pre-labels wrong on **88 of 200 cases
(44%)**. Running the pipeline end to end and then catching its own inflated
headline is the part of this project worth reading.

### Per-intent, with the support behind each bar

![Per-intent F1](outputs/figures/per_class_f1.png)

### Escalation — the number that actually matters

![Escalation](outputs/figures/escalation.png)

| Metric | Value |
|---|---:|
| False auto-handle rate | **0.189** |
| Over-escalation rate | 0.857 |
| Escalation recall / precision | 0.811 / 0.254 |

169 of 200 cases escalate. **Recall of 0.811 is close to meaningless at
precision 0.254** — the system routes 86% of traffic to a human, most of the way
to the `always escalate` baseline that routes 100%.

**The hand-review made this number worse, which is the point.** Against the
machine's pre-fill the false auto-handle rate looked like 0.143; with the
escalation labels set by hand it is **0.189** — 10 cases that needed a human were
answered by the system. The pre-fill marked a case "escalate" merely when the
thread ended on an unanswered turn, which is a different question, and it
under-counted genuine ones.

The diagnosis is a miscalibrated threshold, not a broken design: mean
best-retrieval similarity across the golden set is **0.197** and the escalation
floor is **0.18**, so it fires on 105 of 200 cases *by construction*. The fix is
to recompute the floor as a percentile of the **training** split — not to lower
it until fewer cases escalate, which would be tuning on the test set.

### Grounding and reply quality

| Metric | Value |
|---|---:|
| Evidence judged sufficient by the drafter | 51.5% |
| Reply quality, LLM judge (`glm-5.3`, n=108) | 4.11 / 5 |
| **Judge vs human agreement** (n=50, Cohen's κ) | **0.020** |

**51.5% is the honest headline for this stage** — roughly half the time the
system says it does not have enough to go on. A system reporting 95% here would
be the suspicious one.

**The 4.11 is not a measurement.** 50 replies were scored blind by a human on the
judge's own rubric, and the judge does not agree with them — κ **0.020**,
Pearson r **0.052**, both chance-level. It is also **+0.32** more generous
overall, and **+0.82** on `groundedness`, the dimension this project is built on.
Only `actionability` holds up (r = +0.543).

The judge never once returned a 1 and gave a 5 on 111 of its 250 ratings, against
the human's 51. This is the answer to the brief's ask for *evidence of how well
your judge agrees with a human*: **it does not**, so reply quality is reported as
the judge's opinion rather than as a result. Full tables in
[`results.md`](reports/results.md).

---

## Reproduce the headline results

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .                   # required: makes `import src` work

python scripts/preprocess.py        #  ~25s   raw dump -> conversations + cases
python scripts/train.py             #  ~60s   baselines + classifier
python scripts/evaluate.py          #  ~30s   full evaluation (LLM calls cached)
python scripts/report.py            #   <1s   render reports/results.md
python scripts/10_figures.py        #   <1s   render the figures above

python -m pytest tests/ -q          #   ~2s   26 tests
```

**Measured end to end: 62 seconds.** `make setup && make preprocess && make
train && make evaluate && make report` does the same if you have `make`.

**The one thing to know about that timing.** Every LLM call is content-addressed
to a disk cache under `outputs/cache/`, which is committed, and the LLM-labelled
training pool (`data/processed/pool_labels.jsonl`) is committed alongside it. A
genuinely cold run — including labelling the training pool — is roughly **45
minutes** of API time, nearly all of it the reasoning model thinking before it
answers. The committed cache is what makes the sub-15-minute claim true;
`python scripts/evaluate.py --fresh` is how you bypass it. Stated plainly rather
than buried, because "reproduces in 30 seconds" would otherwise be a misleading
claim about a system that makes ~600 model calls.

### No Kaggle download required

`data/raw/tesco_tweets.csv` (13 MB) is committed. It is *closed under the thread
relation* — every tweet sharing a thread with a Tesco tweet is in it — so
rebuilding threads from the subset gives identical results to rebuilding them
from the full 493 MB dump. Verified: same 16,722 threads, 88s → 24s.

To run from scratch instead, drop the full `twcs.csv` into `data/raw/` and
delete the subset; `preprocess.py` will carve it out again.

### Credentials

Only needed for `scripts/06_label_pool.py` and `scripts/07_build_golden.py`, and
for `evaluate.py --fresh`. Everything in the quickstart above runs offline.

```bash
cp .env.example .env
```

```
ANTHROPIC_AUTH_TOKEN=...         # or ANTHROPIC_API_KEY
ANTHROPIC_BASE_URL=https://agentrouter.org
LLM_MODEL=deepseek-v4-flash
LLM_JUDGE_MODEL=glm-5.3
```

`.env` is gitignored.

### Running the agent on one message

```bash
python scripts/run_agent.py "my delivery was due at 8 and it's now 11"
python scripts/run_agent.py --case-id t622859_m0 --json
python -m streamlit run app.py
```

---

## What's here

```
configs/intents.yaml        11 intents, derived from clustering, with include/exclude rules
configs/model.yaml          every threshold and hyperparameter
src/data/                   thread reconstruction, cleaning, case extraction
src/intents/                taxonomy, LLM labelling, classifier + baselines
src/retrieval/              TF-IDF retrieval over historical replies
src/generation/             grounded reply drafting
src/escalation/             the auto-handle / escalate policy
src/evaluation/             metrics, LLM judge
src/agent.py                the four stages wired together

scripts/01-05               one-off corpus analysis (brand choice, EDA, taxonomy)
scripts/preprocess.py       step 1
scripts/06-09               labelling, golden set, agreement
scripts/train.py            step 2
scripts/evaluate.py         step 3
scripts/report.py           renders reports/results.md from outputs/metrics.json
scripts/10_figures.py       renders the figures in this README
scripts/review.py           review app: hand-label the golden set, score the judge sheet
scripts/run_agent.py        run one message through the agent

reports/report.md           the 6-page submission report
reports/results.md          generated results tables
reports/brand_selection.md  why Tesco and not AppleSupport or AmazonHelp
reports/eda.md              corpus statistics
reports/intent_discovery.md how the taxonomy was derived
docs/walkthrough.md         long-form guide: every file and every concept
docs/assignment-brief.md    the brief, as received
PROJECT_SPEC.md             what "done" means, written before the code
DECISIONS.md                16 non-obvious calls and what each cost
```

## Where each deliverable lives

| The brief asks for | Where |
|---|---|
| Runnable pipeline, reproducible in < 15 min | this README |
| Golden set, 150–250 examples + sampling note | [`data/golden/golden_review.csv`](data/golden/golden_review.csv), [report appendix](reports/report.md) |
| Evaluation harness: metrics + judge rubric + human agreement | [`src/evaluation/`](src/evaluation), [`scripts/09_agreement.py`](scripts/09_agreement.py) |
| Report, max 6 pages | [`reports/report.md`](reports/report.md) |
| Failure analysis, top 5 | [`reports/report.md`](reports/report.md) §4 |
| Decision log, 10–15 decisions | [`DECISIONS.md`](DECISIONS.md) |
| Citations | [below](#dataset-and-citations) |

---

## The honest state of the unfinished parts

**1. The golden set is fully hand-verified now.** All 200 intents and all 200
escalation decisions were worked through by hand in `scripts/review.py`:
**88 intents (44%) disagreed with the pre-label**, and **56 escalation decisions
changed** — the machine had marked a case "escalate" merely when a thread ended
on an unanswered turn, which is a different question. `label_source` is
`human_verified`.

Correcting the escalation labels made the safety number **worse, not better**:
0.143 → **0.189**. That is what honest labelling does.

The golden set is also deliberately hard: 30 of the 200 were drawn *because* the
labeller was least confident, and 20 because the thread was long. 44% is
therefore an upper bound on the labeller's error over the corpus, not an
estimate of it.

**2. The training pool is still LLM-labelled.** Only the 200 *evaluation* labels
were corrected. The classifier still learns from ~1,800 weak labels, so **0.354
is a ceiling on what better evaluation can reveal, not a floor** — the model is
being taught by a labeller measured wrong 44% of the time on the hard cases.
Fixing this is item 1 of the [one-more-week plan](reports/report.md#6-what-id-do-with-one-more-week),
and it is the highest-value work left in the project.

**3. The judge-vs-human study ran, and the judge failed it.**
50 replies were scored blind by hand and joined against the judge:

| statistic | value |
|---|---:|
| Cohen's kappa | **0.020** |
| Pearson r | 0.052 |
| mean bias (judge − human) | **+0.32** |
| `groundedness` bias | **+0.82** |
| `actionability` r | +0.543 |

Chance-level agreement overall, and the judge is systematically more generous —
most of all on `groundedness`, the dimension this project is built on. Only
`actionability` correlates.

This is the answer to the brief's *"evidence of how well your judge agrees with a
human"*: **it does not.** Every reply-quality figure in this README is the
judge's opinion rather than a measurement, and is labelled that way throughout.
Fixing the judge — not re-running it — is item 5 of the one-more-week plan.

### The review app

```bash
python -m streamlit run scripts/review.py     # or: make review
```

Two tabs: the 200 golden cases (message, thread context, the LLM's guess and
what Tesco actually replied — confirm or correct, one screen each), and the 50
blind replies to score. Every answer is written straight back to the CSV, so the
session can be closed and resumed. **Close Excel first** — it locks the files
and nothing can write to them.

Re-running `scripts/evaluate.py` will not wipe scores you have already entered;
it carries them across by `case_id`. It used to, which cost an hour of work once.

---

## Dataset and citations

*Customer Support on Twitter* — Thought Vector / Kaggle
([`thoughtvector/customer-support-on-twitter`](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)),
CC BY-NC-SA 4.0. Used here for non-commercial research. The committed subset is
73,159 tweets belonging to Tesco support threads.

No other datasets or third-party code were borrowed. `Banking77`, the optional
secondary dataset the brief mentions, is **not used** — it is banking intents and
the taxonomy would not transfer to grocery retail.

---

*Founder of [PaperPlanePDF.me](https://paperplanepdf.me), an advanced PDF editor. Use it for free without signing in; some advanced features require an account, with 10 free OCR/AI uses per day.*
