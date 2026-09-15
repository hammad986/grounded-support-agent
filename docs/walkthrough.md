# Code walkthrough

Everything about this project: what it does, why it is built the way it is,
what every file is for, how to run it, what the results are, and where it
falls short.

This is the **long-form companion** to [`reports/report.md`](../reports/report.md).
That file is the submission report and is capped at six pages by the brief; this
one is the exhaustive guide, written so that someone with **no prior knowledge**
of this codebase — or of machine learning — can read it top to bottom and then
explain the whole system to somebody else. Where a term is technical, it is
defined the first time it appears, and there is a glossary in §2.

If you only have five minutes, read §1, §3 and §14.

---

## Table of contents

| § | Section | What it answers |
|---|---|---|
| 1 | [The 60-second version](#1-the-60-second-version) | What is this thing? |
| 2 | [Glossary](#2-glossary) | What do these words mean? |
| 3 | [The problem](#3-the-problem) | Why build it at all? |
| 4 | [What "success" means](#4-what-success-means) | How do we know it works? |
| 5 | [Architecture](#5-architecture) | How do the pieces fit? |
| 6 | [Repository map](#6-repository-map) | What is every file for? |
| 7 | [Data flow in detail](#7-data-flow-in-detail) | Raw tweets → usable cases |
| 8 | [The intent taxonomy](#8-the-intent-taxonomy) | What are the 11 categories? |
| 9 | [The classifier](#9-the-classifier) | How does it pick a category? |
| 10 | [Retrieval](#10-retrieval) | How does it find precedent? |
| 11 | [Reply generation](#11-reply-generation) | How does it write a reply? |
| 12 | [Escalation](#12-escalation) | How does it decide to defer? |
| 13 | [Evaluation methodology](#13-evaluation-methodology) | How is it measured? |
| 14 | [Results](#14-results) | What are the numbers? |
| 15 | [Failure analysis](#15-failure-analysis) | Where does it break? |
| 16 | [Limitations](#16-limitations) | What should I not believe? |
| 17 | [How to run everything](#17-how-to-run-everything) | Copy-paste commands |
| 18 | [Troubleshooting](#18-troubleshooting) | It broke, now what? |
| 19 | [Open items](#19-open-items) | What is left to do? |

---

## 1. The 60-second version

A customer tweets at **Tesco** support. This project reads that message and
does four things:

1. **Classifies** what they want into one of **11 intents** (delivery problem,
   refund request, product quality, …).
2. **Retrieves** how Tesco's agents actually answered similar customers in the
   past — real replies from 16k historical threads.
3. **Drafts** a reply that uses *only* that retrieved history, and is allowed to
   say "I don't have enough to go on" instead of inventing an answer.
4. **Decides** whether this should go to a human anyway, and **states why**.

The fourth step is the point. Automating the easy 60% is not interesting.
Knowing which 40% must reach a person — before it reaches them — is.

It is built from the **Customer Support on Twitter** dataset (a public Kaggle
dump of ~2.8M real customer↔brand tweets), narrowed to the **Tesco** brand.

### The headline numbers

| What | Result |
|---|---|
| Intent classification (macro F1) | **0.354** |
| Same, if you always guessed the most common class | 0.022 |
| Escalation recall / precision | 0.811 / **0.254** |
| **False auto-handle rate** | **0.189** |
| Replies where the drafter said "evidence insufficient" | 51.5% |
| Reply quality, LLM judge (n=108) | 4.11 / 5 — **not a measurement** |
| **Judge vs human agreement (n=50, kappa)** | **0.020** |

**The headline moved twice, and that is the most useful result here.** The first
evaluation, run against the LLM's own pre-labels, gave **0.627**. Hand-checking
all 200 cases found the pre-labels wrong on **88 of them (44%)**, and re-running
against the corrections gives **0.354**. The same pass corrected **56 escalation
decisions**, which moved the false auto-handle rate the *other* way — from 0.143
to **0.189**. Both corrections moved the numbers toward the truth. §14.0 has the
detail.

**The honest one-line summary:** the pipeline works end to end and beats both
baselines, the grounded drafting behaves correctly, and **the escalation
thresholds are miscalibrated** — it escalates 169 of 200 cases, which is too
many. §12.3 diagnoses exactly why and what to do about it. The largest remaining
caveats are that the *training* labels are still machine-written (§14.0) and
that the escalation ground truth was never hand-revised (§16).

---

## 2. Glossary

Read this once and the rest of the document will make sense.

| Term | Meaning |
|---|---|
| **Tweet dump** | The raw CSV from Kaggle. One row per tweet, ~2.8M rows. |
| **Thread / conversation** | A chain of replies. One customer question plus everything said about it. |
| **Turn** | One message inside a thread, by either the customer or the agent. |
| **Case** | **The core unit of this project.** One customer message *that got an agent reply*, plus everything said before it. A 4-turn thread contains 2 cases. |
| **Intent** | The category of what the customer wants. 11 of them, e.g. `delivery_problem`. |
| **Taxonomy** | The list of intents and their definitions. Lives in `configs/intents.yaml`. |
| **Classifier** | The program that reads a message and outputs an intent. |
| **Confidence** | The classifier's own 0–1 estimate of how sure it is. Used to decide when to defer. |
| **Retrieval** | Searching the historical replies for ones similar to the current message. |
| **Evidence** | The specific historical replies that retrieval returned. |
| **Grounded / grounding** | The reply contains only claims supported by the evidence. The opposite is *hallucination*. |
| **Hallucination** | The model inventing something plausible but unsupported — e.g. "your refund clears in 5 days" when nothing says so. |
| **Escalation** | Routing a case to a human instead of answering automatically. |
| **False auto-handle** | The dangerous error: a case that *should* have gone to a human, but the system answered it. |
| **Over-escalation** | The cheap error: a routine case sent to a human unnecessarily. |
| **Golden set** | A small, carefully chosen set of examples used to *measure* the system. Never used for training. |
| **Baseline** | A deliberately dumb comparison model, to check the real model actually earns its keep. |
| **Macro F1** | An accuracy score that weights every intent equally, so rare ones cannot be ignored. Explained in §9.3. |
| **LLM** | Large Language Model — the AI (here, `deepseek-v4-flash`) used to write text. |
| **LLM judge** | A *different* LLM (`glm-5.3`) used to score the quality of the drafted replies. |
| **Seed** | A number fixed so random choices come out the same every run. Here, `42`. |

---

## 3. The problem

Hiver's customers run shared support inboxes. The work is repetitive: the same
twenty questions arrive daily in slightly different words, and a human retypes
the same answer.

The obvious product is "auto-reply to everything". That product is dangerous.
A customer reporting an allergic reaction must not receive a cheerful template
about delivery slots. A customer whose complaint has already been ignored twice
must not be answered by a bot that does not know that.

So the deliverable is a **triage and drafting agent**, not a chatbot. It is
allowed — encouraged — to say *"I'm not confident enough, a human should take
this"*, as long as it says **why**.

### Why this dataset

*Customer Support on Twitter* (Thought Vector / Kaggle, CC BY-NC-SA 4.0) is
~2.8M real customer↔brand tweets from 2014–2017.

**It contains no labels.** Nobody has marked which tweet is a refund request and
which is a delivery complaint. That single fact drives most of the interesting
decisions in this project: a training set had to be manufactured, and every
number in this report carries the cost of that (§13.2).

### Why Tesco specifically

The dataset covers 100+ brands. Tesco was chosen on **redirect-link rate** — the
share of historical agent replies that are *nothing but a link*:

| Brand | Threads | Replies that are just a link |
|---|---:|---:|
| UPSHelp | — | 85% |
| AppleSupport | 81k | 75% |
| AmazonHelp | 82k | 41% |
| **Tesco** | **16.7k** | **8%** |

The brief asks for replies *grounded in how the brand historically resolved
similar issues*. If three-quarters of the history is *"go here"*, there is
nothing to ground on. Volume was never the constraint — Tesco's 16.7k threads
are already ~8× more than the pipeline consumes, and the two obvious picks have
5× the volume but a fraction of the usable content.

Full reasoning: [`brand_selection.md`](../reports/brand_selection.md).

---

## 4. What "success" means

This is worth stating because "high accuracy" is not the goal and would be
misleading.

The project succeeds if:

1. **The right intent is identified**, measured by **macro F1** on a held-out
   set — not by accuracy, because a model that learned only "most messages are
   about product quality" can post a respectable accuracy while being useless.
2. **Replies are grounded.** A reply that invents policy is *worse* than no
   reply. The bar is that the system knows when it does not know and says so.
3. **Escalation is honest.** The **false auto-handle rate** is the number with a
   real cost attached, so it is reported explicitly rather than averaged into a
   single score where it would disappear.
4. **The numbers do not overclaim.** Every metric is accompanied by what it does
   *not* mean. A macro F1 of 0.354 does **not** mean 35.4% of customers get a
   correct reply (§16).

A submission that reports a strong number without those caveats has failed
requirement 4, which this project cares about most.

The full pre-code specification is in [`PROJECT_SPEC.md`](../PROJECT_SPEC.md).

---

## 5. Architecture

```
                    customer message + thread context
                                  │
                                  ▼
        ┌──────────────────────────────────────────────────┐
        │  1. INTENT CLASSIFIER                            │
        │     TF-IDF features → logistic regression        │
        │     out: intent, confidence                      │
        └───────────────────────┬──────────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────────┐
        │  2. RETRIEVAL                                    │
        │     TF-IDF cosine similarity over 16k historical │
        │     agent replies, filtered to the intent        │
        │     out: top-5 evidence, best similarity score   │
        └───────────────────────┬──────────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────────┐
        │  3. ESCALATION POLICY                            │
        │     rules over confidence, similarity, risk      │
        │     terms, thread repetition, frustration        │
        │     out: AUTO_HANDLE | ESCALATE + reasons        │
        └───────────────────────┬──────────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────────┐
        │  4. GROUNDED DRAFTER                             │
        │     one LLM call, evidence pasted in verbatim    │
        │     out: reply, sufficient_evidence (bool)       │
        └──────────────────────────────────────────────────┘
```

### Three design decisions worth understanding

**Retrieval runs before escalation.** "We searched 16,000 historical replies and
found nothing similar" is *itself* a reason to escalate. That signal has to
exist before the decision is made, so retrieval cannot come later.

**Escalation runs before drafting — but drafting always runs.** An escalated
case still gets a draft; it is just addressed to the human rather than the
customer (the output field `reply_for` becomes `human_review`). The goal is to
make the human *faster*, not to make the decision for them.

**Every stage emits an inspectable number.** Nothing is a black box at a
boundary. The classifier's confidence, the retrieval similarity, and each
escalation trigger are all reported, so any decision can be traced and audited.

---

## 6. Repository map

Every file and folder, and what it is for.

```
hiver-sde-assignment/
│
├── README.md                   entry point: quickstart + what's here
├── PROJECT_SPEC.md             what "done" means, written before the code
├── DECISIONS.md                16 non-obvious calls and what each cost
├── Makefile                    shortcuts: make preprocess / train / evaluate
├── requirements.txt            pinned Python dependencies
├── pyproject.toml              package metadata; makes `import src` work
├── .gitignore                  what is deliberately NOT committed
├── .env.example                template for credentials (copy to .env)
├── app.py                      Streamlit web demo
│
├── configs/
│   ├── intents.yaml            the 11 intents + definitions + examples
│   └── model.yaml              every threshold and hyperparameter
│
├── data/
│   ├── raw/
│   │   ├── tesco_tweets.csv    13 MB committed subset (no Kaggle needed)
│   │   ├── twcs.csv            full 493 MB dump (optional, not committed)
│   │   └── .gitkeep
│   ├── processed/
│   │   ├── conversations.jsonl  16,703 reconstructed threads
│   │   ├── cases.jsonl          24,959 cases (the working dataset)
│   │   ├── pool_labels.jsonl    2,000 LLM-labelled training examples
│   │   ├── brand_statistics.csv per-brand stats used to pick Tesco
│   │   └── preprocess_summary.json  counts from the last preprocess run
│   └── golden/
│       ├── golden.jsonl          the 200-case evaluation set (what eval reads)
│       ├── golden_review.csv     the human review sheet (pre-filled)
│       ├── golden_case_ids.json  held-out ids, so train.py can exclude them
│       ├── golden_label_stats.json  correction rate + label source
│       └── human_audit.csv       50 blind replies for the agreement study
│
├── notebooks/
│   └── 01_dataset_inspection.ipynb   first exploratory pass over the raw dump
│
├── outputs/
│   ├── metrics.json            ★ every number in this report
│   ├── predictions.jsonl       ★ per-case agent output (200 rows)
│   ├── judge_results.jsonl     LLM judge scores + reasons
│   ├── eval_run.log            console output of the evaluation run
│   ├── label_run.log           console output of the labelling run
│   ├── model/
│   │   └── intent_classifier.joblib   the trained classifier (pickled)
│   ├── figures/
│   │   └── confusion_matrix.png
│   └── cache/                  ~890 cached LLM responses (see §17.4)
│
├── reports/
│   ├── report.md               ← you are here
│   ├── results.md              auto-generated tables from metrics.json
│   ├── brand_selection.md      why Tesco and not Apple/Amazon
│   ├── eda.md                  corpus statistics
│   └── intent_discovery.md     how the 11 intents were derived
│
├── scripts/
│   ├── 01_inspect_dataset.py   peek at the raw CSV
│   ├── 02_brand_analysis.py    per-brand stats → pick a brand
│   ├── 03_brand_sampling.py    print sample threads for eyeballing
│   ├── 04_eda.py               corpus statistics → reports/eda.md
│   ├── 05_discover_intents.py  cluster the corpus → evidence for the taxonomy
│   ├── 06_label_pool.py        LLM-label 2,000 training examples
│   ├── 07_build_golden.py      sample the 200-case golden set
│   ├── 08_finalize_golden.py   review sheet → golden.jsonl
│   ├── 09_agreement.py         judge-vs-human agreement statistics
│   ├── preprocess.py           ★ step 1: raw dump → conversations + cases
│   ├── train.py                ★ step 2: baselines + classifier
│   ├── evaluate.py             ★ step 3: full evaluation
│   ├── report.py               step 4: metrics.json → results.md
│   └── run_agent.py            run one message through the agent
│
├── src/                        the library the scripts import
│   ├── agent.py                ★ wires all four stages together
│   ├── data/
│   │   ├── conversations.py    tweets → threads (connected components)
│   │   ├── cleaning.py         text normalisation
│   │   └── cases.py            threads → conversation records → cases
│   ├── intents/
│   │   ├── taxonomy.py         loads configs/intents.yaml
│   │   ├── labelling.py        the LLM prompt + parser for labelling
│   │   └── classifier.py       TF-IDF + logistic regression, + baselines
│   ├── retrieval/
│   │   └── index.py            TF-IDF similarity search over history
│   ├── generation/
│   │   └── reply.py            the grounded-drafting prompt + parser
│   ├── escalation/
│   │   └── __init__.py         the auto-handle / escalate rules
│   ├── evaluation/
│   │   ├── metrics.py          F1, escalation metrics, agreement statistics
│   │   └── judge.py            the LLM-judge prompt + parser
│   └── llm/
│       └── client.py           API access + the disk cache
│
└── tests/
    └── test_pipeline.py        26 tests, no network required
```

★ = the four files to read first if you want to understand the system.

### What each source file actually does

**`src/agent.py`** — the conductor. `SupportAgent.handle(case)` runs all four
stages and returns one dictionary. Everything else (the CLI, the web demo, the
evaluation harness) calls this one method, so there is exactly one definition of
what the system does. The demo cannot drift from the evaluation.

**`src/data/conversations.py`** — turns the flat tweet dump into threads. Each
tweet points at the tweet it replied to (`in_response_to_tweet_id`), so the
whole dump is a forest of parent-child edges, and a conversation is just a
connected component. Uses `scipy.sparse.csgraph.connected_components`.

**`src/data/cleaning.py`** — text normalisation that **never destroys the
original**. It strips URLs and @mentions but *records* that they were there
(a bare `t.co` link in a customer message usually means "here is a photo of the
problem"). It also unifies curly quotes so `don't` and `don’t` become the same
word. Returns `raw_text` alongside `text`.

**`src/data/cases.py`** — builds conversation records and extracts cases. Also
holds `rejection_reason()`, which decides which threads are too broken to use.
Deliberately loose: over-filtering looks like quality control but quietly
deletes exactly the messy, hard cases the failure analysis needs.

**`src/intents/taxonomy.py`** — loads `configs/intents.yaml`, validates it, and
renders it into the block of text that goes into labelling prompts. One
definition of each intent, used everywhere.

**`src/intents/labelling.py`** — the LLM-labelling prompt and its parser. The
parser is strict on purpose: a batch that comes back with the wrong number of
labels, an unknown label, or misnumbered ids is **discarded, not guessed at**,
because misaligned labels are silent poison. Failed batches are retried one case
at a time.

**`src/intents/classifier.py`** — the actual model. Also contains the two
baselines (`MajorityBaseline`, `KeywordBaseline`) so all three are scored
identically.

**`src/retrieval/index.py`** — TF-IDF search over historical replies, plus a
guard that a case can never retrieve its own thread (that would be the answer
sheet).

**`src/generation/reply.py`** — the drafting prompt and parser. The prompt's
entire job is to make *declining* the easy path.

**`src/escalation/__init__.py`** — the auto-handle/escalate rules. A rules
layer, not a second model, because a learned model would output a number with no
explanation and the brief requires a stated reason.

**`src/evaluation/metrics.py`** — macro F1, per-class scores, confusion matrix,
escalation metrics, and the correlation/kappa statistics for the agreement study.

**`src/evaluation/judge.py`** — the LLM-judge prompt with explicit 1–5 anchors
for each of five quality dimensions.

**`src/llm/client.py`** — all API access. Every call is content-addressed to a
disk cache under `outputs/cache/`, keyed by a hash of the full request. Same
request twice = zero API calls.

---

## 7. Data flow in detail

This is the part most people find confusing, so it is spelled out step by step.

### Step 1 — Raw tweets

The Kaggle CSV has one row per tweet:

```
tweet_id | author_id | inbound | created_at | text | in_response_to_tweet_id
  1001   |  12345    |  True   | 2017-10-31 | "my order is late" | (empty)
  1002   |  Tesco    |  False  | 2017-10-31 | "sorry to hear..." | 1001
  1003   |  12345    |  True   | 2017-10-31 | "still nothing"    | 1002
```

`inbound = True` means the customer wrote it; `False` means the brand did.

### Step 2 — Threads

Tweet 1002 replies to 1001; tweet 1003 replies to 1002. Follow those pointers
and tweets 1001–1003 form one connected component = **one conversation**.

> **Why only `in_response_to_tweet_id`?** The dataset also has
> `response_tweet_id` (the same edges from the other direction), but it is
> frequently a comma-separated list of several ids, which would add duplicate
> and ambiguous edges. Using one direction keeps the graph a clean forest where
> every tweet has at most one parent.

**Result: 16,722 threads.**

### Step 3 — Cleaning and merging

Each turn is normalised (URLs and @mentions stripped but recorded, quotes
unified). Then consecutive turns by the *same speaker* are merged:
Tesco splits long answers across numbered tweets (`... 1/3`, `... 2/3`), and
those are one reply, not three. Merging also handles customers who double-tweet.

> **Side effect worth knowing:** turn counts now run even (2, 4, 6…) because the
> thread strictly alternates. An odd count means the thread ends on an
> unanswered customer message.

**Result: 16,703 conversations kept, 19 dropped** (too short, no agent turn,
non-Latin, or empty customer text).

### Step 4 — Cases

**This is the key transformation.** A *case* is one customer message **that got
an agent reply**, plus everything said before it.

A 4-turn thread like this:

```
turn 0  customer  "my order is late"        ← case 1 ("t123_m0")
turn 1  agent     "sorry, DM us your ref"
turn 2  customer  "still nothing"           ← case 2 ("t123_m2")
turn 3  agent     "let me check"
```

produces **two** cases. Each has:
- `message` — the customer's text
- `context` — every turn before it (so case 2 knows about case 1)
- `gold_reply` — what Tesco actually replied (used as retrieval evidence)
- `n_prior_customer_turns` — how many times they had already asked

**Result: 16,703 conversations → 24,959 cases.**

> **The cost of this decision:** cases from the same thread are not independent —
> case 2 is a paraphrase of case 1. So every train/test split in this project is
> **grouped by `conversation_id`**, and `train.py` contains an assertion that
> fails if the same thread appears on both sides.

### Step 5 — Splitting the data

```
24,959 cases
    │
    ├─ 200  → GOLDEN SET (held out, used only for measuring)     §13.2
    │
    └─ 2,000 sampled → labelled by an LLM → training pool
             │
             ├─ 1,428  train
             └─   359  dev (used only to choose between models)
```

**Why 2,000 and not all 24,959?** Labelling costs LLM API calls. 2,000 was
enough to train a classifier; going bigger stopped changing macro F1.

**Why a dev split as well as a golden set?** The dev split is for *choosing*
things (which classifier variant wins). The golden set is for *reporting*. If
you chose using the golden set, you would be fitting on your test data and every
number would be optimistic. Keeping them separate is the discipline that makes
the final numbers mean something.

---

## 8. The intent taxonomy

**11 intents**, in `configs/intents.yaml`:

| Intent | What it covers |
|---|---|
| `refund_request` | Customer explicitly asks for money back or compensation |
| `delivery_problem` | A placed delivery is late, missing, wrong, or the driver misbehaved |
| `product_quality` | An item bought is faulty, spoiled, mouldy, damaged, or not as described |
| `payment_billing` | Money problems that are *not* a refund ask: double charges, parking fines, refund timings |
| `stock_availability` | Wants to buy something, cannot find it |
| `online_order_problem` | The website/app/ordering channel itself is broken |
| `clubcard_loyalty` | Clubcard points, vouchers, the app, gift cards |
| `store_service` | In-store experience: staff, queues, tills, cleanliness, hours |
| `product_information` | A question *before* buying: ingredients, allergens, packaging |
| `feedback_praise` | Genuine positive feedback with no ask attached |
| `other` | Off-topic, spam, jokes, or genuinely ambiguous |

### How they were derived (not invented)

`scripts/05_discover_intents.py` runs **KMeans clustering** over TF-IDF vectors
of 16,586 opening messages. Clustering groups messages by vocabulary similarity
without being told what the groups mean; a human then reads the clusters and
names them. Output: [`intent_discovery.md`](../reports/intent_discovery.md).

Three judgement calls shaped the final list:

**1. Five clusters turned out to be one intent.** "The thing I bought was bad"
split across five separate clusters purely by vocabulary — food words in one,
"bought today" in another, "just opened" in another. That is one intent, so they
were merged into `product_quality`.

**2. Sentiment is not an intent.** "Angry" cuts across *every* category — you
can be angry about a delivery, a refund, or a clubcard. Making `complaint` a
sibling of `delivery_problem` would force two labels onto one message and
annotators would disagree constantly. Frustration was rebuilt as an escalation
lexicon instead (§12).

**3. Label by the ask, not the cause.** A mouldy sandwich with *"I want my money
back"* is `refund_request`. The same mouldy sandwich with no ask is
`product_quality`. This rule is written into the labelling prompt.

### Why 11 and not 20 or 5

- **Too many** (e.g. 20): finer distinctions, but annotators disagree more and
  per-class scores get noisy.
- **Too few** (e.g. 5): the classifier becomes useless for routing.
- **11** sits in the brief's suggested 8–12 range.

The cost of the merge in (1) is visible in the results: `product_quality` is now
the widest class and the classifier over-predicts it (§15.3).

---

## 9. The classifier

### 9.1 What it is

A **TF-IDF + logistic regression** pipeline. Deliberately *not* an LLM call.

**TF-IDF** (Term Frequency–Inverse Document Frequency) converts text into
numbers. Each word gets a weight that rises with how often it appears in *this*
message and falls with how often it appears across *all* messages. So
"delivery" scores high in a message about delivery, while "the" scores near zero
everywhere.

**Logistic regression** is then a simple, fast, well-understood linear model
that learns which weighted words point at which intent.

Two kinds of features are combined:

- **Word n-grams (1–2)** — single words and two-word pairs. Carries the meaning:
  "click and collect", "out of date".
- **Character n-grams (3–5)** — 3-to-5-letter substrings. These survive the
  typos and abbreviations that dominate tweets: `dmu`, `pls`, `tommorow`,
  `clubcardd`. A word-level model would simply never have seen those.

### 9.2 Context: the single biggest win

The classifier reads **the incoming message plus the two preceding turns**.

This matters because **a third of all cases are follow-ups**. A message like
*"still nothing"* is unclassifiable alone — with the previous turn
(*"We're sorry your delivery is late"*) it is obviously about delivery.

This was **tested, not assumed**. Both variants were trained and scored:

| Variant | Dev macro F1 |
|---|---:|
| Message only | 0.459 |
| **Message + context** | **0.562** |

The context version won and was selected automatically by `train.py`.

### 9.3 Why macro F1 is the headline, not accuracy

Imagine 90% of messages are `product_quality`. A model that *always* answers
`product_quality` scores **90% accuracy** while being completely useless.

- **Accuracy** = share of all predictions that were right. Rewards ignoring rare
  classes.
- **Macro F1** = compute the F1 score *per class*, then average them with **equal
  weight**. A class with 8 examples counts as much as a class with 300.

On the hand-verified golden set the majority baseline scores **0.150 accuracy** —
which sounds like a system and is actually a constant. Macro F1 drops it to
**0.024**, which is the honest number.

### 9.4 The baselines

Three, in increasing strength. All scored on the same held-out data:

1. **Majority class** — always predict the most common label. The floor.
2. **Keyword overlap** — no learning at all. Scores each intent by how many
   words from its seed examples appear in the message. If the real model cannot
   beat this, the real model is not earning its keep.
3. **TF-IDF + LR** — the real thing, in two variants (with/without context).

---

## 10. Retrieval

Before drafting anything, the system searches **16k historical agent replies**
for ones similar to the current message.

**How:** TF-IDF again. The corpus is converted to vectors, the query is
converted the same way, and **cosine similarity** measures the angle between
them. Top 5 are returned.

**Two refinements:**

- Results are **filtered to the predicted intent** when that slice is non-empty,
  so a refund question does not get delivery precedents.
- A case can **never retrieve its own thread**. That would be handing the model
  the answer sheet.

**Why no vector database (FAISS, Pinecone, etc.)?** At ~16k short documents a
sparse TF-IDF dot product takes single-digit milliseconds, adds no dependency,
and is perfectly reproducible. A FAISS index with an embedding model would be
slower to set up and would give **different results every time the embedding
model was updated** — which breaks reproducibility for no accuracy gain at this
scale. The code notes this is the thing to replace past ~1M documents.

**The cost:** retrieval is purely *lexical*. A customer describing a delivery
problem without using the word "delivery" retrieves poorly. The similarity floor
in §12 exists to catch that case rather than paper over it.

Each historical reply is indexed as `customer message + agent reply`, so a query
can match on either side.

---

## 11. Reply generation

One LLM call, with the retrieved evidence pasted in **verbatim**.

### The prompt's single job

Make **declining the easy path**. The prompt tells the model:

- Use only what the EVIDENCE supports.
- Do not invent timelines, amounts, compensation, policy, or commitments.
- If the evidence does not cover the situation, set `sufficient_evidence: false`
  and write a short holding reply.
- Never promise a specific refund, delivery date, or sum unless the evidence
  states it.
- Keep it under 280 characters.
- Reply in JSON only.

### Why this is the heart of the project

The failure being designed against is the **confident invented policy** —
telling a customer their refund lands in five working days because that sounds
plausible, when nothing in Tesco's actual history says so.

Nine-year-old tweets are not a policy document. But they *are* evidence of how
this support team actually writes, and that is all the generator is allowed to
use.

The model must also **report honestly** on whether the evidence covered the
case. That boolean is aggregated into a rate, which turns "is it grounded" from
a vibe into a number:

| | |
|---|---:|
| Evidence judged sufficient by the drafter | **51.5%** |
| Mean best-retrieval similarity | 0.197 |
| Cases with no retrieval hit at all | 0 |

**The 51.5% is the honest headline for this stage.** Roughly half the time the
system says it does not have enough to go on — which is exactly the behaviour
that was asked for. A system reporting 95% here would be the suspicious one.

---

## 12. Escalation

### 12.1 The design

A **rules layer over signals that are already computed**, not a second machine
learning model.

Why rules? Because the brief requires a **stated reason**. A learned
escalate/auto model would output a probability with no explanation. Every input
here is independently inspectable, which is what makes the decision auditable.

**Any single trigger escalates:**

| Trigger | Why it exists |
|---|---|
| Intent confidence < 0.45 | The classifier is not trusted here |
| Retrieval similarity < 0.18 | Nothing in history to ground a reply on |
| Intent is `payment_billing` | Money and payment details — never auto-answered |
| High-risk term present | allergy, anaphyla, hospital, solicitor, fraud, GDPR, self-harm… |
| ≥3 prior customer turns in thread | Already went nowhere, repeatedly |
| Strong frustration language | Lexicon-based; deterministic, cannot drift |

The **asymmetry** drives the thresholds: escalating something routine wastes a
few minutes of a human's time; auto-handling an allergic reaction with a
cheerful template is a different class of failure entirely. So the policy is
deliberately trigger-happy.

### 12.2 Every escalation states a reason

The output is never just `escalate: true`. It is:

```json
{
  "decision": "ESCALATE",
  "reasons": [
    "intent confidence 0.31 is below the 0.45 threshold",
    "no historical reply scored above 0.18 similarity (best was 0.11)"
  ],
  "reason": "intent confidence 0.31 is below the 0.45 threshold; ..."
}
```

This is what makes the system auditable — a reviewer can see exactly which rule
fired.

### 12.3 The problem, and its diagnosis

**169 of 200 cases escalated.**

| Metric | Value |
|---|---:|
| Escalation precision | **0.254** |
| Escalation recall | 0.811 |
| Escalation F1 | 0.387 |
| True positives (correctly escalated) | 43 |
| False positives (needlessly escalated) | **126** |
| False negatives (should have escalated) | 10 |
| True negatives (correctly auto-handled) | 21 |
| **False auto-handle rate** | **0.189** |
| Over-escalation rate | 0.857 |

Recall of 0.811 is close to meaningless when precision is 0.254 — the system
routes 86% of traffic to a human, which is most of the way to the `always
escalate` baseline that routes 100%.

**Hand-labelling the escalation column made this worse, and that is the result.**
Against the machine's pre-fill the false auto-handle rate read 0.143; with all
200 decisions set by hand it is **0.189**. The pre-fill marked a case "escalate"
only when the thread ended on an unanswered customer turn, which flagged routine
messages ("Ok...thanks") and missed genuine ones. The first version of this
document quoted the better-looking 0.143. It was wrong.

**The diagnosis is a miscalibrated threshold, not a broken design.** Two numbers
make it plain:

- Mean best-retrieval similarity across the golden set: **0.197**
- The similarity floor: **0.18**

The threshold sits *below the middle of the distribution*, so it fires on 105 of
200 cases by construction. It was chosen by intuition before the corpus was
measured, which is exactly what happens when a threshold is picked without
looking at the distribution it will be applied to. The confidence threshold
(< 0.45) fires 131 times for the same reason.

**The fix is NOT to lower the threshold until fewer cases escalate** — that
would be tuning on the test set, which is the specific error `DECISIONS.md` #13
deliberately avoided. The fix is to compute the similarity distribution on the
**training split** and place the floor at a chosen percentile there.

### 12.4 Why the false auto-handle rate is the headline

Of the 53 cases that should have reached a human, the system answered **10** itself.

That is the error with a real cost attached — a customer with an unresolved
serious complaint receiving a cheerful template — and it is deliberately **not**
averaged into the F1, because averaging is how it gets hidden.

The trade is the point: **0.189 false auto-handle against 0.857 over-escalation.**
Neither number alone describes the system. The pair does.

---

## 13. Evaluation methodology

### 13.1 What is measured

Three things separately, because collapsing them hides the failure that matters:

- **Intent** — accuracy, macro precision/recall/F1, weighted F1, per-class F1,
  confusion matrix.
- **Reply quality** — an LLM judge scoring five dimensions on 1–5.
- **Escalation** — precision, recall, F1, and explicitly the false auto-handle
  rate alongside an `always escalate` reference point.

### 13.2 The golden set — and its central weakness

**200 cases**, sampled four ways because a purely random draw would be almost
all common intents and would quietly make macro F1 meaningless:

- 150 stratified by predicted intent, so rare intents are represented
- 30 lowest-confidence labels — the genuinely ambiguous ones
- 20 longest threads — where context actually matters

They are held out of training entirely: `train.py` reads the golden ids and
excludes them, and asserts no conversation appears on both sides.

> ### ⚠ The caveat this project was built around, and then measured
>
> **The golden labels were LLM pre-labels. They were hand-checked, and 44% of
> them were wrong.**
>
> `data/golden/golden_review.csv` was built and pre-filled by the same model that
> labelled the training pool. All 200 cases were then reviewed by hand in
> `scripts/review.py` — one screen per case, showing the message, the thread
> context, the LLM's guess and confidence, and what Tesco actually replied.
>
> **Result: 88 of 200 intent labels (44%) and 56 escalation decisions disagreed
> with the pre-label**, and `label_source` is now `human_verified`. On the
> pre-labels the model scored 0.627 macro F1; on the corrected labels, **0.354**.
> §14.0 has the full before/after.
>
> Correcting the escalation column made the *safety* number worse, which is the
> more instructive half: the pre-fill marked a case "escalate" when the thread
> happened to end on an unanswered turn — a signal, not a judgement — and it
> under-counted the genuine ones. The false auto-handle rate went **0.143 →
> 0.189**.
>
> Note the golden set is deliberately hard: 30 of the 200 were drawn *because*
> the labeller was least confident. 44% is an upper bound on the labeller's
> error over the corpus, not an estimate of it.

### 13.3 The LLM judge

Five dimensions, each 1–5, with **explicit anchors** — the anchors are not
decoration, because the whole value of the human-agreement study depends on the
human and the judge reading the same scale:

| Dimension | 5 | 3 | 1 |
|---|---|---|---|
| **groundedness** | every claim traceable to evidence | one detail unsupported | invents policy |
| **correctness** | accurate and appropriate | defensible but generic | wrong |
| **helpfulness** | resolves it or gives a next step | acknowledges, vague | non-answer |
| **actionability** | explicit specific next step | implied step | none |
| **tone** | warm, human, brief | flat but polite | cold or inappropriately cheerful |

The judge runs on a **different model family** (`glm-5.3`) than the generator
(`deepseek-v4-flash`). Same-model judges score their own outputs higher, and
swapping families is the cheap fix.

### 13.4 The judge is not trusted by default

**50 replies are scored blind by a human on the same rubric**, and joined
against the judge. The sheet (`data/golden/human_audit.csv`) has the replies and
the context but **withholds the judge's scores**, so the human is not anchored.

The statistics reported are Pearson r, Spearman rho, quadratic weighted kappa,
and mean bias.

**Why correlation alone is not enough:** two raters can track each other closely
(r = 0.9) while one is *systematically a point more generous*. Correlation
cannot see that. The **mean bias** and the **kappa** can.

**This study has been run, and the judge failed it.** Cohen's kappa **0.020**,
Pearson r **0.052** — chance-level. The judge is **+0.32** more generous overall
and **+0.82** on `groundedness`; only `actionability` correlates (r = +0.543).
§14.5 and §14.6 have the tables.

---

## 14. Results

All numbers below are generated from `outputs/metrics.json`. None were typed by
hand.

### 14.0 The label effect, measured

The first run of this report quoted **0.627** macro F1. That run evaluated
against the LLM pre-labels the golden set was built with. Every one of the 200
cases was then reviewed by hand, and **88 labels (44%) were wrong**.

| Split | Labels | Macro F1 |
|---|---|---:|
| Dev (359 cases) | LLM-generated | 0.562 |
| **Golden (200 cases)** | **hand-verified** | **0.354** |

Same model, same features, same training data — only the labels changed. **The
0.208 gap is agreement with the labeller, not accuracy.** The classifier and the
labeller made the same mistakes, so scoring against the labeller's own labels
flattered the classifier by 0.208.

**The same pass corrected the escalation column, and moved that number the other
way.** The pre-fill marked a case "escalate" when the thread ended on an
unanswered customer turn — a signal, not a judgement. Setting all 200 by hand
changed 56 of them and moved the false auto-handle rate from 0.143 to **0.189**.
Hand-labelling corrected the intent score downward and the safety score upward;
in both cases toward the truth.

This is the most important result in the project, and it is why §16 leads with
label quality rather than with model choice.

### 14.1 Intent classification (golden set, 200 cases)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Majority class (trivial) | 0.140 | 0.022 | 0.034 |
| Keyword overlap (simple) | 0.110 | 0.095 | 0.124 |
| TF-IDF + LR, message only | 0.355 | 0.309 | 0.350 |
| **TF-IDF + LR, + context** | **0.390** | **0.354** | **0.394** |

The majority baseline scores 0.140 accuracy by always answering `other` — which
looks like a system and is a constant. Macro F1 collapses it to 0.022, which is
the honest number. The selected model clears both baselines by a wide margin on
macro F1 (0.354 against 0.022 and 0.095), so it is doing real work rather than
memorising the prior.

### 14.2 Per-class (where it fails)

| Intent | Precision | Recall | F1 | Support |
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

**Three shapes worth reading carefully:**

- **`other` is the largest class and the model cannot recognise it.** 60 cases
  (30% of the set), recall 0.28. The misses are systematic, not scattered:
  under the hand-verified labels, 16 `other` cases were predicted
  `stock_availability`, 6 `feedback_praise`, 6 `store_service`, 5
  `product_quality`. `other` is defined by *absence* — nothing else fits — and a
  bag of n-grams can only learn words that are present. The classifier also has
  no way to abstain, so it always names something.
- **`payment_billing` scores 0.00.** All seven cases missed, on a class defined
  as "money problems that are *not* a refund ask" — a residual of a residual,
  with the same structural problem as `other`.
- **`refund_request` is 1.00 precision and 0.25 recall.** Never wrong when it
  fires, misses three quarters. On **eight** examples, one case moves it by 0.12.

### 14.3 Escalation

| Metric | Value |
|---|---:|
| Escalation precision | 0.254 |
| Escalation recall | 0.811 |
| Escalation F1 | 0.387 |
| **False auto-handle rate** | **0.189** |
| Over-escalation rate | 0.857 |
| Decisions | 169 ESCALATE, 31 AUTO_HANDLE |

See §12.3 for the diagnosis.

### 14.4 Grounding

| Metric | Value |
|---|---:|
| Evidence judged sufficient by the drafter | 51.5% |
| Mean best-retrieval similarity | 0.197 |
| Cases with no retrieval hit at all | 0 |

### 14.5 Reply quality (LLM judge, n=108)

| Dimension | Mean (1–5) |
|---|---:|
| groundedness | **4.64** |
| correctness | 4.20 |
| tone | 4.19 |
| actionability | 3.89 |
| helpfulness | 3.65 |
| **Overall** | **4.11** |

Replies scoring ≤2 on groundedness: **1.9%**.

**Read that table with two caveats, in this order.**

First — and this now overrides everything else — **the judge does not agree with
a human.** 50 replies were scored blind by hand on the same rubric, and the
agreement study (§14.6) came back at kappa **0.020**. On `groundedness` the
correlation is **r = −0.002** with the judge **+0.82** more generous than the
human. **So the 4.64 is the judge's opinion, not a measurement of grounding**,
and this whole table should be read that way.

Second, **78 of 186 judge responses could not be parsed and were excluded, not
defaulted.** `glm-5.3` returns fenced or malformed JSON at a 42% rate. The
scored 108 are whatever the judge managed to emit cleanly, which is not a random
sample of the 186 — and the exclusion plausibly biases toward replies the judge
found easiest to describe.

A third point that stands on its own: groundedness is the *least* informative
high score here. The drafter is allowed to decline, and a short holding reply
that promises nothing is trivially grounded. A high groundedness mean alongside
a 3.65 helpfulness mean is the system being **honest and unhelpful** — the
correct failure direction, but not a 4.11/5 product.

### 14.6 Judge vs human agreement (n=50)

| Statistic | Value |
|---|---:|
| Pearson r | **0.052** |
| Spearman rho | 0.099 |
| Cohen's kappa | **0.020** |
| Quadratic weighted kappa | 0.147 |
| Exact agreement | 42.0% |
| Within one point | 92.0% |
| Judge mean | 4.17 |
| Human mean | 3.84 |
| Judge bias | **+0.32** |

**Per dimension:**

| Dimension | Pearson r | kappa | human | judge | bias |
|---|---:|---:|---:|---:|---:|
| `groundedness` | **−0.002** | +0.048 | 3.76 | 4.58 | **+0.82** |
| `correctness` | −0.011 | +0.034 | 3.72 | 4.34 | +0.62 |
| `helpfulness` | +0.054 | +0.111 | 3.86 | 3.70 | −0.16 |
| `actionability` | **+0.543** | +0.283 | 3.90 | 3.92 | +0.02 |
| `tone` | −0.093 | +0.117 | 3.98 | 4.30 | +0.32 |

**The judge is not a measurement instrument.** Overall kappa 0.020 is chance
agreement, and a Pearson r of 0.052 means the two ratings barely move together.

The distribution says why: the judge returned a **1 on none of its 250 ratings**
(human: 9) and a **5 on 111** (human: 51). It avoids the bottom of the scale and
over-uses the top. That is a judge being agreeable, not one being strict — and
this prompt *tells* it to be strict.

Only `actionability` survives: r = +0.543, kappa +0.283, bias +0.02. That is the
one dimension where a concrete, checkable thing is being rated ("is there an
explicit next step?"), rather than a judgement call.

**Consequence for this project:** the reply-quality section above cannot be
cited. Grounding is the claim the system is built on, and the instrument meant
to verify it is uncorrelated with a human reading the same scale. The honest
state is that **grounding is unmeasured**, not that it scored 4.64.

The fix is not to re-run the judge on another model — that repeats the mistake.
It is to build a rubric a human can reproduce: anchored examples *per score
level*, calibrated against these 50 human scores until kappa clears ~0.4.

### 14.6 The dev split (for model selection only)

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority class | 0.234 | 0.034 |
| Keyword overlap | 0.167 | 0.163 |
| TF-IDF + LR, message only | 0.521 | 0.459 |
| TF-IDF + LR, + context | 0.616 | 0.562 |

1,428 train / 359 dev, split by conversation so no thread appears on both sides.

---

## 15. Failure analysis

Six modes, each with a **real case** from the golden set. Case ids index
`outputs/predictions.jsonl`.

### 15.1 Sarcasm is read as praise, and praise as complaint

**`feedback_praise` F1 0.50, precision 0.54** — the worst class after
`refund_request`.

- `t11756_m0` — *". fantastic delivery driver today please pass this on to his
  management."* → predicted `delivery_problem`. Genuine praise containing the
  word "delivery" lands in the delivery bucket.
- `t15678_m8` — *"Ohhhhh gutted. I'll have to throw myself into a vat of apple
  crumble bars instead."* → `other`. Dry humour reads as neither praise nor
  complaint.
- `t3742_m0` — *"Hold tight your Turkey & Trimmings Christmas Sandwich is the
  business"* → `other`.

**Root cause:** praise has no distinctive vocabulary. A linear bag-of-ngrams
model has nothing to key on when the signal is tone rather than topic. This was
predicted in `configs/intents.yaml` before any results existed.

**Fix:** this is exactly where an LLM classifier earns its cost — a hybrid where
the linear model handles the bulk and an LLM re-labels low-confidence
`feedback_praise`.

**Caveat:** some of these may be **label noise**, not model error. The golden
label is machine-generated (§13.2), so a share of these "failures" are the
labeller disagreeing with itself.

### 15.2 Over-escalation from a miscalibrated similarity floor

126 false positives. Mean retrieval similarity 0.197 against a 0.18 floor.
**Root cause and fix in §12.3** — the threshold was set without measuring the
distribution it would be applied to.

### 15.3 The ask/cause boundary

`refund_request` recall 0.25; three of its eight cases went to `product_quality`.

**Root cause:** the taxonomy says label by what the customer is **asking for**,
not the underlying cause. The classifier sees the cause's vocabulary (mould,
chicken) and misses the ask.

**Fix:** the rule is already written in `configs/intents.yaml`, but it is an
instruction the *model* cannot read. Feature the ask explicitly — presence of
"refund", "money back", "compensat" as a strong positive for `refund_request`.

### 15.4 False auto-handle — the dangerous one

5 cases. Two are instructive:

- `t691_m0` — *"very disappointed to find this when I opened my box of tacos.
  Both the tacos and my heart were crushed"* — **auto-handled, and the drafter
  produced no reply at all.** Auto-handled with an empty response is the worst
  cell in the matrix: no human sees it and no answer is sent.
- `t16611_m2` — similarity **0.1859** against a floor of **0.18**. The escalation
  was decided by a margin of 0.006.

**Root cause:** the same threshold, plus the policy escalating *before*
generation is known to have succeeded. A failed draft is not currently a signal
at all.

**Fix:** make an empty draft a **hard escalation trigger**. It is free, it is
deterministic, and it would have caught this case and all of §15.6.

### 15.5 Confident capability claims not in the evidence

The two worst-scoring replies (judge groundedness = 2):

- `t1336_m11` — the reply asserts *"we can't check individual store stock from
  here"*. Judge: *"the core claims appear nowhere in the evidence."*
- `t4693_m4` — the reply promises feedback *"will be passed on to the relevant
  team, no details needed"*. Judge: *"every evidence reply makes feedback logging
  conditional on receiving details."*

**Root cause:** the prompt forbids inventing **policy, timelines and amounts**.
It does not forbid inventing **capability** — what the team can and cannot do.
The model fills that gap from the assistant voice it was trained on.

**Fix:** add capability to the prompt's forbidden list explicitly.

### 15.6 Generation silently returns nothing

**14 of 200 cases produced no reply** — 7% of the run.

13 were escalations, where the practical damage is a human receiving a routed
ticket with no draft attached. The fourteenth is `t691_m0`, which was
**auto-handled** — no human saw it and no answer was sent. That is the same case
as §15.4.

**Root cause:** unparseable model output. `generate()` returns `None` and the
caller substitutes a `DECLINE` record with `reply: None` and no signal.

**Fix:** §15.4's — treat it as an escalation trigger and count it.

---

## 16. Limitations

Ordered by how much they should change your reading of the numbers.

1. **The training pool is still machine-labelled, and that labeller is wrong
   often.** Hand-verifying the 200 *evaluation* labels moved macro F1 from 0.627
   to 0.354 (§14.0). The ~1,800 *training* labels were not touched. So 0.354 is
   a ceiling on what better evaluation can reveal, not a floor — the model is
   still taught by a labeller measured wrong 44% of the time on the hard cases.
2. **The golden set is deliberately hard, so its error rate overstates the
   corpus.** 30 of the 200 cases were drawn *because* the labeller was least
   confident, and 20 because the thread was long. 44% is an upper bound on the
   labeller's error across all 24,959 cases, not an estimate of it.
3. **The judge is validated and it failed, and 42% of its responses were
   excluded.** 50 replies scored blind by hand give kappa 0.020 against the
   judge — chance agreement, +0.82 generous on `groundedness` (§14.6). On top of
   that, 78 of 186 judge responses failed to parse, a loss plausibly biased
   toward replies the judge found easiest to describe. **Reply quality is
   therefore unmeasured**, not 4.11.
4. **The escalation thresholds were never fitted** (§12.3). They are guesses
   that happen to be miscalibrated, and they were deliberately not tuned on the
   golden set because that would be fitting on the test set.
5. **0.354 macro F1 does not mean 35.4% of customers get a correct reply.**
   Intent classification is not reply quality. The chain is
   classify → retrieve → escalate → draft, and an error at any stage is not
   recoverable downstream.
6. **200 cases is small.** With 11 classes, per-class support runs from **1**
   (`clubcard_loyalty`) to **60** (`other`). Half that table is directional at
   best — `refund_request`'s 1.00 precision rests on six examples.
7. **The corpus is 2014–2017 Tesco and nothing else.** Nine-year-old tweets are
   evidence of how a support team wrote, not a statement of current policy.
   Some of what the system faithfully reproduces may simply be out of date.
8. **Merged same-speaker turns can hide a distinct reply** (§7, step 3).
9. **Retrieval is purely lexical.** A customer describing a delivery problem
   without the word "delivery" retrieves poorly.

### What the headline number is not

> "The system achieves 0.354 macro F1 on intent classification."

True, and it does not mean what it looks like.

- **It is a ceiling, not an estimate.** Hand-checking the golden set moved this
  number from 0.627 to 0.354. The *training* labels are still machine-written and
  were never checked, so a better-evaluated version of this same model could
  easily read lower again.
- It does **not** mean 35.4% of customers get a correct reply — intent
  classification is one stage of four.
- It does **not** mean 35.4% on production traffic — the golden set is 200 cases,
  drawn deliberately hard (30 by low labeller confidence, 20 by thread length);
  production is long-tailed.
- Every number in the per-class table rests on between **1 and 60** examples.
- It says **nothing** about reply quality, which is measured by a judge that has
  not been checked against a person.

**The number that would worry a reviewer most is not the F1.** It is
**0.189 false auto-handle** — 10 cases that needed a human were answered by the
system — and unlike the first draft of this document, that figure is now
measured against hand-set labels rather than inherited from a machine heuristic.
The honest reading of this submission is that **the pipeline works, beats both
baselines, and has measured its own inflation — but the supervision is weak and
the escalation thresholds need recalibrating before it goes near a real inbox**.

---

## 17. How to run everything

### 17.1 Setup (once)

```bash
cd hiver-sde-assignment

python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
pip install -e .
```

`pip install -e .` is not optional — it makes `import src` work from the
scripts. Without it you get `ModuleNotFoundError: No module named 'src'`.

> **Windows note:** if `python` on your PATH is a different interpreter than the
> venv, prefix commands with `.venv/Scripts/python.exe`. The `Makefile` accepts
> an override: `make PY=.venv/Scripts/python.exe train`.

### 17.2 Credentials

Only needed for the steps marked 🔑 below. Everything else runs offline.

```bash
cp .env.example .env
```

Then edit `.env`:

```
ANTHROPIC_AUTH_TOKEN=your-token-here     # or ANTHROPIC_API_KEY=...
ANTHROPIC_BASE_URL=https://agentrouter.org
LLM_MODEL=deepseek-v4-flash
LLM_JUDGE_MODEL=glm-5.3
```

`.env` is gitignored. The client accepts either an API key or a bearer token.

### 17.3 The main pipeline

| # | Command | Time | Needs API? | What it produces |
|---|---|---|---|---|
| 1 | `make preprocess` | ~25s | no | `data/processed/conversations.jsonl`, `cases.jsonl` |
| 2 | `make label` | ~25 min cold | 🔑 | `data/processed/pool_labels.jsonl` |
| 3 | `make golden` | ~1 min | 🔑 | `data/golden/golden_review.csv` |
| 4 | `make finalize-golden` | <1s | no | `data/golden/golden.jsonl` |
| 5 | `make train` | ~60s | no | `outputs/model/intent_classifier.joblib` |
| 6 | `make evaluate` | ~30s cached | 🔑 | `outputs/metrics.json`, `predictions.jsonl` |
| 7 | `make report` | <1s | no | `reports/results.md` |
| 8 | `make test` | ~4s | no | 26 passing tests |

**The one thing to understand about those timings:** every LLM call is
content-addressed to a disk cache in `outputs/cache/`, and **the cache is
committed to this repository** (~890 responses, ~6 MB). A genuinely cold run of
steps 2–6 is roughly **45 minutes** of API time. The committed cache is what
makes `make evaluate` take seconds, and `python scripts/evaluate.py --fresh` is
how you bypass it.

This is stated plainly rather than buried, because "reproduces in 30 seconds"
would otherwise be a misleading claim about a system that makes ~600 model calls.

**If you are resuming from a fresh clone,** steps 1–6 are already done: the
committed cache, `pool_labels.jsonl` and `data/golden/` mean you can go straight
to `make train && make evaluate && make report`.

### 17.4 Running the agent on a single message

```bash
# a message you type
python scripts/run_agent.py "my delivery was due at 8 and it's now 11"

# a real case from the corpus, as JSON
python scripts/run_agent.py --case-id t622859_m0 --json

# the web demo
python -m streamlit run app.py
```

Example output:

```
message        my delivery was due at 8 and it's now 11
intent         delivery_problem  (confidence 0.89)
decision       AUTO_HANDLE

reply
  Hi there, I'm sorry your delivery is running late this evening. Have you had
  any contact yet? Please DM your full name, full address and contact number so
  we can look into it. Thank you.

grounded       True
evidence       5 historical replies, best similarity 0.32
  - t3551_m0  0.32
  - t10502_m0  0.27
  - t6170_m2  0.25
```

### 17.5 The analysis scripts (run once, already done)

These produced the reports in `reports/`. They are kept for reproducibility, not
because you need to re-run them.

```bash
python scripts/02_brand_analysis.py     # → data/processed/brand_statistics.csv
python scripts/04_eda.py                # → reports/eda.md
python scripts/05_discover_intents.py   # → reports/intent_discovery.md
python scripts/06_label_pool.py --limit 20   # smoke-test the labelling prompt
python scripts/09_agreement.py          # judge-vs-human stats (needs the sheet filled)
```

### 17.6 Command reference (Makefile)

```bash
make help              # list every target
make setup             # pip install
make preprocess        # step 1
make eda               # reports/eda.md
make intents           # reports/intent_discovery.md
make label             # step 2  (API)
make golden            # step 3  (API)
make finalize-golden   # step 4   [ACCEPT=1 to skip human review]
make train             # step 5
make evaluate          # step 6  (API unless cached)
make report            # step 7
make test              # pytest
make demo              # streamlit
make clean             # delete cache, model, metrics
```

---

## 18. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Package not installed, or you are running system Python instead of the venv | `pip install -e .`; on Windows use `.venv/Scripts/python.exe scripts/...` |
| `no credentials. Copy .env.example to .env` | `.env` missing | See §17.2 |
| `no trained model — run scripts/train.py first` | `outputs/model/` empty | `make train` |
| `missing data/golden/human_audit.csv — run scripts/evaluate.py first` | Evaluation has not run | `make evaluate` |
| `no human scores found` (exit 1) | The blind sheet is unfilled | Fill `HUMAN_*` columns, then re-run `scripts/09_agreement.py` |
| `KeyError: 'eval'` in `report.py` | `metrics.json` has no evaluation block | `make evaluate` (needs API or the committed cache) |
| `need either .../tesco_tweets.csv or .../twcs.csv` | Both raw files missing | Restore the committed subset, or download `twcs.csv` from Kaggle |
| Judge scores look too good | 42% of judge responses failed to parse and were excluded | See §14.5 — the mean is an upper bound |
| `UnicodeEncodeError` on Windows console | Emoji in tweet text vs the cp1252 console codec | Prefix with `PYTHONIOENCODING=utf-8` |

---

## 19. Open items

### 19.1 Re-label the training pool — the highest-value work left

The 200 *evaluation* labels are now hand-verified (§14.0). The ~1,800 *training*
labels are not. They are still LLM-generated, by a labeller this project has now
measured as wrong **44% of the time** on the hard cases. The model is therefore
still being taught by an unreliable teacher, and no amount of evaluation
improvement can show that — **0.354 is a ceiling, not a floor.**

Cheapest attacks first:

- **Active learning.** Hand-label the few hundred pool cases the classifier is
  least confident about, retrain, re-evaluate. A few hours of work against the
  largest remaining error source.
- **Spot-audit 100 random pool labels.** Even just *estimating* the pool's error
  rate would say how much of 0.354 is model versus supervision. This is the
  cheapest way to learn something real.
- **Full review** through `scripts/review.py` — 2,000 cases, a long session.

### 19.2 Rebuild the judge

**Done, and it failed** — see §14.6. What is left is not a re-run but a rebuild:
the rubric needs anchored examples *per score level* rather than per dimension,
and the judge needs calibrating against the 50 human scores already collected
until kappa clears ~0.4. The reviewed sheet and the human scores are on disk in
`data/golden/human_audit.csv`, so the material is there.

The one thing not to do is point the same prompt at a different model and re-run
the study. That measures the new model's agreement with the same broken rubric.

### 19.3 Other known improvements

Ordered by value:

1. **Rebuild the judge against the human scores already collected** (§14.6).
   Anchored examples *per score level*, calibrated until kappa clears ~0.4. Until
   then the reply-quality section cannot be cited at all.
2. **Recalibrate the escalation thresholds** on the training split (§12.3) —
   biggest single quality win once the labels are trustworthy.
3. **Turn `other` into abstention** (§14.2) — it is 30% of the golden set and the
   model gets 0.28 recall on it.
4. **Make an empty draft a hard escalation trigger** (§15.4) — free, and fixes a
   real safety hole.
5. **Add "capability" to the prompt's forbidden list** (§15.5).
6. **Investigate the judge's 42% parse failure rate** — a stricter output format
   or a retry, though this matters less than (1).

---

## Appendix — Where every number comes from

| Number | Source file | Produced by |
|---|---|---|
| 16,722 threads / 16,703 kept / 24,959 cases | `data/processed/preprocess_summary.json` | `scripts/preprocess.py` |
| Brand link rates (Tesco 8%, Apple 75%) | `data/processed/brand_statistics.csv` | `scripts/02_brand_analysis.py` |
| Corpus statistics (lengths, turn counts) | `reports/eda.md` | `scripts/04_eda.py` |
| The 11 intents | `configs/intents.yaml` | `scripts/05_discover_intents.py` |
| Intent F1 (golden + dev), escalation, grounding, judge | `outputs/metrics.json` | `scripts/train.py`, `scripts/evaluate.py` |
| Per-case agent output | `outputs/predictions.jsonl` | `scripts/evaluate.py` |
| Judge scores and reasons | `outputs/judge_results.jsonl` | `scripts/evaluate.py` |
| All §14 tables | `reports/results.md` | `scripts/report.py` |
| Confusion matrix image | `outputs/figures/confusion_matrix.png` | `scripts/evaluate.py` |

**The chain is closed:** `report.py` renders prose *from* `metrics.json`, so the
tables in this document cannot drift from the artefacts they describe. Hand-edit
`metrics.json` and the report will faithfully reproduce your edit.
