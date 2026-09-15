# Project spec

What is being built, what it is measured against, and what "done" means. Written
before the code, kept honest afterwards — where the built system diverges from
this document, the divergence is noted rather than the document quietly edited.

---

## 1. Problem statement

Hiver's customers run support inboxes. The work is repetitive: the same twenty
questions arrive in slightly different words, and a human retypes the same
answer. The interesting part is not automating the easy 60% — it is knowing
which 40% must not be automated.

So the deliverable is not a chatbot. It is a **triage and drafting agent**:

1. Read an incoming customer message in the context of its thread.
2. Decide what the customer is asking for (**intent**).
3. Find how this brand actually resolved similar cases before (**retrieval**).
4. Draft a reply grounded only in that history (**generation**).
5. Decide whether a human must handle it anyway, and say why (**escalation**).

Step 5 is the point. A system that drafts confidently and escalates nothing is
worse than no system, because it fails silently and at scale.

## 2. Dataset

*Customer Support on Twitter* — Thought Vector / Kaggle, CC BY-NC-SA 4.0.
~2.8M tweets of real customer↔brand exchanges across 100+ brands, 2014–2017.

Fields used: `tweet_id`, `author_id`, `inbound`, `created_at`, `text`,
`in_response_to_tweet_id`.

Used for non-commercial research here. No labelled data ships with it — the
absence of labels is the central constraint on the whole project and drives
decisions 7, 8 and 14 in `DECISIONS.md`.

## 3. Selected brand

**Tesco.** 16,722 threads, 16,703 kept, 24,959 cases.

Chosen on **redirect-link rate**, not volume: the share of historical agent
replies that are nothing but a link. AppleSupport 75%, UPSHelp 85%, AmazonHelp
41%, Tesco 8%. The brief asks for replies grounded in historical resolution —
if three-quarters of the history is *"go here"*, there is nothing to ground on.
Full reasoning: `reports/brand_selection.md`.

A 13 MB Tesco subset is committed to `data/raw/tesco_tweets.csv`. It is **closed
under the thread relation**, so reconstruction on it is identical to
reconstruction on the full 493 MB dump (verified: same 16,722 threads).

## 4. Input

A **case** — one answered customer message plus its thread context:

```json
{
  "case_id": "t622859_m0",
  "conversation_id": "t622859",
  "message": "my delivery was due at 8 and it's now 11",
  "context": [{"speaker": "customer", "text": "..."}],
  "n_prior_customer_turns": 0,
  "is_first_message": true
}
```

A **case is not a conversation.** A four-turn thread holds two separate customer
asks; one row per conversation would discard most of the data. 16,703
conversations → 24,959 cases. The cost is that cases from one thread are
correlated, so every train/dev split is grouped by `conversation_id`.

## 5. Output

Exactly this shape, for every input:

```json
{
  "case_id": "...",
  "intent": "delivery_problem",
  "intent_confidence": 0.91,
  "retrieval_similarity": 0.62,
  "decision": "AUTO_HANDLE",
  "reason": null,
  "reasons": [],
  "evidence": [{"case_id": "t123_m0", "similarity": 0.62}],
  "reply": "...",
  "grounded": true,
  "reply_for": "customer"
}
```

`decision` is one of `AUTO_HANDLE` / `ESCALATE`. When it is `ESCALATE`, `reason`
is non-empty and human-readable, and `reply_for` becomes `human_review` — the
draft is written for the agent to send, not for the customer.

No free-form text is ever returned. Every field is machine-checkable.

## 6. Intent taxonomy

**11 labels**, derived from KMeans over TF-IDF on 16,586 opening messages rather
than chosen upfront (`reports/intent_discovery.md`). Definitions with
include/exclude rules live in `configs/intents.yaml`.

`refund_request`, `delivery_problem`, `product_quality`, `payment_billing`,
`stock_availability`, `online_order_problem`, `clubcard_loyalty`,
`store_service`, `product_information`, `feedback_praise`, `other`.

Three calls that shaped it:

- **Five clusters were one intent.** "The thing I bought was bad" split across
  five clusters by vocabulary alone (food words vs "bought today" vs "just
  opened"). Merged into `product_quality`.
- **Sentiment is not an intent.** "Angry" cuts across every intent. Making
  `complaint` a sibling of `delivery_problem` would force two labels per message
  and destroy annotator agreement. Frustration is caught by the escalation
  lexicon instead.
- **Label by the ask, not the cause.** A mouldy sandwich with "I want my money
  back" is `refund_request`; the same sandwich with no ask is `product_quality`.

Target range was 8–12. Eleven sits inside it; a 20-label taxonomy would separate
`product_quality` but annotation agreement would collapse.

## 7. Reply-generation strategy

Retrieve, then generate **only from what was retrieved**.

- **Retrieval**: TF-IDF over ~16k historical agent replies, top-k = 5, filtered
  to the predicted intent when that slice is non-empty. Never retrieves the
  case's own thread — that is the answer sheet.
- **No vector database.** The corpus is ~16k short documents; a sparse dot
  product is single-digit milliseconds, adds no dependency, and is
  deterministic across runs. FAISS plus an embedding model would be slower to
  set up and would drift with embedding versions.
- **Generation**: one LLM call, JSON-only, with the retrieved evidence pasted in
  verbatim. The prompt's job is to make **declining the easy path**. If the
  evidence does not cover the situation the model must set
  `sufficient_evidence: false` and write a holding reply rather than invent a
  timeline, an amount, or a policy.

`sufficient_evidence` is reported as a rate, which turns "is it grounded" from a
vibe into a number.

## 8. Escalation strategy

A **rules layer over already-computed signals**, not a second classifier. A
learned escalate/auto model would emit a number with no explanation, and the
brief explicitly asks for a stated reason.

Any single trigger escalates:

| trigger | why |
|---|---|
| intent confidence < 0.45 | the classifier is not trusted |
| retrieval similarity < 0.18 | nothing in history to ground a reply on |
| intent is `payment_billing` | money and payment details, never auto-answered |
| high-risk term present | allergy, legal, fraud, GDPR, self-harm, … |
| ≥3 prior customer turns in the thread | already went nowhere repeatedly |
| strong frustration language | lexicon, not a model — deterministic |

The asymmetry is deliberate and drives the thresholds: escalating something
routine wastes a few minutes of a human's time; auto-handling an allergic
reaction with a cheerful template about delivery slots is a different class of
failure. **Thresholds were not tuned against the golden set** — tuning there
would be fitting on the test set. This is a stated limitation.

## 9. Evaluation methodology

Three things are measured separately, because collapsing them hides the failure
that matters.

**Intent** — accuracy, macro precision/recall/F1, weighted F1, per-class F1,
confusion matrix. Macro F1, not accuracy, is the headline: the majority baseline
posts a respectable-looking accuracy by learning nothing, and macro F1 exposes
it.

**Reply quality** — LLM judge on a 1–5 rubric across groundedness, correctness,
helpfulness, actionability, tone. The judge runs on a **different model family**
(`glm-5.3`) than the generator (`deepseek-v4-flash`); same-model judges score
their own outputs higher.

**Escalation** — precision, recall, F1, confusion matrix, and explicitly the
**false auto-handle rate**: of the cases that should have reached a human, the
share the system answered itself. That number is not averaged into an F1,
because averaging is how it gets hidden. An `always escalate` reference point is
reported beside it.

**The judge is not trusted by default.** 50 replies are scored blind by a human
on the same rubric and joined against the judge, reporting Pearson r, Spearman
rho, quadratic weighted kappa, and mean bias. Correlation alone is insufficient
— two raters can track each other closely while one is systematically a point
more generous, which only the bias and the kappa catch.

## 10. Baselines

Three, in increasing strength. All scored on the same held-out data as the agent.

1. **Majority class** — always predict the most frequent label. The floor. Its
   accuracy is reported precisely to show how misleading accuracy is here.
2. **Keyword overlap** — no learning at all; score each label by how many of its
   seed examples' words appear in the message. If the model cannot beat this,
   the model is not earning its keep.
3. **TF-IDF + logistic regression** — word (1,2) and char (3,5) n-grams unioned.
   Char n-grams exist for "dmu", "pls", "tommorow". Two variants: message only
   vs. message + preceding turns.

The message-only / with-context choice is **decided by the dev split, not by
preference**. A third of all cases are follow-ups, and a bare "still nothing" is
unclassifiable alone.

## 11. Golden-set methodology

**200 hand-verified cases**, stratified across common intents, rare intents,
ambiguous cases, and escalation-worthy cases. Held out of training entirely —
`train.py` reads the golden ids and excludes them, and asserts no conversation
appears on both sides of the split.

**The golden set is for evaluation, never for fitting.** Thresholds, prompts and
hyperparameters are all set before it is read and are not revisited.

**Outcome, measured:** the labels started as **LLM pre-labels**, and all 200
cases were then reviewed by hand in `scripts/review.py`. **88 of 200 intent
labels (44%) and 56 escalation decisions were wrong**, `label_source` is now
`human_verified`, and re-running against the corrected labels moved macro F1 from
**0.627 to 0.354**.

That 0.273 drop is the single most useful result in the project: it is the
measured cost of weak supervision, and it is exactly what this document was
written to guard against. It is reported in full in `reports/report.md` §5.

The escalation corrections moved the number the other way, which is the more
instructive half: the pre-fill marked a case "escalate" when the thread happened
to end on an unanswered customer turn — a signal, not a judgement — and it
under-counted genuine ones. Hand-setting all 200 moved the false auto-handle rate
from 0.143 to **0.189**. Correcting the labels made the headline safety figure
worse, because the original was measuring against the wrong answer key.

**What this does not fix:** the ~1,800 *training* labels are still machine-written
and were never checked. Only the evaluation labels were corrected, so 0.354 is a
ceiling on what better evaluation can reveal, not a floor. Re-labelling the
training pool is the first item of the one-more-week plan.

## 12. Failure analysis methodology

At least five failure modes, each with a **real example from the golden set**,
not a hypothetical. For each: the failure, the expected behaviour, the actual
behaviour, the root cause, and the fix.

The modes are diagnosed from `outputs/predictions.jsonl` — cases where the
predicted intent disagrees with the golden label, cases where the escalation
decision disagrees, and replies the judge scored 2 or below on groundedness.

Modes already known to exist by construction:

- **Sarcasm read as praise.** "Thanks for ruining Sunday lunch" is a complaint
  wearing praise's clothes. `feedback_praise` has the lowest expected precision.
- **Ambiguous intent.** "I've been waiting forever and nobody is helping" is
  `delivery_problem`, `store_service`, and `complaint` at once.
- **Missing context.** "Still not working" is unclassifiable without the
  preceding turn.
- **Complaint vs. quality.** A fault described without an ask sits on the
  `product_quality` / `refund_request` boundary.
- **Over-escalation.** Routine cases sent to a human because of a single
  frustration word.

## 13. Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
make preprocess && make train && make evaluate && make report
python -m pytest tests/ -q
```

- `seed: 42` in `configs/model.yaml`; every threshold and hyperparameter lives in
  `configs/`, not in code.
- `data/raw/tesco_tweets.csv` is committed, so **no Kaggle download is needed**.
- Every LLM call is content-addressed to `outputs/cache/` (committed). ~600 calls
  cold is ~45 min of API time; with the cache, `make evaluate` is seconds.
  `--fresh` bypasses it.
- Artefacts: `outputs/metrics.json` (every number the report cites),
  `outputs/predictions.jsonl` (per-case agent output),
  `outputs/figures/confusion_matrix.png`.
- `scripts/report.py` **generates** `reports/results.md` from `metrics.json`, so
  the prose cannot drift from the numbers it claims to describe.

## 14. What success means

Not "high accuracy". Four things, in priority order:

1. **The right intent**, measured by macro F1 against a held-out golden set —
   not by accuracy, which a model that learned only the prior can post.
2. **Grounded replies.** A reply that invents policy is worse than no reply.
   The bar is that the system knows when it does not know, and says so.
3. **Honest escalation.** The false auto-handle rate is the number with a real
   cost attached, and it is reported explicitly rather than averaged away.
4. **Numbers that do not overclaim.** Every metric is accompanied by what it
   does *not* mean. A headline macro F1 of X does not mean X% of customers get a
   correct reply: intent classification is not reply quality, the golden set is
   200 cases, the training pool is machine-labelled, the corpus is 2014–2017
   Tesco and nothing else, and — as the human-agreement study went on to
   confirm — **the LLM judge does not agree with a human**, so reply quality is
   reported as unmeasured rather than as a score.

A submission that reports a strong number without the caveats has failed
requirement 4, which is the one this project cares about most.

**Postscript — this held.** Every claim above was verified after the fact and
every one moved the wrong way: macro F1 0.627 → 0.354, false auto-handle
0.143 → 0.189, and reply quality from a number to no number. Writing the caveats
down first is what made those checks obvious things to run.
