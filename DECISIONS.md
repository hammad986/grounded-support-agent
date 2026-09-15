# Decision log

The non-obvious calls, and what they cost. Ordered roughly by how much they
changed the outcome.

---

**1. Chose the brand on redirect-link rate, not volume.**
The two obvious picks were AmazonHelp (82k threads) and AppleSupport (81k).
The number that decided it was the share of historical agent replies that are
nothing but a link: Apple 75%, UPSHelp 85%, Amazon 41%, Tesco 8%. Deliverable 2
is "draft a reply grounded in how the brand has historically resolved similar
issues" — if three-quarters of the history is *"go here"*, there is nothing to
ground on. Volume was never the binding constraint; 16k threads is ~8× what the
pipeline consumes.
*Cost:* a smaller pool for finding rare/ambiguous cases than Amazon would give.

**2. Reconstructed threads from `in_response_to_tweet_id` alone.**
That pointer gives every tweet at most one parent, so the dump is a forest and
a conversation is a connected component. Using both link directions (adding
`response_tweet_id`) would make the graph undirected and risk merging unrelated
threads into blobs. The data supports this: 798,197 threads, only 0.07% over 50
turns.
*Cost:* threads split wherever the parent row is missing (794,335 rows have no
parent at all).

**3. Committed a 13 MB brand subset instead of requiring the 493 MB dump.**
The subset is *closed under the thread relation* — every tweet sharing a thread
with a Tesco tweet is exported — so rerunning reconstruction on it produces
identical results. Verified: same 16,722 threads, 88s → 24s.
*Cost:* the repo can only ever rerun this one brand without the Kaggle download.

**4. Merged consecutive same-speaker turns.**
Tesco splits long answers across numbered tweets ("... 1/3", "... 2/3"). Left
alone, one reply reads as three turns, inflating conversation length and making
the agent look like it is monologuing. Merging also handles customers who
double-tweet.
*Cost:* a merged turn can contain two genuinely distinct agent replies if the
customer stayed silent through both. Turn counts run even as a result, which
took a moment to understand in the EDA.

**5. Cleaning never destroys the original.**
`raw_text` is kept beside the normalised text. `?` vs `!` is the difference
between a question and a complaint, order numbers are identifiers, and a bare
`t.co` link in a customer message almost always means they attached a photo of
the problem. The filter is deliberately loose — it drops 19 of 16,722 threads.
*Cost:* the corpus is noisier than an aggressive filter would leave it. That is
the intent; over-filtering quietly deletes the hard cases the failure analysis
needs.

**6. A "case" is one answered customer message, not one conversation.**
A four-turn thread holds two separate customer asks. Emitting one row per
conversation would throw away most of the data. 16,703 conversations → 24,959
cases.
*Cost:* cases from one thread are correlated, so every split is grouped by
`conversation_id`. There is an assertion in `train.py` that fails if a thread
appears on both sides. An ungrouped split leaks badly here because a thread's
second message paraphrases its first.

**7. Training labels are LLM-generated; evaluation labels are hand-verified.**
There is no labelled data in this dataset, so something had to give. The split
is: 1,800 weak-labelled cases train the classifier, 200 hand-verified cases
evaluate it.
*Cost:* this is the biggest weakness in the whole project and it is stated in
the report. The classifier is partly learning to imitate the labeller, and if
the labeller is wrong the golden labels are wrong too. The mitigation was to
measure the human correction rate rather than hide it — and the measured answer
is that **the pre-labels were wrong 44% of the time**, which moved macro F1 from
0.627 to **0.354**. The training pool was not re-labelled, so 0.354 is a ceiling
on what better evaluation can reveal, not a floor.

**8. Eleven intents, derived from clustering rather than chosen.**
KMeans over TF-IDF of 16,586 opening messages. The map forced two calls: five
separate clusters were all "the thing I bought was bad" split by vocabulary
(food words vs "bought today" vs "just opened"), so they merge into
`product_quality`; and clusters 6/19 mix praise with complaints.
*Cost:* `product_quality` is now the widest class and absorbs a lot. A 20-label
taxonomy would separate them but annotation agreement would drop.

**9. Sentiment and repetition are not intents.**
They cut across every intent. Cluster 18 is purely about *repetition* ("2nd
time", "3rd time") and clusters 6/19 contain praise and complaints side by
side. Making `complaint` a sibling of `delivery_problem` was the obvious
mistake here — a message would then need two labels and annotators would
disagree constantly.
*Cost:* the classifier cannot express "angry", so that signal had to be rebuilt
as a lexicon in the escalation policy instead.

**10. TF-IDF + logistic regression is the production classifier, not an LLM, and
word and char n-grams are unioned.**
An LLM call per message is ~2s, non-deterministic, and costs money per
classification. A linear model is milliseconds, reproducible, and — on this
corpus — competitive, because support messages are short and lexically
distinctive ("cockroach", "clubcard", "click and collect"). Word n-grams carry
the meaning; char n-grams survive the abbreviations and typos that dominate
("dmu", "pls", "tommorow"). Tested `message_only` against `with_context` on the
dev split and let the numbers pick — context won, 0.309 → 0.354. LLM calls are
spent only where they add something a linear model cannot: drafting language and
judging quality.
*Cost:* ~140k features, no longer interpretable by eye, and no real handling of
novelty or paraphrase — an intent expressed in vocabulary absent from training is
invisible to it.

**11. No vector database for retrieval.**
~16k short documents. A sparse TF-IDF dot product is single-digit
milliseconds, adds no dependency, and is deterministic. FAISS plus an embedding
model would be slower to set up and non-reproducible across embedding versions.
*Cost:* purely lexical retrieval. A customer describing a delivery problem
without using the word "delivery" may retrieve poorly. The similarity floor in
the escalation policy exists to catch that case rather than paper over it.

**12. Escalation is a rules layer over model signals, not a second classifier.**
Every input is already computed and independently inspectable — confidence,
retrieval similarity, risk terms, thread repetition. That is what makes the
decision auditable; a learned escalate/auto model would give a number with no
explanation, and the brief explicitly asks for a stated reason.
*Cost:* thresholds are hand-tuned, not fitted. They are all in
`configs/model.yaml` and none of them were optimised against the golden set,
which is itself a limitation — tuning them there would be fitting on the test
set.

**13. The escalation ground truth is human judgement, pre-filled from an outcome signal.**
The suggestion written into the review sheet is "does the thread end on a
customer turn" — i.e. nobody answered the last thing they said. This is
deliberately *not* computed the way the policy decides. If the ground truth
were derived from the same signals as the policy, the policy would score well
against it by construction and the metric would be worthless.
*Cost:* the annotator is nudged by the suggestion — and reviewing all 200 by hand
showed the nudge was a poor proxy. It marked a case "escalate" whenever a thread
ended unanswered, which flagged routine messages ("Ok...thanks") and missed
genuine ones. Correcting it moved the false auto-handle rate from 0.143 to
**0.189** — the number got worse, which is the point.

**14. The judge runs on a different model family than the generator.**
Generation is `deepseek-v4-flash`; judging is `glm-5.3`. Same-model judges
score their own outputs higher, and swapping families is the cheap fix.
*Cost:* the judge has its own idiosyncratic reading of the rubric — which is
exactly why the human-agreement study exists rather than assuming the judge is
right. **It ran, and the judge failed it:** κ 0.020 against 50 hand-scored
replies, with a +0.82 generosity bias on `groundedness` and only `actionability`
correlating. Swapping families was necessary and not sufficient.

**15. Every LLM call is content-addressed to a disk cache.**
~600 generations and judge calls. Without the cache the README's "reproduce in
under 15 minutes" claim is false on a cold machine; with it, `make evaluate` is
seconds. `--fresh` bypasses it.
*Cost:* the committed cache means a reviewer re-running the pipeline is not
actually re-running the model. Stated plainly in the README rather than buried.
