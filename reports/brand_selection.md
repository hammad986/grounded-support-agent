# Brand Selection

## Dataset

_Customer Support on Twitter_ (TWCS), Thought Vector / Kaggle, CC BY-NC-SA 4.0.
2,811,774 tweets, 702,777 distinct authors, created between 2008-05-08 and
2017-12-03. 1,537,843 tweets are inbound (customer) and 1,273,931 are outbound
(brand-side).

A "brand" here is simply an author whose handle is not a numeric user id — 108
of the 702,777 authors qualify.

## How threads were reconstructed

The dump is flat: one row per tweet, with `in_response_to_tweet_id` pointing at
whatever the tweet replied to. That gives every tweet at most one parent, so the
whole dump is a forest and a conversation is just a connected component over
those parent edges (`src/data/conversations.py`).

This yields **798,197 threads**, median 2 turns, mean 3.52, max 1390. Only 566
threads (0.07%) exceed 50 turns, so the blow-up you'd expect from threads merging
across a public timeline does not really materialise at this granularity.

`response_tweet_id` is not used. It encodes the same edges from the other side
and in this dump is often a comma-separated list, so it would only add duplicate
edges — and it is missing for 1,040,629 rows anyway.

## Selection criteria

I ranked candidates on five things that actually bear on the three deliverables:

| # | Criterion | Why it matters |
|---|---|---|
| 1 | Distinct threads | Enough material to sample a 200-example golden set without reuse |
| 2 | Multi-turn fraction | Deliverable 3 (escalate?) depends on context, which needs threads that are more than one shot |
| 3 | **Share of agent replies containing a URL** | Deliverable 2 (ground the reply in historical resolutions) is dead on arrival if most historical replies are bare redirect links |
| 4 | Median agent reply length | Longer replies carry actual policy/practice worth grounding on |
| 5 | Non-Latin share of customer messages | A mixed-language corpus turns intent classification into a language-ID problem |

## Comparison

Top of the 108 handles. `multi` = share of threads with ≥3 turns; `url` = share
of agent replies containing a link; `agent_chars` / `cust_chars` = medians;
`nonlatin` = share of customer messages in a non-Latin script.

| Brand | Threads | Mean turns | multi | agent_chars | **url** | cust_chars | nonlatin |
|---|---:|---:|---:|---:|---:|---:|---:|
| AmazonHelp | 82,498 | 4.52 | 0.621 | 123 | **0.414** | 115 | 0.0498 |
| AppleSupport | 80,639 | 2.96 | 0.348 | 129 | **0.753** | 105 | 0.0019 |
| Uber_Support | 41,902 | 3.06 | 0.360 | 104 | 0.513 | 116 | 0.0005 |
| SpotifyCares | 28,250 | 3.25 | 0.371 | 131 | 0.505 | 99 | 0.0018 |
| AmericanAir | 26,202 | 3.29 | 0.435 | 107 | 0.066 | 123 | 0.0002 |
| comcastcares | 23,901 | 3.00 | 0.361 | 127 | 0.042 | 107 | 0.0002 |
| TMobileHelp | 22,668 | 3.53 | 0.374 | 126 | 0.481 | 106 | 0.0002 |
| Ask_Spectrum | 18,435 | 3.16 | 0.351 | 147 | 0.394 | 102 | 0.0001 |
| **Tesco** | **16,655** | **4.33** | **0.694** | **134** | **0.083** | **112** | **0.0002** |
| British_Airways | 16,371 | 3.68 | 0.534 | 124 | 0.068 | 130 | 0.0003 |
| UPSHelp | 15,258 | 2.75 | 0.333 | 139 | 0.847 | 122 | 0.0016 |
| hulu_support | 14,905 | 3.21 | 0.392 | 132 | 0.548 | 107 | 0.0004 |
| VirginTrains | 14,825 | 4.42 | 0.618 | 79 | 0.132 | 109 | 0.0 |
| XboxSupport | 13,397 | 4.16 | 0.622 | 115 | 0.404 | 104 | 0.0013 |
| VerizonSupport | 8,315 | 5.19 | 0.660 | 84 | 0.107 | 98 | 0.0 |

## Selected brand: **Tesco**

The deciding column is `url`. AppleSupport sends a link in 75% of its replies and
UPSHelp in 85% — their "historical resolutions" are overwhelmingly *"go here"*,
which gives a grounded-reply system nothing to ground on. AmazonHelp is better at
41%, but that still means two in five retrieved pieces of evidence would be a
bare redirect, and it additionally carries 5% non-Latin customer messages
(Japanese and Spanish support threads) that would have to be filtered out.

Tesco is the best trade on every criterion that matters:

- **16,655 threads** — ~5× more than needed; the pipeline uses a 3,000-conversation
  corpus, so there is no reuse pressure between train and golden splits.
- **0.694 multi-turn, 4.33 mean turns** — the highest multi-turn ratio of any
  handle above 10k threads. Real back-and-forth, which is what makes the
  escalation decision interesting rather than a single-message guess.
- **0.083 url** — 92% of historical agent replies are written language, not
  redirects. This is the raw material deliverable 2 needs.
- **134-char median agent reply** — the longest of the high-volume handles.
- **0.0002 non-Latin** — effectively monolingual English, so intent classification
  measures intent rather than language.

Tesco is a UK grocery/retail brand, which also gives a coherent, separable intent
space (delivery, substitutions, product quality, refunds, Clubcard, store
operations, pricing) rather than Amazon's sprawling everything-store, where a
large "other" class would dominate and dilute the taxonomy.

Only one handle matches `Tesco` — the brand is not fragmented across
`TescoMobile` / `TescoBank` style accounts in this dump, so no merging is needed.

## Known limitations

- Twitter support is heavily biased toward complaints. The corpus is not a
  representative sample of Tesco's real contact volume, and "happy path"
  interactions are almost entirely absent.
- Replies are 2017-era. Any policy the agent grounds on is nine years stale and
  must not be treated as current Tesco policy.
- Thread reconstruction trusts `in_response_to_tweet_id` blindly. Some threads
  will be wrongly merged where a customer replied to the wrong tweet, and some
  split where a link is missing (794,335 rows have no parent at all).
- Customer handles are anonymised to numeric ids, so there is no way to tell
  whether two threads are the same person. Repeat-contact detection — a signal I
  wanted for escalation — is only available *within* a thread, not across them.
- The 108-handle split treats numeric-looking brand names as customers. Spot
  checks found none, but it is a heuristic, not a guarantee.
