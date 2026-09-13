# Exploratory Data Analysis

Corpus: **16,703 conversations**, **24,959 cases**.

## Customer message length (characters)

| stats | value |
|---|---:|
| mean | 119.7 |
| median | 109.0 |
| p25 | 69.0 |
| p75 | 134.0 |
| p95 | 262.0 |
| max | 3,212.0 |

Median **20 words**. Twitter's 140-char cap in this era is visible: the distribution is hard-truncated, and a long tail of very short messages ("dmu", "help") is expected.

## Conversation length (turns)

| turns | conversations | share |
|---:|---:|---:|
| 2 | 9,274 | 55.5% |
| 3 | 1,840 | 11.0% |
| 4 | 3,253 | 19.5% |
| 5 | 606 | 3.6% |
| 6 | 934 | 5.6% |
| 7 | 188 | 1.1% |
| 8 | 302 | 1.8% |
| 9+ | 306 | 1.8% |

mean 3.18, median 2, max 39

Turn counts run even (2, 4, 6...) because consecutive turns by the same speaker are merged during cleaning, so the thread strictly alternates. An odd count means the thread ends on an unanswered customer message.

## Customer vs agent

| | customer | agent |
|---|---:|---:|
| messages | 24,959 | 24,959 |
| median chars | 109 | 158 |
| mean chars | 119.7 | 197.5 |
| share containing a URL | 27.7% | 12.3% |

Agent replies are longer than customer messages, which is the opposite of what you would guess. The reason is that Tesco agents ask a clarifying question and then restate the customer's details back at them.

## Case position in thread

- opening message of a thread: 16,586 (66.5%)
- follow-up message: 8,373 (33.5%)

A third of all cases are follow-ups rather than opening messages. That is the argument for feeding conversation context into the classifier rather than classifying the last message in isolation — a bare "still not arrived" is unclassifiable on its own.

## Most common terms in customer messages

- `tesco` — 3,066
- `just` — 3,040
- `store` — 2,932
- `it's` — 2,554
- `thanks` — 2,243
- `delivery` — 1,818
- `hi` — 1,771
- `i'm` — 1,420
- `don't` — 1,397
- `time` — 1,271
- `today` — 1,257
- `i've` — 1,234
- `order` — 1,234
- `service` — 1,184
- `like` — 1,183
- `thank` — 1,174
- `bought` — 1,154
- `can't` — 1,150
- `got` — 1,024
- `online` — 1,016
- `staff` — 925
- `customer` — 924
- `help` — 904
- `know` — 897
- `shopping` — 885
- `shop` — 872
- `need` — 854
- `really` — 821
- `new` — 819
- `stock` — 809
- `christmas` — 799
- `going` — 748
- `food` — 741
- `use` — 736
- `think` — 734

## Temporal

- first case: 2014-09-07
- last case: 2017-12-03
- busiest month: 2017-11

![corpus overview](../outputs/figures/corpus_overview.png)
