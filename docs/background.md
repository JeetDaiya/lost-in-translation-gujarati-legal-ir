# Background

## The idea
Long term: an app for people in Gujarati villages. A user describes a legal problem
in Gujarati (text, later voice), and the app returns the relevant Indian law sections
with a plain-Gujarati explanation and next steps.

For the IT550 (Information Retrieval) course project, we build and evaluate only the
**retrieval** part: given a Gujarati query, find the relevant statute sections.
Starting domain: **family and inheritance law** (divorce, maintenance, dowry,
domestic violence, succession, guardianship).

## Research question
The statutes are in English, but the queries are in Gujarati. How should we bridge the
two languages, and how much accuracy does the language gap cost compared with
English queries?

Candidate approaches (**none chosen yet**, see [decisions.md](decisions.md)):
- translate the Gujarati query into English, then search the English statutes;
- translate the statutes into Gujarati, then search in Gujarati;
- use multilingual embeddings that place Gujarati and English text in one shared space.

The "cost of the gap" is measured by running the same method on the original English
queries and on their Gujarati versions, then comparing scores.

## Data
ILSIC (arXiv 2602.00881, github.com/Law-AI/ilsic): real layperson legal questions
(English, scraped from kaanoon.com), each labelled with the statute sections a lawyer
cited. We use the ILSIC-Lay split: 6,465 train / 826 dev / 836 test queries, and
567 statutes with full text. Details: [data.md](data.md) and
[`../ilsic_exploration.md`](../ilsic_exploration.md).

## Why family law
- 323 of the 836 test queries (38.6%) cite at least one family-law statute, which is
  enough for a reliable evaluation.
- Family statute texts are short (median 164 words), so they fit into most models whole.
- It matters to the target users (marriage, maintenance, property within families).

We still search the **full** 567-statute pool, because family queries often also need
IPC/CrPC sections, and we report results both on all test queries and on the
family subset.

## Evaluation setup
Standard IR "test collection" style: queries + statutes + an answer key (qrels).
Each method produces a ranked list per query (a run), which is scored with nDCG@10,
R@10 and MAP (see [glossary.md](glossary.md)).

## Team and constraints
- Two team members, both fluent in Gujarati (they can check translations by hand).
- About 6–8 hours per week each, so keep solutions simple.
- One GPU with about 12 GB of VRAM, so prefer models that fit in that.
- Deadline mid-November 2026. The deliverable is a report or paper with quantitative evaluation.
- Don't translate data or call paid APIs without agreeing first.
