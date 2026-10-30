
# CLAUDE.md

# IT550 Project: Gujarati legal statute retrieval

## What this project is
Course project for IT550 (Information Retrieval), done in a team of two.
Deadline: mid-November 2026. Deliverable: a report/paper with quantitative evaluation.

Long-term idea: an app for people in Gujarati villages. A user describes a legal
problem in Gujarati (text, later voice), and the system returns the relevant Indian
law sections with a plain-Gujarati explanation and next steps.

For this course, the core is the RETRIEVAL part: given a Gujarati query, find the
relevant statute sections. Starting domain: family and inheritance law.

## Research question
The statutes are in English and the queries are in Gujarati. How should we bridge
the two (e.g. translate the query, translate the statutes, or use multilingual
embeddings), and how much accuracy does the language gap cost compared with
English queries?
(Approaches are not decided yet. Don't assume one.)

## Team and constraints
- Both team members read and write Gujarati fluently.
- GPU: about 12 GB VRAM. Prefer models that fit in that.
- About 6–8 hours/week each, so keep solutions simple.
- I'm learning IR: explain what you did and why in plain language,
  and define IR terms (qrels, nDCG, BM25, etc.) the first time you use them.

## Data: ILSIC (arXiv 2602.00881, github.com/Law-AI/ilsic)
Raw data is in data/raw/ILSIC-dataset. NEVER modify it.
Full findings: ilsic_exploration.md. Read it before any data work.
- We use ILSIC-Lay (Layman-new-dataset): 6,465 train / 826 dev / 836 test English
  layperson queries. Fields: "instruction" (query text), "answer" (list of labels).
- Labels look like "Section 498A of The Indian Penal Code, 1860" and exactly match
  the keys of section-formal-texts.json (567 statutes with full text).
- Family-law subset (defined by cited statutes, see is_family() in scripts/common.py):
  323 test / 278 dev / 2,384 train queries.
- Plan: search the FULL statute pool; report all test queries AND the family subset.

## Known data problems (don't "fix" silently; handle and mention)
- No query IDs and no legal-area labels in the data.
- Two statutes appear twice in section_title.txt (Partnership Act s.42, Registration
  Act s.17). Use the lower line number as the ID.
- Lettered sections (e.g. HMA 13B) seem merged into the base section (HMA 13);
  171 queries list the same label twice. Deduplicate.
- Labels use old criminal law only (IPC/CrPC, not BNS/BNSS).
- Layperson queries are NOT name-masked in the raw data (masked copies for translation:
  data/processed/queries_*_masked.tsv, see docs/data.md); ~4% mention their own answer's section number.
- Labels are noisy (they come from lawyers' answers).

## Conventions
- Query IDs: train-0001, dev-0001, test-0001 (file order, 4-digit padding).
- Statute IDs: "S" + line number in section_title.txt (e.g. S153 = HMA s.13).
  Lookup table: data/processed/statutes.tsv.
- Evaluation files use TREC format:
  run:   test-0001 Q0 S153 1 12.84 bm25_en   (query, Q0, statute, rank, score, run name)
  qrels: test-0001 0 S153 1                  (query, 0, statute, relevant)
- Evaluate with the ir_measures Python package.

## Folder layout
data/raw/         original ILSIC files (read-only)
data/processed/   generated files (IDs, qrels, queries, translations)
scripts/          re-runnable Python scripts
notebooks/        Colab notebooks that run scripts/translate.py (needs a GPU)
runs/             TREC run files, one per method
results/          evaluation outputs
docs/             background, data formats, decisions, results, how-to-run, work log

## Docs (docs/, start at docs/README.md)
- If something is unclear or looks wrong, check docs/data.md and docs/log.md first.
- Before changing how data is processed or evaluated, check docs/decisions.md.
- After each task: add a dated entry to docs/log.md; update results.md, how_to_run.md,
  decisions.md, data.md or glossary.md if the task affected them (see docs/README.md).

## Working rules
- Python 3. Ask before adding heavy dependencies.
- Every script must be re-runnable and print a short summary of what it wrote.
- Never translate data or call paid APIs without asking first.
- Keep changes small, and tell me what changed and how to check it.


# Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
