# Work log

Newest first. One entry per task: what changed, why, and how it was checked.

## 2026-11-10
- **Family ID lists for train and dev.** `scripts/build_ids.py` now writes `family_{train,dev,test}_ids.txt`
  with the same `is_family()` rule as before (it only wrote the test list). Needed to translate only the
  family train queries for fine-tuning (`translate.py --ids`). Result: 2,384 train / 278 dev / 323 test,
  matching the counts in CLAUDE.md. Checked: re-ran the script with ir-measures 0.4.3 installed in the
  project `.venv` (it was missing); every other output file is byte-identical (git shows no change),
  `family_test_ids.txt` included, and the dummy-run scores are unchanged.
- **Statutes translated to Gujarati and checked; 2 section numbers corrected.** The translation
  (committed 2026-11-04 as `ac5ea85`) ran on Colab with `notebooks/statuteTranslation.ipynb`:
  `translate.py` with `indictrans2-en-indic-1B`, beams=5, `--id-field statute_id --text-field text
  --items-per-chunk 4` → `data/processed/statute_texts_gu.jsonl`. The run hit a CUDA out-of-memory
  error (long legal sentences, 16 per batch); the last 63 statutes were translated after a restart with
  `--batch-size 4` (1 stuck sentence retried). Checked: 567 records, all statute IDs, no duplicates,
  no stuck, empty or mostly-English texts; Gujarati/English word ratio median 0.85; the longest texts
  are complete (S204 28,903 → 24,247 words, S194 10,294 → 8,539). Found: the letter of lettered
  sections is translated (`498A.` → `498એ.`, 34 statutes), the same way as in the Gujarati queries;
  line breaks between subsections are lost; and **2 headings have the wrong section number**:
  S261 (IPC 306, abetment of suicide, gold for 6 test queries) `303 છે.` and S386 (Succession Act 213)
  `212.` (Succession Act 212 is S385, so two statutes carried the same number). Added
  `scripts/fix_statute_numbers.py`, which copies the leading number's digits from the English text
  when they differ (the letter and the rest of the text are untouched). Checked: it changed exactly
  S261 → `306.` and S386 → `213.` (git diff: 2 lines), a second run changes nothing, and every
  statute's Gujarati text starts with a number. Not done: reading the Gujarati of the most-cited
  family sections by eye.

## 2026-10-30
- **First language-gap numbers for BM25** (English vs English → Gujarati → English). Added
  `scripts/text_norm.py` (the `fix_spacing` rule, identical to `translate.py`; changes 198 of 836 masked
  test queries), options `--queries`, `--run-name` and `--fix-spacing` in `scripts/bm25_en.py` (a custom
  `--run-name` writes only `runs/<name>_test.txt` and skips the v1/v2 table; with no options the code path is
  unchanged, but I did not re-run it), and `scripts/evaluate_gap.py` → `results/language_gap_bm25.md`
  (R@5/10/20, nDCG@10, MAP, MRR@10 on all / family / all_clean / family_clean, plus paired t-test and
  sign-flip randomisation test on per-query nDCG@10). New runs: `bm25_en_masked`, `bm25_en_masked_spacefix`,
  `bm25_gu2en_1B` (A1), `bm25_gu2en_200M` (A2); R1u is the existing `bm25_en_v2_test.txt`.
  Result: masking and the spacing fix have no effect (nDCG@10 0.1289 in all three English runs).
  Round-trip gap on family (323): nDCG@10 −7.7% with 1B (p≈0.017) and −12.1% with 200M (p≈0.0005); without
  leaky queries (282) −7.8% and −12.6%; on all 836 about −4.5% / −4.4% (p≈0.07 / 0.15, not significant). 1B beats 200M
  on family (p≈0.02), equal on all.
  Checked: R1u reproduces `results/bm25_en_test.tsv` (nDCG@10, R@10, MAP on all 4 subsets); every run has all
  836 query IDs; the t-test and randomisation p-values agree. The spacing-fix run failed once on the Pyserini
  network timeout and was simply re-run. Caveats: the Gujarati queries are machine-translated from English, so
  this measures round-trip translation loss, not real Gujarati text; BM25's ceiling is low (about 0.13), so
  the absolute gap is small; about 15 tests were run with no multiple-comparison correction. Note: the
  translated query files are at `data/processed/queries_*_gu*.tsv` (not a `translations/` folder) and
  are tracked in git. Not done: `results.md` and `how_to_run.md` not yet updated for these runs.

## 2026-10-29
- **Docs brought up to date and checked against the files** (data.md, decisions.md,
  how_to_run.md, README.md, CLAUDE.md layout). Found: the masking script, masked queries,
  translation notebooks and `handtrans_sample.tsv` were not documented, `data.md` still said names
  were "not handled", and `how_to_run.md` still pointed at `../venv`. Added: a "Masked queries" section,
  the translate/mask/sample commands, and four decisions (masking, IndicTrans2 1B on Colab, back-translation
  models, errors left unfixed). Checked: all 11 `queries_*.tsv` have the right row counts
  (6,465 / 826 / 836), header, no duplicate or missing IDs, no empty rows; dev files are in ID
  order, the three test translation files are not; `sample_handtrans.py` re-runs to an identical file.
  Not run: `translate.py` (needs a GPU). Open: `requirements.txt` lacks the translation packages; the two
  untracked `requirements-freeze-py312*.txt` are not described anywhere.
- **Teammate's report added to the docs** (Nisarg's summary of his masking and translation work, which
  he hadn't documented). Checked against the repo: the committed `_masked.tsv` files are exactly the
  **regex-only** output of `mask_pii.py` (re-ran its rules on all three splits: 0 differences), so spaCy was
  **not** used, and my earlier same-day wording that it was is corrected. Name examples like "Deepika" and
  "Somnath" come from the "my name is X" rule. Also confirmed: test-0019/0048/0042/0255 errors, the
  `[ઇમેઇલ]`/`[ફોન]` placeholders, `data/raw/` and unmasked queries still tracked in git, real names still
  in `ilsic_exploration.md`. Not in the repo, so recorded as reported only: `statute_texts_gu.jsonl`,
  family dev/train translations, model revision hash, speed, the "spaCy flagged ~4,900 names" figure.
  Found: there is no `nisarg` branch locally or on origin (his work reached `main` through PRs #2 and #3),
  and the script's spaCy step is on by default, so it must be run with `--no-spacy`.
- **Gujarati → English test translation with the 200M model** (for A4, translator comparison), on
  Colab with `ai4bharat/indictrans2-indic-en-dist-200M` (beams=5) →
  `data/processed/queries_test_gu2en_200m.tsv`. 836 queries in 1,421 s on a T4 (8,629 sentences,
  2 stuck sentences retried). Checked: 836 rows, all IDs, no duplicates, no stuck or empty rows.
  Compared with the 1B back-translation on the same queries: word ratio median 1.01 (same), 78% of
  the original English word types come back (1B: 79%), section numbers kept 87/92 (same), dropped
  sentence starts in 4 queries (2 family: test-0110, 0210, 0692, 0781) vs 6 for 1B; 2 of them
  (0210, 0781) are dropped by both models. So by these rough checks the two are very close; A4's retrieval
  scores will decide. Found: 6 Gujarati words left untranslated in 5 queries (test-0233, 0493, 0513,
  0678, 0756), each glued to punctuation or English (`પ્રશ્ન-1.Can`, `#પ્રથમ`); harmless for retrieval.
  Not fixed (same reason as the 1B errors). Note: on Drive, the shared `IT550/output/` folder holds
  header-only (14-byte) `queries_{test,dev}_gu2en.tsv`; the full files are the ones in `data/processed/`.

## 2026-10-28
- **Gujarati → English back-translation of test and dev** (strategy A input), on Colab with
  `ai4bharat/indictrans2-indic-en-1B` (beams=5) → `data/processed/queries_test_gu2en.tsv`,
  `queries_dev_gu2en.tsv`. Checked: 836 / 826 rows, all IDs present, no duplicates, no stuck or
  empty rows, no Gujarati script left; word count vs original English median 1.01; 79% (test) /
  78% (dev) of the original English word types come back; section numbers kept 87/92 (test,
  3 of the 5 misses are glued like `173crpc`, real losses test-0519 s.68, test-0697 s.306) and 171/172 (dev).
  Found: the model sometimes drops the first part of a sentence (back-translation < 75% of the
  original length: 6 test, 3 of them family, and 12 dev; e.g. test-0781 loses the false-case/FIR
  part). Not tied to sentence length. **Left unfixed on purpose:** it is a real strategy-A error and
  belongs in the language gap. Minor: test-0368 has ~60 repeated `*`, dev-0532 ends with a Hindi word.
  The 200M translator run for A4 followed on 2026-10-29.
- **English → Gujarati translation of dev** (same model and settings as test) →
  `data/processed/queries_dev_gu.tsv`. Checked: 826 rows, all IDs, in ID order, no stuck, empty or
  mostly-English rows, word ratio median 1.00, dev-0271 (7,268 words) translated to the end.
  Found: dev-0764 is Hindi in Devanagari, so the output is invented text (2 test, 1 dev, 14 train
  queries contain Devanagari); dev-0707's `=====` line became `= = = …` (harmless); `[NAME]` is
  sometimes translated to `[નામ]` and sometimes kept, even within one query (dev-0434).

## 2026-10-27
- **Personal-detail masking and first English → Gujarati run** (logged late, on 2026-10-29, from
  commit f9da8fa and a check of the files). `scripts/mask_pii.py` writes `queries_{train,dev,test}_masked.tsv`
  (regex rules only; the spaCy step in the script was not used); `scripts/translate.py` translated
  the masked test queries to Gujarati with IndicTrans2 1B. Checked on 2026-10-29: queries changed
  183 train / 25 dev / 20 test; no email or 10-digit mobile left in any split. Found: names are only
  partly masked (missed e.g. Vaiyaapuri, Rohit Seth, Ramesh, `Mrs.B`), about half of the 709 name
  replacements are placeholders like `Mr. X`, and the titled-name pattern sometimes swallows the
  next sentence's first word. Not fixed; see data.md.
- **Stuck translations fixed** in `scripts/translate.py`, and test re-translated where needed.
  Problem: in the first English → Gujarati test run, 17 of 836 outputs got stuck (16 in a run of
  hundreds of dots that dropped the rest of the query, triggered by `....` in the English; test-0794
  repeated one word ~30 times). Fix: runs of dots in English input are collapsed to one full stop
  before translating, and any output sentence that is still stuck (10+ dots, or a 2+ character
  word 5+ times in a row) is translated once more with `no_repeat_ngram_size=3`; other sentences
  are unchanged. The 17 rows were deleted and re-translated on Colab; `queries_test_gu.tsv` moved
  from `results/` to `data/processed/`. Checked: 836 rows, all IDs, no stuck/empty rows, the 17
  rows now have word counts close to the English (e.g. test-0297 12 → 47 words vs 37 in English).
  Known weak spots for the hand-check: English typos are translated literally ("wuashing" →
  washing, test-0297), and Hindi written in Latin letters stays Hindi (test-0472).

## 2026-10-14
- **Git repository set up** for sharing on GitHub. Added `.gitignore` (excludes `__pycache__`, venvs,
  the rebuildable Lucene index `data/processed/bm25_en_index/`, and the scratch `temp.py`),
  `requirements.txt` (ir-measures 0.4.3, pyserini 2.4.0, the versions used so far), and a root
  `README.md`. `how_to_run.md` setup now creates a venv inside the project instead of using the
  shared `../venv`. All of `data/raw/` is committed unchanged (the 3 extracted `.jsonl` files match
  their `.xz` originals byte for byte). Found: `../venv` no longer works, because the OS now only has
  Python 3.14 and the venv was built on 3.12, so `import pyserini` fails.

## 2026-10-01
- **Lucene query-length limit checked.** Counted distinct analysed terms per query with Anserini's
  analyser: max 921 (train), 928 (dev-0271, the 7,308-word query), 387 (test). None reach the 1,024 limit,
  so raising it in `bm25_en.py` is only a safeguard and BM25 results are unaffected. Corrected the reason
  in decisions.md (it wrongly said some queries exceed the limit; that came from a synthetic smoke test)
  and the code comment. No re-run needed (only a comment changed).
- **Heading space fix + BM25 v2.** `build_ids.py` adds a space after the leading section number in
  `statute_texts.jsonl` (565 of 567 texts changed). `bm25_en.py` now writes `runs/bm25_en_v2_test.txt`
  and scores v1 (frozen file) and v2 in `results/bm25_en_test.tsv` (new `run` column). Result: top-10
  metrics unchanged (821/836 queries have the same top 10), and R@100 0.423 → 0.426 (leaky queries 0.395 → 0.421).
  IPC 498A (gold for 95 test queries) is never in BM25's top 10, and in the top 100 only 16 → 21 times.
  Checked: each text change is exactly one inserted space, other outputs unchanged, v2 run has
  all 836 queries, and the v1 run file is untouched. Problem: Pyserini's import needs
  `raw.githubusercontent.com`, which times out inside Claude Code's sandbox (including `!` commands).
  Run in a separate terminal it works, and a re-run there gave identical scores.

## 2026-09-30
- **Leaky queries flagged** (`scripts/flag_leaky.py` → `data/processed/leaky_test_ids.txt`):
  67 of 836 test queries (8.0%, 41 of them family) mention one of their own gold section numbers.
  Checked: read all 67 matches in context, no false positives. `bm25_en.py` now reports 6 subsets
  (all/family × all/clean/leaky). The run file is unchanged. Removing leaky queries changes BM25
  nDCG@10 by <0.005. Found: 24 lettered-section statute texts start like `498A.Husband`, which
  Lucene keeps as a single token (not fixed, open in decisions.md).
- **English BM25 baseline** (`scripts/bm25_en.py`, Pyserini 2.4.0 with default k1=0.9, b=0.4).
  Test scores: all nDCG@10 0.129 / R@10 0.189 / R@100 0.423 / MAP 0.099;
  family 0.178 / 0.247 / 0.506 / 0.130 (see [results.md](results.md)). Lucene's
  1,024-term query limit was raised because some queries are thousands of words long.
  Checked: 567 docs indexed, all 836 queries in the run (2 got fewer than 100 results),
  defaults confirmed equal to explicit k1=0.9/b=0.4, R@10 recomputed by hand matches,
  re-run gives identical files.
- **Docs folder created.** Added `docs/` (this log, background, data, decisions, glossary,
  results, how_to_run) and pointed CLAUDE.md at `docs/README.md`.
- **Control-character cleaning** (`scripts/build_ids.py`): in titles, statute texts and
  query texts, `\x97`→—, `\x96`→–, and other `\x80`–`\x9f` characters removed. Changed:
  7 titles, 14 statute texts, 0 queries. Only `statutes.tsv` and `statute_texts.jsonl`
  changed. Checked: no `\x80`–`\x9f` left in any `data/processed/` file, dummy scores
  unchanged, `data/raw` untouched.
- **Original exploration scripts restored** (`00_prepare.sh`, `01`–`03`, `common.py`,
  `results.json`). Two edits to `common.py`: `DATA` now defaults to `data/raw/ILSIC-dataset`
  (it pointed at another machine's path), and `load_jsonl` reads `.jsonl.xz` when there's no
  plain `.jsonl`. `build_ids.py` was switched to the original helper names. Checked:
  `build_ids.py` outputs byte-identical to before, `02_analysis.py` regenerates an identical
  `results.json`, and `03_extra_checks.py` output is unchanged. Known issue: `01_inventory.py`
  skips `.xz` files, so on `data/raw` it shows less than on an extracted copy.
- **`scripts/build_ids.py` created.** Makes statute IDs, query IDs, qrels, the family test
  list and a dummy run (see [data.md](data.md)). Checked: 567 statutes, 6,465/826/836
  queries, all labels map to an ID, qrels match the raw labels exactly, 323 family test
  queries, re-running gives identical files.
- **Dummy word-overlap run evaluated** to prove the qrels and run formats work (scores
  in [results.md](results.md)). Installed `ir-measures` 0.4.3 into `../venv`.

## Before 2026-09-30
- **ILSIC dataset explored** (findings in `../ilsic_exploration.md`): chose ILSIC-Lay,
  defined the family subset, and listed the data problems.
