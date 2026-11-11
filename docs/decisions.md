# Decisions

Check this before changing how data is processed or evaluated. When an open question
is settled, move it to "Made" with the date and the reason.

## Made
| Date | Decision | Reason |
|---|---|---|
| 2026-09-30 | Use ILSIC-Lay (Layman-new-dataset), not the Court or Synthetic sets | Real layperson questions, which is closest to our users |
| 2026-09-30 | Family law = at least one family-statute label (definition in `scripts/common.py`) | The data has no area labels. This gives 323 test queries |
| 2026-09-30 | Search the full 567-statute pool, and report both all test queries and the family subset | Family queries also need IPC/CrPC sections, and a family-only pool would be artificially easy |
| 2026-09-30 | Statute ID = `S` + line number in `section_title.txt`. For duplicates, keep the lower line number | Stable, and traceable back to the raw file |
| 2026-09-30 | Query ID = `{split}-{NNNN}` by file order | The data has no IDs |
| 2026-09-30 | Deduplicate repeated labels within a query | Duplicates come from merged lettered sections, and a statute is either relevant or not |
| 2026-09-30 | Keep HMA 13 as "all divorce", and don't try to predict 13B | The data merges 13B into 13 |
| 2026-09-30 | Keep IPC/CrPC labels for evaluation | That's what the gold data uses |
| 2026-09-30 | Clean `\x80`–`\x9f` in titles/texts/queries: `\x97`→—, `\x96`→–, remove the rest (this includes removing the curly quotes `\x93`/`\x94`) | Invisible broken characters. Removing the quotes doesn't join any words |
| 2026-09-30 | Relevance is binary (1 = cited) | ILSIC gives no graded relevance |
| 2026-09-30 | Evaluate with ir_measures: nDCG@10, R@10, R@100, MAP | Standard metrics, and they read TREC files. R@100 was added with BM25 to show what a re-ranker could still find |
| 2026-09-30 | Raw data is read-only, and `.xz` files are read directly | Keeps the original data intact |
| 2026-09-30 | BM25 baseline uses Pyserini's default settings (k1=0.9, b=0.4, Porter stemming, stopwords) and the full query text | A standard, reproducible baseline. Tuning, if any, happens on dev |
| 2026-09-30 | "Leaky" query = mentions a gold section number (section/sec/s./u/s + number, Act abbreviation + number either way round, bare number+letter). Only the number is compared, not the Act. Report all / clean / leaky | A keyword method gets free hits on these. Checked all 67 matches by hand-reading their context and found no false positives |
| 2026-10-01 | Add a space after the leading section number in every statute text (`498A.Husband` → `498A. Husband`). Keep the v1 BM25 run file, and evaluate v1 and v2 side by side | Lets keyword methods match "498A". The v1 run can't be regenerated (no git), so its file is kept as the record |
| 2026-09-30 | Never cut queries short. Raise Lucene's max query terms from 1,024 to 100,000 instead of truncating to the first ~500 words | Cutting would change the input and throw away information. Checked 2026-10-01: the limit counts distinct terms after stopword removal and stemming, and no query in any split reaches it (max 928 terms, dev-0271, which is 7,308 words; test max 387). So the raise is only a safeguard and doesn't change any result |
| 2026-10-27 | Mask names, emails and phone numbers (`scripts/mask_pii.py`, **regex rules only**) before translating, and translate the masked copies. English baseline results keep using the unmasked queries | Names get transliterated and may confuse the retriever; masking also protects privacy. Names are only partly masked (see data.md) |
| 2026-10-27 | No spaCy NER for names (reported by Nisarg) | It flagged about 4,900 "names" in train alone, mostly places and legal or family words (Divorce, Maintenance, Will, Gift Deed, Grandfather); masking those would remove the words that identify the law. Run the script with `--no-spacy` |
| 2026-10-27 | Translate on Colab (free T4) from a Google Drive folder (`MyDrive/IT550/{input,scripts,output}`), not from the repo | Only masked data leaves the laptop |
| 2026-10-27 | Gujarati queries come from machine translation with IndicTrans2 (`ai4bharat/indictrans2-en-indic-1B`, beams=5), run on Colab, for **all** test (836) and dev (826) queries, not only the family subset | Open model run on free Colab, so no paid API (those need agreement first). Train is not translated |
| 2026-10-28 | Gujarati → English back-translation uses IndicTrans2 1B for test and dev. On 2026-10-29 a 200M model was also run on test, for the translator comparison | Input for the "translate the query" strategy |
| 2026-10-30 | Keep the English baselines without the spacing fix (`--fix-spacing` in `bm25_en.py` stays off by default). Masked English queries give the same scores as unmasked, so masking needs no separate baseline | R1 vs R1s (masked, with vs without the fix): nDCG@10 0.1289 vs 0.1289 (p=0.99), and the top 10 changes for 130 of 836 queries, so no measurable effect on BM25. R1u vs R1: identical to 4 decimals (p=0.50), 14 queries differ. The Gujarati queries came from cleaned English (`translate.py`), but for BM25 this does not change the language-gap comparison. Revisit for dense retrieval (`results/language_gap_bm25.md`) |
| 2026-10-28 | Translation errors (dropped sentence starts, literal typos, Hindi queries) are **not** fixed by hand | They are real errors of the pipeline and part of what the language gap measures |
| 2026-11-04 | Translate all 567 statutes to Gujarati with the same model and settings as the queries (`statute_texts_gu.jsonl`), for the "translate the laws" strategy | Only 567 documents, translated once offline on free Colab |
| 2026-11-10 | In the Gujarati statutes, correct the leading section number when the translator changed it (`scripts/fix_statute_numbers.py`; 2 statutes). Nothing else in the statute text is corrected | Unlike a user's query, the collection is translated once and would be checked before use, and the number is an identifier, not translated meaning. Left wrong, S386 and S385 both said "212", and keyword search would miss "306" for IPC 306 (gold for 6 test queries) |
| 2026-10-14 | Dense retrieval (`scripts/dense.py`): bge-m3, multilingual-e5-large, bge-large-en-v1.5, each with the prefixes from its model card, fp16, normalised embeddings, cosine similarity, top 100 | Two multilingual models (usable with Gujarati queries later) and one English-only model as an English upper reference |
| 2026-10-14 | Statutes longer than the model's limit are split into chunks (128-token overlap), scored by their best chunk. This applies to every model, so for bge-m3 (8,192 tokens) only Income Tax s.2 and s.10 (S194, S204) are chunked | Nothing is thrown away. Applying the same rule to every model keeps them comparable. A plain "no chunking for bge-m3" was not possible: those 2 statutes are longer than 8,192 tokens |
| 2026-10-14 | **Exception to "never cut queries short":** for the 512-token models (e5, bge-large-en), queries longer than 512 tokens are truncated. `dense.py` lists them in `emb/<model>/truncated_en_test_ids.txt`, and they are scored as a separate `long` subset (`evaluate.py --long`) | Truncation is standard for these models and keeps the method simple. Reporting the long subset shows what it costs, and bge-m3 sees the full queries as a comparison |
| 2026-10-14 | The `long` subset is the union of the two 512-token models' truncated queries (81), and every run, BM25 and bge-m3 included, is scored on it | The two lists differ (different tokenizers), and using one fixed set compares all methods on the same queries |
| 2026-10-14 | Rocchio PRF on the dense models (`scripts/rocchio.py`): `q' = q + β·mean(top-k) − γ·mean(ranks 101+)`, normalised; a statute's feedback vector is its best chunk for the query. Grid k ∈ {1,3,5,10}, β ∈ {0.25,0.5,1}, γ ∈ {0,0.1,0.25}, plus no feedback. Chosen per model on **dev nDCG@10**, then run once on test | Negatives come only from below the top 100, because ranks 11–100 still hold many correct statutes (R@10 ≈ 0.27 vs R@100 ≈ 0.6). Tuning on dev keeps the test numbers honest |
| 2026-10-14 | Dense encoding runs on Colab (T4). Embeddings are cached in `data/processed/emb/<model>/`, and evaluation runs locally with `scripts/evaluate.py` | No local GPU setup needed. Gujarati runs reuse the statute embeddings |
| 2026-11-04 | The language-gap dense runs use `multilingual-e5-base` and Indic SBERT, **without chunking** (custom mode of `dense.py`: text past 512 tokens is cut by the model and only counted) | Smaller models and one simple code path for any model and query file, so the six runs fit one Colab session. Cost: long statutes (153 of 567) and queries (78–124 of 836) are cut, and Gujarati queries are cut more often. The earlier bge-m3 / e5-large / bge-large-en runs do chunk, so the two sets of numbers are not directly comparable |
| 2026-11-04 | Dense language-gap report is `evaluate_gap.py --report dense` → `results/dense_runs.md`; the BM25 report keeps its default. In the dense report the BM25 run on the 200M back-translation is called A1-200M | One script for both reports, same metrics and tests. A2 already means "dense, 1B back-translation" |
| 2026-10-30 | The embedding vectors (`emb/*/*.npy`, 30 MB) are **not in git** (`.gitignore`); they stay on Google Drive and can be rebuilt on Colab. The run files, result tables and the small text files in `emb/` (`info.json`, `statute_chunks.tsv`, ID lists) are committed | Binary files add about 30 MB to history every time they are re-committed, nothing but `rocchio.py` reads them locally, and Colab recreates them in minutes. To re-run Rocchio on a fresh clone, copy `emb/` back from Drive |

## Open
- **How to bridge Gujarati and English** (the main research question): translate the
  query, translate the statutes, or use multilingual embeddings. Probably compare more than one.
  Only the query-translation inputs exist so far; no Gujarati retrieval has been run.
- **Check the Gujarati translations by hand?** `handtrans_sample.tsv` has 40 test queries picked
  for the team to translate by hand and compare with the machine output. No hand translations are
  in the repo yet.
- **Is masking final?** The masker misses names with no title and no "my name is" ("I am Bhargav",
  "my mother – X") and over-captures some titled names (data.md, "Masked queries"). Add the two extra
  rules Nisarg offered, or accept it? Keep the `@handle` rule or not?
- **Untrack `data/raw/` and the unmasked query files from git?** Nisarg tried and reverted it, so
  raw, unmasked data is still tracked. Also scrub the real names quoted in `ilsic_exploration.md`?
- **Apply the English spacing/dot fix (`translate.py`) to the English queries in all experiments?**
  The Gujarati queries were made from cleaned English, but the BM25 baseline uses the raw English,
  so the English-vs-Gujarati gap is not measured on identical text.
- **Family dev and train subsets:** `family_dev_ids.txt` (278) and `family_train_ids.txt` (2,384) exist
  since 2026-11-10. Use a family-only dev set? Ask Nisarg which family dev/train translations he already ran (none are in the repo).
- **Hand-written Gujarati set:** regenerate `handtrans_sample.tsv` from the masked queries, then write the
  hand translations (not started). Did Nisarg start a `translation_errors.md`?
- **Secondary numbers**: also report the strict family subset (219) and/or a family-only pool?
- **Tune BM25 (k1, b) on dev?** Currently defaults.
- **IPC/CrPC → BNS/BNSS mapping for display** in the app (not for evaluation).
