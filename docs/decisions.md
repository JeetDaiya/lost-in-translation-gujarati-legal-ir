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

## Open
- **How to bridge Gujarati and English** (the main research question): translate the
  query, translate the statutes, or use multilingual embeddings. Probably compare more than one.
- **How to get Gujarati queries**: machine translation (which tool? paid APIs need
  agreement first), with manual checking by the team. Also decide how many to translate:
  family test only (323, about 63k words) or all of test (836, about 150k words).
- **Mask names/emails/phones before translation?** Names get transliterated and may
  confuse the retriever. Masking also protects privacy.
- **Long statutes** (e.g. CrPC 125, 2,045 words; Income Tax s.10, 28,902 words): split
  them into chunks for models with input limits?
- **Secondary numbers**: also report the strict family subset (219) and/or a family-only pool?
- **Tune BM25 (k1, b) on dev?** Currently defaults.
- **IPC/CrPC → BNS/BNSS mapping for display** in the app (not for evaluation).
