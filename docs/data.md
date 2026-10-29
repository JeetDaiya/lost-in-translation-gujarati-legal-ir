# Data

Raw data: `data/raw/ILSIC-dataset/` (**read-only, never modify**). Most `.jsonl` files
exist only as `.jsonl.xz`; `scripts/common.py` reads the `.xz` directly, so nothing
needs extracting. Full findings: [`../ilsic_exploration.md`](../ilsic_exploration.md).

## Raw files we use
| File | Content |
|---|---|
| `Layman-new-dataset/FT-Layman-{train,dev,test}.jsonl(.xz)` | ILSIC-Lay queries. Fields: `instruction` (query text), `answer` (list of statute labels) |
| `section-formal-texts.json` | statute label → full text (567 entries) |
| `section_title.txt` | numbered list `153. Section 13 of The Hindu Marriage Act, 1955 - Divorce.` (569 lines) |

Labels look like `Section 498A of The Indian Penal Code, 1860` and match the keys of
`section-formal-texts.json` exactly.

## IDs
- **Statute ID** = `S` + line number in `section_title.txt`, e.g. `S153` = Hindu
  Marriage Act s.13. There are 567 IDs. Two statutes are listed twice (lines 253/468
  and 378/510), and only the lower line number is used. So **S468 and S510 don't exist**:
  those statutes are S253 and S378.
- **Query ID** = split + position in the file, 4 digits: `train-0001`, `dev-0001`, `test-0001`.

## Generated files (`data/processed/`, made by `scripts/build_ids.py`)
| File | Format | Rows |
|---|---|---|
| `statutes.tsv` | header + `statute_id, full_name, act, section, title` (tab-separated) | 567 |
| `statute_texts.jsonl` | `{"statute_id": "S153", "text": "..."}` per line | 567 |
| `queries_{split}.tsv` | header + `query_id, text` (tabs/newlines in text replaced by spaces) | 6,465 / 826 / 836 |
| `qrels_{split}.txt` | TREC qrels, `test-0001 0 S257 1` (query, 0, statute, relevant) | 14,057 / 1,897 / 1,973 lines |
| `family_test_ids.txt` | one query ID per line: test queries with ≥1 family-law label | 323 |
| `leaky_test_ids.txt` | one query ID per line: test queries that mention one of their own gold section numbers (made by `scripts/flag_leaky.py`) | 67 (41 of them family) |

## Translated queries (`data/processed/`, made on Colab by `scripts/translate.py`)
IndicTrans2 1B with beams=5, run from `notebooks/`. Same format as `queries_{split}.tsv`
(header + `query_id, text`). Row order is not guaranteed to follow the IDs, so look queries up by ID.

| File | Translation | Input | Rows |
|---|---|---|---|
| `queries_test_gu.tsv` | English → Gujarati (`indictrans2-en-indic-1B`) | `queries_test_masked.tsv` | 836 |
| `queries_dev_gu.tsv` | English → Gujarati (`indictrans2-en-indic-1B`) | `queries_dev_masked.tsv` | 826 |
| `queries_test_gu2en.tsv` | Gujarati → English (`indictrans2-indic-en-1B`), for strategy A | `queries_test_gu.tsv` | 836 |
| `queries_dev_gu2en.tsv` | Gujarati → English (`indictrans2-indic-en-1B`), for strategy A | `queries_dev_gu.tsv` | 826 |
| `queries_test_gu2en_200m.tsv` | Gujarati → English (`indictrans2-indic-en-dist-200M`), for A4 (translator comparison) | `queries_test_gu.tsv` | 836 |

Before English → Gujarati, `translate.py` collapses runs of dots and adds a missing space after a
full stop. Stuck output sentences are retried once (see log.md, 2026-10-27). The `[NAME]`
placeholder is sometimes translated (`[નામ]`) and sometimes kept as is.

`bm25_en_index/` is the Lucene index built by `scripts/bm25_en.py` (567 statutes, regenerated on each run).

Run files (`runs/`) use TREC run format: `test-0001 Q0 S153 1 12.84 bm25_en`
(query, Q0, statute, rank, score, run name).

**Reading the TSVs:** query texts contain `"` characters and are not quoted, so use
`pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE)` or split each line on `\t`.

## Family-law subset
Defined by cited statute in `scripts/common.py` (`FAMILY_ACTS`, `FAMILY_SECTIONS`,
`is_family(label)`): a query is "family" if at least one label is a family statute.
Counts: 2,384 train / 278 dev / **323 test**. The strict version (every label is a
family statute) gives 219 test queries. There are 123 family statutes in the pool.

## Known data problems and how we handle them
| Problem | Handling |
|---|---|
| No query IDs or legal-area labels | We assign IDs by file order and define family law by cited statute |
| 2 statutes listed twice in `section_title.txt` | Keep the lower line number as the ID |
| Same label twice in one query (171 queries: 121 train / 19 dev / 31 test), caused by lettered sections like HMA 13B being merged into the base section | Deduplicated in qrels |
| HMA 13B (mutual-consent divorce) merged into HMA 13 | Treat HMA 13 as "all divorce"; mention it in the report |
| Old criminal law only (IPC/CrPC, not BNS/BNSS) | Keep for evaluation; a mapping for display is still open |
| Queries mention their own answer's section number: 67 test queries (8.0%) with our broader detection (section/sec/u/s + number, IPC 498A, 125 CrPC, bare 498A). The exploration's narrower regex found 29 on test (~4% over all splits) | Flagged in `leaky_test_ids.txt`. Results are reported for all, clean and leaky queries. Only the number is compared, not the Act |
| The section number is glued to the heading word in the statute text (`498A.Husband`). For lettered sections, Lucene then makes one token `498a.husband`. That affects 24 statutes (IPC 498A, 304B, 120B, HMA 13B, …), which are 125 of the 1,973 test qrels lines | **Fixed (2026-10-01):** `build_ids.py` adds a space after the leading section number (`498A. Husband`) in `statute_texts.jsonl`. 565 of 567 texts changed (the other 2 already had a space); only the start of each text changes |
| Names, emails and phone numbers not masked in queries | Not handled yet (open) |
| Noisy labels (they come from lawyers' answers) | Not fixed; mention it as a limit on the best possible score |
| Invisible Windows-1252 control characters (`\x80`–`\x9f`) in 7 titles and 14 statute texts | `build_ids.py` turns `\x97`/`\x96` into —/– and removes the rest. Queries had none. Full names are untouched |
| Some "English" queries are Hindi: in Devanagari (2 test, 1 dev, 14 train) or in Latin letters (e.g. test-0472) | Translated as is. Devanagari gives invented Gujarati (dev-0764); Latin-letter Hindi stays Hindi in Gujarati script. Too few to affect scores; mention in the report |
| Machine-translation errors: English typos translated literally; Gujarati → English sometimes drops the start of a sentence (1B: 6 test, 12 dev; 200M: 4 test); 200M leaves 6 Gujarati words untranslated in 5 test queries | Not fixed by hand: they are real errors of the translation pipeline and part of what the language gap measures. Details in log.md (2026-10-27 to 2026-10-29) |
| "CrPC 1973 s.488" doesn't exist (it's the old 1898 maintenance section) | Counted as family law. Otherwise kept as is |
