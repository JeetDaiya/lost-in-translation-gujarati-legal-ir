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
| `long_en_test_ids.txt` | one query ID per line: English test queries longer than 512 tokens for e5-large and/or bge-large-en (union of their `emb/<model>/truncated_en_test_ids.txt`, 79 and 62, 60 shared). Made with `sort -u` (see how_to_run.md) | 81 |
| `leaky_test_ids.txt` | one query ID per line: test queries that mention one of their own gold section numbers (made by `scripts/flag_leaky.py`) | 67 (41 of them family) |

`bm25_en_index/` is the Lucene index built by `scripts/bm25_en.py` (567 statutes, regenerated on each run).

`emb/<model>/` holds dense embeddings made by `scripts/dense.py` on Colab (`<model>` = `bge-m3`,
`multilingual-e5-large`, `bge-large-en-v1.5`), reused by later runs (e.g. Gujarati queries):
| File | Content |
|---|---|
| `statutes.npy` | one normalised float32 vector per statute chunk (a statute has 1 chunk unless it's longer than the model's limit) |
| `statute_chunks.tsv` | header + `row, statute_id, start_char, end_char`: which statute and which part of its text each row of `statutes.npy` is |
| `queries_en_{test,dev}.npy`, `queries_en_{test,dev}_ids.txt` | one vector per English query of that split, and its query ID (same order). Dev comes from `dense.py --splits dev` |
| `truncated_en_{test,dev}_ids.txt` | queries longer than the model's limit, which were cut (test: none for bge-m3; dev: dev-0271, 7,308 words, is longer than even bge-m3's limit) |
| `info.json` | model, max length, chunk settings and counts, prefixes, input-file hashes (used to decide whether the cache is still valid), GPU and library versions |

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
| "CrPC 1973 s.488" doesn't exist (it's the old 1898 maintenance section) | Counted as family law. Otherwise kept as is |
