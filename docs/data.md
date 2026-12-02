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
| `handtrans_sample.tsv` | header + `query_id, topic, words, text`: 40 test queries picked at random (seed 42), stratified by family-law topic, for the team to translate into Gujarati by hand (made by `scripts/sample_handtrans.py`) | 40 |
| `hand_trans_gu.tsv` | header `ID, Topic, Word_Count, Query`: the 40 hand-written Gujarati translations of those queries (written by the team; `Word_Count` = words of the Gujarati text, space-split). Cleaned 2026-11-17: a repeated header line was removed and `Word_Count` recomputed | 40 |
| `queries_hand_gu.tsv` | `query_id, text` (same format as `queries_test_gu.tsv`), made from `hand_trans_gu.tsv` by `scripts/make_hand_queries.py` | 40 |
| `queries_hand_gu2en.tsv` | the hand-written Gujarati queries translated to English with IndicTrans2-1B (Colab, `dense_colab_hand.ipynb` cell 4), the input of the A runs `dense_*_hand_gu2en_1B` | `queries_hand_gu.tsv` | 40 |
| `hand_test_ids.txt` | one query ID per line: the 40 hand-translated test queries (36 are in the family subset) | 40 |

## Masked queries (`data/processed/`, made by `scripts/mask_pii.py`)
`queries_{train,dev,test}_masked.tsv`: same rows, order and format as `queries_{split}.tsv`
(6,465 / 826 / 836), with personal details replaced by `[NAME]`, `[EMAIL]`, `[PHONE]`.
These are the **input to translation**. The BM25 baseline and all English results use the
unmasked `queries_{split}.tsv`.

| Split | Queries changed | `[NAME]` | `[EMAIL]` | `[PHONE]` |
|---|---|---|---|---|
| train | 183 | 554 | 10 | 11 |
| dev | 25 | 90 | 2 | 3 |
| test | 20 | 85 | 2 | 1 |

**Regex rules only (spaCy was not used).** Checked 2026-10-29: running the script's regex rules on the
original queries reproduces all three committed `_masked.tsv` files exactly (0 differences). It masks
emails (also ones missing ".com"), `@handles`, Indian mobile numbers (10 digits starting 6–9, optional
+91 or leading 0), any `+country-code` number, an 8+ digit number right after "call / contact / phone /
mobile / mob / whatsapp", titled names (Mr/Mrs/Ms/Miss/Dr/Smt/Shri/Sri + up to 3 capitalised words),
and "my name is X" (also lowercase names and initials like "A K Sharma"; it stops at common words,
words ending -ed/-ing/-ly, and punctuation). Nisarg reports that spaCy NER was tried and rejected:
it flagged about 4,900 "names" in train alone, mostly places and legal or family words (Divorce,
Maintenance, Will, Gift Deed, Grandfather), and masking those would remove the words that identify the
law. The script still has a spaCy step that is **on by default**, so always run it with `--no-spacy`.
Limits (checked 2026-10-29, see log.md):
- **Names are the weak part.** No email or 10-digit mobile number is left in any split, but a
  by-eye scan of test found names it missed: test-0078 (Vaiyaapuri, Srinivasan, Rajammal),
  test-0168 (Rohit Seth), test-0754 (Ramesh), and `Mrs.B` without a space (test-0136).
  A name with no title and no "my name is" is never masked (Nisarg's examples: "I am Bhargav",
  "my mother – [name]"; he offered two extra rules for these, not added). A lowercase name ending
  in -ed (e.g. "ahmed") can be missed. The real miss rate is unknown (no hand-labelled sample).
- **Many masked "names" are not real names.** Roughly half of the 709 name replacements are
  placeholders the asker already used (`Mr. X`, `Mr. A`, `Mr. ABC`). Masking them is harmless.
- **Over-capture:** the titled-name pattern sometimes swallows the first word of the next
  sentence (`Mr. Sharma. Every` → `[NAME]`; also test-0067, 0308, 0338, 0660). A URL like
  `medium.com/@user/...` became `[EMAIL]/...` (test-0554).
- A mention like "my name is not mentioned" is left alone on purpose (17 train, 6 dev, 2 test).
- `[ECS]` in train-1282 is in the original text, not a mask.
- The script writes review files (the original span for each replacement) to `--review-dir`, outside
  the repo. They are not in the repo and not on the main machine (`~/it550_masking_review` doesn't
  exist), so the spans above were recovered by diffing the original and masked files.
- **Raw data is not masked and is tracked in git.** `data/raw/` and the unmasked `queries_*.tsv` are
  in the repo. Nisarg looked at untracking them and reverted it. `ilsic_exploration.md` also quotes real
  names (e.g. line 65: "Mr. Suresh", "Dr. Devendra", "My name is A K Sharma"; lawyer names in line 46)
  and has not been scrubbed. Only masked data was uploaded to Colab. Keep the repo private.

## Translated queries (`data/processed/`, made on Colab by `scripts/translate.py`)
IndicTrans2 with beams=5 (1B unless the table says 200M), run from `notebooks/`. Same format as
`queries_{split}.tsv` (header + `query_id, text`). **All 836 test and 826 dev queries are
translated; train is not.** Row order is not guaranteed to follow the IDs (checked: dev files are in
ID order, the three test files are not), so look queries up by ID.

| File | Translation | Input | Rows |
|---|---|---|---|
| `queries_test_gu.tsv` | English → Gujarati (`indictrans2-en-indic-1B`) | `queries_test_masked.tsv` | 836 |
| `queries_dev_gu.tsv` | English → Gujarati (`indictrans2-en-indic-1B`) | `queries_dev_masked.tsv` | 826 |
| `queries_test_gu2en.tsv` | Gujarati → English (`indictrans2-indic-en-1B`), for strategy A | `queries_test_gu.tsv` | 836 |
| `queries_dev_gu2en.tsv` | Gujarati → English (`indictrans2-indic-en-1B`), for strategy A | `queries_dev_gu.tsv` | 826 |
| `queries_test_gu2en_200m.tsv` | Gujarati → English (`indictrans2-indic-en-dist-200M`), for A4 (translator comparison) | `queries_test_gu.tsv` | 836 |

Before English → Gujarati, `translate.py` collapses runs of dots and adds a missing space after a
full stop. Stuck output sentences are retried once (see log.md, 2026-10-27). In the Gujarati
files the placeholders are mostly translated: `[NAME]` → `[નામ]` (dev: 77 translated, 8 kept as
`[NAME]`; test: 82 translated, 0 kept), `[EMAIL]` → `[ઇમેઇલ]`, `[PHONE]` → `[ફોન]` (dev: 2 and 3;
test: 0 and 1, plus 1 `[EMAIL]` kept). The English back-translations have `[name]`, `[email]`,
`[phone]` in lower case. Retrieval can ignore them either way.

## Translated statutes (`data/processed/statute_texts_gu.jsonl`)
All 567 statutes translated English → Gujarati in full with the same model and script
(`notebooks/statuteTranslation.ipynb`), for the "translate the laws" strategy. Same format as
`statute_texts.jsonl`: `{"statute_id": "S153", "text": "..."}` per line. Differences from the English:
- The letter of a lettered section is translated: `498A.` → `498એ.` (34 statutes). The Gujarati
  queries write it the same way (`498એ`). Digits stay Western (0–9).
- Line breaks between subsections are lost; each text is one paragraph.
- Gujarati texts are shorter in words (median 0.85 of the English).
- 2 headings had a wrong section number from the translator (S261 `303 છે.` for IPC 306, S386 `212.`
  for Succession Act 213). `scripts/fix_statute_numbers.py` copies the number from the English, so
  re-run it after any re-translation. The rest of the text is not corrected.

## Statute headers for the prefix study (`statute_headers_*.jsonl`, `statute_prefix_gu.tsv`)
Made by `scripts/make_headers.py` (2026-11-18). `statute_headers_en.jsonl`: 644 records `{"statute_id", "text"}`: the 77 Act names (ids `A01`..`A77`) and the 567 section titles
(ids `S..`) from `statutes.tsv`, with the trailing dash / colon / full stop removed; it is the input of the Gujarati translation. `statute_headers_gu.jsonl`: the same ids, translated
English → Gujarati with IndicTrans2-1B on Colab (`notebooks/prefix_study_colab.ipynb`); machine-translated; 7 of the 77 Act names had a wrong meaning and are corrected by hand in `scripts/make_headers.py` (`CORRECTIONS`), the titles are not corrected. `statute_prefix_gu.tsv`: per statute
`"<Act in Gujarati> ની કલમ <N>. <title in Gujarati>"` (કલમ = section), the text put in front of every piece in the Gujarati c128t configuration. Nothing existing is changed.

**Reported by Nisarg, not in the repo** (no file found on 2026-10-29): Gujarati/English translations
of a family dev and family train subset (these would need `family_dev_ids.txt` and `family_train_ids.txt`, which
don't exist). He also called the back-translation files `queries_test_gu2en_1B.tsv` / `_200M.tsv`;
in the repo they are `queries_test_gu2en.tsv` (1B) and `queries_test_gu2en_200m.tsv`.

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
| Names, emails and phone numbers in queries (raw queries are not masked) | Masked copies `queries_*_masked.tsv` are made by `mask_pii.py` and used for translation. Emails and phones are caught; names only partly (see "Masked queries" above). The English baseline still uses unmasked queries |
| Noisy labels (they come from lawyers' answers) | Not fixed; mention it as a limit on the best possible score |
| Invisible Windows-1252 control characters (`\x80`–`\x9f`) in 7 titles and 14 statute texts | `build_ids.py` turns `\x97`/`\x96` into —/– and removes the rest. Queries had none. Full names are untouched |
| Some "English" queries are Hindi: in Devanagari (2 test, 1 dev, 14 train) or in Latin letters (e.g. test-0472) | Translated as is. Devanagari gives invented Gujarati (dev-0764); Latin-letter Hindi stays Hindi in Gujarati script. Too few to affect scores; mention in the report |
| Machine-translation errors: English typos translated literally; Gujarati → English sometimes drops the start of a sentence (1B: 6 test, 12 dev; 200M: 4 test); 200M leaves 6 Gujarati words untranslated in 5 test queries | Not fixed by hand: they are real errors of the translation pipeline and part of what the language gap measures. Details in log.md (2026-10-27 to 2026-10-29). Examples for the error analysis: test-0019 "high court madras" comes back as "High Court Madrasas" and "dismissed" becomes "quashed" (1B back-translation; Nisarg saw the Gujarati as મદ્રેસા and "cancelled", which would reverse the legal meaning); test-0048 has glued list markers in the **original** English ("b.marriage", "c.mutual"); test-0042 "martial" is the asker's own typo, kept in the back-translation; test-0255 is just "As per above" (a data issue, not a translation error) |
| "CrPC 1973 s.488" doesn't exist (it's the old 1898 maintenance section) | Counted as family law. Otherwise kept as is |
