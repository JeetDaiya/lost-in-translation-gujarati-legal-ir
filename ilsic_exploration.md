# ILSIC dataset exploration (IT550 project)

Data explored: `ILSIC-dataset-20260924T183540Z-1-001.zip` (Google Drive download). Raw files were not modified; all work was done on an extracted copy. Scripts are in `scripts/`.

## Summary (answers to the five questions)

1. **Family-law queries:** plenty. In the main layperson set (ILSIC-Lay), **323 of 836 test queries (38.6%)** cite at least one family-law statute (train 2,384, dev 278). Even the strictest count (every label on the query is family law) gives **219 test queries**, well above the ~80 threshold.
2. **Statute text:** **yes, full text is included** for all sections (`section-formal-texts.json`, 567 texts, median 190 words). No need to fetch from India Code for the existing labels.
3. **Licence:** **nothing inside the data folder.** The GitHub repo (Law-AI/ilsic) has an **MIT licence**, which is written for "software" and doesn't clearly cover the data. The queries were scraped from kaanoon.com, which has its own terms. Treat as "research use, cite the paper" and confirm with the authors.
4. **Criminal law version:** **old law only.** Labels use IPC 1860 / CrPC 1973. There are **zero** BNS/BNSS/BSA statutes. In the test split, 141 of the 323 family queries cite an IPC section and 121 cite a CrPC section.
5. **Statute IDs:** labels are plain strings like `"Section 498A of The Indian Penal Code, 1860"`. They match the keys of `section-formal-texts.json` exactly (100% of labels found). There is a second, short-key format (`"498a indian penal code"`) with a few problems: 2 duplicate sections, lettered sub-sections apparently collapsed into the base number (e.g. HMA 13B shows up as HMA 13), and Constitution Articles labelled "Section".

---

## 1. What is in the files (inventory)

There are **no area/category labels, no query IDs, and no README/LICENSE** in the split files. Every split file has exactly two fields: `instruction` (the query text) and `answer` (list of statute strings).

| File | Size (uncompressed) | Format | What it is |
|---|---|---|---|
| `Layman-new-dataset/FT-Layman-{train,dev,test}.jsonl` | 7.2 MB / 0.95 MB / 0.94 MB | JSONL (one JSON object per line) | **ILSIC-Lay**: 6,465 / 826 / 836 layperson queries, full 567-statute label set. **This is the one to use.** |
| `Layman-subset-data/FT-LMsub-{train,dev,test}.jsonl` | 6.6 / 0.85 / 0.86 MB | JSONL | ILSIC-Multi layperson side: the same queries as Layman, but labels trimmed to the 398 statutes shared with the court data. Queries with no remaining labels dropped. |
| `court-dataset/FT-Court-{train,dev,test}.jsonl` | 58 / 7.8 / 8.0 MB | JSONL | ILSIC-Multi court side: paragraphs from court judgments, with entities masked (`[ENTITY]`, `[SECTION]`, `[ACT]`, `[PRECEDENT]`). |
| `synthetic-layman-dataset/FT-SyntheticLM-{train,dev,test}.jsonl` | 18.5 / 2.4 / 2.6 MB | JSONL | Court paragraphs **rewritten in plain language** (probably by an LLM). Line-for-line aligned with the court files, identical labels. |
| `section-formal-texts.json` | 1.4 MB | JSON dict | **Statute texts**, keyed by the same string used in the labels. 567 entries. |
| `section-texts.json` | 1.4 MB | JSON dict | Same texts, keyed by short key (`"13 hindu marriage act"`). 569 entries. |
| `id-section-meta.json` | 105 KB | JSON dict | Short key → `[section, Act name, section title, line number in section_title.txt]`. 569 entries. |
| `id-act-meta.json` | 3.7 KB | JSON dict | Act name → Act number (1–77). |
| `section_title.txt` | 59 KB | text, 569 lines | Numbered list: `"153. Section 13 of The Hindu Marriage Act, 1955 - Divorce."` |
| `queries_to_annotate.json` | 320 KB | JSON list, 54 items | An annotation file (see below). The **only** place with legal-area categories, URLs and lawyer responses. |
| `*.jsonl.xz` | — | xz-compressed | Compressed originals of the JSONL files. |

Example records (truncated):

```
Layman-test:  {"instruction": "Well, I'm into digital marketing and my client had not paid me for my services. He had also threatened me …",
               "answer": ["Section 420 of The Indian Penal Code, 1860", "Section 506 of The Indian Penal Code, 1860"]}
Court-dev:    {"instruction": "Prayer made in this petition is for quashing of FIR No.255 dated 10.11.2007, under [SECTION], [SECTION] … [ACT] …",
               "answer": ["Section 148 of The Indian Penal Code, 1860", "Section 149 of …", …]}
SynthLM-dev:  {"instruction": "a person is seeking to have an FIR from 2007 quashed, along with a subsequent order declaring them a Proclaimed Offender …",
               "answer": [same as Court-dev line 2]}
section-formal-texts: "Section 12 of The Hindu Marriage Act, 1955" -> "12.Voidable marriages. (1) Any marriage solemnised … "
id-section-meta: "13b hindu marriage act" -> ["Section 13B", "The Hindu Marriage Act, 1955", "Divorce by mutual consent.", "156"]
```

**`queries_to_annotate.json`**: 54 queries, all from **Layman-test**, each with a kaanoon.com URL, title, `query-category` (e.g. "Family Law"), `query-religion`, full lawyer responses (with lawyer names), the gold citations, and a longer `annotated_ids` list (4.5 IDs per query on average). It looks like a pilot for human re-annotation. It shows the original scrape *had* category labels, but they weren't released for the other 8,073 queries.

---

## 2. Paper vs. data

| Paper claim | What the data shows | Verdict |
|---|---|---|
| ILSIC-Lay: 8,127 queries | 6,465 + 826 + 836 = **8,127** | Match |
| Split 6,465 / 826 / 836 | Same | Match |
| 569 statutes | 569 short keys, but only **567 unique** statutes (2 duplicates). Only **551** ever appear as labels in ILSIC-Lay | Partial mismatch |
| 2.2–2.6 statutes per query | Lay: 2.20 / 2.32 / 2.40. Court: 2.39 / 2.59 / **4.56 (test)** | Match for Lay; Court-test outside the range |
| Avg query ~180 words | Lay mean 181 words (median 140) | Match |
| ILSIC-Multi: 399 common statutes | **398** | Off by one |
| Multi Lay train 5,793 / val 735 / test 757 | Same | Match |
| Multi Court train 12,930 / val 1,652 | Same | Match |
| (no court test in your list) | Court test file exists: **1,672** queries | Extra data |
| (not in your list) | Whole **synthetic-layman** set (12,930 / 1,652 / 1,672) | Extra data |
| ~10 legal areas incl. Family, Business, Tax, Constitutional, IP, Consumer, Criminal | **No area field in any split file.** 10 categories exist only in the 54-query annotation file. The statute list has **no IP Act at all** (no Copyright/Trade Marks/Patents Act), so IP queries can't have IP labels | Mismatch (not released) |
| Named entities masked with NER | Court files: masked. **Layperson files: not masked.** 73 queries have titled names ("Mr. Suresh", "Dr. Devendra"), 9 have email addresses, 8 have phone numbers, and some include self-introductions ("My name is A K Sharma") | Mismatch |

Likely explanations:
- **567 vs 569:** Section 42 of the Partnership Act and Section 17 of the Registration Act each have two short keys (`"42 partnership act"` and `"42 indian partnership act"`). The paper probably counted keys, not unique sections.
- **398 vs 399:** possibly the same duplicate issue, or a statute dropped in a later version. I couldn't confirm.
- **Missing areas and masking:** this Drive release seems to be the "fine-tuning" (`FT-`) export (instruction/answer pairs for training an LLM), not the full annotated corpus. File dates range from June to Dec 2025, so it may also be an earlier or later version than the paper.
- **Court test 4.56 labels/query:** the test set seems to have been built differently. 130 of its queries have 10+ labels.

---

## 3. Details for the five questions

### Q1. Family-law queries per split

No category field exists, so family law was identified **by cited statute** (definition in `scripts/common.py`).
- **Family Acts (whole Act counts):** HMA 1955, HSA 1956, HAMA 1956, Hindu Minority & Guardianship 1956, SMA 1954, PWDVA 2005, Dowry Prohibition 1961, Guardians & Wards 1890, Indian Succession 1925, Dissolution of Muslim Marriages 1939, Family Courts 1984, Indian Divorce Act 1869, Foreign Marriage Act 1969, Muslim Women (Protection of Rights on Marriage) 2019.
- **Family sections inside general Acts:** CrPC 125–128 (and "CrPC 488", see Q5), IPC 498A, 304B (dowry death), 494–498 (bigamy/adultery), Evidence Act 112 (legitimacy).
- **Not present in the data at all:** Muslim Personal Law (Shariat) Application Act 1937, BNSS 144.

| Split | ≥1 family label | All labels family | Family Acts only (no IPC/CrPC sections) | + borderline |
|---|---|---|---|---|
| **Layman train** | 2,384 (36.9%) | 1,594 | 1,769 | 2,837 |
| **Layman dev** | 278 (33.7%) | 178 | 213 | 345 |
| **Layman test** | **323 (38.6%)** | **219** | **250** | 398 |
| LMsub test | 296 | 200 | 206 | 371 |
| Court test | 129 | – | – | – |

- The vocabulary contains **123 family statutes**, and 121 of them are cited at least once.
- Two family statutes appear in test but never in train: PWDVA s.25 and HMA s.18.
- Family queries average 2.86 labels and 198 words.
- They often co-cite IPC (1,162 times) and CrPC (534 times), which is why "all labels family" is much lower than "≥1 family label".

**Borderline** (reported separately, not counted above):
- **IPC 406** (criminal breach of trust). Very common in stridhan/dowry disputes but also in business fraud. 87 test queries.
- **TPA 122/126** (gifts, often within family).
- **IPC 493** (deceitful cohabitation).
- **Senior Citizens Maintenance Act 2007.**

Label caveat: **64 test queries** mention ≥3 family words (divorce, husband, dowry…) but carry no family label. Example: "My Daughter In Law filed a police complaint … Dowry Harassment and DV" is labelled only *Passports Act s.22*. Labels seem to come from whatever sections the answering lawyer mentioned, so a statute-based filter will miss some family queries and include some odd ones.

### Q2. Statute text

Full text is included. `section-formal-texts.json` has one text per unique statute, and its keys are exactly the label strings. Every label in every split is found there.
- Texts are messy but usable: they begin with the section number and title, sometimes include editorial comments and bracketed amendments, and 7 titles contain a broken character (`\x97`, a Windows dash).
- Length: median 190 words, but 43 texts exceed 1,000 words (Income Tax s.10 is 28,902 words).
- **Family texts are short:** median 164 words, only 7 over 512 words. The longest is CrPC 125, at 2,045 words.

### Q3. Licence
- **Inside the data folder:** no LICENSE, README, or terms of any kind.
- **GitHub repo (Law-AI/ilsic):** MIT licence, "Copyright (c) 2026 Law and AI, IIT Kharagpur". The README only links to the Drive folder.
- MIT covers "software and associated documentation files". Whether it covers the scraped queries is unclear, and kaanoon.com content has its own terms of use.

For a course project, citing the paper is fine. For anything public (e.g. hosting the app with this data), email the authors.

### Q4. Old vs new criminal law

All labels use pre-2024 law. There are no BNS, BNSS or BSA statutes, and no query text mentions them either.

| Layman split | Queries citing IPC | Queries citing CrPC | Family queries citing IPC | Family queries citing CrPC |
|---|---|---|---|---|
| train | 2,618 | 1,844 | 1,043 | 801 |
| dev | 339 | 233 | 119 | 97 |
| test | 350 | 263 | **141** | **121** |

About 40% of family test queries depend on IPC/CrPC labels, mainly 498A and CrPC 125.

IPC 497 (adultery) is cited 155 times even though the Supreme Court struck it down in 2018. Labels reflect what lawyers wrote, not what is currently valid law.

Other Acts in the list have also been replaced since: Consumer Protection Act 1986 (2019), Companies Act 1956 (2013), Land Acquisition Act 1894 (2013), Mental Health Act 1987 (2017).

### Q5. How statutes are identified

| Form | Example | Where used |
|---|---|---|
| Formal name (the real ID for evaluation) | `Section 13 of The Hindu Marriage Act, 1955` | all `answer` fields, `section-formal-texts.json` keys |
| Short key | `13 hindu marriage act` | `section-texts.json`, `id-section-meta.json` |
| Line number | `153` | 4th field of `id-section-meta.json`, `section_title.txt`, `citations-id` in the annotation file |
| Act number | `27` | `id-act-meta.json` only (not referenced anywhere else) |

Mapping: split the label on `" of "` to get section (`13`, `498A`) and Act name. Act names match `id-act-meta.json` exactly (77 Acts, no spelling variants).

Inconsistencies:
- **Duplicate sections:** Partnership Act s.42 and Registration Act s.17 each have two short keys (`partnership act` / `indian partnership act`; same for Registration). Indian Divorce Act also has two short-key spellings.
- **Lettered sections collapsed into the base number (important for family law).** 16 statutes are never used as labels, and all 16 are lettered sections: **HMA 13A, HMA 13B**, Evidence 65A/65B, CrPC 41A, IPC 354A/354C, IT Act 66A/66D/66E/67A, Income Tax 54B/54F/67A, Passports 10A, TPA 53A. At the same time, their base section appears **twice in the same query's label list**; for HMA 13 this happens in 76 queries. A few of those queries literally say "13B". So "13B" was most likely converted to "13" during labelling. **HMA 13B (divorce by mutual consent) is one of the most common family questions, and it is merged into HMA 13 (contested divorce).** 171 queries in total have a duplicated label.
- **Wrong Act year:** "Section 488 of The Code of Criminal Procedure, 1973" doesn't exist. CrPC 1973 ends at s.484. The stored text is the **old 1898 CrPC maintenance section**, the predecessor of CrPC 125.
- **Constitution Articles are called "Section"** (`Section 14 of Constitution of India` = Article 14).
- The "4th field" in `id-section-meta.json` looks like an Act ID but is the line number in `section_title.txt`.

---

## 4. Statistics (ILSIC-Lay, all 8,127 queries unless stated)

### Queries per legal area
This uses **my own mapping** of the 77 Acts to areas, since the data has none. Family sections of IPC/CrPC count as Family. A query touching two areas is counted in both; 1,561 queries (19%) are multi-area.

| Area | All | Train | Dev | Test |
|---|---|---|---|---|
| Criminal | 3,571 | 2,821 | 373 | 377 |
| **Family** | **2,998** | 2,393 | 282 | **323** |
| Property / Land / Tenancy | 1,020 | 835 | 101 | 84 |
| Business / Banking / Contract | 827 | 648 | 99 | 80 |
| Civil procedure / Evidence | 649 | 517 | 70 | 62 |
| Tax / Stamp | 266 | 214 | 23 | 29 |
| Constitutional / Admin | 263 | 204 | 25 | 34 |
| Labour | 76 | 58 | 12 | 6 |
| Consumer | 50 | 34 | 9 | 7 |
| Transport | 39 | 25 | 0 | 14 |
| IT / Cyber | 31 | 24 | 2 | 5 |
| Other | 14 | 10 | 2 | 2 |

Consumer law is tiny (7 test queries), so "family + consumer" wouldn't add much.

Top Acts by number of queries:

| Act | Queries |
|---|---|
| IPC | 3,307 |
| CrPC | 2,340 |
| **Hindu Marriage Act** | 1,278 |
| Transfer of Property Act | 432 |
| **PWDVA** | 427 |
| Contract Act | 340 |
| NI Act | 275 |
| **Hindu Succession Act** | 275 |
| CPC | 259 |
| Registration Act | 245 |

### Top 30 statutes (count in all splits, count in test)
| # | Statute | All | Test |
|---|---|---|---|
| 1 | IPC 498A (cruelty by husband) | 881 | 95 |
| 2 | IPC 420 (cheating) | 811 | 98 |
| 3 | HMA 13 (divorce) | 790 | 108 |
| 4 | IPC 406 (criminal breach of trust) | 767 | 87 |
| 5 | CrPC 125 (maintenance) | 728 | 84 |
| 6 | CrPC 156 (police investigation) | 658 | 66 |
| 7 | IPC 506 (criminal intimidation) | 508 | 50 |
| 8 | CrPC 482 (High Court inherent powers) | 401 | 44 |
| 9 | HMA 9 (restitution of conjugal rights) | 293 | 35 |
| 10 | NI Act 138 (cheque bounce) | 265 | 27 |
| 11 | IPC 500 (defamation) | 249 | 31 |
| 12 | PWDVA 12 | 247 | 22 |
| 13 | IPC 494 (bigamy) | 224 | 16 |
| 14 | Registration Act 17 | 186 | 14 |
| 15 | CrPC 200 | 183 | 28 |
| 16 | PWDVA 19 | 183 | 18 |
| 17 | PWDVA 18 | 161 | 19 |
| 18 | IPC 497 (adultery) | 155 | 18 |
| 19 | PWDVA 20 | 142 | 16 |
| 20 | Contract Act 27 | 135 | 14 |
| 21 | HMA 24 (interim maintenance) | 133 | 16 |
| 22 | IPC 504 | 131 | 10 |
| 23 | HMA 12 (voidable marriage) | 126 | 19 |
| 24 | Evidence Act 65 | 124 | 6 |
| 25 | PWDVA 22 | 122 | 15 |
| 26 | IPC 323 | 116 | 6 |
| 27 | HSA 8 (intestate succession, males) | 113 | 10 |
| 28 | CrPC 340 | 112 | 11 |
| 29 | IPC 499 | 111 | 7 |
| 30 | IPC 376 | 107 | 9 |

### Top 20 family statutes
| # | Statute | All | Test |
|---|---|---|---|
| 1 | IPC 498A | 881 | 95 |
| 2 | HMA 13 | 790 | 108 |
| 3 | CrPC 125 | 728 | 84 |
| 4 | HMA 9 | 293 | 35 |
| 5 | PWDVA 12 | 247 | 22 |
| 6 | IPC 494 | 224 | 16 |
| 7 | PWDVA 19 | 183 | 18 |
| 8 | PWDVA 18 | 161 | 19 |
| 9 | IPC 497 | 155 | 18 |
| 10 | PWDVA 20 | 142 | 16 |
| 11 | HMA 24 | 133 | 16 |
| 12 | HMA 12 | 126 | 19 |
| 13 | PWDVA 22 | 122 | 15 |
| 14 | HSA 8 | 113 | 10 |
| 15 | Dowry Prohibition 3 | 106 | 9 |
| 16 | Dowry Prohibition 4 | 95 | 10 |
| 17 | PWDVA 23 | 91 | 11 |
| 18 | HMA 25 | 82 | 15 |
| 19 | HMA 5 | 79 | 8 |
| 20 | PWDVA 21 | 78 | 9 |

### Statutes per query (Layman, all splits)
| Labels | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10+ |
|---|---|---|---|---|---|---|---|---|---|---|
| Queries | 3,959 | 1,944 | 959 | 504 | 251 | 179 | 110 | 68 | 42 | 111 |

Almost half the queries (49%) have a single label; the maximum is 31.

### Query length (words)
| Stat | Min | 10th pct | 25th pct | Median | 75th pct | 90th pct | 99th pct | Max | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Words | 1 | 53 | 85 | 140 | 228 | 370 | 606 | 7,308 | 181 |

The distribution is long-tailed: 357 queries have 500+ words and 701 have under 50.

### Rare statutes
- **No statute has only 1–2 queries.** The minimum is 3, so the authors probably filtered out rarer statutes.
- 87 statutes have ≤5 queries.
- 16 statutes in the text file are never used as labels (the collapsed lettered sections from Q5).
- 8 test statutes never appear in train; they affect 41 test queries.

### Data-quality problems
| Issue | Count |
|---|---|
| Empty queries / queries with no labels | 0 / 0 |
| Very short queries (<8 words, e.g. "Divorce", "Criminal") | 7 |
| Same label listed twice in one query (lettered-section collapse) | 171 |
| Exact duplicate queries: within Layman train / across train-dev-test | 4 / 0 |
| Exact duplicates within Court train / dev / test | 175 / 42 / 19 |
| Same text with conflicting labels | 1 |
| Queries containing Hindi (Devanagari) script | 17 |
| Romanised Hindi ("Hinglish"), rough estimate | ~49 |
| Unmasked names / emails / phone numbers | ≥73 / 9 / 8 |
| Query mentions a section number | 1,004 (12.4%) |
| Query mentions **one of its own gold section numbers** | 315 (3.9%) |
| Obviously wrong labels (e.g. a marriage-fraud query labelled Income Tax s.67) | not measured; spot checks find several |

---

## 5. What this means for the project

**Family law is viable as the test domain.** 323 family test queries is about 4× the 80 threshold, and there are 2,384 training queries if you fine-tune anything. Recommended setup:

- **Main evaluation:** the Layman test family subset (323 queries, "≥1 family label" definition). Also report the strict subset (219, all labels family) so readers can see how sensitive results are.
- **Search the full 567-statute pool, not just the 123 family statutes.**
  - Family queries often need IPC/CrPC sections too.
  - A family-only pool would make the task artificially easy.
  - A family-only pool would also hide mistakes where the system suggests a wrong area.
  - You can still report a family-only pool as a secondary number.
- **Also report all 836 test queries,** with family broken out separately. It costs nothing extra (same system, just more queries to translate), and it lets you say whether the Gujarati gap is bigger or smaller for family law than for other areas.
- **Translation budget:** 323 family test queries ≈ 63k words to translate into Gujarati. All 836 test queries ≈ 150k words.

Things to handle:
1. **Old criminal law.** A Gujarati user in 2026 lives under BNS/BNSS. Keep the IPC/CrPC labels for evaluation, since that's what the gold data uses, and add a small mapping table for display: IPC 498A → BNS 85/86, IPC 304B → BNS 80, IPC 494 → BNS 82, CrPC 125 → BNSS 144. Note in the report that IPC 497 no longer exists.
2. **HMA 13 vs 13B.** Treat "HMA 13" as covering all divorce, and don't try to predict 13B. Mention this as a known dataset flaw.
3. **Label noise.** Labels come from lawyers' answers, so some are odd. This limits the best achievable score. Mention it; don't try to fix it.
4. **Section numbers in queries.** 3.9% of queries contain their own answer's section number, and numbers survive translation into Gujarati, so a keyword-matching method gets free hits there. Report results with and without those queries.
5. **Names aren't masked.** Decide whether to mask them before translation. Names get transliterated into Gujarati and could confuse the retriever. Masking also protects privacy.
6. **Long statute texts.** Family texts are short (median 164 words), so most fit whole into a model's input. Split CrPC 125 (2,045 words) and a few others into chunks.

**Next-best scope, if family law ever doesn't work out:** "family + criminal" (610 test queries combined), or all areas with family reported separately. "Family + consumer" isn't worth it: consumer has only 7 test queries.

---

## 6. What I couldn't determine

- **Why ILSIC-Multi has 398 common statutes instead of 399.** Nothing in the files explains it.
- **Where exactly the lettered sections got collapsed.** The evidence is strong (duplicate base labels, the lettered sections never used), but the files don't show the labelling step itself.
- **Real legal-area labels.** They exist for only 54 queries (`queries_to_annotate.json`). My area table uses my own Act→area mapping and could differ from the paper's.
- **Whether names were masked by substitution.** The paper says NER masking, but the layperson text has no mask tokens and has obvious real names. If masking replaced names with fake ones, I can't tell from the text alone.
- **How the synthetic-layman set was generated** (which model, what prompt). Nothing in the files says.
- **Why Court-test has 4.56 labels per query** vs ~2.5 elsewhere.
- **Licence for the data itself.** The MIT licence is on the code repo, and its scope for data is unclear. Kaanoon's terms weren't checked. Ask the authors.
- **The paper itself.** I compared against the claims as you listed them and did not re-read the paper. If some numbers come from different tables (e.g. counts after deduplication), some "mismatches" may shrink.
- **How accurate the labels are overall.** Measuring that would need a lawyer or manual review. I only counted keyword-based suspicious cases (64 in test).

---

## Scripts (`scripts/`)

```
bash scripts/00_prepare.sh /path/to/ILSIC-dataset-*.zip ./ilsic_work   # extract + decompress (keeps originals)
export ILSIC_DIR=./ilsic_work/ILSIC-dataset
cd scripts
python3 01_inventory.py      # Step 1: files, schemas, examples
python3 02_analysis.py       # Steps 2–4: counts, family subset, old/new law, stats -> results.json
python3 03_extra_checks.py   # annotation file, duplicate labels, lettered-section collapse, label-noise examples
```
`common.py` holds the loaders, the family-law definition (`FAMILY_ACTS`, `FAMILY_SECTIONS`, `BORDERLINE_*`), and the Act→area mapping. Edit it to change what counts as family law, then re-run.
