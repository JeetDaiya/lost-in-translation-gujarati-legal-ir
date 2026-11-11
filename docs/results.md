# Results

Test split, full 567-statute pool, binary relevance, top 100 per query. Metrics computed with ir_measures
(see [glossary.md](glossary.md)). "All" = 836 test queries, "Family" = the 323 in
`data/processed/family_test_ids.txt`.

Add one row per method. Record the query language, and use the run file name from
`runs/`. Tune settings on **dev** and only report test numbers for final settings.

| Date | Method (run file) | Query lang | All nDCG@10 | All R@10 | All R@100 | All MAP | Family nDCG@10 | Family R@10 | Family R@100 | Family MAP | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-04 | Indic SBERT (`dense_indic_gu_test.txt`) | Gujarati | 0.0886 | 0.1421 | – | 0.0753 | 0.0878 | 0.1521 | – | 0.0732 | B1-indic. No chunking, 512 tokens, no prefixes |
| 2026-11-04 | Indic SBERT (`dense_indic_en_masked_spacefix_test.txt`) | English, masked + spacing fix | 0.0927 | 0.1509 | – | 0.0768 | 0.0987 | 0.1740 | – | 0.0803 | R2-indic. Much weaker than e5-base even on English |
| 2026-11-04 | e5-base (`dense_e5base_gu_test.txt`) | **Gujarati** | 0.1301 | 0.1830 | – | 0.1042 | 0.1873 | 0.2478 | – | 0.1478 | B1. Strategy B: Gujarati text against the English statutes. 124 queries truncated |
| 2026-11-04 | e5-base (`dense_e5base_gu2en_200M_test.txt`) | En→Gu→En, IndicTrans2 200M | 0.1701 | 0.2344 | – | 0.1380 | 0.2149 | 0.2860 | – | 0.1701 | A2-200M |
| 2026-11-04 | e5-base (`dense_e5base_gu2en_1B_test.txt`) | En→Gu→En, IndicTrans2 1B | 0.1735 | 0.2395 | – | 0.1394 | 0.2195 | 0.2932 | – | 0.1711 | A2 |
| 2026-11-04 | e5-base (`dense_e5base_en_masked_spacefix_test.txt`) | English, masked + spacing fix | 0.1740 | 0.2434 | – | 0.1388 | 0.2198 | 0.2952 | – | 0.1719 | R2. `multilingual-e5-base`, `query: `/`passage: ` prefixes, **no chunking** (153 statutes cut at 512 tokens), 78 queries truncated |
| 2026-10-30 | BM25 (`bm25_gu2en_200M_test.txt`) | En→Gu→En, IndicTrans2 200M | 0.1232 | 0.1794 | – | 0.0946 | 0.1570 | 0.2185 | – | 0.1124 | A2. Same BM25 as v2. R@100 not computed (`evaluate_gap.py` reports R@5/10/20 and MRR@10, see below) |
| 2026-10-30 | BM25 (`bm25_gu2en_1B_test.txt`) | En→Gu→En, IndicTrans2 1B | 0.1231 | 0.1765 | – | 0.0957 | 0.1649 | 0.2242 | – | 0.1198 | A1. Back-translation of the machine-translated Gujarati queries (`queries_test_gu2en.tsv`) |
| 2026-10-30 | BM25 (`bm25_en_masked_spacefix_test.txt`) | English, masked + spacing fix | 0.1289 | 0.1888 | – | 0.0992 | 0.1786 | 0.2478 | – | 0.1299 | R1s. `--fix-spacing` |
| 2026-10-30 | BM25 (`bm25_en_masked_test.txt`) | English, masked | 0.1289 | 0.1891 | – | 0.0990 | 0.1782 | 0.2470 | – | 0.1296 | R1. Same as the v2 baseline (unmasked, R1u) to 4 decimals |
| 2026-10-14 | bge-m3 + Rocchio (`bge-m3_rocchio_en_test.txt`) | English | 0.1847 | 0.2774 | 0.6222 | 0.1520 | 0.2114 | 0.3444 | 0.7875 | 0.1629 | PRF, chosen on dev: k=3, β=0.25, γ=0.1. Gain over bge-m3 not significant (see below) |
| 2026-10-14 | multilingual-e5-large + Rocchio (`multilingual-e5-large_rocchio_en_test.txt`) | English | 0.1765 | 0.2674 | 0.5470 | 0.1378 | 0.2419 | 0.3727 | 0.7057 | 0.1793 | PRF, chosen on dev: k=10, β=0.5, γ=0.25. Better top 10 (family +0.030), but **R@100 −0.030** |
| 2026-10-14 | bge-large-en-v1.5 + Rocchio (`bge-large-en-v1.5_rocchio_en_test.txt`) | English | 0.1907 | 0.2843 | 0.5919 | 0.1535 | 0.2405 | 0.3863 | 0.7532 | 0.1784 | PRF, chosen on dev: k=3, β=0.25, γ=0.25. No real change |
| 2026-10-14 | bge-m3 (`bge-m3_en_test.txt`) | English | 0.1802 | 0.2663 | **0.6224** | 0.1500 | 0.2012 | 0.3159 | **0.7778** | 0.1586 | Dense, multilingual, 8,192-token limit: sees whole queries. 2 statutes chunked (S194, S204). Best R@100. Scores: `results/eval_bge-m3_en_test.tsv` |
| 2026-10-14 | multilingual-e5-large (`multilingual-e5-large_en_test.txt`) | English | 0.1700 | 0.2647 | 0.5768 | 0.1340 | 0.2119 | 0.3492 | 0.7281 | 0.1576 | Dense, multilingual, 512 tokens, `query: `/`passage: ` prefixes. 153 statutes chunked (1,111 chunks), 79 queries truncated |
| 2026-10-14 | bge-large-en-v1.5 (`bge-large-en-v1.5_en_test.txt`) | English | **0.1932** | **0.2859** | 0.5916 | **0.1549** | **0.2366** | **0.3669** | 0.7497 | **0.1781** | Dense, **English-only** (can't take Gujarati queries; an English reference). 512 tokens, query instruction. 144 statutes chunked (1,050 chunks), 62 queries truncated |
| 2026-10-01 | BM25 v2 (`bm25_en_v2_test.txt`) | English | 0.1289 | 0.1891 | 0.4259 | 0.0991 | 0.1783 | 0.2470 | 0.5122 | 0.1296 | **Current English baseline.** Same as v1, but the statute texts have a space after the section number (`498A. Husband`). Scores file: `results/bm25_en_test.tsv` |
| 2026-09-30 | BM25 v1 (`bm25_en_test.txt`) | English | 0.1289 | 0.1891 | 0.4234 | 0.0990 | 0.1783 | 0.2470 | 0.5058 | 0.1295 | Pyserini defaults (k1=0.9, b=0.4, Porter stemming, stopwords removed), full query text. Texts as `498A.Husband` (glued). Run file kept, can't be regenerated |
| 2026-09-30 | Word overlap (`overlap_dummy_test.txt`) | English | 0.0418 | 0.0809 | – | 0.0295 | 0.0583 | 0.1100 | – | 0.0356 | Sanity check only, **not a baseline**: counts distinct shared words and favours long statutes |

**BM25 by leakage** ("leaky" = the query mentions one of its own gold section numbers, `leaky_test_ids.txt`):

| Subset | Queries | nDCG@10 (v1 / v2) | R@10 (v1 / v2) | R@100 (v1 / v2) | MAP (v1 / v2) |
|---|---|---|---|---|---|
| all | 836 | 0.1289 / 0.1289 | 0.1891 / 0.1891 | 0.4234 / 0.4259 | 0.0990 / 0.0991 |
| all_clean | 769 | 0.1245 / 0.1245 | 0.1865 / 0.1865 | 0.4259 / 0.4263 | 0.0968 / 0.0968 |
| all_leaky | 67 | 0.1794 / 0.1794 | 0.2188 / 0.2188 | 0.3950 / 0.4208 | 0.1245 / 0.1252 |
| family | 323 | 0.1783 / 0.1783 | 0.2470 / 0.2470 | 0.5058 / 0.5122 | 0.1295 / 0.1296 |
| family_clean | 282 | 0.1753 / 0.1753 | 0.2503 / 0.2503 | 0.5254 / 0.5266 | 0.1283 / 0.1283 |
| family_leaky | 41 | 0.1984 / 0.1984 | 0.2243 / 0.2243 | 0.3708 / 0.4130 | 0.1376 / 0.1387 |

- Removing leaky queries lowers nDCG@10 by only ~0.004, so the leak barely inflates BM25.
- **v1 → v2 (heading space fix):** the top 10 is unchanged for 821 of 836 queries, so the top-10
  metrics are identical. Only R@100 rises, mostly on leaky queries (0.395 → 0.421). Now that "498a"
  can match, IPC 498A moves from "not found" to about rank 55–62. That's still too low to reach the top 10.
- **IPC 498A is BM25's blind spot:** it is gold for 95 test queries (the most-cited statute), and
  BM25 never puts it in the top 10 (top 100: 16 times in v1, 21 in v2). Long, chatty queries share
  many everyday words with other statutes, and that outweighs the one "498a" match. This is a motivation
  for meaning-based (dense) retrieval.

## Language gap, BM25 (2026-10-30)
Full tables (R@5/10/20, nDCG@10, MAP, MRR@10 on all / family / all_clean / family_clean, and the paired tests)
are in `results/language_gap_bm25.md`, made by `scripts/evaluate_gap.py`. R1u = the v2 baseline above (unmasked
English), R1 = masked, R1s = masked + spacing fix, A1 / A2 = English → Gujarati → English with IndicTrans2 1B / 200M.

- **Masking and the spacing fix change nothing:** nDCG@10 is 0.1289 for R1u, R1 and R1s (p=0.50 and 0.99). So the English ceiling is the same either way.
- **Round-trip gap, nDCG@10, reference R1s:** family (323): A1 −7.7% (p≈0.017), A2 −12.1% (p≈0.0005);
  family without leaky queries (282): −7.8% / −12.6%; all 836: −4.5% / −4.4% (p≈0.07 / 0.15, not significant).
  R@10 on family: −9.5% (A1), −11.8% (A2).
- **1B vs 200M:** 1B is better on family (p≈0.02) and equal on all 836.
- **Read with care:** the Gujarati queries are machine-translated from English, so this is round-trip translation loss,
  not real Gujarati text. BM25's ceiling is low, so the absolute gap is small. p-values are not corrected for
  the ~15 tests run; the main comparison is family, English vs each translator.

Extra BM25 numbers (printed during checking, not saved): at least one correct statute in the top 10 (Success@10) for 31% of all queries, 46% of family queries and 21% of non-family queries. Correct statute at rank 1 (Success@1): 9% all, 15% family.

## Language gap, dense (2026-11-04)
Full tables (6 metrics on all / family / all_clean / family_clean, paired tests, truncation counts) are in
`results/dense_runs.md`, made by `python scripts/evaluate_gap.py --report dense`. Run codes are in
[glossary.md](glossary.md). Gap = (English − other) / English, on nDCG@10; p = paired randomisation test.

| Comparison (e5-base) | family (323) | all (836) |
|---|---|---|
| R2 English → A2 (En→Gu→En, 1B) | 0.2198 → 0.2195, −0.2% (p≈0.95) | 0.1740 → 0.1735, −0.3% (p≈0.90) |
| R2 English → A2-200M | 0.2149, −2.2% (p≈0.43) | 0.1701, −2.2% (p≈0.29) |
| R2 English → **B1 (Gujarati directly)** | 0.1873, **−14.8% (p≈0.0004)** | 0.1301, **−25.2% (p<1e-5)** |
| A2 → B1 | −14.6% (p≈0.0003) | −25.0% (p<1e-5) |
| R2-indic → B1-indic (Indic SBERT) | 0.0987 → 0.0878, −11.1% (p≈0.04) | 0.0927 → 0.0886, −4.4% (p≈0.33, not significant) |

- **Translating the query back to English loses almost nothing for dense retrieval** (≤2%, not significant), whereas the
  same round trip cost BM25 8–12% on family. The dense model seems to tolerate translation noise better than word matching.
- **Gujarati queries searched directly (strategy B) are the real cost:** −15% on family, −25% on all, for
  the same model and statutes. Gujarati also still beats BM25 on English (B1 0.130 vs R1s 0.129 on all; family 0.187 vs 0.179).
  Without leaky queries the family gap is the same (−14.6%).
- **Dense beats BM25 in every matched pair** (R1s → R2 +35% on all, +23% on family; A1 → A2 +41% / +33%; all p<0.005).
- **Indic SBERT is not a good choice:** about half of e5-base's nDCG@10 on English (0.099 vs 0.220 on family). Its
  Gujarati gap is smaller only because it starts low.
- **Read with care:** (1) Gujarati queries are machine-translated English, not real Gujarati. (2) Gujarati text takes more
  tokens, so e5-base truncated 124 Gujarati queries against 78 English ones, and part of B1's gap may be truncation,
  not language (not tested; chunking or bge-m3 would show it). (3) No chunking here, unlike the 2026-10-14 runs.
  (4) 33 paired comparisons (11 on each of 3 subsets), no multiple-comparison correction. (5) e5-base R@100 is not in the report, so these rows
  cannot be compared with the R@100 column of the larger models below.

## Dense retrieval (English queries, 2026-10-14)
Encoded on Colab (Tesla T4, fp16) with `scripts/dense.py`: bge-m3 took 89 s and bge-large-en 43 s, including
the model download (e5 time not recorded). nDCG@10 / R@100 per subset
(full table: `results/eval_*_en_test.tsv`):

| Subset | Queries | BM25 v2 | bge-m3 | e5-large | bge-large-en |
|---|---|---|---|---|---|
| all | 836 | 0.129 / 0.426 | 0.180 / **0.622** | 0.170 / 0.577 | **0.193** / 0.592 |
| all_clean | 769 | 0.125 / 0.426 | 0.178 / **0.625** | 0.167 / 0.580 | **0.193** / 0.597 |
| all_leaky | 67 | 0.179 / 0.421 | **0.205** / **0.588** | 0.204 / 0.545 | 0.199 / 0.525 |
| family | 323 | 0.178 / 0.512 | 0.201 / **0.778** | 0.212 / 0.728 | **0.237** / 0.750 |
| family_clean | 282 | 0.175 / 0.527 | 0.205 / **0.803** | 0.218 / 0.758 | **0.246** / 0.787 |
| family_leaky | 41 | **0.198** / 0.413 | 0.177 / **0.603** | 0.171 / 0.522 | 0.173 / 0.491 |
| long (>512 tokens) | 81 | 0.113 / 0.313 | 0.137 / **0.517** | 0.130 / 0.442 | **0.182** / 0.499 |
| short | 755 | 0.131 / 0.438 | 0.185 / **0.634** | 0.174 / 0.591 | **0.194** / 0.602 |

"long" = the 81 test queries that e5 and/or bge-large-en had to truncate (`data/processed/long_en_test_ids.txt`,
the union of their two lists: 79 and 62, 60 shared). Every method is scored on the same 81.

**IPC 498A (S258), gold for 95 test queries** (`results/ranks_S258_test.tsv`):

| Run | Rank 1 | Top 10 | Top 100 | Median rank (when in top 100) |
|---|---|---|---|---|
| BM25 v2 | 0 | 0 | 21 | 60 |
| bge-m3 | 6 | 20 | 69 | 30 |
| multilingual-e5-large | 2 | 11 | 66 | 34.5 |
| bge-large-en-v1.5 | 1 | 12 | 55 | 30 |

- **All three dense models beat BM25 on every subset except family_leaky**, by about +0.04 to +0.06 nDCG@10
  and +0.15 to +0.20 R@100 on all queries.
- **bge-large-en is best at the top of the list** (nDCG@10, R@10, MAP). **bge-m3 finds the most correct statutes in
  the top 100** (R@100 0.62 all, 0.78 family), which makes it the best first stage for a re-ranker. The gaps between
  the three dense models (~0.01–0.03 nDCG@10) are small and not yet tested for significance.
- **Truncation:** long queries are harder for every method, including BM25 and bge-m3, which read them in full.
  So the drop isn't caused by truncation alone. bge-large-en, which truncates, is still the best on long queries
  (0.182). On 81 queries this is a weak signal, but there's no sign that cutting at 512 tokens hurt.
- **Leaky queries:** on family_leaky (41 queries) BM25 is best at nDCG@10, because those queries contain the section number,
  which keyword matching uses directly. Dense models don't use exact numbers that way.
- **498A:** dense models get it into the top 10 for 11–20 of the 95 queries (BM25: never). bge-m3 is best, but it
  still misses the top 10 for ~80% of 498A queries.

## Rocchio pseudo-relevance feedback (2026-10-14)
`q' = q + β·mean(top-k) − γ·mean(ranks 101+)`, setting chosen per model on dev nDCG@10 out of 39
(`results/rocchio_<model>_dev_grid.tsv`), then run once on test.

**Dev (where the setting was chosen), nDCG@10:**

| Model | No feedback | Negatives only (best) | Positive only (best) | Both (chosen) |
|---|---|---|---|---|
| bge-m3 | 0.1800 | 0.1826 | 0.1853 | 0.1869 (k=3, β=0.25, γ=0.1) |
| e5-large | 0.1661 | 0.1699 | 0.1692 | 0.1710 (k=10, β=0.5, γ=0.25) |
| bge-large-en | 0.1816 | 0.1844 | 0.1860 | 0.1886 (k=3, β=0.25, γ=0.25) |

**Test, change from the plain dense run, with a paired randomization test** (10,000 permutations,
two-sided; p < 0.05 = probably not chance):

| Model | nDCG@10 all | nDCG@10 family | R@100 all | R@100 family |
|---|---|---|---|---|
| bge-m3 | +0.004 (p=0.14) | +0.010 (p=0.07) | −0.000 (p=0.97) | +0.010 (p=0.15) |
| e5-large | +0.007 (p=0.04) | **+0.030 (p<0.001)** | **−0.030 (p<0.001)** | −0.022 (p=0.02) |
| bge-large-en | −0.003 (p=0.35) | +0.004 (p=0.40) | +0.000 (p=0.96) | +0.004 (p=0.52) |

498A (95 queries) in the top 10: bge-m3 20 → 19, e5 11 → 10, bge-large-en 12 → 12. No help there.

- **Small effect overall.** On dev every model gains ~0.005–0.007 nDCG@10. On test only e5's gain is
  significant, and for bge-m3 and bge-large-en the change is within chance.
- **Your negative-term idea works a little.** On dev, γ alone gives +0.003–0.004, and the best setting
  uses both terms for every model. It is close to subtracting the average statute, which removes the "legal
  text" direction all statutes share.
- **e5 shows the trade-off of PRF.** Its chosen setting is the strongest (10 feedback statutes, β=0.5). It
  moves correct statutes into the top 10 (family nDCG@10 0.212 → 0.242, now above plain bge-large-en),
  but it pushes others out of the top 100 (R@100 −0.03, 75 queries worse vs 28 better). That's query drift.
- These p-values come from 12 tests, so one "significant" result in 12 could be luck. The e5 results
  (p<0.001) are solid; p=0.04 is borderline.

## Notes for the report
- For the language-gap question, put English and Gujarati rows of the same method next
  to each other. The gap is the difference.
- Always report the clean and leaky subsets too (`leaky_test_ids.txt`, 8% of test). The leak may
  matter more for Gujarati queries, because numbers survive translation even when words don't.
