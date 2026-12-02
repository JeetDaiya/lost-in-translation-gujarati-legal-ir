# Results

Test split, full 567-statute pool, binary relevance, top 100 per query. Metrics computed with ir_measures
(see [glossary.md](glossary.md)). "All" = 836 test queries, "Family" = the 323 in
`data/processed/family_test_ids.txt`.

Add one row per method. Record the query language, and use the run file name from
`runs/`. Tune settings on **dev** and only report test numbers for final settings.

| Date | Method (run file) | Query lang | All nDCG@10 | All R@10 | All R@100 | All MAP | Family nDCG@10 | Family R@10 | Family R@100 | Family MAP | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-13 | Fusion bge-m3 E + gte B (`fuse_gu_Em3_Bgte_test.txt`) | Gujarati | 0.1899 | 0.3008 | – | 0.1479 | 0.2207 | 0.3824 | – | 0.1611 | F-m3gte. RRF k=60, two models. One cell of the 16-combination grid (see below) |
| 2026-11-13 | Fusion bge-m3 E + gte E (`fuse_gu_Em3_Egte_test.txt`) | Gujarati | 0.1821 | 0.2857 | – | 0.1432 | 0.2163 | 0.3765 | – | 0.1578 | F-Em3gte. Control: two models, both strategy E |
| 2026-11-13 | Fusion bge-m3 B + gte B (`fuse_gu_Bm3_Bgte_test.txt`) | Gujarati | 0.1845 | 0.2850 | – | 0.1479 | 0.1937 | 0.3413 | – | 0.1457 | F-Bm3gte. Control: two models, both strategy B |
| 2026-11-13 | Fusion gte B + E (`fuse_gte_gu_B_E_test.txt`) | Gujarati | 0.1709 | 0.2709 | – | 0.1364 | 0.1857 | 0.3302 | – | 0.1394 | F-gte. Not better than B1-gte alone |
| 2026-11-13 | Fusion bge-m3 B + E (`fuse_bgem3_gu_B_E_test.txt`) | Gujarati | 0.1704 | 0.2698 | – | 0.1361 | 0.1975 | 0.3395 | – | 0.1498 | F-m3. Not better than E-m3 alone (family p≈0.21) |
| 2026-11-13 | Fusion e5-large B + E (`fuse_e5large_gu_B_E_test.txt`) | Gujarati | 0.1567 | 0.2320 | – | 0.1308 | 0.2094 | 0.3323 | – | 0.1650 | F-e5L. About the same as B1-e5L alone, far above E-e5L |
| 2026-11-13 | Fusion e5-base B + E (`fuse_e5base_gu_B_E_test.txt`) | Gujarati | 0.1367 | 0.1926 | – | 0.1113 | 0.1933 | 0.2542 | – | 0.1561 | F. About the same as B1 alone, far above E |
| 2026-11-13 | gte-multilingual-base (`dense_gte_gu_gustat_test.txt`) | Gujarati, **Gujarati statutes** | 0.1596 | 0.2554 | – | 0.1262 | 0.1808 | 0.3275 | – | 0.1325 | E-gte. 8,192 tokens, no prefixes, 2 statutes cut |
| 2026-11-13 | gte-multilingual-base (`dense_gte_gu_test.txt`) | **Gujarati** | 0.1746 | 0.2676 | – | 0.1406 | 0.1915 | 0.3207 | – | 0.1463 | B1-gte. English statutes. Best Gujarati-query run on all queries of the four models. English and back-translated gte runs added 2026-11-14 (rows below) |
| 2026-11-14 | gte-multilingual-base (`dense_gte_en_masked_spacefix_test.txt`) | English, masked + spacing fix | 0.1989 | 0.2973 | – | 0.1611 | 0.2200 | 0.3576 | – | 0.1690 | R2-gte. 8,192 tokens, no prefixes, 2 statutes cut. Best English run on all queries (vs e5-base p≈0.004, bge-m3 p≈0.005, e5-large p<1e-4) |
| 2026-11-14 | gte-multilingual-base (`dense_gte_gu2en_1B_test.txt`) | Gujarati → English (IndicTrans2 1B) | 0.2014 | 0.2988 | – | 0.1627 | 0.2275 | 0.3723 | – | 0.1720 | A2-gte. Not different from English (p≈0.53 all, 0.20 family); better than B1-gte (+13.3% all, p<1e-5) |
| 2026-11-13 | bge-m3 (`dense_bgem3_gu_gustat_test.txt`) | Gujarati, **Gujarati statutes** | 0.1692 | 0.2622 | – | 0.1348 | 0.2080 | 0.3506 | – | 0.1549 | E-m3. Better than B1-m3 on family (p≈0.01), not significantly different from English |
| 2026-11-13 | e5-large (`dense_e5large_gu_gustat_test.txt`) | Gujarati, **Gujarati statutes** | 0.1353 | 0.2005 | – | 0.1124 | 0.1666 | 0.2714 | – | 0.1298 | E-e5L. Worse than B1-e5L on family (p≈0.003). 182 statutes cut at 512 tokens |
| 2026-11-13 | e5-base (`dense_e5base_gu_gustat_test.txt`) | Gujarati, **Gujarati statutes** | 0.1164 | 0.1658 | – | 0.0973 | 0.1504 | 0.2083 | – | 0.1243 | E. Worse than B1 on family (p≈0.003). 182 statutes cut at 512 tokens |
| 2026-11-13 | e5-large (`dense_e5large_gu_test.txt`) | **Gujarati** | 0.1475 | 0.2314 | – | 0.1174 | 0.2063 | 0.3378 | – | 0.1561 | B1-e5L. 512 tokens, 124 queries truncated. Run date not recorded (documented 2026-11-13) |
| 2026-11-13 | e5-large (`dense_e5large_gu2en_1B_test.txt`) | En→Gu→En, IndicTrans2 1B | 0.1804 | 0.2726 | – | 0.1443 | 0.2294 | 0.3629 | – | 0.1745 | A2-e5L. Better than English (see below) |
| 2026-11-13 | e5-large (`dense_e5large_en_masked_spacefix_test.txt`) | English, masked + spacing fix | 0.1707 | 0.2603 | – | 0.1370 | 0.2147 | 0.3487 | – | 0.1639 | R2-e5L. No chunking, 512 tokens, 78 queries and 153 statutes cut |
| 2026-11-13 | bge-m3 (`dense_bgem3_gu_test.txt`) | **Gujarati** | 0.1610 | 0.2479 | – | 0.1317 | 0.1760 | 0.2854 | – | 0.1392 | B1-m3. 8,192 tokens: **0 queries cut**, 2 statutes cut (S194, S204) |
| 2026-11-13 | bge-m3 (`dense_bgem3_gu2en_1B_test.txt`) | En→Gu→En, IndicTrans2 1B | 0.1841 | 0.2776 | – | 0.1499 | 0.1998 | 0.3215 | – | 0.1538 | A2-m3 |
| 2026-11-13 | bge-m3 (`dense_bgem3_en_masked_spacefix_test.txt`) | English, masked + spacing fix | 0.1799 | 0.2666 | – | 0.1495 | 0.2001 | 0.3155 | – | 0.1577 | R2-m3. No chunking (unlike the 2026-10-14 bge-m3 run, which used unmasked queries) |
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

## Language gap, bge-m3 and e5-large (2026-11-13)
The same three query types as the e5-base section above, for two more models (runs from PR #7, documented later).
Full tables (6 metrics on all / family / all_clean / family_clean, 14 paired comparisons, truncation counts):
`results/dense_main_models.md`, made by `python scripts/evaluate_gap.py --report main`. Change = (other − English) / English
on nDCG@10; p = paired randomisation test.

| Model | Query | family (323) | all (836) |
|---|---|---|---|
| bge-m3 | English → A2-m3 (En→Gu→En, 1B) | 0.2001 → 0.1998, −0.2% (p≈0.96) | 0.1799 → 0.1841, +2.4% (p≈0.24) |
| bge-m3 | English → **B1-m3 (Gujarati directly)** | 0.1760, **−12.1% (p≈0.014)** | 0.1610, **−10.5% (p≈0.002)** |
| e5-large | English → A2-e5L | 0.2147 → 0.2294, **+6.9% (p≈0.03)** | 0.1707 → 0.1804, **+5.7% (p≈0.01)** |
| e5-large | English → **B1-e5L (Gujarati directly)** | 0.2063, −3.9% (p≈0.41) | 0.1475, **−13.6% (p<0.0001)** |

- **Back-translating the query still costs nothing** (bge-m3), or even helps (e5-large). The e5-large gain is odd:
  one idea is that the round trip rewrites messy queries into cleaner English, but this is untested, and with 42
  uncorrected tests a p near 0.03 could be luck.
- **Truncation does not explain the Gujarati gap on its own.** bge-m3 reads every Gujarati query in full
  (0 of 836 over 8,192 tokens, longest 1,931) and still loses 10–12%. For e5-large (124 queries cut) the family gap is
  small and not significant, but the gap on all queries is as large as e5-base's. So there is no consistent link
  between truncation and the gap across the three models.
- **On Gujarati, e5-base is the weakest** (all: bge-m3 +24% over it, p<0.001; e5-large +13%, p≈0.02). On family, neither
  beats e5-base significantly (p≈0.44 and 0.17). bge-m3 and e5-large do not clearly beat each other: e5-large is ahead on
  family (+17%, p≈0.02), bge-m3 on all (+8%, p≈0.055). **On English the three models are not significantly different**
  (all p>0.16), so which to carry forward should be decided on the Gujarati numbers and the fine-tuning budget.
- **Dense beats BM25 on English again:** on all queries R1s → bge-m3 +40% and → e5-large +32% (both p<0.0001); on family
  e5-large +20% (p≈0.02) but bge-m3 +12% is not significant (p≈0.21).
- **Read with care:** (1) Gujarati queries are machine-translated English. (2) No chunking, so these English rows
  differ from the 2026-10-14 chunked runs below (bge-m3 family nDCG@10 0.200 here, 0.201 there). (3) 42 paired tests (14 × 3 subsets), no
  multiple-comparison correction. (4) R@100 is not in this report.

## Gujarati queries against Gujarati statutes (strategy E, 2026-11-13)
Same Gujarati queries as B1, but searched against the 567 statutes translated to Gujarati (`statute_texts_gu.jsonl`).
Full tables and truncation counts: `results/dense_gu_statutes.md` (`python scripts/evaluate_gap.py --report gustat`).
Change = (E − other) / other on nDCG@10; p = paired randomisation test.

| Model | E vs B1 (same queries, English statutes), family 323 | all 836 | E vs English queries, family | all |
|---|---|---|---|---|
| e5-base | 0.1873 → 0.1504, **−19.7% (p≈0.003)** | −10.5% (p≈0.06) | 0.2198 → 0.1504, −31.6% (p<1e-5) | −33.1% (p<1e-5) |
| e5-large | 0.2063 → 0.1666, **−19.3% (p≈0.003)** | −8.3% (p≈0.09) | 0.2147 → 0.1666, −22.4% (p≈0.0006) | −20.7% (p<1e-5) |
| bge-m3 | 0.1760 → 0.2080, **+18.2% (p≈0.01)** | +5.1% (p≈0.25) | 0.2001 → 0.2080, +3.9% (p≈0.51) | −5.9% (p≈0.12) |
| gte-multilingual-base | 0.1915 → 0.1808, −5.6% (p≈0.31) | −8.6% (p≈0.026) | 0.2200 → 0.1808, −17.8% (p≈0.003) | −19.8% (p<1e-5) |

- **Translating the statutes helps only bge-m3.** For the two e5 models it hurts clearly on family (about −19%), and for
  gte it does not help. So "translate the statutes" is not a general win; it depends on the model.
- **With bge-m3, Gujarati against Gujarati is not significantly different from English** (family 0.2080 vs 0.2001, all 0.1692 vs
  0.1799). This is the closest any Gujarati setup gets to the English score, but it is one model and the all-queries gain over B1 is
  not significant.
- **Truncation is part of the e5 story, not all of it.** Gujarati statutes are longer: 182 of 567 are over 512 tokens (153 in
  English), the longest 47,656 tokens (40,377 in English). So the 512-token e5 models see less of each statute. bge-m3 and gte cut
  only 2. But gte reads whole statutes too and gains nothing, so why bge-m3 gains is untested.
- **gte-multilingual-base handles Gujarati** (the check we wanted, since its model card does not name the language): B1-gte is
  the best of the four models on all queries (0.1746; vs e5-base p<1e-5, e5-large p<0.001, bge-m3 +7.8% p≈0.10). On family
  gte is not significantly different from any of the other three (p 0.30–0.81). **gte's language gap** (English and back-translated runs added 2026-11-14): English 0.2200 family / 0.1989 all, back-translated 0.2275 / 0.2014, Gujarati queries (B1-gte) 0.1915 / 0.1746. So Gujarati costs gte **−13.0% family (p≈0.004) and −12.2% all (p<1e-4)**, about the same as bge-m3 (−12.1%, p≈0.014), and translating the queries back to English **recovers all of it** (A vs English p≈0.20 family, 0.53 all; A vs B1 p<0.001). gte is also the best English run on all queries (0.1989; vs e5-base p≈0.004, bge-m3 p≈0.005, e5-large p<1e-4), so it is the strongest model overall with English or back-translated queries; on family it is not significantly different from e5-large (A: 0.2275 vs 0.2294). Our earlier guess that the gap would be small for gte was wrong.
- **No clear overall winner.** Best on all queries: gte with English statutes (0.1746). Best on family: bge-m3 with Gujarati
  statutes (0.2080; e5-large with English statutes is 0.2063, not tested against it).
- **Read with care:** (1) queries and statutes were translated by the same model (IndicTrans2 1B), so a gain from E may
  partly be matching translation style; the Gujarati queries are machine-translated English, not real Gujarati. (2) No chunking.
  (3) 39 paired tests (13 × 3 subsets), no multiple-comparison correction. (4) R@100 is not in this report.

## Fusion of B and E (strategy C, 2026-11-13)
Reciprocal Rank Fusion (RRF) merges two ranked lists: a statute scores `1/(60 + rank)` in each list, the scores are added,
and the list is re-sorted. Two reports: `results/dense_fusion.md` (selected fusions with their inputs;
`python scripts/fuse.py`, then `python scripts/evaluate_gap.py --report fusion`) and `results/dense_fusion_grid.md`
(**all 16 combinations** of a B run with an E run; `python scripts/fusion_grid.py`). Nothing in the grid was picked after
seeing scores. nDCG@10; p = paired randomisation test against the better of the two inputs.

**Fusion nDCG@10, family 323** (rows = E model, columns = B model; the diagonal is the same model for B and E). Single runs: B = 0.1873 /
0.2063 / 0.1760 / 0.1915, E = 0.1504 / 0.1666 / 0.2080 / 0.1808 for e5-base / e5-large / bge-m3 / gte.

| E \ B | e5-base | e5-large | bge-m3 | gte |
|---|---|---|---|---|
| **e5-base** | 0.1933 | 0.1841 | 0.1811 | 0.1651 |
| **e5-large** | 0.1842 | 0.2094 | 0.1963 | 0.1934 |
| **bge-m3** | 0.2144 | **0.2303** | 0.1975 | 0.2207 |
| **gte** | 0.1910 | 0.2196 | 0.1888 | 0.1857 |

**Gain over the better of the two inputs** (positive = the fusion beats both), family / all 836:

| E \ B | e5-base | e5-large | bge-m3 | gte |
|---|---|---|---|---|
| **e5-base** | +3.2% (p=0.45) / +5.1% (0.16) | −10.8% (0.033) / −1.9% (0.63) | +2.9% (0.59) / −4.5% (0.21) | −13.8% (0.04) / −11.3% (0.005) |
| **e5-large** | −1.7% (0.81) / +2.6% (0.56) | +1.5% (0.75) / +6.2% (0.075) | **+11.5% (0.038)** / +0.8% (0.83) | +1.0% (0.87) / −3.8% (0.33) |
| **bge-m3** | +3.1% (0.58) / −4.6% (0.24) | **+10.8% (0.01)** / +2.4% (0.49) | −5.0% (0.21) / +0.7% (0.79) | +6.1% (0.15) / **+8.8% (0.0055)** |
| **gte** | +2.0% (0.73) / −3.1% (0.48) | +6.5% (0.15) / +6.1% (0.14) | +4.5% (0.4) / **+7.2% (0.028)** | −3.1% (0.43) / −2.1% (0.45) |

- **Fusing B and E of the same model (the diagonal) never significantly beats that model's better run** (all p ≥ 0.075, on family and all).
  It does beat the worse one, so it rescues e5's poor E.
- **Some mixed-model fusions do beat both inputs:** on family bge-m3's E with e5-large's B (+10.8%, p≈0.01) and e5-large's E with
  bge-m3's B (+11.5%, p≈0.038); on all bge-m3's E with gte's B (+8.8%, p≈0.0055) and gte's E with bge-m3's B (+7.2%, p≈0.028).
  That is 4 of 32 cells (16 × 2 subsets) with p<0.05 in the useful direction, more than chance alone would give (about 1.6),
  but each is a single uncorrected test.
- **Fusing with a clearly weaker run hurts.** e5-base's E (0.150) fused with e5-large's or gte's B falls below that B alone
  (−10.8% and −13.8% on family, p≈0.03–0.04; −11.3% on all with gte, p≈0.005).
- **"Mixing models helps" is not a general rule.** Average gain over the better input: same-model fusions −0.8% (family) / +2.5% (all) /
  −0.3% (family_clean); mixed-model +1.8% / −0.1% / +2.0%. The gain appears for **pairs of similar strength that make different
  mistakes** (bge-m3, gte, e5-large), not for every mixed pair.
- **Controls** (two models, one strategy; `fuse_gu_Bm3_Bgte`, `fuse_gu_Em3_Egte`): family 0.1937 (both B) and 0.2163 (both E) vs
  0.2207 for E-m3 + B1-gte; all 0.1845 / 0.1821 vs 0.1899. The B+E mix adds at most a small edge over mixing two models with one
  strategy (family vs both-E p≈0.57; all vs both-B p≈0.27, vs both-E p≈0.09), so the gain is mostly model diversity.
- **Best fused cells vs English (tested 2026-11-14, against gte on English queries, the best English run):** no B+E fusion beats it.
  The nearest cells: family bge-m3 E + e5-large B +4.7% (p≈0.46), bge-m3 E + gte B +0.3% (p≈0.95); all, bge-m3 E + gte B −4.5%
  (p≈0.17), every other cell below it. The cells that looked ahead of English earlier were ahead of the weaker English runs
  (e5-base, e5-large, bge-m3), not of gte. Full table: the "Fusion against English queries" part of `results/dense_fusion_grid.md`.
- **Tie order matters a little.** RRF gives exact ties when ranks are mirrored (rank 17 in B and 1 in E vs rank 1 in B and 17 in E), and
  they are ordered by statute id. Ordering them the other way changes a cell's nDCG@10 by 0.0017 on average and up to 0.0049 (family),
  so differences smaller than that are not meaningful.
- **Read with care:** (1) 108 paired tests (20 in the selected-runs report + 16 in the grid, × 3 subsets), no multiple-comparison
  correction. (2) RRF constant 60 untuned, no weighted fusion. (3) The same-translator caveat of strategy E applies. (4) R@100 is not in
  these reports. (5) No dev-set confirmation; the grid removes the selection problem for the pair, not the question of how it does on new data.


### Fusion of A and E (2026-11-14)
Same 4 × 4 grid as above with the back-translated queries (A, English statutes) in place of B: `python scripts/fusion_grid.py A` →
`results/dense_fusion_grid_A.md`. Nothing picked after the fact; each cell is also tested against gte on English queries.
- **A fused with E does not beat the best A run.** The best single run on all queries is A-gte (0.2014); the best fusion is
  bge-m3 E + gte A at 0.1997 (−0.8% vs its better input, p≈0.77). On family the best cell is bge-m3 E + e5-large A, 0.2435 vs
  0.2294 for e5-large A (+6.1%, p≈0.14).
- **Where a fusion does beat both inputs, the A input is weak:** bge-m3 E with e5-base A (all +9.7%, p≈0.0015; family +9.5%,
  p≈0.048) and with e5-large A (all +8.0%, p≈0.009). Those cells beat bge-m3 E and the weak A run, but stay below A-gte.
- **Against English queries (gte): no A+E fusion is significantly better on any subset.** Best cells: family bge-m3 E + e5-large A
  +10.7% (p≈0.08); family_clean the same cell +14.4% (p≈0.023, one of 96 uncorrected tests, and on all queries it is −2.0%, p≈0.59,
  so I do not trust it); all, bge-m3 E + gte A +0.4% (p≈0.89). Same-model fusions: −2.5% (family) and −5.0% (all) on average.
- **Fusing with a weak run hurts again** (e5-base E with gte A: family −19.8%, p≈0.0003; all −19.4%, p<1e-5).
- **Conclusion:** translate-the-query with gte (A-gte, no fusion) is as good as English queries and as good as any fusion we tried.
  Fusion buys nothing once a strong model sees English text. Fusion is still the only thing that helped a weak B or A input.
- Caveats as before: RRF untuned, 96 uncorrected tests per grid, tie order moves a cell by about 0.001 (A) / 0.0017 (B), and the
  queries are machine-translated English.
## What survives the Holm correction (2026-11-14)
Every report now has a `p (Holm)` column (adjusted over all its comparisons × 3 subsets; below 0.05 = still significant). Raw p-values
in the tables above are unchanged. Counts of tests with raw p < 0.05 that still pass: main models 10 of 35 (69 tests), Gujarati
statutes 10 of 24 (42), fusion report 15 of 29 (60), dense (e5-base) 19 of 23 (33), BM25 4 of 10 (15). In both fusion grids,
**no fusion that beats its better input survives** (grid B: 0 of 96 tests pass in the positive direction, 15 pass only because a fusion is *worse*; grid A: 0 and 10).
- **Survives (all 836 queries):** Gujarati queries cost gte (−12.2%, Holm 0.004) and e5-large (−13.6%, Holm 0.006); translating the
  query back to English beats using Gujarati for gte (+13.3%, Holm 0.0007), e5-large (+18.2%, 0.0007) and bge-m3 (+12.5%, 0.006);
  the Gujarati statutes are worse than English queries for e5-base
  (−33%), e5-large (−21%) and gte (−19.8%), all Holm 0.0004.
- **Does not survive:** gte being the best English model (only its win over e5-large holds, −16.5%, Holm 0.005; over e5-base Holm 0.21, over
  bge-m3 0.29), so call gte "at least as good as the others", not "the best"; the bge-m3 gap on all queries (−10.5%, Holm 0.09); every language gap measured on the **family subset alone**
  (gte −13.0%, Holm 0.21; bge-m3 −12.1%, 0.70; A vs B for gte 0.054); "E beats B1 for bge-m3" (+18.2%, raw p≈0.01, **Holm 0.22**);
  "E hurts e5-base and e5-large vs B1 on family" (−19.7% / −19.3%, raw p≈0.003, Holm 0.08); gte E vs B1 (Holm 1); the fusion cells
  that looked like gains (for example family bge-m3 E + e5-large B, raw p≈0.01).
- **What this means for the claims:** the language gap and the "translate the query" fix are solid on all queries. The family-subset
  numbers are consistent in direction but too few queries to be proven on their own. Treat "translating the statutes helps bge-m3"
  and every fusion gain as **unproven**.

## Hand-written Gujarati queries (H) against machine-translated ones (MT, 2026-11-17)
The team hand-translated 40 test queries (36 in the family subset) into Gujarati. Same four models and strategies as above, run on these 40
queries only (`results/dense_hand_queries.md`, made by `scripts/evaluate_hand.py`; runs `runs/dense_*_hand_*`). MT = the machine-translated versions of
the same 40 queries (cut from the existing runs), R = English. nDCG@10, mean over the 40 queries:

| Model | R (English) | A MT / H | B MT / H | E MT / H |
|---|---|---|---|---|
| e5-base | 0.2269 | 0.2012 / 0.1919 | 0.1643 / 0.1153 | 0.1833 / 0.1264 |
| e5-large | 0.1763 | 0.1980 / 0.1778 | 0.1907 / 0.1672 | 0.1711 / 0.1181 |
| bge-m3 | 0.2322 | 0.2077 / 0.2013 | 0.2100 / 0.1942 | 0.2364 / 0.1876 |
| gte | 0.1970 | 0.2042 / 0.1846 | 0.2156 / 0.1710 | 0.1913 / 0.1597 |

The comparisons (28) and their Holm correction were fixed before the runs existed (`decisions.md`, 2026-11-17): H vs MT (12), H vs R (12), A vs B on H (4).
- **Hand-written is lower than machine-made in all 12 cells**, but the size depends on the strategy: on average **A −6.9%, B −17.6%, E −24.8%** (relative to MT).
  A (translate the query to English first) is the most robust; B and E, where the model reads the Gujarati directly, lose most (3 of 4 models; for gte E lost less than B).
  gte with A on hand-written queries is 0.1846 against 0.1970 for English (−6.3%, raw p = 0.46).
- **Almost nothing is proven.** After Holm over the 28 tests, **one** passes: e5-base B on H is worse than English (−49.2%, raw p = 0.00047, Holm 0.013).
  **None of the 12 H-vs-MT differences survives** (smallest raw p 0.0098, e5-large E, Holm 0.25). "12 of 12 lower" is not 12 independent pieces of evidence,
  since all cells use the same 40 queries. State it as: lower in every cell, but with 40 queries no single drop is shown to be real.
  A beats B on H for all four models in direction (not significant; e5-base +66.5%, raw p = 0.008, Holm 0.22).
- **Reading (a hypothesis, not tested):** the machine-translated queries and statutes share a translator's style, which may have flattered E (and B) on MT;
  hand-written Gujarati (natural spelling, transliterated English words such as ફાધર, ડિવોર્સ) breaks that match. This supports the earlier same-translator caveat.
- **Fusions with gte (exploratory, 14):** none beats gte on English (nDCG@10 0.1970), none is significant; the same fusions score higher on MT than on H.
- **How many queries would settle it?** A rough power estimate from these 40 queries (average of the 4 models per query, 3 tests, 80% power):
  about 95 queries for B, 70 for E and 260 for A. These use the observed drops, which a small sample tends to exaggerate, so they are minimums.
  Single model-and-strategy cells would need hundreds to thousands. For A the useful statement is the size of the loss with an interval, not a proof of "no difference".
- **Caveats:** only 40 queries; the Gujarati was translated from English by team members, not written from scratch by someone describing their own problem; the A runs use
  IndicTrans2-1B (the same translator as the MT back-translation); e5 cuts 7 to 9 of the 40 queries at 512 tokens (bge-m3 and gte cut none).

## ChromaDB and chunk aggregation (English queries, 2026-11-18)
An experiment requested via "use a vector DB" (sir) and chunking; it changes none of the reported numbers above. Local only: the 2026-10-14 chunked English vectors
(bge-m3, multilingual-e5-large, bge-large-en-v1.5, `data/processed/emb/`) were loaded into persistent ChromaDB collections (`scripts/vector_store.py`; each chunk is an entry with its
statute ID as metadata), searched with all 836 English test queries and turned into statute rankings (best chunk per statute, top 100). Plan and rules were fixed in `decisions.md`
before running. Reports: `results/chroma_equivalence.md`, `results/chunk_aggregation.md`.
- **Equivalence.** Chroma vs exact numpy on the same unit-length vectors: top-10 order identical for all 836 queries in all three models (only deep near-ties differ).
  Against the saved runs, the pre-declared setting (cosine) **passes** the 0.001 nDCG@10 criterion for bge-m3 and bge-large and **fails for e5-large on the family subset**
  (0.2144 vs 0.2119, difference 0.0026; all queries 0.0005). The cause is scaling the slightly-off-unit fp16 vectors to unit length, not Chroma: numpy on the same unit vectors gives the same numbers.
  A second collection added **after** seeing this (unscaled vectors, inner-product distance = the original dot product) matches the saved runs' nDCG@10 and R@10 to 4 decimals for all three.
  Recomputing the dot product in numpy on a CPU differs from the saved GPU run in the deep top-100 order for 5 to 44 queries per model (the noise floor).
- **Aggregation rules** (how a statute's chunk scores become one score; fixed in advance; Holm over the 6 primary comparisons, e5-large and bge-large, all 836 queries), nDCG@10:

| Model | best chunk (baseline) | top-2 mean | mean of all chunks | RRF sum over chunks |
|---|---|---|---|---|
| e5-large (153 multi-chunk statutes) | 0.1700 | **0.1773** (+4.3%, Holm 0.026) | 0.1589 (−6.6%, Holm 0.026) | 0.0745 (−56.2%, Holm 6e-5) |
| bge-large (144 multi-chunk statutes) | 0.1932 | **0.2108** (+9.1%, Holm 6e-5) | 0.1847 (−4.4%, Holm 0.15) | 0.0711 (−63.2%, Holm 6e-5) |
| bge-m3 (2 multi-chunk statutes, control) | 0.1802 | 0.1811 | 0.1812 | 0.1474 |

  **Top-2 mean beats best chunk** for both models and survives Holm (5 of the 6 primary comparisons are significant after correction; the exception is bge-large mean). This is
  against what was expected before the run (best chunk is the standard choice). RRF over chunks is far worse: it adds up over chunks, so long statutes win by having many chunks.
  The bge-m3 control barely moves, as it should with 2 multi-chunk statutes. On the family subset the direction is the same (exploratory, raw p).
- **Hypothesis, not tested:** with the best-chunk rule a statute with many chunks has many chances to hit one high score, so top-2 may help by reducing that length bias, not because two matching chunks are stronger evidence.
- **Caveats:** English queries only; vectors are the 2026-10-14 ones (chunk = the model's token limit, 128-token overlap); bge-large is English-only (not in the Gujarati pipeline); gte, our best model, has almost no multi-chunk
  statutes at 8,192 tokens, so the rules cannot matter for it; no clean chunking-vs-no-chunking test (the November unchunked English runs also used masked queries and a spacing fix);
  about 1,100 vectors, so no speed benefit to show.

## Chunk study: cutting statutes into pieces, Gujarati pipeline (2026-11-18)
Full tables: `results/chunk_study.md`. Plan and comparison families were fixed in `decisions.md` before the vectors existed. It changes none of the numbers above; it is an experiment.

**What was tested, in plain words.** The computer turns each statute into a list of numbers and compares it with the query's numbers. A **chunk** is a small piece of a statute, with its own numbers
(like comparing a question with each paragraph of a book instead of the whole chapter). Because one statute then has several scores, we need one score per statute. Two ways:
**best** = the score of its best piece; **top-2** = the average of its two best pieces. We tried pieces of **128 tokens** (about 3 to 4 lines), **256 tokens** (about 7 to 8 lines) and
"as long as the model allows" (**limit**, the old setting). All four models, strategies R, A, B and E, all 836 test queries. Vectors were made on Colab; the search ran locally through ChromaDB.

**Sanity check.** For bge-m3 and gte at the limit, almost no statute is cut, so they must match the published runs. They do, to the fourth decimal (for example gte R 0.1984 vs 0.1989).

**Three questions fixed in advance** (each corrected with Holm inside its own group; "significant" below means still below 0.05 after that correction):
1. **Does cutting at the model limit help?** No. 0 of 16 comparisons are significant. e5-base moves +0.010 and e5-large -0.003, small and in both directions.
2. **Does top-2 beat best on Gujarati queries?** Not shown. 0 of 6 significant. It helps slightly for Gujarati queries against English statutes (e5-large: A +0.005, B +0.001) and hurts slightly
   for Gujarati statutes (E: -0.004 to -0.006). The earlier English gain does not carry over as a clear effect.
3. **Does piece size matter?** 7 of 32 are significant, in two groups:
   - **Small pieces (128) hurt the e5 models:** e5-base on A and B (-12% to -38%, all four significant) and e5-large on A with best (-13%). A 3-line piece has too little context, and the "best piece" is
     often a lucky match that is not the right statute.
   - **Medium pieces (256) help bge-m3 on B** (Gujarati queries, English statutes): best +12% (Holm 0.046), top-2 +18% (Holm 0.0006).
   - Hints that are **not proven** after correction: bge-m3 at 256 is up on every strategy (+5% to +18%); e5-large at 256 with top-2 is up about +7% to +10%; gte gains nothing from plain chunking.

**Extra findings (exploratory: they have their own correction and are not used for claims).**
- **Top-2 is safer than best when pieces are small.** At 128 tokens top-2 is better than best in almost every cell (e5-base B +37%). Averaging two pieces stops one lucky piece from deciding the rank. At 256 the difference mostly disappears.
- **Putting the Act name and title in front of every piece helps the most** (English statutes only; no title is available in the Gujarati statutes, so E was not tested). For gte it adds +0.026 to +0.038 nDCG@10 in all six comparisons
  (for example R 0.188 -> 0.223, B 0.157 -> 0.190). It also helps e5-base, parts of bge-m3, and is mixed for e5-large. Why: cut the middle out of a statute and the piece forgets which Act it belongs to.
  The statute text already starts with the section number and title ("13. Divorce. -"), so the prefix adds the Act name to every piece and the title to pieces 2 onward; we cannot separate the two.
- Best numbers seen: gte with titled 128-token pieces, R 0.226, A 0.222, B 0.191, against its unchunked 0.199, 0.201 and 0.175. That comparison with the published runs was **not** pre-declared, so it is a lead, not a result (followed up in the prefix study below: not confirmed on dev).

**What it means for the research question.** The language gap is still there however the statutes are cut: R about equal to A, both above B and E (bge-m3, 256 tokens, top-2: R 0.201, A 0.198, B 0.189, E 0.186).
Chunking lifts all strategies about equally; it does not close the gap or change which strategy is best.

**What is not proven / caveats.** Scores are low overall (0.13 to 0.23), so "+20%" is often only a few hundredths of nDCG@10. All 836 queries are shared by every cell, so the comparisons are not independent. The claim "chunking
helps bge-m3" rests on one strategy (B). The Gujarati query files are in a different row order from the sorted IDs; rows are matched by ID, so this does not affect any number. Statutes are unchanged apart from the cutting.
A few "limit" pieces are 1 token over the model limit (513 vs 512; 2 Gujarati bge-m3 pieces 8,193): the model cuts them, as in the old runs.

## Prefix study: the statute's name and title on every piece (2026-11-18)
Full tables: `results/prefix_study.md`. Plan, comparison families and the pass rule for the dev check were fixed in `decisions.md` before the vectors existed. It follows up the best lead of the chunk study above. It changes none of the numbers above.

**The idea, in plain words.** When a statute is cut into small pieces (128 tokens), a piece from the middle no longer says which Act it comes from, so it can be confused with a piece of another Act (like a page torn out of a book that has lost its cover).
The fix tested: write a label at the top of every piece. **Name** = "Section 13 of The Hindu Marriage Act, 1955"; **title** = "Divorce"; **both** = the two together. For the Gujarati statutes the label is the Act name in Gujarati + "ની કલમ" (section) + the Gujarati title.
The label is machine-translated (IndicTrans2-1B); after translation we found meaning errors in 7 of the 77 Act names (for example "maintenance" rendered as "upkeep", "stamp" as "postage stamp") and corrected those by hand, with wording suggested by Claude. The 567 titles and the statute texts themselves were **not** corrected.
All four models, strategies R, A, B (English statutes) and E (Gujarati statutes), 836 test queries; the dev check uses the 826 dev queries (gte only).

**Question 1 (F4, 24 comparisons, test queries): which part of the label helps?** 13 of 24 are significant after correction, and it **depends on the model**:
- **e5-base and e5-large: the name helps** a lot (e5-base +19% to +45%), the title little.
- **bge-m3: the title helps** (+11% to +14% on R, A, B, all significant); the name does nothing (B even -4%).
- **gte: both help** (name +9% to +10%, title +8% to +14%), and both together are better than the name alone on all three strategies (exploratory).
Before the run we guessed "the name matters at least as much as the title". That was right for e5, wrong for bge-m3, and about even for gte. So "the title is what helps" is not a safe claim. Why the models differ was not tested.

**Question 2 (F5, 3 comparisons): does it hold on queries we did not look at when choosing the prefix?** The 826 dev queries, gte, full label vs the whole statute. **Pass rule (fixed in advance): proven only if all three are positive and significant after correction. Result: NOT CONFIRMED.**

| Strategy | Whole statute | Full label | Change | After correction (Holm) |
|---|---|---|---|---|
| R | 0.2109 | 0.2257 | +7.0% | 0.056 |
| A | 0.2041 | 0.2184 | +7.0% | 0.056 |
| B | 0.1759 | 0.1837 | +4.4% | 0.24 |

All three point the same way, but the gain is about half of what the test queries showed (+9% to +12%), and none is below 0.05. We keep that verdict. The likely reason for the shrinking is that the prefix was picked **after looking at the test results**,
among many options (piece sizes, rules, label versions, models), so its test gain is partly luck. The models themselves were never trained on our queries; "fresh" only means that the choice was not guided by these queries.
Also on dev (exploratory): the label against **no label at the same piece size** is strongly positive (+16%, +14%, +13%, all significant). So the label mostly **repairs the damage of cutting**; its gain over keeping the statute whole is small and not proven.

**Question 3 (F6, 4 comparisons, test): does the Gujarati label help the Gujarati statutes (E)?** All four models improve: e5-base +11%, e5-large +19%, bge-m3 +6%, gte +16%. **Two are significant** after correction (e5-large, gte); e5-base and bge-m3 are close (0.069).

**What it means for the research question.** The language gap is still there. Best setup (gte, full label, 128-token pieces): R 0.223, A 0.223, B 0.190, E 0.176, against 0.199, 0.201, 0.175, 0.160 unchunked. R and A stay equal, B and E stay lower,
and the relative drop from R to B is not smaller than before (about 15% vs 12%; R to E about 21% vs 20%).

**Not proven / caveats.** The F5 verdict above. The remaining 74 comparisons are exploratory (own correction, no claims). e5-base with the label is still below its unchunked score on R, A, B (-4% to -10%, none significant).
The dev check covers gte only; the label arms were not split for the Gujarati statutes. The Gujarati label is machine-translated (7 names hand-fixed, titles not), so F6 measures that label, not a perfect one. Scores are low overall (0.13 to 0.23).
All queries are shared by every cell, so the comparisons are not independent.

## Re-ranker study: bge-reranker-v2-m3, zero-shot (2026-11-19)
Full tables: `results/rerank_study.md` (the re-ranker alone) and `results/rerank_fusion.md` (mixing it with the first stage). Plan, comparison families and the pass rule were fixed in `decisions.md` before any score existed. Input lengths: `results/reranker_lengths.md`. It changes none of the numbers above.

**The idea, in plain words.** The first stage (gte, 128-token pieces with the label) is fast but rough: it compares one query vector with many statute vectors. A **re-ranker** is slower and, in theory, more careful: it reads the query and one statute **together** and gives one relevance score. It only reorders the first stage's top 100 statutes for each query (like a second reader who takes the shortlist and sorts it again). So it cannot find a statute the first stage missed (R@100 is the ceiling, 0.65 to 0.69), but it can move the right one up, or down. Nothing was trained: the model `BAAI/bge-reranker-v2-m3` was used as it comes, on a Colab T4, about 35 minutes per set of 836 queries x 100 statutes.
The pair it read: the whole query (never chunked), the statute's Act name and title, and the first 512 tokens of the statute text; at most 2,048 tokens. R and A use English statutes, B English statutes with Gujarati queries, E Gujarati (machine-translated) statutes with the Gujarati header.

**Question 1 (F7, 4 comparisons, test queries): does re-ranking help?** **No, it makes every strategy worse**, and each loss is significant after correction (Holm):

| Strategy | First stage | Re-ranked | Change | After correction (Holm) |
|---|---|---|---|---|
| R: English queries | 0.2228 | 0.1984 | -11.0% | 0.012 |
| A: back-translated queries | 0.2225 | 0.2049 | -7.9% | 0.049 |
| B: Gujarati queries, English statutes | 0.1903 | 0.1482 | -22.1% | 0.00004 |
| E: Gujarati queries, Gujarati statutes | 0.1756 | 0.1500 | -14.6% | 0.005 |

R@10 falls too (R 0.335 to 0.303, B 0.290 to 0.235). The same loss shows on the family-law subset (-20% to -25%, all four significant).

**Question 2 (F8, 3 comparisons): does it hold on the 826 dev queries?** The rule fixed in advance asked for "all positive and significant". The result is the opposite: R -19%, A -16%, B -25%, all three significantly worse. **Verdict by the rule: NOT CONFIRMED (0 of 3 positive).** In plain words, the loss is not a fluke of the test queries.

**Question 3 (exploratory): did the language gap shrink?** No. The loss from R to B was 14.6% before and 25.3% after re-ranking; R to E 21.2% before and 24.4% after. A stays equal to R (0.2049 against 0.1984). Zero-shot, the re-ranker is worse at Gujarati than at English, not better.

**Why? We did not test it.** Our guesses: the model was trained on web-style question and passage pairs, our queries are long stories told by laypeople, the statutes are formal legal text and the labels come from lawyers' answers (noisy). The scores are not broken: no NaN, a sensible range, the order only partly agrees with the first stage, and the first-stage numbers are reproduced exactly. Not checked: fp16 against fp32 on the same pairs, and other re-rankers.

**Follow-up (F9, exploratory, decided after seeing F7 and F8): mixing the re-ranker with the first stage.** Its scores still carry something the first stage does not, so we tried two mixes, using only the saved scores:
- **Blend** (z-score both lists per query, `0.6 x first stage + 0.4 x re-ranker`): the weight 0.4 was chosen on the **dev** queries only (best mean nDCG@10; the curve rises from 0.2093 at weight 0 to 0.2252 at 0.4 and falls to 0.1684 with the re-ranker alone) and applied **once** to test. Test: R 0.2228 to 0.2409 (+8.1%), A 0.2225 to 0.2417 (+8.6%), B 0.1903 to 0.2030 (+6.6%), E 0.1756 to 0.1913 (+9.0%). **All four are significant after Holm** (8 comparisons together: 0.0001, 0.00008, 0.008, 0.002).
- **RRF** (k = 60, no parameter, the same fusion as strategy C): smaller gains, +7.7% (R) and +7.3% (A) significant (Holm 0.024), B +4.9% and E +6.8% not significant (0.12, 0.086). On dev, RRF gave R 0.2258 (first stage 0.2257, no gain), A 0.2205 (0.2184), B 0.1925 (0.1837).

So a re-ranker that is clearly worse **alone** helps when mixed in at a 40% weight: each ranking gets some queries right that the other gets wrong. The gain is about +0.013 to +0.019 nDCG@10. **The language gap does not shrink**: after the blend R is 0.2409, B 0.2030 (15.7% below R, was 14.6%), E 0.1913 (20.6% below, was 21.2%).

**Not proven / caveats.** F9 was chosen after seeing F7 and F8, so it is a lead, not a verified result; the weight comes from dev, which has the same kind of queries as test, and the dev curve is in-sample for that weight. One re-ranker, one first stage (gte), one setting (512 tokens of statute text, fp16). Gujarati queries, statutes and headers are machine-translated (7 Act names hand-corrected). The 836 queries are shared across cells, so the comparisons are not independent. Scores are low overall (0.14 to 0.24).

## Fine-tuning the embedding model: gte-multilingual-base trained on the family train queries (2026-11-28)
Full tables: `results/finetune.md` (generated by `scripts/finetune_study.py`; the per-epoch dev scores are in `results/finetune_epochs.md`). Plan, families and the two pass rules were fixed in `decisions.md` (2026-11-26, corrected 2026-11-27) before any run. It changes none of the numbers above. All numbers below: 323 family test queries, whole-statute search, nDCG@10 averaged over 3 seeds per query, Holm within each family.

**The idea, in plain words.** The untuned gte learned from general text, not from "a layperson's story, then the statute that answers it". We kept training it on the 2,384 family train queries (6,647 question-statute pairs): for each question, its own statute should score higher than the other statutes in the same batch of 64. Three versions: **D-EN** (English questions), **D-GU** (the machine-translated Gujarati questions), **D-MIX** (both). Statutes stay English. Test and dev questions were never used in training (checked by script). Epochs were chosen on dev (D-EN 2, D-GU 2, D-MIX 1).

| Model | R: English queries | A: back-translated | B: Gujarati, English statutes | E: Gujarati statutes (not trained for) |
|---|---|---|---|---|
| untuned gte | 0.2198 | 0.2273 | 0.1923 | 0.1809 |
| D-EN | 0.2796 (+27%) | 0.2729 (+20%) | 0.2114 (+10%, not significant) | 0.1969 (+9%, not significant) |
| D-GU | 0.2914 (+33%) | 0.2861 (+26%) | **0.2530 (+32%)** | 0.1874 (+4%, not significant) |
| D-MIX | 0.2905 (+32%) | 0.2827 (+24%) | **0.2481 (+29%)** | 0.1977 (+9%, not significant) |

**Question 1 (FT1, 12 comparisons): does fine-tuning help?** **Yes on R, A and B; no on E.** Eight of 12 are significant after Holm: R and A for all three models (Holm 0.0001 to 0.023), B for D-GU (0.0025) and D-MIX (0.0043). D-EN on B (+10%, Holm 0.51) and all three on E (Holm 0.51 to 0.55) are not significant. Pass rule 1 ("positive and Holm < 0.05"): R, A: all three models; B: D-GU and D-MIX; E: no model.

**Question 2 (FT2, 3 comparisons): does the language of training matter for Gujarati questions (path B)?** **Yes.** D-GU beats D-EN by +0.042 (+19.7%, Holm 0.00003) and D-MIX beats D-EN by +0.037 (+17.4%, Holm 0.00004); D-MIX against D-GU is a tie (-0.005, Holm 0.44). **Pass rule 2 ("Gujarati training helps the language gap"): YES.** Training on English questions alone gave only +10% on Gujarati questions.

**The language gap.** R minus B as a share of R: untuned 12.6%; D-EN 24.4% (it learned English questions better than Gujarati ones, so the gap grew); D-GU 13.2%; D-MIX 14.6%. So Gujarati training keeps the **relative** gap at the untuned size while lifting every score; it does not close it.

**Recall (how many relevant statutes end up in the top K).** On B, D-EN is worse than untuned in the top 50 and 100 (R@50 0.579 against 0.645, R@100 0.721 against 0.775); D-GU is better (0.667 and 0.796) and D-MIX equal (0.650 and 0.772). On R, D-GU raises R@100 from 0.810 to 0.857. This matters if a re-ranker or a blend works on the top 100 later.

**Outside the training area (FT4, 513 non-family test queries).** It does not hurt: R and A improve for all three models (+14% to +19%, Holm 0.001 to 0.018); B improves by +4% to +13% but is not significant after Holm (0.078, 0.078, 0.48). Unexpected, and we did not test why (maybe the model learned the task, a layperson's story and a statute text, and not only the family statutes).

**The c128t format (FT3, a lead).** The same picture: D-GU is significant on R, A and B (Holm 0.006, 0.019, 0.002; B 0.2311 to 0.2893), D-MIX on B only (0.0475), D-EN on none (0.060 on R and A); 4 of 9. The c128t numbers are higher than whole-statute ones (D-GU R 0.3254), but the c128t advantage on dev (F5) was never confirmed.

**Seeds.** The three seeds of one model differ by up to 0.026 (D-EN on B) and by 0.0025 to 0.025 for the others, so differences of that size between models (D-MIX against D-GU, for example) are not reliable.

**The most important caveat: the 40 hand-written Gujarati queries (H, n = 40, descriptive).** On path B the fine-tuned models score **lower** than untuned on the hand-written Gujarati (untuned 0.1710; D-EN 0.1377, D-GU 0.1576, D-MIX 0.1266), while on the machine translation of the same 40 questions D-GU gains (0.2153 to 0.2572). On path A (hand-written Gujarati translated back to English) all three gain a lot (0.1810 to 0.269 to 0.275). So the B gain may partly be **translation style** (train and test Gujarati come from the same translation system) and not Gujarati in general. With 40 queries the difference is noisy and was not tested; judging it properly needs a larger set of hand-written queries.

**Other caveats.** gte was chosen on test scores (the other models have no dev vectors). The popular statutes dominate the training pairs (498A 703, CrPC 125 581, HMA 13 562 of 6,647) and train and test cite the same 567 statutes, so the model may mostly have learned which statutes are cited often. Batches were plain random batches of 64 (the planned duplicate-free batching did not take effect), so a popular statute can count as a wrong answer within a batch. The epoch was chosen on one seed and the curves are flat; the seed-42 model is a fresh run of the chosen setting, not the checkpoint scored on dev. The untuned baseline was re-encoded on Kaggle and reproduces the earlier numbers within 0.0007 nDCG@10.

## More training data: D-EN-ALL, trained on all 6,465 English train queries (2026-11-29)
Full tables: `results/finetune_all.md` (generated by `scripts/finetune_all_study.py`; the per-epoch dev scores are in `results/finetune_epochs_all.md`). Plan, families FA1 to FA4, the pass rule and the expectations were written in `decisions.md` (2026-11-28) before the run; it was run exactly as written. It changes none of the numbers above. Numbers: whole-statute search, nDCG@10 averaged over 3 seeds per query, paired randomisation test (100,000 sign flips) with Holm per family.

**The idea, in plain words.** The first study trained on the 2,384 family questions only, so the model had never seen an example for 18% of the statutes the test questions cite (68% covered for non-family questions). D-EN-ALL uses the same recipe on all 6,465 train questions (14,057 question-statute pairs, 535 statutes), English questions and English statutes, no translation. 2 epochs, chosen on dev (stage A, dev mean 0.3196 against 0.2307 for D-EN and 0.1970 untuned); seeds 42, 43, 44, 220 steps per epoch as planned.

| All 836 test queries | R: English | A: back-translated | B: Gujarati, English statutes | E: Gujarati statutes |
|---|---|---|---|---|
| untuned gte | 0.1987 | 0.2017 | 0.1755 | 0.1592 |
| D-EN (family only) | 0.2426 | 0.2388 | 0.1957 | 0.1791 |
| **D-EN-ALL (all train)** | **0.3389** | **0.3349** | **0.2687** | **0.2151** |

**Pass rule (FA1, 3 comparisons): "more training data helps" = YES.** D-EN-ALL beats D-EN on R by +0.0964 (+39.7%, Holm 3e-05); on A +0.0961 (+40.2%) and on B +0.0729 (+37.2%), all Holm 3e-05. Against the untuned gte (FA4, 4 comparisons) it gains +71% on R, +66% on A, +53% on B and +35% on E (the Gujarati-statute path, which no model was trained for), all Holm 4e-05. Each of the 13 comparisons is significant after Holm.

**Where the gain comes from (FA2, FA3).** Non-family queries (513): R 0.2193 to 0.3527 (+61%), A +60%, B +50%, all Holm 3e-05: the expectation of a clear gain there held. **Family queries (323): R 0.2796 to 0.3170 (+13%), A +16%, B 0.2114 to 0.2531 (+20%), all Holm 3e-05. We expected little or no gain here (their statutes were already 97% covered); that expectation was wrong.** We did not test why; the plain reading is that the model also learns "what a layperson's story and a statute look like" from the other areas of law, and sees each family statute against more competing statutes. D-EN-ALL on family queries is now above D-GU and D-MIX of the first study on R and A (0.3170 against 0.2914 and 0.2905), and 0.2531 on B is close to D-GU's 0.2530, with English training questions only.

**Recall.** All 836 test queries, path R: R@10 0.297 untuned, 0.343 D-EN, **0.487 D-EN-ALL**; R@100 0.644, 0.752, **0.904**. Path B: R@100 0.622, 0.702, **0.865**. So 9 in 10 correct statutes are now inside the first-stage top 100, which is what a later re-ranker or blend would work on.

**The language gap.** R minus B as a share of R, all 836 queries: untuned 11.7%, D-EN 19.3%, **D-EN-ALL 20.7%** (family 20.2%, non-family 21.1%). Every Gujarati score went up, but English questions went up more, because the model was trained on English questions only; the relative gap grew. Training on Gujarati questions (plan 2) is what held the gap at the untuned size in the first study (D-GU 13.2%). The A path (Gujarati translated back to English) is within 0.004 of R for D-EN-ALL, so for an app that translates first the translation costs almost nothing here.

**Micro and macro F1 (descriptive; k chosen on dev for each model, path R; the paper: BM25 3.84 / 3.81, SBERT 9.02 / 9.19).** All 836 test queries, micro / macro F1 in %: untuned gte (k=2) 9.77 / 10.08; D-EN (k=3) 13.49 / 13.37; **D-EN-ALL (k=4) 18.26 / 18.09**. On B (Gujarati): 8.23, 10.55, 14.43 (micro).

**Seeds.** The three seeds of D-EN-ALL differ by 0.002 to 0.007 on all 836 queries (D-EN: 0.002 to 0.013), far below the gains above.

**The 40 hand-written Gujarati queries (H, n = 40, descriptive).** Path B: untuned 0.1710, D-EN 0.1377, **D-EN-ALL 0.1807** (+0.01 over untuned, not tested); on the machine translation of the same 40 questions D-EN-ALL scores 0.2303, so H stays below MT (-0.050). Path A: untuned 0.1810, D-EN 0.2691, D-EN-ALL 0.3196 (MT 0.3171). So the hand-written Gujarati questions that drop for D-EN no longer drop for D-EN-ALL, but the 40 questions cannot show whether the B gain on the machine-translated test questions is real Gujarati understanding; D-EN-ALL never saw Gujarati.

**Caveats.** 98% of the test questions' correct statutes occur in the training pairs (dataset's train and test cite the same 567 statutes), so part of the gain is label overlap: a statute with no examples would not benefit, and the model may mostly have learned which statutes are cited often. gte was chosen on test scores; epochs were chosen on one seed (dev curve flat from epoch 2 to 3: 0.3196, 0.3192); plain batches of 64 contain the same statute several times; the family and non-family subsets are defined by the cited statutes. Plan 2 (translating the 4,081 non-family train questions to Gujarati to train D-GU-ALL and D-MIX-ALL) is not started and needs approval.

## Plan 2: Gujarati training data on top of all the data, D-GU-ALL and D-MIX-ALL (2026-11-30)
Full tables: `results/finetune_all_gu.md` (generated by `scripts/finetune_all_gu_study.py`; per-epoch dev scores in `results/finetune_epochs_all_gu.md`). Plan, families GA1 to GA4, pass rule and expectations were written in `decisions.md` (2026-11-29) before the run; run as written. Whole-statute search, nDCG@10 averaged over 3 seeds per query, paired randomisation test (100,000 sign flips), Holm per family.

**The idea, in plain words.** D-EN-ALL learned from English questions only, so Gujarati questions gained less than English ones. Plan 2 translates all 6,465 train questions to Gujarati (IndicTrans2 1B) and trains D-GU-ALL on them (2 epochs, chosen on dev) and D-MIX-ALL on English and Gujarati together (5 epochs, still rising at the last epoch tried).

| All 836 test queries | R | A | B | E |
|---|---|---|---|---|
| untuned gte | 0.1987 | 0.2017 | 0.1755 | 0.1592 |
| D-EN-ALL | 0.3389 | 0.3349 | 0.2687 | 0.2151 |
| D-GU-ALL | 0.3224 | 0.3201 | **0.3146** | 0.2314 |
| D-MIX-ALL | 0.3424 | 0.3414 | **0.3224** | 0.2712 |

**Pass rule (GA1): "Gujarati training still helps" = YES.** On B, D-GU-ALL +0.0459 (+17.1%) and D-MIX-ALL +0.0537 (+20.0%) over D-EN-ALL, both Holm 3e-05. D-MIX-ALL against D-GU-ALL: +2.5%, Holm 0.226, so adding English questions to the Gujarati ones does not clearly help B. The same on the 323 family queries (+19.7%, +22.3%) and the 513 non-family queries (+15.6%, +18.7%), all Holm 3e-05 (GA2, GA3).

**Does it cost English accuracy (GA4)?** D-MIX-ALL: no (R +1.0%, A +1.9%, Holm 0.614). D-GU-ALL: yes, a little (R -4.9%, A -4.4%, Holm 0.008 and 0.020).

**The language gap (R minus B as a share of R, all 836).** untuned 11.7%, D-EN-ALL 20.7%, **D-GU-ALL 2.4%, D-MIX-ALL 5.8%**. For D-GU-ALL part of the shrinking is that its R fell.

**Recall and F1.** R@50 on R: D-EN-ALL 0.804, D-GU-ALL 0.785, D-MIX-ALL 0.817 (the K=50 ceiling for a re-ranker). Micro F1 on B at the dev-chosen k=4 (all 836): D-EN-ALL 14.43, D-GU-ALL 17.18, D-MIX-ALL 17.52 (untuned 8.75; paper: BM25 3.84, SBERT 9.02 on path R).

**Seeds.** Range over the three seeds on B: D-GU-ALL 0.008, D-MIX-ALL 0.021 (D-EN-ALL 0.007). The D-MIX-ALL gain over D-EN-ALL (+0.054) is larger than its seed range; the gap between D-MIX-ALL and D-GU-ALL (+0.008) is not.

**The translation-style check: the 40 hand-written queries (H, n = 40, descriptive, untested).** Gain over D-EN-ALL on B: **D-GU-ALL +0.0016 on H against +0.0897 on the machine translations (MT) of the same 40 questions; D-MIX-ALL +0.0473 on H against +0.0732 on MT.** H scores on B: D-EN-ALL 0.1807, D-GU-ALL 0.1823, D-MIX-ALL 0.2280 (untuned 0.1710). So D-GU-ALL's test-set gain is almost entirely a gain on machine-translation style; D-MIX-ALL keeps some gain on hand-written Gujarati, but 40 queries cannot say how much.

**Caveats.** Train and test Gujarati come from the same translator, so the B gains on the test set are probably overstated for real village Gujarati (H is the only check, n = 40). Same as D-EN-ALL: 98% label overlap between train and test, gte chosen on test scores, plain batches contain duplicates (D-MIX-ALL has each question twice), epochs chosen on one seed (D-MIX-ALL at the last epoch tried), 11 of 6,465 Gujarati rows had '?' loops collapsed. Not tested here: why D-GU-ALL is higher than D-EN-ALL on family R (0.3353 against 0.3170) but lower on non-family R (0.3144 against 0.3527).

## Micro and macro F1 at the top k statutes, the ILSIC paper's evaluation (2026-11-28)
Full tables: `results/f1_study.md` (generated by `scripts/f1_study.py`); the plan and the rules are in `decisions.md` (2026-11-28). It changes none of the numbers above. nDCG@10 stays the main measure; F1 is added so our numbers can be put next to the paper's (arXiv 2602.00881, table 3).

**The idea, in plain words.** F1 needs a set of answers, so each question gets its **top k statutes** as "the prediction". **Precision** = how many of the k are correct; **recall** = how many of the correct statutes were returned; **F1** = one number that balances the two. **Micro F1** pools all decisions of all questions (the popular statutes dominate). **Macro F1** is the average of the per-question F1 (read from the paper's own table: its macro precision equals its micro precision for BM25, SBERT and SAILER, which only happens with a per-question average). A second macro, **macro-S**, averages the F1 of each statute (every statute counts the same, so rare statutes matter). k was chosen on the dev queries (best micro F1, path R, per model); the paper does not say which metric picked its k. All 836 test queries, path R, in %:

| Model | k | micro P | micro R | micro F1 | macro F1 | macro-S F1 |
|---|---|---|---|---|---|---|
| BM25 (paper) | 5 | 2.81 | 6.05 | 3.84 | 3.81 | not given |
| SBERT all-mpnet-base-v2 (paper) | 3 | 8.05 | 10.24 | 9.02 | 9.19 | not given |
| our BM25 (masked + spacing fix) | 5 | 5.14 | 10.90 | 6.99 | 6.77 | 4.27 |
| untuned gte | 2 | 10.65 | 9.02 | 9.77 | 10.08 | 7.12 |
| D-EN | 3 | 12.05 | 15.32 | 13.49 | 13.37 | 9.19 |
| D-GU | 3 | 12.12 | 15.41 | 13.57 | 13.41 | 9.30 |
| D-MIX | 4 | 10.54 | 17.86 | 13.25 | 12.80 | 9.65 |

**What it says.**
- **The untuned gte is about where the paper's best retrieval baseline is** (micro F1 9.77 against SBERT 9.02), and **fine-tuning adds about 3.5 points** (13.3 to 13.6, +36% to +39%); the seeds of one model differ by 0.3 to 0.8 points, so D-EN, D-GU and D-MIX are not separated at R.
- **D-MIX returns more of the right statutes, with lower precision** (micro recall 17.86, macro-S 9.65 at k = 4); D-EN and D-GU are more precise at k = 3.
- **Our BM25 is stronger than the paper's** (micro F1 6.99 against 3.84), probably other BM25 settings and masking, so the paper's BM25 is not an exact copy of ours; the code check itself holds (macro P = micro P at fixed k, same as in the paper).
- **The paper's best language models are far ahead on micro F1**: GPT-4.1 reaches 31.6 to 34.2, fine-tuned Llama-3 and Gemma-3 31.5 and 33.2, against our best retrieval 13.6; on macro F1 the gap is small (our 13.4 against 10.9 and 9.95 for the fine-tuned open models and 14.8 for GPT-4.1). We did not test why the micro scores differ so much.
- **Other paths at the same k (F1 micro):** D-GU R 13.57, A 13.79, B 11.62, E 9.21; untuned R 9.77, A 9.55, B 8.23, E 7.35. So the Gujarati path B keeps most of its F1 after fine-tuning (D-GU B 11.62, untuned 8.23), the same picture as nDCG@10.

**Caveats.** The paper does not give its formulas or the metric that chose k; the choices are in `decisions.md`, and its numbers were transcribed from the HTML version (internally consistent, but re-check against the PDF before quoting). Our queries are masked with a different tool, our models are not the paper's SBERT, and the fine-tuned ones were trained on this dataset's train queries (family subset), so the comparison is not like for like. At a fixed k, F1 is low by construction: 46% of the test questions have exactly one gold statute (mean 2.36). No significance test (decision of 2026-11-28).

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
- The hand-written test (40 queries) is the check on the biggest weakness of the benchmark (Gujarati made by machine from English):
  report it next to the MT numbers, with the Holm result and the "40 queries" limit stated (see the 2026-11-17 section).
- Vector DB (sir's request): ChromaDB holds the chunk vectors and reproduces the numpy rankings (top 10 identical against exact search); report it as the retrieval layer, with the cosine-scaling caveat
  and the aggregation finding (top-2 mean beats best chunk, English only; see the 2026-11-18 section).
- Re-ranker (2026-11-19): report the zero-shot `bge-reranker-v2-m3` as a **negative result** (all strategies worse, F8 not confirmed) together with the follow-up blend (+7% to +9%, exploratory,
  weight chosen on dev, see the 2026-11-19 section). The language gap is the same with and without the re-ranker.
- Always report the clean and leaky subsets too (`leaky_test_ids.txt`, 8% of test). The leak may
  matter more for Gujarati queries, because numbers survive translation even when words don't.

## Fine-tuned re-ranker on top of D-EN-ALL (2026-11-29)
Full tables: `results/rerank_ft.md` (generated by `scripts/rerank_ft_study.py`). Plan, families RF1 to RF4 and pass rules were written in `decisions.md` (2026-11-29) before the run; it was run as written. Numbers: nDCG@10 per query, paired randomisation test (100,000 sign flips) with Holm per family; epoch and blend weight chosen on dev only.

**The idea, in plain words.** The first stage (D-EN-ALL, three seeds averaged) brings candidate statutes (top 50 per question). A re-ranker (`bge-reranker-v2-m3`, a model that reads the question and a statute *together* and gives one score) then re-orders them. The zero-shot re-ranker was worse than the first stage alone. Here it was trained on our 6,465 train questions (per question: 1 right statute and 7 look-alike wrong ones, taken from the untuned gte's top 30), 2 epochs. **Blend** = for each question both score lists are put on the same scale and mixed, 50% first stage and 50% re-ranker.

| All 836 test queries (nDCG@10) | R: English | A: back-translated | B: Gujarati |
|---|---|---|---|
| first stage (D-EN-ALL ensemble) | 0.3467 | 0.3462 | 0.2752 |
| re-ranker alone | 0.3442 | 0.3395 | 0.2884 |
| **blend (w = 0.5)** | **0.4649** | **0.4596** | **0.3789** |

**Pass rules.** "The re-ranker alone helps" = **NO**: R -0.0025 (-0.7%, Holm 1), A -1.9%, B +4.8% (Holm 0.95); the fine-tuned re-ranker is as good as the first stage, no better. **"Re-ranking with the blend helps" = YES**: R +0.1182 (+34.1%), A +0.1134 (+32.7%), B +0.1037 (+37.7%), all Holm 3e-05. The blend also beats the re-ranker alone (RF3: +35% R, +35% A, +31% B, Holm 3e-05), so neither part is enough alone. Family queries (323) and non-family queries (513) gain alike (RF4: +31% to +39%, all Holm < 1e-4). R@10 on R rises 0.491 to 0.609, on B 0.425 to 0.530.

**Language gap R to B (relative, all 836):** first stage 20.6%, re-ranker alone 16.2%, blend 18.5%. The blend lifts every path by about the same amount, so the gap stays in the same range.

**Choices on dev.** Epoch 1 gave 0.2873 (mean of R, A, B), epoch 2 gave 0.3308 against 0.3218 for the first stage, so epoch 2 was chosen; the dev blend curve peaks at w = 0.5 (mean 0.4342) and the test numbers match the dev ones (R 0.4627 dev, 0.4649 test).

**Hand-written Gujarati (40, descriptive only).** Path B first stage 0.1711, re-ranker alone 0.2332, blend 0.2589 (the machine-translated versions of the same 40: 0.2393, 0.2652, 0.3688); path A 0.3288 and 0.4264.

**Expectations written before the run.** The re-ranker would be close to the first stage: held. The blend would add +0.01 to +0.03: **wrong, it added +0.118**. The 40 hand-written queries would not gain on B: wrong in the descriptive numbers.

**Caveats.** One seed, one first stage. Only 2 epochs were tried and epoch 2 beat epoch 1 clearly, so a longer run might be better. K = 50 caps recall at about 0.80. The negatives come from the untuned gte. Train and test share 98% of their statutes, so both models may learn popular statutes. gte was chosen on test scores. We did not test why the blend is so much better than either part; the plain reading is that a vector model and a reading model make different mistakes. The Gujarati version of this re-ranker (trained on Gujarati questions) is planned after plan 2.

## Combining first-stage models: D-EN-ALL + D-MIX-ALL + D-GU-ALL (2026-11-30)
Full tables: `results/combine_first_stage.md` (generated by `scripts/combine_first_stage.py`; plan in `decisions.md`, 2026-11-30, "CF"). First stage only (no re-ranker), whole-statute format, English statutes, each model a 3-seed ensemble; a combination's score = the mean of its models' scores. Variant chosen on dev (C2 = E + M + G, dev 0.3674 against 0.3667 for E + M, a very small margin); tested once on test: paired randomisation test (100,000 sign flips), Holm over 3.

| nDCG@10, all 836 test queries | R | A | B |
|---|---|---|---|
| E = D-EN-ALL (the finder of the 0.4649 pipeline) | 0.3467 | 0.3462 | 0.2752 |
| M = D-MIX-ALL | 0.3533 | 0.3495 | 0.3363 |
| G = D-GU-ALL | 0.3261 | 0.3245 | 0.3212 |
| **C2 = E + M + G** | **0.3680** | **0.3665** | **0.3469** |

**Pass rule ("combining helps the first stage" = positive change and Holm < 0.05 on B): YES.** C2 against E: R +6.2%, A +5.9%, B +26.1%, all Holm 3e-05. **Recall at 50** (the ceiling for the re-ranker; R / A / B): E 0.810 / 0.793 / 0.751, M 0.834 / 0.827 / 0.804, C2 0.832 / 0.830 / 0.807.
**Where the gain comes from (descriptive, no test).** Most of it is D-MIX-ALL: M alone beats E by +0.0611 on B (+22.2%) and has about the same R@50 as C2. Combining adds a little more on top of M (C2 minus M: +0.015 R, +0.017 A, +0.011 B nDCG@10; R@50 -0.002 / +0.003 / +0.004). So "put D-MIX-ALL in front of the re-ranker" is the main step; the three-model average is a small extra.
**The 40 hand-written queries (descriptive, n = 40):** path A: E 0.3288, M 0.3403, C2 0.3605; path B: E 0.1711, **M 0.2509**, C2 0.2352. On real Gujarati text D-MIX-ALL alone is better than the combination, and the dev choice between C1 and C2 was a near tie, so do not read more into C2 than into M.
**Expectations written before the run:** at least as good as the better of E and M: held; R@50 up by 1 to 2 points: did not hold (+2.3 / +3.7 / +5.6 over E, but almost nothing over M); small gain over M on B: +0.0106 (+3.2%), borderline. **Not measured:** the pipeline after the re-ranker. The top-50 candidates of C2 are saved (`data/processed/cf_cands/`, git-ignored) for a re-ranker run.
**Caveats.** The three models share one base model and the same train questions, so their mistakes are correlated; gte was chosen on test scores; 98% label overlap; D-MIX-ALL was at the last epoch tried; the dev numbers are slightly optimistic (epochs were chosen on dev).

## Fusing paths A and B (2026-11-30)
Full tables: `results/fuse_paths.md` (generated by `scripts/fuse_paths.py`; plan in `decisions.md`, 2026-11-30, "FU"). For each query the scores of path A (the English translation) and path B (the Gujarati text) are z-scored and mixed, fused = (1 - l) * A + l * B, l chosen on dev; also reciprocal rank fusion (RRF). First stage only, whole-statute format, 3-seed ensembles. Test: paired randomisation test, Holm over 4.

| nDCG@10, all 836 test queries | A alone | B alone | mix at dev l | RRF |
|---|---|---|---|---|
| E = D-EN-ALL (dev chose l = 0) | 0.3462 | 0.2752 | 0.3462 (= A) | 0.3124 |
| M = D-MIX-ALL (dev chose l = 0.3) | 0.3495 | 0.3363 | 0.3535 | 0.3544 |

**Pass rule ("fusing helps" = positive and Holm < 0.05 against A alone for at least one finder): NO.** M's mix is +0.0041 (+1.2%) over A alone, Holm 0.453; E's dev curve falls steadily with l, so its best mix is A alone. Against B alone the mix helps for M (+5.1%, Holm 0.004), but B is the weak path. RRF is worse for E and ties the weighted mix for M. R@50 for M: A 0.827, B 0.804, mix 0.829. On the 40 hand-written queries M's mix (0.3400) equals A alone (0.3403): it beats A on 9 queries and loses on 13 (descriptive, n = 40).
**In plain words:** searching with the Gujarati text as well as its translation does not beat searching with the translation alone, so for the application use path A. The two paths do not fail on very different questions (for M, 504 of the 836 queries tie exactly with A). **Expectations:** mix at least as good as A with a +1% to +4% gain: half held (no loss, but no significant gain); gain over B larger: held; RRF not better: held. **Caveats.** Fusion needs the translation at query time (the path A text); the test queries and their translations come from one system; the hand-written 40 are the only check on real Gujarati; the re-ranker is not part of this study.

## Hit@1 and Hit@5 of the old and the new pipeline (2026-11-30, descriptive)
Full tables: `results/hit_at_k.md` (generated by `scripts/hit_at_k.py`; plan in `decisions.md`, 2026-11-30). **Hit@k = the share of questions (in %) with at least one correct statute among the top k suggestions.** No test, no Holm; the same candidates, scores and blend weights as the pipeline comparison below (w = 0.4 old, 0.5 new, rule reproduced).

| All 836 test queries (%) | R Hit@1 | R Hit@5 | A Hit@1 | A Hit@5 | B Hit@1 | B Hit@5 |
|---|---|---|---|---|---|---|
| old pipeline (blend) | 14.5 | 40.1 | 16.0 | 39.1 | 12.8 | 33.6 |
| **new pipeline (blend)** | **37.9** | **67.7** | **36.0** | **66.3** | **27.5** | **57.2** |

In words: for 38% of the English questions the very first suggestion is a correct statute (old 14.5%), and for 68% a correct statute is among the first five (old 40%). On Gujarati questions (path B) 27.5% and 57.2%. The new first stage alone (before the re-ranker) gives 24.4 / 51.2 on R and 15.9 / 43.3 on B, so the re-ranker blend adds about 13 points to Hit@1. Family and non-family queries give nearly the same numbers.
**The 40 hand-written queries (new pipeline blend, n = 40, one question = 2.5 points):** path A 35.0 / 70.0, path B 20.0 / 45.0 (first stage alone: A 22.5 / 55.0, B 12.5 / 27.5). Hit@k does not count how many correct statutes a question has, so it sits beside nDCG@10 and recall, not instead of them. The plain embedding models are not in this table.

## Popularity prior on the CF pipeline (2026-12-01)
Full tables: `results/popularity_prior.md` (generated by `scripts/popularity_prior_study.py`; plan in `decisions.md`, 2026-12-01, "PP"). A bonus for statutes that are frequent in the train labels is added to the blended score of the CF pipeline: prior = log(1 + number of the 6,465 train queries that list the statute), z-scored over the 50 candidates, weight lambda = 0.4 chosen on dev (w = 0.5 fixed). Only the 50 candidates are re-ordered (recall unchanged). Nothing from dev or test is used for the prior. Test: paired randomisation test, Holm within each family.

| nDCG@10, all 836 test queries | R | A | B |
|---|---|---|---|
| CF pipeline (C2 + re-ranker) | 0.4893 | 0.4863 | 0.4495 |
| **+ popularity prior** | **0.5322** | **0.5257** | **0.4911** |
| change | +0.0429 (+8.8%) | +0.0394 (+8.1%) | +0.0416 (+9.2%) |

All three Holm 3e-05; PP2 (family 323 / non-family 513): 6 of 6 significant (family +14% to +16%, non-family +4% to +5.5%; no group loses). **Pass rule ("the prior helps" = positive and Holm < 0.05 on B): YES.** Hit@1 / Hit@5 on B (all 836): 35.6 / 65.4 -> 38.5 / 70.5; on R: 38.6 / 69.9 -> 43.5 / 74.5. The hand-written 40 (descriptive, n = 40): A 0.4713 -> 0.5349, B 0.2883 -> 0.4124.
**The important number:** ranking the same 50 candidates by the prior alone, with no look at the question, already gives nDCG@10 0.4190 (R), 0.4246 (A), 0.4085 (B) on all 836, and on the family queries 0.4873 on R, which is above the CF pipeline's own 0.4765. So a large part of the benchmark score is the label distribution: a few statutes (S258 703 times, S267 635, S263 598, S28 581, S153 562 in the train labels) are cited by many questions, and 98% of the test questions' correct statutes occur in the training pairs. The finder and the re-ranker add the question-specific part on top.
**Expectations written before the run:** gain +0.5% to +3%: did NOT hold (+8% to +9%); dev lambda 0.1 to 0.3: did NOT hold (0.4; the dev curve is flat from 0.3 to 0.6); non-family gains less than family: held. **How to report it:** as a separate, optional add-on (the headline stays the CF pipeline without it), always with the label-overlap caveat; the prior would not carry over to another set of laws or to users whose problems are distributed differently. Other caveats: w not re-tuned; one re-ranker, one seed; the hand-written 40 are test queries and only n = 40.

## 2x2 attribution: finder (embedding) against sorter (re-ranker) (2026-12-01)
Full tables: `results/attribution.md` (generated by `scripts/attribution_study.py`; plan in `decisions.md`, 2026-11-29). Finder F0 = untuned gte, F1 = D-EN-ALL (3 seeds); sorter S0 = untrained bge-reranker-v2-m3, S1 = our fine-tuned re-ranker (epoch 2); whole statute, top 50, all 836 test queries; each cell's blend weight chosen on dev.

| nDCG@10 (test, all 836) | w | R | A | B | R@50 (R) |
|---|---|---|---|---|---|
| F0S0 untuned finder + untrained sorter | 0.5 | 0.2266 | 0.2288 | 0.1979 | 0.533 |
| F0S1 untuned finder + trained sorter | 0.7 | 0.3784 | 0.3712 | 0.3323 | 0.533 |
| F1S0 trained finder + untrained sorter | 0.0 | 0.3467 | 0.3462 | 0.2752 | 0.810 |
| **F1S1 both trained (the new pipeline)** | 0.5 | **0.4649** | **0.4596** | **0.3789** | 0.810 |

**Where the gain comes from (R: total +0.2383):** training the finder +0.1201, training the sorter +0.1518, interaction -0.0336. On A the steps are +0.1175 and +0.1424, on B +0.0773 and +0.1344 (total +0.1810). All 12 single-step contrasts (AT1), the 3 totals (AT2) and the 3 interactions (AT3) are significant after Holm (the weakest: finder step on B with a trained sorter, +14.0%, Holm 0.00023; interaction on A and B Holm 0.0122). **Pass rules: "training the finder helps" YES; "training the sorter helps" YES.**
In words: both trainings matter, and **training the re-ranker gave the larger single step**, most clearly on Gujarati (B: +0.134 against +0.077). They overlap a little (negative interaction): once one is trained, the other adds less than it would alone. The untrained re-ranker adds only +0.028 on the untuned finder (on F1 the dev rule gives it no weight at all, w = 0). The finder's other role is recall: R@50 is 0.533 for untuned gte against 0.810 for D-EN-ALL, which caps what any sorter can reach.
**Expectations written before the run:** the finder gives the larger share: **did not hold**; all 12 changes positive: held; negative interaction on R: held; untrained sorter about +0.02: +0.028. **Caveats.** One seed and one epoch choice for the sorter; F1 is a 3-seed ensemble and F0 a single model (about 0.008 advantage on R); the finder and sorter effects are not independent (a weak finder caps the sorter); the numbers are for this recipe and this order of stages; gte was chosen on test scores; 98% label overlap.

## Pipeline with the combined first stage: C2 + the fine-tuned re-ranker (2026-11-30)
Full tables: `results/cf_pipeline.md` (generated by `scripts/cf_pipeline_study.py`; plan in `decisions.md`, 2026-11-30, "CP"). The top-50 candidates of the three-model combination C2 (D-EN-ALL + D-MIX-ALL + D-GU-ALL, equal weights) were scored with the same fine-tuned re-ranker (epoch 2) on Colab and blended (per query z-score, w chosen on dev: 0.5 for both pipelines). Test: paired randomisation test, Holm within each family. Nothing was trained.

| nDCG@10, all 836 test queries | R | A | B |
|---|---|---|---|
| new pipeline (D-EN-ALL + re-ranker) | 0.4649 | 0.4596 | 0.3789 |
| **CF pipeline (C2 + re-ranker)** | **0.4893** | **0.4863** | **0.4495** |
| change | +0.0245 (+5.3%) | +0.0267 (+5.8%) | +0.0706 (+18.6%) |

All three Holm 3e-05 (CP1); CP2 (family 323 / non-family 513): 6 of 6 significant (family B +22.3%, non-family B +16.6%, non-family R and A +3.4%). **Pass rule ("the combined first stage improves the pipeline" = positive and Holm < 0.05 on B): YES.**

| Hit@1 / Hit@5 (%), all 836 | R | A | B |
|---|---|---|---|
| new pipeline | 37.9 / 67.7 | 36.0 / 66.3 | 27.5 / 57.2 |
| CF pipeline | 38.6 / 69.9 | 38.9 / 70.5 | 35.6 / 65.4 |

In words: for Gujarati questions (path B) the first suggestion is a correct statute for 35.6% (before 27.5%), and a correct one is in the first five for 65.4% (before 57.2%). The language gap (R minus B, share of R) after the blend fell from 18.5% to 8.1%. R@50 on B rose from 0.751 to 0.807, so the candidate list also holds more right answers. **The 40 hand-written Gujarati queries (descriptive, n = 40):** path A 0.4264 -> 0.4713, path B 0.2589 -> 0.2883 (Hit@1 on B 20.0 -> 22.5, Hit@5 45.0 -> 57.5); the hand-written gain on B is small and uncertain at n = 40.
**Expectations written before the run:** B improves clearly: held; R and A +3% to +6%: held (+5.3%, +5.8%); dev weight near 0.5: held. **Caveats.** C2 mixes three models and most of its first-stage gain comes from D-MIX-ALL, so this run cannot say whether the average adds anything over D-MIX-ALL alone inside the pipeline; one re-ranker (English-trained, one seed); K = 50 caps recall; gte chosen on test scores; 98% label overlap train/test; Gujarati train and test come from one translator (the hand-written 40 are the only check on real Gujarati); dev numbers slightly optimistic.

## Whole pipeline before and after fine-tuning (paired test, 2026-11-29)
Full tables: `results/pipeline_compare.md` (generated by `scripts/pipeline_compare.py`; plan in `decisions.md`, 2026-11-29). Old pipeline = untrained gte (128-token pieces with title) + untrained re-ranker blend (w = 0.4 chosen on dev); new pipeline = D-EN-ALL ensemble + fine-tuned re-ranker blend (w = 0.5 chosen on dev); each weight was chosen on its own dev curve by the same rule.

| All 836 test queries (nDCG@10) | R | A | B |
|---|---|---|---|
| old pipeline | 0.2409 | 0.2417 | 0.2030 |
| new pipeline | 0.4649 | 0.4596 | 0.3789 |
| change | +0.2240 (+93.0%) | +0.2179 (+90.2%) | +0.1760 (+86.7%) |

All three Holm 3e-05, pass rule "the new pipeline is better" = YES. Family queries (323): +45% to +54%; non-family (513): +122% to +126%; 6 of 6 Holm 6e-05. The relative gap R to B is 15.8% (old blend) and 18.5% (new blend). **What this does not say:** which part caused the gain (finder, sorter, setup: 128-token pieces with 100 candidates against whole statute with 50). That needs a 2x2 attribution (untrained or trained finder, untrained or trained sorter), a separate plan. Caveats: the new first stage is a 3-seed ensemble; gte was chosen on test scores; train and test share 98% of their statutes.
