# Results

Test split, full 567-statute pool, binary relevance, top 100 per query. Metrics computed with ir_measures
(see [glossary.md](glossary.md)). "All" = 836 test queries, "Family" = the 323 in
`data/processed/family_test_ids.txt`.

Add one row per method. Record the query language, and use the run file name from
`runs/`. Tune settings on **dev** and only report test numbers for final settings.

| Date | Method (run file) | Query lang | All nDCG@10 | All R@10 | All R@100 | All MAP | Family nDCG@10 | Family R@10 | Family R@100 | Family MAP | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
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

Extra BM25 numbers (printed during checking, not saved): at least one correct statute in the top 10 (Success@10) for 31% of all queries, 46% of family queries and 21% of non-family queries. Correct statute at rank 1 (Success@1): 9% all, 15% family.

## Notes for the report
- For the language-gap question, put English and Gujarati rows of the same method next
  to each other. The gap is the difference.
- Always report the clean and leaky subsets too (`leaky_test_ids.txt`, 8% of test). The leak may
  matter more for Gujarati queries, because numbers survive translation even when words don't.
