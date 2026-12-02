# Re-ranker input lengths (tokens)

Planned input: query + header (Act name + title) + statute text cut at 512 tokens (+ about 4 special tokens).
567 statutes. Query sets: test English (masked) 836, test Gujarati 836, test back-translated 836, dev English (masked) 826, dev Gujarati 826, dev back-translated 826.

## bge-reranker-v2-m3 (XLM-R)

| Queries | tokens (percentiles) | longer than 256 | 512 | 1024 |
|---|---|---|---|---|
| test English (masked) | 50%: 176 | 90%: 492 | 95%: 621 | 99%: 766 | max 1586 | 250 | 76 | 4 |
| test Gujarati | 50%: 227 | 90%: 623 | 95%: 790 | 99%: 973 | max 1929 | 358 | 123 | 7 |
| test back-translated | 50%: 176 | 90%: 485 | 95%: 608 | 99%: 765 | max 1519 | 247 | 70 | 3 |
| dev English (masked) | 50%: 167 | 90%: 474 | 95%: 643 | 99%: 749 | max 10019 | 245 | 73 | 4 |
| dev Gujarati | 50%: 219 | 90%: 609 | 95%: 810 | 99%: 998 | max 12218 | 356 | 125 | 7 |
| dev back-translated | 50%: 167 | 90%: 479 | 95%: 627 | 99%: 738 | max 9357 | 246 | 69 | 4 |

| Statutes | text tokens | text longer than the cut | header tokens |
|---|---|---|---|
| English | 50%: 258 | 90%: 1190 | 95%: 1655 | 99%: 4038 | max 40373 | 153 of 567 (27%) | 50%: 22 | 90%: 32 | 95%: 36 | 99%: 50 | max 76 |
| Gujarati | 50%: 299 | 90%: 1408 | 95%: 1992 | 99%: 4765 | max 47652 | 180 of 567 (32%) | 50%: 26 | 90%: 38 | 95%: 44 | 99%: 69 | max 104 |

Pairs (every query x every statute), total = query + header + min(text, 512) + 4:

| Strategy | query set x statutes | median pair | longer than 1024 | longer than 2048 |
|---|---|---|---|---|
| R | test English (masked) x English | 537 | 4.3% | 0.04% |
| A | test back-translated x English | 535 | 4.0% | 0.03% |
| B | test Gujarati x English | 593 | 8.3% | 0.22% |
| E | test Gujarati x Gujarati | 626 | 9.1% | 0.24% |

## jina-reranker-v3.5 (Qwen)

| Queries | tokens (percentiles) | longer than 256 | 512 | 1024 |
|---|---|---|---|---|
| test English (masked) | 50%: 168 | 90%: 474 | 95%: 596 | 99%: 751 | max 1478 | 239 | 67 | 4 |
| test Gujarati | 50%: 1082 | 90%: 3003 | 95%: 3828 | 99%: 4659 | max 9851 | 810 | 716 | 446 |
| test back-translated | 50%: 172 | 90%: 468 | 95%: 586 | 99%: 750 | max 1414 | 241 | 68 | 3 |
| dev English (masked) | 50%: 165 | 90%: 457 | 95%: 603 | 99%: 759 | max 9928 | 238 | 67 | 4 |
| dev Gujarati | 50%: 1043 | 90%: 2927 | 95%: 3888 | 99%: 4557 | max 52516 | 800 | 683 | 420 |
| dev back-translated | 50%: 165 | 90%: 460 | 95%: 602 | 99%: 711 | max 9158 | 237 | 63 | 4 |

| Statutes | text tokens | text longer than the cut | header tokens |
|---|---|---|---|
| English | 50%: 240 | 90%: 1122 | 95%: 1600 | 99%: 3908 | max 38450 | 146 of 567 (26%) | 50%: 25 | 90%: 33 | 95%: 37 | 99%: 51 | max 87 |
| Gujarati | 50%: 1331 | 90%: 6378 | 95%: 8871 | 99%: 21696 | max 213278 | 469 of 567 (83%) | 50%: 109 | 90%: 167 | 95%: 192 | 99%: 297 | max 468 |

Pairs (every query x every statute), total = query + header + min(text, 512) + 4:

| Strategy | query set x statutes | median pair | longer than 1024 | longer than 2048 |
|---|---|---|---|---|
| R | test English (masked) x English | 508 | 3.6% | 0.00% |
| A | test back-translated x English | 508 | 3.4% | 0.00% |
| B | test Gujarati x English | 1408 | 73.1% | 26.13% |
| E | test Gujarati x Gujarati | 1690 | 90.5% | 34.30% |

