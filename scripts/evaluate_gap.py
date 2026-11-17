"""Language-gap evaluation for BM25: original English vs Gujarati -> English back-translation.

Runs compared (all BM25, same settings, all in runs/):
  R1u  bm25_en_v2_test.txt              English, unmasked queries (the existing baseline)
  R1   bm25_en_masked_test.txt          English, masked queries
  R1s  bm25_en_masked_spacefix_test.txt English, masked queries + spacing fix
  A1   bm25_gu2en_1B_test.txt           English -> Gujarati -> English, IndicTrans2 1B
  A2   bm25_gu2en_200M_test.txt         same, IndicTrans2 200M (distilled)

Metrics (ir_measures): R@5, R@10, R@20, nDCG@10, MAP, MRR@10, on 4 subsets: all, family,
all_clean, family_clean (clean = query does not mention one of its own gold section numbers).
Then, on family and family_clean: the gap between English and back-translated runs, with a paired
test over queries on nDCG@10.

Reads data/processed/{qrels_test.txt,family_test_ids.txt,leaky_test_ids.txt}, runs/*.txt.
Writes results/language_gap_bm25.md.

Dense report (--report dense): the same metrics, subsets and tests for the dense runs (multilingual-e5-base
and the Indic SBERT model, English / back-translated / Gujarati queries) next to their BM25 counterparts,
plus the truncation counts from runs/dense_*_truncation.json. Writes results/dense_runs.md. In this report
the BM25 run on the 200M back-translation is called A1-200M (A2 is the dense run on the 1B back-translation).

Main-models report (--report main): the same for bge-m3 (suffix -m3, 8,192 tokens) and multilingual-e5-large
(suffix -e5L, 512 tokens) on English / back-translated / Gujarati queries, next to the e5-base rows (R2, A2, B1)
and the BM25 English run; gte-multilingual-base rows (suffix -gte, 8,192 tokens) are included. Writes results/dense_main_models.md.

Translated-statutes report (--report gustat): strategy E, Gujarati queries against the Gujarati statutes
(`statute_texts_gu.jsonl`), for e5-base (E), bge-m3 (E-m3), e5-large (E-e5L) and gte-multilingual-base (E-gte),
next to the same queries against the English statutes (B1, B1-m3, B1-e5L, B1-gte) and the English reference runs.
Writes results/dense_gu_statutes.md.

Fusion report (--report fusion): the runs made by scripts/fuse.py (Reciprocal Rank Fusion of B and E, F, F-e5L,
F-m3, F-gte, and the cross-model F-m3gte) against the two runs each one merges. Writes results/dense_fusion.md.

Usage: python scripts/evaluate_gap.py                  # BM25 report
       python scripts/evaluate_gap.py --report dense   # dense report (e5-base, Indic SBERT)
       python scripts/evaluate_gap.py --report main    # bge-m3 and e5-large
       python scripts/evaluate_gap.py --report gustat  # Gujarati queries vs Gujarati statutes
       python scripts/evaluate_gap.py --report fusion  # fusion of B and E (run scripts/fuse.py first)
"""
import argparse
import json
import numpy as np
import ir_measures
from ir_measures import AP, RR, R, nDCG
from pathlib import Path
from scipy import stats

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

ap = argparse.ArgumentParser()
ap.add_argument("--report", choices=["bm25", "dense", "main", "gustat", "fusion"], default="bm25")
REPORT = ap.parse_args().report
OUT = ROOT / "results" / {"bm25": "language_gap_bm25.md", "dense": "dense_runs.md", "main": "dense_main_models.md",
                          "gustat": "dense_gu_statutes.md", "fusion": "dense_fusion.md"}[REPORT]

RUNS_BM25 = {  # label -> (run file, description)
    "R1u": ("bm25_en_v2_test.txt", "English, unmasked"),
    "R1": ("bm25_en_masked_test.txt", "English, masked"),
    "R1s": ("bm25_en_masked_spacefix_test.txt", "English, masked + spacing fix"),
    "A1": ("bm25_gu2en_1B_test.txt", "En→Gu→En, 1B"),
    "A2": ("bm25_gu2en_200M_test.txt", "En→Gu→En, 200M"),
}
RUNS_DENSE = {  # BM25 rows first (reference), then dense
    "R1u": ("bm25_en_v2_test.txt", "BM25, English, unmasked"),
    "R1s": ("bm25_en_masked_spacefix_test.txt", "BM25, English, masked + spacing fix"),
    "A1": ("bm25_gu2en_1B_test.txt", "BM25, En→Gu→En 1B"),
    "A1-200M": ("bm25_gu2en_200M_test.txt", "BM25, En→Gu→En 200M"),
    "R2": ("dense_e5base_en_masked_spacefix_test.txt", "e5-base, English, masked + spacing fix"),
    "A2": ("dense_e5base_gu2en_1B_test.txt", "e5-base, En→Gu→En 1B"),
    "A2-200M": ("dense_e5base_gu2en_200M_test.txt", "e5-base, En→Gu→En 200M"),
    "B1": ("dense_e5base_gu_test.txt", "e5-base, Gujarati queries"),
    "R2-indic": ("dense_indic_en_masked_spacefix_test.txt", "Indic SBERT, English, masked + spacing fix"),
    "B1-indic": ("dense_indic_gu_test.txt", "Indic SBERT, Gujarati queries"),
}
RUNS_MAIN = {  # BM25 and e5-base rows first (reference), then bge-m3, then e5-large
    "R1u": RUNS_DENSE["R1u"],  # also needed by the sanity check below
    "R1s": RUNS_DENSE["R1s"],
    "R2": RUNS_DENSE["R2"],
    "A2": RUNS_DENSE["A2"],
    "B1": RUNS_DENSE["B1"],
    "R2-m3": ("dense_bgem3_en_masked_spacefix_test.txt", "bge-m3, English, masked + spacing fix"),
    "A2-m3": ("dense_bgem3_gu2en_1B_test.txt", "bge-m3, En→Gu→En 1B"),
    "B1-m3": ("dense_bgem3_gu_test.txt", "bge-m3, Gujarati queries"),
    "R2-e5L": ("dense_e5large_en_masked_spacefix_test.txt", "e5-large, English, masked + spacing fix"),
    "A2-e5L": ("dense_e5large_gu2en_1B_test.txt", "e5-large, En→Gu→En 1B"),
    "B1-e5L": ("dense_e5large_gu_test.txt", "e5-large, Gujarati queries"),
    "R2-gte": ("dense_gte_en_masked_spacefix_test.txt", "gte-multilingual-base, English, masked + spacing fix"),
    "A2-gte": ("dense_gte_gu2en_1B_test.txt", "gte-multilingual-base, En→Gu→En 1B"),
    "B1-gte": ("dense_gte_gu_test.txt", "gte-multilingual-base, Gujarati queries"),
}
RUNS_GUSTAT = {  # English reference, Gujarati vs English statutes (B1), Gujarati vs Gujarati statutes (E)
    "R1u": RUNS_DENSE["R1u"],  # also needed by the sanity check below
    "R1s": RUNS_DENSE["R1s"],
    "R2": RUNS_MAIN["R2"],
    "B1": RUNS_MAIN["B1"],
    "E": ("dense_e5base_gu_gustat_test.txt", "e5-base, Gujarati queries, Gujarati statutes"),
    "R2-e5L": RUNS_MAIN["R2-e5L"],
    "B1-e5L": RUNS_MAIN["B1-e5L"],
    "E-e5L": ("dense_e5large_gu_gustat_test.txt", "e5-large, Gujarati queries, Gujarati statutes"),
    "R2-m3": RUNS_MAIN["R2-m3"],
    "B1-m3": RUNS_MAIN["B1-m3"],
    "E-m3": ("dense_bgem3_gu_gustat_test.txt", "bge-m3, Gujarati queries, Gujarati statutes"),
    "R2-gte": RUNS_MAIN["R2-gte"],
    "B1-gte": ("dense_gte_gu_test.txt", "gte-multilingual-base, Gujarati queries, English statutes"),
    "E-gte": ("dense_gte_gu_gustat_test.txt", "gte-multilingual-base, Gujarati queries, Gujarati statutes"),
}
RUNS_FUSION = {  # per model: English reference, B, E, then F = RRF of B and E; then the cross-model fusion
    "R1u": RUNS_DENSE["R1u"],  # also needed by the sanity check below
    "R2": RUNS_GUSTAT["R2"], "B1": RUNS_GUSTAT["B1"], "E": RUNS_GUSTAT["E"],
    "F": ("fuse_e5base_gu_B_E_test.txt", "e5-base, RRF of B1 and E"),
    "R2-e5L": RUNS_GUSTAT["R2-e5L"], "B1-e5L": RUNS_GUSTAT["B1-e5L"], "E-e5L": RUNS_GUSTAT["E-e5L"],
    "F-e5L": ("fuse_e5large_gu_B_E_test.txt", "e5-large, RRF of B1-e5L and E-e5L"),
    "R2-m3": RUNS_GUSTAT["R2-m3"], "B1-m3": RUNS_GUSTAT["B1-m3"], "E-m3": RUNS_GUSTAT["E-m3"],
    "F-m3": ("fuse_bgem3_gu_B_E_test.txt", "bge-m3, RRF of B1-m3 and E-m3"),
    "B1-gte": RUNS_GUSTAT["B1-gte"], "E-gte": RUNS_GUSTAT["E-gte"],
    "F-gte": ("fuse_gte_gu_B_E_test.txt", "gte, RRF of B1-gte and E-gte"),
    "F-m3gte": ("fuse_gu_Em3_Bgte_test.txt", "cross-model: RRF of E-m3 and B1-gte"),
    "F-Bm3gte": ("fuse_gu_Bm3_Bgte_test.txt", "control: RRF of B1-m3 and B1-gte (two models, both B)"),
    "F-Em3gte": ("fuse_gu_Em3_Egte_test.txt", "control: RRF of E-m3 and E-gte (two models, both E)"),
}
RUNS = {"bm25": RUNS_BM25, "dense": RUNS_DENSE, "main": RUNS_MAIN, "gustat": RUNS_GUSTAT,
        "fusion": RUNS_FUSION}[REPORT]
MEASURES = [R @ 5, R @ 10, R @ 20, nDCG @ 10, AP, RR @ 10]
NAMES = ["R@5", "R@10", "R@20", "nDCG@10", "MAP", "MRR@10"]
PAIRS_BM25 = [("R1s", "A1"), ("R1", "A1"), ("R1s", "A2"), ("R1", "A2"), ("A1", "A2")]  # (reference, other)
PAIRS_DENSE = [  # (first, second); gap = first - second
    ("R2", "A2"),            # language gap, strategy A (translate back, then search), dense
    ("R2", "A2-200M"),       # same with the 200M translator
    ("R2", "B1"),            # language gap, strategy B (search in Gujarati directly)
    ("A2", "B1"),            # which strategy is better
    ("A2", "A2-200M"),       # 1B vs 200M translator, dense
    ("R2-indic", "B1-indic"),  # language gap, Indic model
    ("B1", "B1-indic"),      # e5 vs Indic model on Gujarati
    ("R2", "R2-indic"),      # e5 vs Indic model on English (extra: "weak at the task?")
    ("R1s", "R2"),           # BM25 vs dense, English
    ("A1", "A2"),            # BM25 vs dense, strategy A (1B)
    ("A1-200M", "A2-200M"),  # BM25 vs dense, strategy A (200M)
]
PAIRS_MAIN = [  # (first, second); gap = first - second
    ("R2-m3", "A2-m3"),      # language gap, strategy A, bge-m3
    ("R2-m3", "B1-m3"),      # language gap, strategy B, bge-m3
    ("A2-m3", "B1-m3"),      # which strategy is better, bge-m3
    ("R2-e5L", "A2-e5L"),    # language gap, strategy A, e5-large
    ("R2-e5L", "B1-e5L"),    # language gap, strategy B, e5-large
    ("A2-e5L", "B1-e5L"),    # which strategy is better, e5-large
    ("R2", "R2-m3"),         # e5-base vs bge-m3, English
    ("R2", "R2-e5L"),        # e5-base vs e5-large, English
    ("R2-m3", "R2-e5L"),     # bge-m3 vs e5-large, English
    ("B1", "B1-m3"),         # e5-base vs bge-m3, Gujarati queries
    ("B1", "B1-e5L"),        # e5-base vs e5-large, Gujarati queries
    ("B1-m3", "B1-e5L"),     # bge-m3 vs e5-large, Gujarati queries
    ("R1s", "R2-m3"),        # BM25 vs bge-m3, English
    ("R1s", "R2-e5L"),       # BM25 vs e5-large, English
    ("R2-gte", "A2-gte"),    # language gap, strategy A, gte
    ("R2-gte", "B1-gte"),    # language gap, strategy B, gte
    ("A2-gte", "B1-gte"),    # which strategy is better, gte
    ("R2", "R2-gte"),        # e5-base vs gte, English
    ("R2-m3", "R2-gte"),     # bge-m3 vs gte, English
    ("R2-e5L", "R2-gte"),    # e5-large vs gte, English
    ("A2-m3", "A2-gte"),     # bge-m3 vs gte, back-translated queries
    ("A2-e5L", "A2-gte"),    # e5-large vs gte, back-translated queries
    ("R1s", "R2-gte"),       # BM25 vs gte, English
]
PAIRS_GUSTAT = [  # (first, second); gap = first - second
    ("B1", "E"),             # does translating the statutes help? e5-base
    ("B1-e5L", "E-e5L"),     # e5-large
    ("B1-m3", "E-m3"),       # bge-m3
    ("B1-gte", "E-gte"),     # gte-multilingual-base
    ("R2", "E"),             # language gap left after translating the statutes, e5-base
    ("R2-e5L", "E-e5L"),     # e5-large
    ("R2-m3", "E-m3"),       # bge-m3
    ("R2-gte", "E-gte"),     # gte
    ("E-m3", "E-e5L"),       # which model is best with Gujarati statutes
    ("E-m3", "E-gte"),
    ("E-gte", "E-e5L"),
    ("B1-gte", "B1-m3"),     # gte vs bge-m3 on Gujarati queries, English statutes
    ("B1-gte", "B1-e5L"),
    ("B1-gte", "B1"),
]
PAIRS_FUSION = [  # (first, second); gap = first - second, so a negative gap means the fusion (second) is better
    ("B1", "F"), ("E", "F"),                    # e5-base: fusion vs each input
    ("B1-e5L", "F-e5L"), ("E-e5L", "F-e5L"),    # e5-large
    ("B1-m3", "F-m3"), ("E-m3", "F-m3"),        # bge-m3
    ("B1-gte", "F-gte"), ("E-gte", "F-gte"),    # gte
    ("E-m3", "F-m3gte"), ("B1-gte", "F-m3gte"),  # cross-model fusion vs its inputs
    ("R2", "F"), ("R2-e5L", "F-e5L"), ("R2-m3", "F-m3"),  # fusion vs English queries (is the gap closed?)
    ("F-m3", "F-m3gte"),                        # same-model vs cross-model fusion
    # controls: is the cross-model gain from mixing models, or from mixing B and E?
    ("B1-m3", "F-Bm3gte"), ("B1-gte", "F-Bm3gte"),
    ("E-m3", "F-Em3gte"), ("E-gte", "F-Em3gte"),
    ("F-Bm3gte", "F-m3gte"), ("F-Em3gte", "F-m3gte"),
]
PAIRS = {"bm25": PAIRS_BM25, "dense": PAIRS_DENSE, "main": PAIRS_MAIN, "gustat": PAIRS_GUSTAT,
         "fusion": PAIRS_FUSION}[REPORT]
N_PERM = 100_000
SEED = 0

qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
all_ids = sorted({r.query_id for r in qrels})
family = set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split())
leaky = set((PROCESSED / "leaky_test_ids.txt").read_text(encoding="utf-8").split())
SUBSETS = {
    "all": [q for q in all_ids],
    "family": [q for q in all_ids if q in family],
    "all_clean": [q for q in all_ids if q not in leaky],
    "family_clean": [q for q in all_ids if q in family and q not in leaky],
}
print({k: len(v) for k, v in SUBSETS.items()})
assert len(all_ids) == 836 and len(SUBSETS["family"]) == 323

# per_query[label][measure name][query id]; a query with no results scores 0
per_query = {}
for label, (fname, _) in RUNS.items():
    run = list(ir_measures.read_trec_run(str(ROOT / "runs" / fname)))
    run_ids = {r.query_id for r in run}
    assert run_ids == set(all_ids), f"{fname}: query IDs differ from qrels"
    scores = {n: dict.fromkeys(all_ids, 0.0) for n in NAMES}
    for m in ir_measures.iter_calc(MEASURES, qrels, run):
        scores[NAMES[MEASURES.index(m.measure)]][m.query_id] = m.value
    per_query[label] = scores


def mean(label, name, ids):
    return float(np.mean([per_query[label][name][q] for q in ids]))


# Sanity check: R1u is the existing v2 baseline, so it must match results/bm25_en_test.tsv.
saved = {}
for line in (ROOT / "results" / "bm25_en_test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
    run, subset, n, ndcg, r10, r100, map_ = line.split("\t")
    saved[(run, subset)] = (float(ndcg), float(r10), float(map_))
for subset in SUBSETS:
    ours = (mean("R1u", "nDCG@10", SUBSETS[subset]), mean("R1u", "R@10", SUBSETS[subset]),
            mean("R1u", "MAP", SUBSETS[subset]))
    assert all(round(a, 4) == b for a, b in zip(ours, saved[("bm25_en_v2", subset)])), \
        f"R1u does not reproduce results/bm25_en_test.tsv for {subset}"
print("check: R1u reproduces results/bm25_en_test.tsv (nDCG@10, R@10, MAP on all 4 subsets)")


def fmt_rand_p(p):
    """The randomisation p-value can't go below 1/(N_PERM+1); show that floor as '<'."""
    floor = 1 / (N_PERM + 1)
    return f"<{floor:.0e}" if p <= floor * 1.0001 else f"{p:.4g}"


def sign_flip_p(diff):
    """Two-sided paired randomisation test: randomly flip the sign of each query's difference."""
    rng = np.random.default_rng(SEED)
    observed = abs(diff.mean())
    hits = 0
    for _ in range(N_PERM // 10_000):
        signs = rng.choice([-1.0, 1.0], size=(10_000, len(diff)))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum())
    return (hits + 1) / (N_PERM + 1)


if REPORT == "bm25":
    title = "# Language gap, BM25 (test split)"
    method = ("Same BM25 (Pyserini defaults k1=0.9, b=0.4, Porter stemming, stopwords) and same statute index "
              "for every run.")
elif REPORT == "main":
    title = "# bge-m3, e5-large and the language gap (test split)"
    method = ("Dense runs: `BAAI/bge-m3` (no prefixes, 8,192-token limit) and `intfloat/multilingual-e5-large` "
              "(prefixes `query: ` / `passage: `, 512-token limit), next to the `multilingual-e5-base` rows (R2, A2, B1; "
              "512 tokens) and the BM25 English run. Cosine similarity over the same 567 English statutes, top 100, fp16. "
              "**No chunking**: a text longer than the model's limit is cut by the model (counts below), so these English "
              "numbers differ a little from the chunked 2026-10-14 runs.")
elif REPORT == "fusion":
    title = "# Fusing Gujarati-vs-English-statutes (B) and Gujarati-vs-Gujarati-statutes (E) searches (test split)"
    method = ("**F** = Reciprocal Rank Fusion of two runs (`scripts/fuse.py`): each statute scores the sum of "
              "`1 / (60 + rank)` over the two lists, then the lists are re-sorted (top 100). Only ranks are used; the "
              "constant 60 is the usual default and was **not tuned**. B, E, R2 are the runs of the previous report "
              "(`results/dense_gu_statutes.md`). F-m3gte mixes models: E from bge-m3 and B from gte. "
              "In the comparison table the gap is first − second, so a **negative** gap means the fused run (second) is better.")
elif REPORT == "gustat":
    title = "# Gujarati queries against the Gujarati statutes (test split)"
    method = ("Dense runs on the Gujarati queries (`queries_test_gu.tsv`, machine-translated from English). **B1** = "
              "the English statutes, **E** = the 567 statutes machine-translated to Gujarati (`statute_texts_gu.jsonl`, "
              "IndicTrans2 1B); nothing else changes between the two. Models: `multilingual-e5-base` / "
              "`multilingual-e5-large` (512 tokens, `query: ` / `passage: `), `BAAI/bge-m3` and "
              "`Alibaba-NLP/gte-multilingual-base` (8,192 tokens, no prefixes). Cosine similarity, top 100, fp16, "
              "**no chunking**: a text longer than the limit is cut by the model (counts below). gte's English "
              "reference run (R2-gte) is the one from `results/dense_main_models.md`. The queries and the statutes were translated by the "
              "same model, so a gain from E may partly come from matching translation style.")
else:
    title = "# Dense retrieval and the language gap (test split)"
    method = ("Dense runs: `intfloat/multilingual-e5-base` (prefixes `query: ` / `passage: `) and "
              "`l3cube-pune/indic-sentence-similarity-sbert` (no prefixes), cosine similarity over the same 567 English "
              "statutes, top 100, fp16. **No chunking**: a query or statute longer than the model's 512-token limit is cut "
              "by the model (counts below). BM25 rows are the existing runs (Pyserini defaults) at the same depth.")
lines = [title, "",
         "Generated by `scripts/evaluate_gap.py` from the run files in `runs/`. Do not edit by hand.", "",
         method,
         "Metrics via ir_measures. R@k = share of a query's relevant statutes found in the top k (averaged over queries); "
         "nDCG@10 = ranking quality in the top 10; MAP = mean average precision; MRR@10 = mean of 1/rank of the first relevant statute (0 if not in the top 10). "
         "\"clean\" = queries that do not mention one of their own gold section numbers.", "",
         "| Label | Run file | Setup |", "|---|---|---|"]
for label, (fname, desc) in RUNS.items():
    lines.append(f"| {label} | `runs/{fname}` | {desc} |")

for subset, ids in SUBSETS.items():
    lines += ["", f"## {subset} ({len(ids)} queries)", "", "| Run | " + " | ".join(NAMES) + " |",
              "|---|" + "---|" * len(NAMES)]
    for label in RUNS:
        lines.append(f"| {label} | " + " | ".join(f"{mean(label, n, ids):.4f}" for n in NAMES) + " |")

if REPORT == "bm25":
    gap_title = "## Gap: English vs back-translated, with paired tests"
    gap_sign = "Gap = reference − other (positive = the other run is worse). Relative gap = gap / reference."
else:
    gap_title = "## Comparisons, with paired tests"
    gap_sign = ("Gap = first − second, so positive = the second run is worse and negative = the second run is better "
                "(e.g. in `R1s` vs `R2`, a negative gap means dense beats BM25). Relative gap = gap / first.")
lines += ["", gap_title, "",
          gap_sign + " "
          f"Paired tests over queries on per-query nDCG@10: **t** = paired t-test (scipy `ttest_rel`); "
          f"**rand** = paired randomisation test (sign flips, {N_PERM:,} permutations, seed {SEED}), two-sided. "
          "nDCG@10 per query is very skewed (many zeros), so trust **rand** more; they should agree. "
          "**Holm** = the rand p-value after Holm's correction for running many tests: it is adjusted over all "
          f"{len(PAIRS) * 3} comparisons in this report (3 subsets × {len(PAIRS)} pairs), so compare it with 0.05 "
          "(adjusted p below 0.05 = still significant after correction; `scripts/holm.py`).", ""]
# p-values first, so the Holm correction can see all of them
rand_p = {}
for subset in ("family", "family_clean", "all"):
    ids = SUBSETS[subset]
    for ref, other in PAIRS:
        rand_p[(subset, ref, other)] = sign_flip_p(
            np.array([per_query[ref]["nDCG@10"][q] - per_query[other]["nDCG@10"][q] for q in ids]))
holm_p = dict(zip(rand_p, holm_adjust(list(rand_p.values()))))
for subset in ("family", "family_clean", "all"):
    ids = SUBSETS[subset]
    lines += [f"### {subset} ({len(ids)} queries)", "",
              "| Reference | Other | nDCG@10 ref | nDCG@10 other | gap (rel.) | R@10 ref | R@10 other | gap (rel.) | p (t) | p (rand) | p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ref, other in PAIRS:
        cells = []
        for name in ("nDCG@10", "R@10"):
            a, b = mean(ref, name, ids), mean(other, name, ids)
            cells += [f"{a:.4f}", f"{b:.4f}", f"{a - b:+.4f} ({(a - b) / a:+.1%})"]
        p_t = stats.ttest_rel([per_query[ref]["nDCG@10"][q] for q in ids],
                              [per_query[other]["nDCG@10"][q] for q in ids]).pvalue
        lines.append(f"| {ref} | {other} | " + " | ".join(cells) + f" | {p_t:.4g} | {fmt_rand_p(rand_p[(subset, ref, other)])} | "
                     f"{holm_p[(subset, ref, other)]:.4g} |")
    lines.append("")

if REPORT in ("dense", "main", "gustat"):
    lines += ["## Truncation (from `runs/dense_*_truncation.json`)", "",
              "Counts use the model's own tokenizer on the text actually encoded (prefix and spacing fix included). "
              "Everything past the limit is ignored by the model.", "",
              "| Run | Model | Max length | Queries over limit | Longest query (tokens) | Statutes over limit | Longest statute (tokens) |",
              "|---|---|---|---|---|---|---|"]
    for label, (fname, _) in RUNS.items():
        if not fname.startswith("dense_"):
            continue
        t = json.loads((ROOT / "runs" / fname.replace("_test.txt", "_truncation.json")).read_text(encoding="utf-8"))
        assert t["queries"] == 836 and t["depth"] == 100
        lines.append(f"| {label} | {t['model'].split('/')[-1]} | {t['max_seq_length']} | "
                     f"{t['queries_over_limit']} / {t['queries']} | {t['longest_query_tokens']} | "
                     f"{t['statutes_over_limit']} / {t['statutes']} | {t['longest_statute_tokens']} |")
    lines.append("")

# The same masked-vs-unmasked and spacing comparisons, tested the same way (all queries).
if REPORT == "bm25":
    lines += ["## Smaller comparisons on English (all 836 queries)", "",
              "| Reference | Other | nDCG@10 ref | nDCG@10 other | p (t) | p (rand) | queries whose top 10 differs |",
              "|---|---|---|---|---|---|---|"]
    tops = {}
    for label in ("R1u", "R1", "R1s"):
        run = {}
        for r in ir_measures.read_trec_run(str(ROOT / "runs" / RUNS[label][0])):  # file order = rank order
            run.setdefault(r.query_id, []).append(r.doc_id)
        tops[label] = {q: v[:10] for q, v in run.items()}
    for ref, other in (("R1u", "R1"), ("R1", "R1s")):
        ids = SUBSETS["all"]
        a_vals = [per_query[ref]["nDCG@10"][q] for q in ids]
        b_vals = [per_query[other]["nDCG@10"][q] for q in ids]
        diff = np.array(a_vals) - np.array(b_vals)
        p_t = stats.ttest_rel(a_vals, b_vals).pvalue if np.any(diff) else float("nan")
        p_r = sign_flip_p(diff) if np.any(diff) else float("nan")
        n_diff = sum(tops[ref][q] != tops[other][q] for q in ids)
        lines.append(f"| {ref} | {other} | {np.mean(a_vals):.4f} | {np.mean(b_vals):.4f} | {p_t:.4g} | {p_r:.4g} | {n_diff} |")

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\n{OUT.relative_to(ROOT)}: written")
