"""All 16 fusions of a B run (or an A run) with an E run (4 models x 4 models), with nothing picked after the fact.

B = Gujarati queries against the English statutes, A = the same queries translated back to English (IndicTrans2 1B)
against the English statutes, E = Gujarati queries against the Gujarati statutes.
Models: e5-base, e5-large, bge-m3, gte-multilingual-base. Each (B or A model, E model) pair is fused with
Reciprocal Rank Fusion (scripts/fuse.py, k=60) in memory, so no run files are written (16 files would add
about 70 MB to git); only the tables are saved.

For every pair, per subset (family 323, all 836, family_clean 282):
  nDCG@10 and R@10 of the fusion, the gain over the better of its two inputs, and a paired randomisation test
  (sign flips of the per-query nDCG@10 difference, 100,000 permutations, seed 0, same test as evaluate_gap.py).
Each cell is also compared with the best English run (gte, runs/dense_gte_en_masked_spacefix_test.txt), the fixed
reference for "does the fusion reach what English queries give?".
For B the diagonal (same model for B and E) is also a check: it must reproduce runs/fuse_*_gu_B_E_test.txt.
(There are no saved A + E runs, so nothing to check for A.)

Reads runs/dense_*_gu_test.txt (B) or runs/dense_*_gu2en_1B_test.txt (A), runs/dense_*_gu_gustat_test.txt, data/processed/{qrels_test,family_test_ids,leaky_test_ids}.
Writes results/dense_fusion_grid.md (B) or results/dense_fusion_grid_A.md (A). Needs ir_measures and numpy (the project environment).

Usage: python scripts/fusion_grid.py [A]     # no argument = B
"""
import sys
import ir_measures
import numpy as np
from ir_measures import R, nDCG
from pathlib import Path

from fuse import fuse, read_run
from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
FIRST = sys.argv[1] if len(sys.argv) > 1 else "B"
assert FIRST in ("A", "B"), "usage: python scripts/fusion_grid.py [A]"
OUT = ROOT / "results" / ("dense_fusion_grid.md" if FIRST == "B" else "dense_fusion_grid_A.md")
ENGLISH_REF = "dense_gte_en_masked_spacefix"
N_PERM, SEED = 100_000, 0

_FIRST_RUN = {"B": {"e5-base": "dense_e5base_gu", "e5-large": "dense_e5large_gu", "bge-m3": "dense_bgem3_gu",
                    "gte": "dense_gte_gu"},
              "A": {"e5-base": "dense_e5base_gu2en_1B", "e5-large": "dense_e5large_gu2en_1B",
                    "bge-m3": "dense_bgem3_gu2en_1B", "gte": "dense_gte_gu2en_1B"}}[FIRST]
MODELS = {  # label -> (B or A run, E run)
    "e5-base": (_FIRST_RUN["e5-base"], "dense_e5base_gu_gustat"),
    "e5-large": (_FIRST_RUN["e5-large"], "dense_e5large_gu_gustat"),
    "bge-m3": (_FIRST_RUN["bge-m3"], "dense_bgem3_gu_gustat"),
    "gte": (_FIRST_RUN["gte"], "dense_gte_gu_gustat"),
}
SAVED_DIAGONAL = {"e5-base": "fuse_e5base_gu_B_E", "e5-large": "fuse_e5large_gu_B_E",
                  "bge-m3": "fuse_bgem3_gu_B_E", "gte": "fuse_gte_gu_B_E"}

qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
all_ids = sorted({r.query_id for r in qrels})
family = set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split())
leaky = set((PROCESSED / "leaky_test_ids.txt").read_text(encoding="utf-8").split())
SUBSETS = {"family": [q for q in all_ids if q in family], "all": all_ids,
           "family_clean": [q for q in all_ids if q in family and q not in leaky]}
assert len(all_ids) == 836 and len(SUBSETS["family"]) == 323


def per_query(ranked):
    """ranked: {query: [(statute, score), ...] best first} or {query: {statute: rank}} -> (nDCG@10, R@10) per query"""
    docs = []
    for q, hits in ranked.items():
        if isinstance(hits, dict):  # {statute: rank}
            hits = [(s, 1.0 / r) for s, r in hits.items()]
        else:  # best first; score by position so exact ties in the fused scores do not decide the order
            hits = [(s, 1.0 / (i + 1)) for i, (s, _) in enumerate(hits)]
        docs += [ir_measures.ScoredDoc(q, s, sc) for s, sc in hits]
    nd, r10 = dict.fromkeys(all_ids, 0.0), dict.fromkeys(all_ids, 0.0)
    for m in ir_measures.iter_calc([nDCG @ 10, R @ 10], qrels, docs):
        (nd if str(m.measure) == str(nDCG @ 10) else r10)[m.query_id] = m.value
    return nd, r10


def sign_flip_p(diff):
    rng = np.random.default_rng(SEED)
    observed = abs(diff.mean())
    hits = 0
    for _ in range(N_PERM // 10_000):
        signs = rng.choice([-1.0, 1.0], size=(10_000, len(diff)))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum())
    return (hits + 1) / (N_PERM + 1)


def fmt_p(p):
    return "<1e-05" if p <= 1.0001 / (N_PERM + 1) else f"{p:.2g}"


runs = {m: (read_run(b), read_run(e)) for m, (b, e) in MODELS.items()}
single = {}  # (model, "B"/"E") -> per-query scores
for m, (b, e) in runs.items():
    single[(m, "B")], single[(m, "E")] = per_query(b), per_query(e)

grid = {}  # (b_model, e_model) -> (nDCG per query, R@10 per query)
grid_flipped = {}  # the same, with exact ties in the fused score ordered the other way (sensitivity check)
for bm in MODELS:
    for em in MODELS:
        grid[(bm, em)] = per_query(fuse([runs[bm][0], runs[em][1]]))
        grid_flipped[(bm, em)] = per_query(fuse([runs[bm][0], runs[em][1]], ties_descending=True))

# Sanity check: the diagonal must equal the saved fused runs.
# Two ways of scoring the saved file must agree: by its rank column, and as evaluate_gap.py does, with the normal
# ir_measures reader (which orders by the score column, so exact ties in the scores would be re-broken there).
for m, name in (SAVED_DIAGONAL.items() if FIRST == "B" else []):
    by_rank = per_query(read_run(name))
    by_score = {x.query_id: x.value for x in ir_measures.iter_calc(
        [nDCG @ 10], qrels, list(ir_measures.read_trec_run(str(ROOT / "runs" / f"{name}_test.txt"))))}
    assert all(abs(by_rank[0][q] - grid[(m, m)][0][q]) < 1e-9 for q in all_ids), f"{m}: diagonal differs from runs/{name}_test.txt"
    assert all(abs(by_score.get(q, 0.0) - grid[(m, m)][0][q]) < 1e-9 for q in all_ids), \
        f"{m}: runs/{name}_test.txt scores differently when read by its score column (ties?)"
print("check: the 4 diagonal fusions reproduce runs/fuse_*_gu_B_E_test.txt, by rank column and by score column"
      if FIRST == "B" else "no saved A + E runs to check the diagonal against")


def mean(scores, ids):
    return float(np.mean([scores[q] for q in ids]))


english_ref = per_query(read_run(ENGLISH_REF))[0]
lines = [f"# Fusion grid: every {FIRST} run with every E run (test split)", "",
         "Generated by `scripts/fusion_grid.py`. Do not edit by hand.", "",
         "B = Gujarati queries against the English statutes, A = the same queries translated back to English "
         "(IndicTrans2 1B) against the English statutes, E = Gujarati queries against the Gujarati statutes. "
         f"Each cell fuses one model's {FIRST} run (column) with one model's E run (row) by Reciprocal Rank Fusion "
         "(`1/(60+rank)` summed over the two lists, k=60 not tuned). **All 16 combinations are shown; nothing was picked "
         f"after seeing scores.** The diagonal is the same model for {FIRST} and E"
         + (", the earlier same-model fusion. " if FIRST == "B" else ". ") +
         "Gain = (fusion − better input) / better input on nDCG@10, where the better input is the higher-scoring of "
         "the two runs on that subset; p = paired randomisation test of the fusion against that input "
         f"({N_PERM:,} sign flips, seed {SEED}). **Holm** = that p-value after Holm's correction for running many tests, "
         "adjusted over all 96 p-values in this file (16 cells × 3 subsets × 2 comparisons: against the better input and "
         "against English); an adjusted value below 0.05 is still significant after correction (`scripts/holm.py`).", ""]
names = list(MODELS)


def better_input(bm, em, ids):
    b_sc, e_sc = single[(bm, "B")][0], single[(em, "E")][0]  # "B" = key of the first run, whichever FIRST is
    return b_sc if mean(b_sc, ids) >= mean(e_sc, ids) else e_sc


# All p-values first (per cell: against its better input, and against English), so Holm's correction can see them all.
pvals = {}
for subset, ids in SUBSETS.items():
    for em in names:
        for bm in names:
            fused = grid[(bm, em)][0]
            for kind, ref in (("better", better_input(bm, em, ids)), ("english", english_ref)):
                pvals[(kind, subset, bm, em)] = sign_flip_p(np.array([fused[q] - ref[q] for q in ids]))
holm = dict(zip(pvals, holm_adjust(list(pvals.values()))))
for subset, ids in SUBSETS.items():
    lines += [f"## {subset} ({len(ids)} queries)", "", "**Single runs** (nDCG@10 / R@10):", "",
              f"| Model | {FIRST} (English statutes) | E (Gujarati statutes) |", "|---|---|---|"]
    for m in names:
        cells = [f"{mean(single[(m, k)][0], ids):.4f} / {mean(single[(m, k)][1], ids):.4f}" for k in ("B", "E")]  # "B" is the key of the first run, whichever FIRST is
        lines.append(f"| {m} | {cells[0]} | {cells[1]} |")
    lines += ["", f"**Fusion nDCG@10 / R@10** (rows = E model, columns = {FIRST} model; diagonal = same model):", "",
              f"| E \\ {FIRST} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for em in names:
        lines.append(f"| **{em}** | " + " | ".join(
            f"{mean(grid[(bm, em)][0], ids):.4f} / {mean(grid[(bm, em)][1], ids):.4f}" for bm in names) + " |")
    gains, rows = {}, []
    for em in names:
        row = []
        for bm in names:
            fused = grid[(bm, em)][0]
            better = better_input(bm, em, ids)
            gain = (mean(fused, ids) - mean(better, ids)) / mean(better, ids)
            p, h = pvals[("better", subset, bm, em)], holm[("better", subset, bm, em)]
            gains[(bm, em)] = gain
            row.append(f"{gain:+.1%} (p={fmt_p(p)}, Holm {h:.2g})")
        rows.append((em, row))
    lines += ["", "**Gain over the better of the two inputs** (nDCG@10; positive = the fusion beats both inputs):", "",
              f"| E \\ {FIRST} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for em, row in rows:
        lines.append(f"| **{em}** | " + " | ".join(row) + " |")
    eng_rows = []
    for em in names:
        row = []
        for bm in names:
            fused = grid[(bm, em)][0]
            gain = (mean(fused, ids) - mean(english_ref, ids)) / mean(english_ref, ids)
            p, h = pvals[("english", subset, bm, em)], holm[("english", subset, bm, em)]
            row.append(f"{gain:+.1%} (p={fmt_p(p)}, Holm {h:.2g})")
        eng_rows.append((em, row))
    lines += ["", f"**Fusion against English queries** (gte on the English queries, `{ENGLISH_REF}`: nDCG@10 "
                  f"{mean(english_ref, ids):.4f} on this subset, a fixed reference: the best English run on all queries; positive = the fusion of Gujarati "
                  "runs beats English queries):", "",
              f"| E \\ {FIRST} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for em, row in eng_rows:
        lines.append(f"| **{em}** | " + " | ".join(row) + " |")
    diag = [gains[(m, m)] for m in names]
    off = [gains[(b, e)] for b in names for e in names if b != e]
    diag_sc = [mean(grid[(m, m)][0], ids) for m in names]
    off_sc = [mean(grid[(b, e)][0], ids) for b in names for e in names if b != e]
    lines += ["", f"Average over the 4 same-model fusions (diagonal): fusion nDCG@10 {np.mean(diag_sc):.4f}, "
                  f"gain over the better input {np.mean(diag):+.1%}. Average over the 12 mixed-model fusions: "
                  f"fusion nDCG@10 {np.mean(off_sc):.4f}, gain {np.mean(off):+.1%}."]
    shifts = [abs(mean(grid[k][0], ids) - mean(grid_flipped[k][0], ids)) for k in grid]
    lines += ["", "Sensitivity to the order of exact ties (two statutes with mirrored ranks, e.g. 17th in B and 1st in E "
                  "vs 1st in B and 17th in E, get the same fused score; we order them by statute id, ascending). "
                  f"Ordering them descending instead changes a cell's nDCG@10 by {np.mean(shifts):.4f} on average and "
                  f"by at most {np.max(shifts):.4f}. Differences smaller than this are not meaningful.", ""]

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\n{OUT.relative_to(ROOT)}: written")
