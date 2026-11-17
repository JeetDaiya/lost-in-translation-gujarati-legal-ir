"""Reciprocal Rank Fusion (RRF): merge the ranked lists of two searches into one list.

For each query, every statute gets  sum over runs of  1 / (K + rank in that run)  (0 from a run that does
not list it), and statutes are re-sorted by that sum. Only ranks are used, not the raw scores, so runs from
different models can be mixed. K = 60 is the usual constant (not tuned: nothing here is fitted on test data).

Fusions made (input run -> output run, all in runs/, test split):
  B + E, same model: Gujarati queries against the English statutes (B) and against the Gujarati statutes (E)
      fuse_{e5base,e5large,bgem3,gte}_gu_B_E_test.txt
  Cross-model: bge-m3's E with gte's B
      fuse_gu_Em3_Bgte_test.txt
  Controls for the cross-model fusion (same strategy, two models): bge-m3's B with gte's B, bge-m3's E with gte's E
      fuse_gu_Bm3_Bgte_test.txt, fuse_gu_Em3_Egte_test.txt

Reads runs/dense_*_gu_test.txt and runs/dense_*_gu_gustat_test.txt. Writes the fused runs (top 100 per query).
Needs nothing but the standard library. Re-running overwrites the outputs with identical files.

Usage: python scripts/fuse.py
"""
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
K = 60
DEPTH = 100

FUSIONS = {  # output name -> input run names (without "_test.txt")
    "fuse_e5base_gu_B_E": ("dense_e5base_gu", "dense_e5base_gu_gustat"),
    "fuse_e5large_gu_B_E": ("dense_e5large_gu", "dense_e5large_gu_gustat"),
    "fuse_bgem3_gu_B_E": ("dense_bgem3_gu", "dense_bgem3_gu_gustat"),
    "fuse_gte_gu_B_E": ("dense_gte_gu", "dense_gte_gu_gustat"),
    "fuse_gu_Em3_Bgte": ("dense_bgem3_gu_gustat", "dense_gte_gu"),
    # controls for the cross-model fusion: same strategy, two models (is the gain model diversity or B+E diversity?)
    "fuse_gu_Bm3_Bgte": ("dense_bgem3_gu", "dense_gte_gu"),
    "fuse_gu_Em3_Egte": ("dense_bgem3_gu_gustat", "dense_gte_gu_gustat"),
}


def read_run(name):
    """query id -> {statute id: rank}"""
    ranks = defaultdict(dict)
    with open(RUNS / f"{name}_test.txt", encoding="utf-8") as f:
        for line in f:
            query_id, _, statute_id, rank, _, _ = line.split()
            ranks[query_id][statute_id] = int(rank)
    return ranks


def fuse(runs, ties_descending=False):
    """runs: list of {query: {statute: rank}} -> {query: [(statute, score), ...] best first, top DEPTH}
    Exact ties in the fused score are ordered by statute id, ascending (descending if `ties_descending`; only used
    to check how much the arbitrary tie order matters)."""
    queries = set(runs[0])
    assert all(set(r) == queries for r in runs), "the runs do not have the same query IDs"
    fused = {}
    for q in sorted(queries):
        score = defaultdict(float)
        for run in runs:
            for statute_id, rank in run[q].items():
                score[statute_id] += 1.0 / (K + rank)
        # ties (same score) are broken by statute id so the output is reproducible
        by_id = sorted(score.items(), reverse=ties_descending)  # stable sort below keeps this order inside a tie
        fused[q] = sorted(by_id, key=lambda kv: -kv[1])[:DEPTH]
    return fused


def strict_scores(hits):
    """Make the written scores strictly decreasing by at least 1e-6, so that scorers that read the score column
    (ir_measures / trec_eval, which keep scores in single precision) give exactly the order of `hits`.
    RRF gives exact ties (a statute that is rank 17 in one list and 1 in the other ties with the reverse), and
    ties would otherwise be re-broken by the scorer in its own way. The order of `hits` is never changed;
    scores are rounded to 6 decimals and pushed down by up to 1e-6 per step where needed."""
    out, previous = [], None
    for statute_id, s in hits:
        s = round(s, 6)
        if previous is not None and s > previous - 1e-6:
            s = round(previous - 1e-6, 6)
        previous = s
        out.append((statute_id, s))
    assert all(a[1] - b[1] > 0.9e-6 for a, b in zip(out, out[1:])), "scores are not strictly decreasing"
    return out


if __name__ == "__main__":
    for out_name, inputs in FUSIONS.items():
        runs = [read_run(name) for name in inputs]
        fused = fuse(runs)
        path = RUNS / f"{out_name}_test.txt"
        with open(path, "w", encoding="utf-8") as f:
            for q, hits in fused.items():
                for rank, (statute_id, s) in enumerate(strict_scores(hits), start=1):
                    f.write(f"{q} Q0 {statute_id} {rank} {s:.6f} {out_name}\n")
        overlap = sum(len(set(runs[0][q]) & set(runs[1][q])) for q in fused) / len(fused)
        top10_same = sum(set(sorted(runs[0][q], key=runs[0][q].get)[:10]) == set(sorted(runs[1][q], key=runs[1][q].get)[:10])
                         for q in fused)
        print(f"{path.relative_to(ROOT)}: {len(fused)} queries x {DEPTH} | inputs {inputs[0]} + {inputs[1]} | "
              f"average statutes in both top-100 lists: {overlap:.1f} | queries with identical top 10 in the two inputs: {top10_same}")
