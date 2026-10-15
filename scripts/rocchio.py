"""Rocchio pseudo-relevance feedback (PRF) on cached dense embeddings. Runs locally (numpy, no GPU).

For each query: rank statutes as dense.py does (cosine, a statute's score = its best chunk), then
  q' = q + beta * mean(top-k statutes) - gamma * mean(statutes ranked 101 and lower)
normalise q' and rank again. A statute's feedback vector is its best-matching chunk for this query.
Negatives come from below the top 100 only, because ranks 11-100 still hold many correct statutes.

The setting (k, beta, gamma) is chosen on dev by nDCG@10 (beta = gamma = 0 = no feedback, the
baseline), then applied once to test.

Reads data/processed/emb/<model>/ (statutes.npy, statute_chunks.tsv, queries_en_{dev,test}.npy and
their _ids.txt; dev comes from dense.py --splits dev) and data/processed/qrels_dev.txt.
Writes:
  results/rocchio_<model>_dev_grid.tsv   dev scores of every setting
  runs/<model>_rocchio_en_test.txt       test run with the chosen setting, run name <model>_rocchio_en

Usage: python scripts/rocchio.py --model bge-m3      (then evaluate the test run with evaluate.py)
"""
import argparse
import itertools
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import AP, R, nDCG

from dense import TOP_K, top_k_per_query

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
KS = [1, 3, 5, 10]
BETAS = [0.25, 0.5, 1.0]
GAMMAS = [0.0, 0.1, 0.25]
MEASURES = [nDCG @ 10, R @ 10, R @ 100, AP]


def load(emb_dir, split):
    with open(emb_dir / "statute_chunks.tsv", encoding="utf-8") as f:
        next(f)
        chunk_ids = [line.split("\t")[1] for line in f]
    query_ids = (emb_dir / f"queries_en_{split}_ids.txt").read_text().split()
    return np.load(emb_dir / "statutes.npy"), chunk_ids, np.load(emb_dir / f"queries_en_{split}.npy"), query_ids


def feedback_means(query_emb, chunk_emb, chunk_ids):
    """First-pass ranking, then per query: mean best-chunk vector of the top k (for each k in KS)
    and of the statutes ranked below TOP_K."""
    starts = [i for i in range(len(chunk_ids)) if i == 0 or chunk_ids[i] != chunk_ids[i - 1]]
    ends = starts[1:] + [len(chunk_ids)]
    sims = query_emb @ chunk_emb.T                                # queries x chunks
    scores = np.maximum.reduceat(sims, starts, axis=1)            # queries x statutes
    best = np.tile(np.array(starts), (len(query_emb), 1))         # best chunk row per statute
    for j, (s, e) in enumerate(zip(starts, ends)):
        if e - s > 1:
            best[:, j] = s + sims[:, s:e].argmax(axis=1)
    order = np.argsort(-scores, axis=1, kind="stable")
    pos = {k: np.stack([chunk_emb[best[q, order[q, :k]]].mean(axis=0) for q in range(len(order))])
           for k in KS}
    neg = np.stack([chunk_emb[best[q, order[q, TOP_K:]]].mean(axis=0) for q in range(len(order))])
    return pos, neg


def new_queries(query_emb, pos, neg, k, beta, gamma):
    q = query_emb + (beta * pos[k] if beta else 0) - gamma * neg
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def ranking(query_emb, chunk_emb, chunk_ids, query_ids):
    statute_ids, hits = top_k_per_query(query_emb, chunk_emb, chunk_ids, TOP_K)
    return {q: [(statute_ids[j], float(s)) for j, s in h] for q, h in zip(query_ids, hits)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["bge-m3", "multilingual-e5-large", "bge-large-en-v1.5"])
    args = parser.parse_args()
    emb_dir = PROCESSED / "emb" / args.model

    # ------------------------------------------------------------ 1. Grid on dev
    chunk_emb, chunk_ids, dev_emb, dev_ids = load(emb_dir, "dev")
    qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_dev.txt")))
    pos, neg = feedback_means(dev_emb, chunk_emb, chunk_ids)
    # beta = 0 ignores k, so k is only varied when beta > 0 (k shown as 0 otherwise)
    settings = [(0, 0.0, g) for g in GAMMAS] + list(itertools.product(KS, BETAS, GAMMAS))
    grid = []
    for k, beta, gamma in settings:
        run = ranking(new_queries(dev_emb, pos, neg, k, beta, gamma), chunk_emb, chunk_ids, dev_ids)
        run = {q: {s: score for s, score in hits} for q, hits in run.items()}
        scores = ir_measures.calc_aggregate(MEASURES, qrels, run)
        grid.append((k, beta, gamma, [scores[m] for m in MEASURES]))

    grid_path = ROOT / "results" / f"rocchio_{args.model}_dev_grid.tsv"
    with open(grid_path, "w", encoding="utf-8") as f:
        f.write("k\tbeta\tgamma\tnDCG@10\tR@10\tR@100\tMAP\n")
        for k, beta, gamma, values in grid:
            f.write(f"{k}\t{beta}\t{gamma}\t" + "\t".join(f"{v:.4f}" for v in values) + "\n")

    def show(label, row):
        k, beta, gamma, v = row
        print(f"{label:28s} k={k:<2d} beta={beta:<4} gamma={gamma:<4}  nDCG@10={v[0]:.4f}  R@10={v[1]:.4f}  "
              f"R@100={v[2]:.4f}  MAP={v[3]:.4f}")

    by_ndcg = lambda row: row[3][0]
    best = max(grid, key=by_ndcg)  # max keeps the first of equal scores, and the baseline comes first
    print(f"dev, {len(dev_ids)} queries, {len(grid)} settings ({grid_path.relative_to(ROOT)}):")
    show("no feedback (baseline)", grid[0])
    show("best, negatives only", max([r for r in grid if r[1] == 0], key=by_ndcg))
    show("best, positive only (g=0)", max([r for r in grid if r[2] == 0], key=by_ndcg))
    show("best overall (chosen)", best)

    # ------------------------------------------------------------ 2. Chosen setting on test
    k, beta, gamma, _ = best
    chunk_emb, chunk_ids, test_emb, test_ids = load(emb_dir, "test")
    pos, neg = feedback_means(test_emb, chunk_emb, chunk_ids)
    run = ranking(new_queries(test_emb, pos, neg, k, beta, gamma), chunk_emb, chunk_ids, test_ids)
    run_name = f"{args.model}_rocchio_en"
    run_path = ROOT / "runs" / f"{run_name}_test.txt"
    with open(run_path, "w", encoding="utf-8") as f:
        for q in test_ids:
            for rank, (s, score) in enumerate(run[q], start=1):
                f.write(f"{q} Q0 {s} {rank} {score:.6f} {run_name}\n")
    print(f"{run_path.relative_to(ROOT)}: {len(test_ids)} queries, k={k} beta={beta} gamma={gamma}"
          + ("  (baseline won on dev: same ranking as the plain dense run)" if beta == gamma == 0 else ""))
