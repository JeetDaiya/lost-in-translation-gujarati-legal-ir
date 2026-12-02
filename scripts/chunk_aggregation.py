"""How should a statute's chunk scores be combined into one score? Four rules, same chunk vectors, searched in ChromaDB.

A long statute was split into overlapping chunks, so one statute has several scores for one query. The rules
(fixed in docs/decisions.md, 2026-11-18, before this ran):
  best  the highest chunk score (what scripts/dense.py does; the baseline)
  top2  the mean of the two highest chunk scores (a statute with one chunk keeps its score)
  mean  the mean of all its chunk scores
  rrf   the sum of 1/(60 + rank of the chunk among all chunks of the query) over its chunks (favours statutes with many chunks)
Searches go through the inner-product Chroma collections (statutes_ip_<model>, the dot product the saved runs used),
so `best` reproduces the saved runs. Models: multilingual-e5-large and bge-large-en-v1.5 (primary; 153 and 145 statutes
have several chunks) and bge-m3 (control; 2 statutes do). English test queries, the 2026-10-14 vectors.

Primary comparisons: each rule vs best, e5-large and bge-large, all 836 queries, paired randomisation test on per-query
nDCG@10 (100,000 sign flips, seed 0), Holm over these 6. The bge-m3 rows and the family subset are exploratory
(raw p only).

Needs the collections from scripts/vector_store.py. Writes results/chunk_aggregation.md. Needs ir_measures, numpy, chromadb.

Usage: python scripts/chunk_aggregation.py
"""
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, nDCG

from fuse import read_run
from holm import holm_adjust
from vector_store import chunk_scores, load_inputs, open_collection, raw_inputs, statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "results" / "chunk_aggregation.md"
N_PERM, SEED = 100_000, 0
PRIMARY = ["multilingual-e5-large", "bge-large-en-v1.5"]
CONTROL = ["bge-m3"]
RULES = ["best", "top2", "mean", "rrf"]
SAVED = {"bge-m3": "bge-m3_en", "multilingual-e5-large": "multilingual-e5-large_en", "bge-large-en-v1.5": "bge-large-en-v1.5_en"}

qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
all_ids = sorted({r.query_id for r in qrels})
family = set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split())
SUBSETS = {"all": all_ids, "family": [q for q in all_ids if q in family]}
assert len(all_ids) == 836 and len(SUBSETS["family"]) == 323


def per_query(rank):
    """rank: {query id: [statute id, ...] best first} -> ({q: nDCG@10}, {q: R@10}), scored by position"""
    docs = [ir_measures.ScoredDoc(q, s, 1.0 / (i + 1)) for q, ids in rank.items() for i, s in enumerate(ids)]
    nd, r10 = dict.fromkeys(all_ids, 0.0), dict.fromkeys(all_ids, 0.0)
    for m in ir_measures.iter_calc([nDCG @ 10, R @ 10], qrels, docs):
        (nd if str(m.measure) == str(nDCG @ 10) else r10)[m.query_id] = m.value
    return nd, r10


def sign_flip_p(diff):
    """Two-sided paired randomisation test: randomly flip the sign of each query's difference."""
    rng = np.random.default_rng(SEED)
    observed = abs(diff.mean())
    hits = 0
    for _ in range(N_PERM // 10_000):
        signs = rng.choice([-1.0, 1.0], size=(10_000, len(diff)))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum())
    return (hits + 1) / (N_PERM + 1)


def fmt_p(p):
    return "<1e-05" if p <= 1.0001 / (N_PERM + 1) else f"{p:.3g}"


results = {}  # (model, rule) -> (nDCG per query, R@10 per query)
n_multi = {}
for model in PRIMARY + CONTROL:
    _, statute_ids, _, _, _, query_ids = load_inputs(model)
    counts = {}
    for s in statute_ids:
        counts[s] = counts.get(s, 0) + 1
    n_multi[model] = sum(c > 1 for c in counts.values())
    scores = chunk_scores(open_collection(model, "ip"), raw_inputs(model)[1])
    for rule in RULES:
        ranking = statute_ranking(scores, statute_ids, rule=rule)
        results[(model, rule)] = per_query({query_ids[i]: [s for s, _ in hits] for i, hits in ranking.items()})
    # check: best chunk reproduces the saved run (nDCG@10 to 4 decimals)
    saved = read_run(SAVED[model])
    saved_nd, _ = per_query({q: sorted(saved[q], key=saved[q].get) for q in all_ids})
    ours, theirs = np.mean(list(results[(model, "best")][0].values())), np.mean(list(saved_nd.values()))
    assert abs(ours - theirs) < 5e-4, f"{model}: best chunk through Chroma {ours:.4f} != saved run {theirs:.4f}"
    print(f"{model}: best chunk through Chroma nDCG@10 {ours:.4f} vs saved {theirs:.4f}")


def row(model, rule, subset):
    ids = SUBSETS[subset]
    base, other = results[(model, "best")][0], results[(model, rule)][0]
    d = np.array([other[q] - base[q] for q in ids])
    b = float(np.mean([base[q] for q in ids]))
    return {"base": b, "other": float(np.mean([other[q] for q in ids])), "change": float(d.mean()),
            "rel": float(d.mean() / b), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
            "p": sign_flip_p(d)}


primary_keys = [(m, r) for m in PRIMARY for r in RULES[1:]]
prim = {k: row(k[0], k[1], "all") for k in primary_keys}
holm = dict(zip(primary_keys, holm_adjust([prim[k]["p"] for k in primary_keys])))

L = ["# Combining chunk scores into a statute score (English test queries, ChromaDB)", "",
     "Generated by `scripts/chunk_aggregation.py`. Do not edit by hand.", "",
     "A long statute is split into overlapping chunks, so a query gets several scores for one statute. Four rules combine them "
     "(fixed in `docs/decisions.md` on 2026-11-18, before this ran): **best** = highest chunk score (what `dense.py` does, the baseline); "
     "**top2** = mean of the two highest chunk scores (a one-chunk statute keeps its score); **mean** = mean of all chunk scores; "
     "**rrf** = sum of `1/(60 + rank of the chunk among all chunks)` over the statute's chunks (favours statutes with many chunks). "
     "Searches go through the inner-product ChromaDB collections, so `best` reproduces the saved runs (checked). "
     "Vectors are the 2026-10-14 English ones (chunk = the model's limit, 128-token overlap). "
     f"Statutes with more than one chunk: e5-large {n_multi['multilingual-e5-large']}, bge-large {n_multi['bge-large-en-v1.5']}, bge-m3 {n_multi['bge-m3']} (of 567). "
     "Change = rule − best on mean nDCG@10; better/worse = queries where the rule scored higher/lower; p = paired randomisation test "
     f"({N_PERM:,} sign flips, seed {SEED}), two-sided; **Holm** = p adjusted over the 6 primary comparisons "
     "(e5-large and bge-large, 3 rules each, all 836 queries); below 0.05 = still significant.", "",
     "## Mean scores", "", "| Model | Rule | nDCG@10 all | R@10 all | nDCG@10 family | R@10 family |", "|---|---|---|---|---|---|"]
for model in PRIMARY + CONTROL:
    for rule in RULES:
        nd, r10 = results[(model, rule)]
        L.append(f"| {model} | {rule} | {np.mean([nd[q] for q in all_ids]):.4f} | {np.mean([r10[q] for q in all_ids]):.4f} | "
                 f"{np.mean([nd[q] for q in SUBSETS['family']]):.4f} | {np.mean([r10[q] for q in SUBSETS['family']]):.4f} |")

L += ["", "## Primary comparisons (6, all 836 queries, Holm over these)", "",
      "| Model | Rule vs best | best | rule | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
for k in primary_keys:
    r = prim[k]
    L.append(f"| {k[0]} | {k[1]} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | "
             f"{r['better']} / {r['worse']} | {fmt_p(r['p'])} | {holm[k]:.3g} |")

L += ["", "## Exploratory (raw p only): family subset (323 queries) and the bge-m3 control", "",
      "| Model | Subset | Rule vs best | best | rule | change (rel.) | better / worse | p (rand) |", "|---|---|---|---|---|---|---|---|"]
for model, subset in [(m, "family") for m in PRIMARY] + [(m, s) for m in CONTROL for s in ("all", "family")]:
    for rule in RULES[1:]:
        r = row(model, rule, subset)
        L.append(f"| {model} | {subset} | {rule} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | "
                 f"{r['better']} / {r['worse']} | {fmt_p(r['p'])} |")

OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
print(f"\n{OUT.relative_to(ROOT)}: written")
