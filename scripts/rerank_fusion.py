"""Re-ranker study, follow-up F9 (exploratory, local): does mixing the re-ranker with the first-stage order recover anything? Writes results/rerank_fusion.md.

Uses only the saved files of scripts/rerank_candidates.py (cands_*.jsonl, with the first-stage scores) and scripts/rerank_bge.py (scores_*.npz); no model is run.
Plan fixed in docs/decisions.md (2026-11-19, "outcome, and a follow-up fusion (F9)") before this script was run:
  (a) RRF: 1/(60 + first-stage rank) + 1/(60 + re-ranker rank); no parameter.
  (b) blend: per query z-score both lists over the 100 candidates; score = (1 - w) * first + w * re-ranker, w in {0, 0.1, ..., 1};
      w is chosen on the DEV queries only (best mean dev nDCG@10 over R, A, B; a tie goes to the smaller w) and applied once to the test queries.
  Test: each method vs the first-stage order, strategies R, A, B, E = 8 comparisons, paired randomisation test (100,000 sign flips, seed 0), one Holm over the 8.
  Reported without a test: the dev curve over w, and the dev numbers of RRF (the blend's dev numbers are in-sample for w).

Usage: ../venv/bin/python scripts/rerank_fusion.py [--dir DIR] [--out FILE]
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import nDCG

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, default=PROC / "rerank")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "rerank_fusion.md")
ARGS = ap.parse_args()
N_PERM, SEED, RRF_K = 100_000, 0, 60
WS = [round(0.1 * i, 1) for i in range(11)]
SPLITS = {"test": {"n": 836, "strats": ["R", "A", "B", "E"], "qrels": "qrels_test.txt"},
          "dev": {"n": 826, "strats": ["R", "A", "B"], "qrels": "qrels_dev.txt"}}
NAMES = {"R": "R: English queries, English statutes", "A": "A: back-translated queries, English statutes",
         "B": "B: Gujarati queries, English statutes", "E": "E: Gujarati queries, Gujarati statutes"}
for sp in SPLITS.values():
    sp["qrels"] = list(ir_measures.read_trec_qrels(str(PROC / sp["qrels"])))
    sp["ids"] = sorted({r.query_id for r in sp["qrels"]})
    assert len(sp["ids"]) == sp["n"]


def ndcg(ranking, split):
    sp = SPLITS[split]
    docs = [ir_measures.ScoredDoc(q, s, 1.0 / (i + 1)) for q, ids in ranking.items() for i, s in enumerate(ids)]
    out = dict.fromkeys(sp["ids"], 0.0)
    for m in ir_measures.iter_calc([nDCG @ 10], sp["qrels"], docs):
        out[m.query_id] = m.value
    return out


def sign_flip_p(diff):
    rng = np.random.default_rng(SEED)
    observed = abs(diff.mean())
    hits = 0
    for _ in range(N_PERM // 10_000):
        signs = rng.choice([-1.0, 1.0], size=(10_000, len(diff)))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum())
    return (hits + 1) / (N_PERM + 1)


def fmt_p(p):
    return "<1e-05" if p <= 1.0001 / (N_PERM + 1) else f"{p:.3g}"


def zscore(x):
    s = x.std(axis=1, keepdims=True)
    return (x - x.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def order(score):
    """row-wise positions of the candidates, best first (ties keep the first-stage order)"""
    return np.argsort(-score, axis=1, kind="stable")


def rank_of(score):
    """row-wise rank (0 = best) of each candidate"""
    o = order(score)
    r = np.empty_like(o)
    np.put_along_axis(r, o, np.arange(score.shape[1])[None, :].repeat(len(score), 0), axis=1)
    return r


def rows_to_ranking(cands, score):
    return {c["query_id"]: [c["candidates"][j] for j in row] for c, row in zip(cands, order(score))}


# ---------------------------------------------------------------- load
data = {}   # (split, strat) -> dict(cands, first (n,100) scores, rerank (n,100) scores)
for split, sp in SPLITS.items():
    for s in sp["strats"]:
        cands = [json.loads(l) for l in open(ARGS.dir / f"cands_{split}_{s}.jsonl", encoding="utf-8")]
        z = np.load(ARGS.dir / f"scores_{split}_{s}.npz")
        assert [c["query_id"] for c in cands] == list(z["query_ids"]) and all(c["candidates"] == list(r) for c, r in zip(cands, z["candidates"]))
        first = np.array([c["first_stage"] for c in cands], dtype=np.float64)
        assert first.shape == (sp["n"], 100) and (np.diff(first, axis=1) <= 1e-9).all(), "first-stage scores must be best first"
        data[(split, s)] = {"cands": cands, "first": first, "rerank": z["scores"].astype(np.float64)}


def blend(d, w):
    return (1 - w) * zscore(d["first"]) + w * zscore(d["rerank"])


def rrf(d):
    return 1.0 / (RRF_K + 1 + rank_of(d["first"])) + 1.0 / (RRF_K + 1 + rank_of(d["rerank"]))


def per_query(split, s, score):
    return ndcg(rows_to_ranking(data[(split, s)]["cands"], score), split)


# ---------------------------------------------------------------- choose w on dev
dev_curve = {w: {s: float(np.mean(list(per_query("dev", s, blend(data[("dev", s)], w)).values()))) for s in "RAB"} for w in WS}
dev_mean = {w: float(np.mean(list(dev_curve[w].values()))) for w in WS}
best = max(dev_mean.values())
W = min(w for w in WS if dev_mean[w] >= best - 1e-12)
first_dev = {s: float(np.mean(list(per_query("dev", s, data[("dev", s)]["first"]).values()))) for s in "RAB"}
assert abs(dev_curve[0.0]["R"] - first_dev["R"]) < 1e-9, "w = 0 must equal the first stage"
print(f"chosen w = {W} (dev mean nDCG@10 {dev_mean[W]:.4f}; w = 0 gives {dev_mean[0.0]:.4f})", flush=True)

# ---------------------------------------------------------------- test comparisons
rows = []
for method, fn in (("RRF (k=60)", rrf), (f"blend (w={W})", lambda d: blend(d, W))):
    for s in "RABE":
        d = data[("test", s)]
        base = per_query("test", s, d["first"])
        other = per_query("test", s, fn(d))
        ids = SPLITS["test"]["ids"]
        diff = np.array([other[q] - base[q] for q in ids])
        b = float(np.mean([base[q] for q in ids]))
        rows.append({"method": method, "s": s, "base": b, "other": float(np.mean([other[q] for q in ids])), "change": float(diff.mean()),
                     "rel": float(diff.mean() / b), "better": int((diff > 1e-12).sum()), "worse": int((diff < -1e-12).sum()), "p": sign_flip_p(diff)})
        print(f"test {s} {method}: {b:.4f} -> {rows[-1]['other']:.4f}", flush=True)
holm = holm_adjust([r["p"] for r in rows])

# ---------------------------------------------------------------- report
L = ["# Re-ranker study, follow-up F9: mixing the re-ranker with the first-stage order", "",
     "Generated by `scripts/rerank_fusion.py`. Do not edit by hand.", "",
     "Exploratory, decided after seeing the zero-shot result (F7, F8 in `rerank_study.md`: the re-ranker alone made every strategy worse); a gain here is a lead, not a claim. "
     "Plan fixed in `docs/decisions.md` (2026-11-19) before this script was run. No model is run: only the saved first-stage and re-ranker scores of the same 100 candidates are combined. "
     f"**RRF** = reciprocal rank fusion of the two orders, k = {RRF_K}, no parameter. **Blend** = per query both score lists are z-scored over the 100 candidates, "
     "score = (1 − w) × first stage + w × re-ranker; w = 0 is the first stage, w = 1 the re-ranker alone; **w is chosen on the dev queries only** and then used once on test. "
     f"Test: each method against the first-stage order, 8 comparisons, paired randomisation test ({N_PERM:,} sign flips, seed {SEED}), one Holm over the 8.", "",
     "## Choosing w on the dev queries (826 queries, mean nDCG@10)", "",
     "| w | R | A | B | mean of R, A, B |", "|---|---|---|---|---|"]
for w in WS:
    mark = " **(chosen)**" if w == W else ""
    L.append(f"| {w}{mark} | {dev_curve[w]['R']:.4f} | {dev_curve[w]['A']:.4f} | {dev_curve[w]['B']:.4f} | {dev_mean[w]:.4f} |")
L += ["", "w = 0 is the first stage, w = 1 is the re-ranker alone. These dev numbers are in-sample for w (w was picked on them), so they are not evidence on their own.", "",
      "Dev, RRF (no parameter, so not in-sample): " + ", ".join(
          f"{s} {float(np.mean(list(per_query('dev', s, rrf(data[('dev', s)])).values()))):.4f} (first stage {first_dev[s]:.4f})" for s in "RAB") + ".", "",
      f"## Test split ({SPLITS['test']['n']} queries): fusion against the first-stage order", "",
      "| Method | Strategy | first stage | fused | change (rel.) | better / worse | p (rand) | p (Holm, 8) |", "|---|---|---|---|---|---|---|---|"]
for r, h in zip(rows, holm):
    L.append(f"| {r['method']} | {NAMES[r['s']]} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
pos = [r for r, h in zip(rows, holm) if r["change"] > 0 and h < 0.05]
neg = [r for r, h in zip(rows, holm) if r["change"] < 0 and h < 0.05]
L += ["", f"{len(pos)} of {len(rows)} comparisons significantly better and {len(neg)} significantly worse after Holm."]
ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("## Choosing w on the dev queries (826 queries, mean nDCG@10)"):]))
print(f"\n{ARGS.out}: written")
