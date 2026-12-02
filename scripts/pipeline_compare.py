"""Whole pipeline before and after fine-tuning: a paired test of the new pipeline against the old one (local, no model is run). Writes results/pipeline_compare.md.

Plan fixed in docs/decisions.md (2026-11-29, "Whole pipeline before and after fine-tuning") before this script was written or run.
  Old pipeline: untuned gte, 128-token pieces with Act name and title (c128t), top 100, untrained bge-reranker-v2-m3, blend with w chosen on dev (F9 rule; it was 0.4).
                Files: data/processed/rerank/cands_<split>_<path>.jsonl and scores_<split>_<path>.npz
  New pipeline: D-EN-ALL (3-seed mean), whole statute, top 50, fine-tuned re-ranker epoch 2, blend with w chosen on dev by the same rule (it was 0.5).
                Files: data/processed/rerank_ft/cands_*.jsonl and data/processed/rerank_ft_out/scores/e2/scores_*.npz
  Blend: per query both score lists are z-scored over the candidates; score = (1 - w) * first stage + w * re-ranker; w in {0, 0.1, ..., 1}; best mean dev nDCG@10 over R, A, B, a tie goes to the smaller w.
  Families (test, per-query nDCG@10, paired randomisation test, 100,000 sign flips, seed 0, a separate Holm per family):
    HC1 (3) new against old on R, A, B, all 836 queries     HC2 (6) the same on the 323 family and the 513 non-family queries
  Pass rule: "the new pipeline is better" = positive change and Holm < 0.05 on path R in HC1.

Usage: ../venv/bin/python scripts/pipeline_compare.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, nDCG

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "results" / "pipeline_compare.md")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0
WS = [round(0.1 * i, 1) for i in range(11)]
PATHS = "RAB"
MEASURES = [nDCG @ 10, R @ 10]
PIPES = {  # name -> (candidate dir, score dir for a split/path, depth, expected w)
    "old": (PROC / "rerank", lambda sp, p: PROC / "rerank" / f"scores_{sp}_{p}.npz", 100, 0.4),
    "new": (PROC / "rerank_ft", lambda sp, p: PROC / "rerank_ft_out" / "scores" / "e2" / f"scores_{sp}_{p}.npz", 50, 0.5),
}
qrels = {"test": list(ir_measures.read_trec_qrels(str(PROC / "qrels_test.txt"))), "dev": list(ir_measures.read_trec_qrels(str(PROC / "qrels_dev.txt")))}
IDS = {sp: sorted({q.query_id for q in qrels[sp]}) for sp in qrels}
FAM = sorted(set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(IDS["test"]) - set(FAM))
assert (len(IDS["test"]), len(IDS["dev"]), len(FAM), len(NONFAM)) == (836, 826, 323, 513)


def zscore(x):
    s = x.std(axis=1, keepdims=True)
    return (x - x.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def load(pipe, split, path):
    cdir, sdir, depth, _ = PIPES[pipe]
    rows = [json.loads(l) for l in open(cdir / f"cands_{split}_{path}.jsonl", encoding="utf-8")]
    z = np.load(sdir(split, path))
    qids = [r["query_id"] for r in rows]
    assert qids == [str(q) for q in z["query_ids"]] and all(r["candidates"] == [str(c) for c in cs] for r, cs in zip(rows, z["candidates"])), f"{pipe} {split}_{path}: candidates differ"
    first = np.array([r["first_stage"] for r in rows], dtype=np.float64)
    assert first.shape[1] == depth and len(qids) == len(IDS[split])
    return {"qids": qids, "cand": [r["candidates"] for r in rows], "first": first, "rr": z["scores"].astype(np.float64)}


DATA = {(pipe, sp, p): load(pipe, sp, p) for pipe in PIPES for sp in ("dev", "test") for p in PATHS}


def per_query(pipe, split, path, w):
    d = DATA[(pipe, split, path)]
    score = (1 - w) * zscore(d["first"]) + w * zscore(d["rr"])
    order = np.argsort(-score, axis=1, kind="stable")
    docs = [ir_measures.ScoredDoc(q, d["cand"][i][j], 1.0 / (k + 1)) for i, q in enumerate(d["qids"]) for k, j in enumerate(order[i])]
    out = {str(m): dict.fromkeys(IDS[split], 0.0) for m in MEASURES}
    for m in ir_measures.iter_calc(MEASURES, qrels[split], docs):
        out[str(m.measure)][m.query_id] = m.value
    return out


def mean(d, ids):
    return float(np.mean([d[q] for q in ids]))


def sign_flip_p(diff):
    rng = np.random.default_rng(SEED)
    observed, hits = abs(diff.mean()), 0
    for _ in range(N_PERM // 10_000):
        signs = rng.choice([-1.0, 1.0], size=(10_000, len(diff)))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum())
    return (hits + 1) / (N_PERM + 1)


def fmt_p(p):
    return "<1e-05" if p <= 1.0001 / (N_PERM + 1) else f"{p:.3g}"


# ---------------------------------------------------------------- choose w on dev, for each pipeline by itself
CHOSEN = {}
dev_curve = {}
for pipe in PIPES:
    curve = {w: np.mean([mean(per_query(pipe, "dev", p, w)["nDCG@10"], IDS["dev"]) for p in PATHS]) for w in WS}
    dev_curve[pipe] = curve
    CHOSEN[pipe] = max(WS, key=lambda w: (round(curve[w], 12), -w))   # a tie goes to the smaller w
    print(f"{pipe}: chosen w = {CHOSEN[pipe]} (dev mean nDCG@10 {curve[CHOSEN[pipe]]:.4f}; w = 0 gives {curve[0.0]:.4f})", flush=True)
    assert CHOSEN[pipe] == PIPES[pipe][3], f"{pipe}: the dev rule gives w = {CHOSEN[pipe]}, the plan recorded {PIPES[pipe][3]}"

# ---------------------------------------------------------------- test
PQ = {(pipe, p): per_query(pipe, "test", p, CHOSEN[pipe]) for pipe in PIPES for p in PATHS}
FIRST = {(pipe, p): per_query(pipe, "test", p, 0.0) for pipe in PIPES for p in PATHS}


def compare(path, ids):
    old, new = PQ[("old", path)]["nDCG@10"], PQ[("new", path)]["nDCG@10"]
    d = np.array([new[q] - old[q] for q in ids])
    b = mean(old, ids)
    return {"old": b, "new": mean(new, ids), "change": float(d.mean()), "rel": float(d.mean() / b), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}


def family(rows):
    res = [(lab, compare(p, ids)) for lab, p, ids in rows]
    holm = holm_adjust([r["p"] for _, r in res])
    L = ["| Subset | Path | old pipeline | new pipeline | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for ((lab, r), h), p in zip(zip(res, holm), [x[1] for x in rows]):
        L.append(f"| {lab} | {p} | {r['old']:.4f} | {r['new']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, res, holm


HC1, r1, h1 = family([("all 836", p, IDS["test"]) for p in PATHS])
HC2, r2, h2 = family([(f"{lab} ({len(ids)})", p, ids) for lab, ids in (("family", FAM), ("non-family", NONFAM)) for p in PATHS])
passed = r1[0][1]["change"] > 0 and h1[0] < 0.05


def gap(pipe, key):
    r, b = mean(key[(pipe, "R")]["nDCG@10"], IDS["test"]), mean(key[(pipe, "B")]["nDCG@10"], IDS["test"])
    return (r - b) / r


L = ["# Whole pipeline before and after fine-tuning: paired test (HC)", "", "Generated by `scripts/pipeline_compare.py`. Do not edit by hand.", "",
     "Plan fixed in `docs/decisions.md` (2026-11-29, \"Whole pipeline before and after fine-tuning\") before the script was written or run. No model is run: the script reads the saved first-stage and re-ranker scores of both pipelines.", "",
     "**Old pipeline:** untuned gte, 128-token pieces with Act name and title (c128t), top 100 candidates, untrained `bge-reranker-v2-m3`, blend. "
     f"**New pipeline:** D-EN-ALL (mean of 3 seeds), whole statute, top 50 candidates, fine-tuned `bge-reranker-v2-m3` (epoch 2), blend. Each pipeline's blend weight w was chosen on the dev queries by the same rule (best mean dev nDCG@10 over R, A, B, a tie goes to the smaller w): "
     f"old w = {CHOSEN['old']}, new w = {CHOSEN['new']} (w is the share of the re-ranker; the script stops if the rule does not give the weights recorded in the plan). Paired randomisation test (100,000 sign flips, seed 0), a separate Holm per family.", "",
     "## Dev curves of the blend weight (mean nDCG@10 over R, A, B; w = 0 is the first stage alone, w = 1 the re-ranker alone)", "",
     "| w | " + " | ".join(str(w) for w in WS) + " |", "|---|" + "---|" * len(WS),
     "| old pipeline | " + " | ".join(f"{dev_curve['old'][w]:.4f}" for w in WS) + " |",
     "| new pipeline | " + " | ".join(f"{dev_curve['new'][w]:.4f}" for w in WS) + " |", "",
     "## Test: mean nDCG@10 and R@10 of both pipelines, all 836 queries", "",
     "| Pipeline | R | A | B | R@10 (R) | R@10 (B) |", "|---|---|---|---|---|---|"]
for pipe, lab in (("old", "old: first stage only"), ("old", "old: + untrained re-ranker, blend"), ("new", "new: first stage only"), ("new", "new: + fine-tuned re-ranker, blend")):
    src = FIRST if "first stage only" in lab else PQ
    ns = [mean(src[(pipe, p)]["nDCG@10"], IDS["test"]) for p in PATHS]
    L.append(f"| {lab} | {ns[0]:.4f} | {ns[1]:.4f} | {ns[2]:.4f} | {mean(src[(pipe, 'R')]['R@10'], IDS['test']):.3f} | {mean(src[(pipe, 'B')]['R@10'], IDS['test']):.3f} |")
L += ["", "(The old first stage here is the c128t first stage reading the top 100 of `data/processed/rerank/`; the headline untuned whole-statute gte of `results/finetune_all.md` is a different, lower row: 0.1987 / 0.2017 / 0.1755.)", "",
      "## HC1 (3): new pipeline against old pipeline, all 836 test queries", ""] + HC1 + ["",
      "## HC2 (6): new pipeline against old pipeline, family and non-family test queries", ""] + HC2 + ["",
      f"**Pass rule (written in advance): \"the new pipeline is better than the old\" = positive change and Holm < 0.05 on path R in HC1.** Result: **{'YES' if passed else 'NO'}** (change {r1[0][1]['change']:+.4f}, Holm {h1[0]:.3g}).", "",
      "## Language gap R to B (relative, descriptive; all 836)", "",
      "| Pipeline | gap |", "|---|---|",
      f"| old: first stage only | {gap('old', FIRST):.1%} |", f"| old: blend | {gap('old', PQ):.1%} |", f"| new: first stage only | {gap('new', FIRST):.1%} |", f"| new: blend | {gap('new', PQ):.1%} |", "",
      "## Caveats (to repeat wherever these numbers are used)", "",
      "- This test says the whole new pipeline is better than the old one beyond chance. It cannot say which part caused it: the finder (embedding), the sorter (re-ranker), or the setup (c128t with 100 candidates against whole statute with 50). That needs the 2x2 attribution (separate plan).",
      "- The new first stage is a 3-seed ensemble, the old one a single model (the single-seed mean of D-EN-ALL on R is 0.3389 against 0.3467 for the ensemble).",
      "- The blend weights differ (each chosen on dev for its own pipeline); the dev rows of the weight curves are in-sample for w.",
      "- gte was chosen on test scores earlier; train and test questions share 98% of their statutes; one seed for the re-ranker; path E is not part of this test."]
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("## HC1 (3): new pipeline against old pipeline, all 836 test queries"):]))
print(f"\nwritten to {ARGS.out}")
