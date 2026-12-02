"""Pipeline with the combined first stage (CP): the candidates of the three-model combination C2 re-ordered by the fine-tuned re-ranker. Local, no model is run. Writes results/cf_pipeline.md.

Plan fixed in docs/decisions.md (2026-11-30, "Pipeline with the combined first stage (CP)") before the notebook, the upload folder or this script were made.
  New pipeline (baseline): D-EN-ALL 3-seed mean, whole statute, top 50, fine-tuned re-ranker (epoch 2), blend w = 0.5 (chosen on dev).
                           Files: data/processed/rerank_ft/cands_*.jsonl and data/processed/rerank_ft_out/scores/e2/scores_*.npz   (nDCG@10 0.4649 / 0.4596 / 0.3789)
  CF pipeline:             C2 = D-EN-ALL + D-MIX-ALL + D-GU-ALL (study CF), same top 50, the SAME re-ranker, blend w chosen on dev by the same rule.
                           Files: data/processed/cf_cands/cands_*.jsonl (from scripts/combine_first_stage.py) and data/processed/cf_out/scores_*.npz (Colab, notebooks/cf_rerank_colab.ipynb)
  Blend: per query both score lists are z-scored over the candidates; score = (1 - w) * first stage + w * re-ranker; w in {0, 0.1, ..., 1};
         best mean dev nDCG@10 over R, A, B, a tie goes to the smaller w.
  Families (test, per-query nDCG@10, paired randomisation test, 100,000 sign flips, seed 0, a separate Holm per family):
    CP1 (3) the CF pipeline against the new pipeline on R, A, B, all 836 queries     CP2 (6) the same on the 323 family and the 513 non-family queries
  Pass rule: "the combined first stage improves the pipeline" = positive change and Holm < 0.05 on path B in CP1.
Descriptive, no test: dev curve of w, first stage against blend, R@10 / R@50 after the blend, Hit@1 / Hit@5, the language gap, the 40 hand-written queries.

Checks (stop on failure): the new pipeline's w must be 0.5 and its test nDCG@10 must be 0.4649 / 0.4596 / 0.3789 (within 0.0005); the CF candidates' first-stage nDCG@10 (w = 0) must equal
the C2 numbers of results/combine_first_stage.md (0.3680 / 0.3665 / 0.3469, within 0.0005). --skip-known-check turns the second check off (only for a test with stand-in files).

Usage: ../venv/bin/python scripts/cf_pipeline_study.py [--cf-cands DIR] [--cf-scores DIR] [--out FILE] [--skip-known-check]
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, Success, nDCG

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--cf-cands", type=Path, default=PROC / "cf_cands")
ap.add_argument("--cf-scores", type=Path, default=PROC / "cf_out")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "cf_pipeline.md")
ap.add_argument("--skip-known-check", action="store_true")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0
WS = [round(0.1 * i, 1) for i in range(11)]
PATHS = "RAB"
MEASURES = [nDCG @ 10, R @ 10, R @ 50, Success @ 1, Success @ 5]
KNOWN_NEW = {"R": 0.4649, "A": 0.4596, "B": 0.3789}   # results/pipeline_compare.md
KNOWN_C2 = {"R": 0.3680, "A": 0.3665, "B": 0.3469}    # results/combine_first_stage.md, first stage alone
PIPES = {  # name -> (candidate dir, score dir)
    "new": (PROC / "rerank_ft", PROC / "rerank_ft_out" / "scores" / "e2"),
    "cf": (ARGS.cf_cands, ARGS.cf_scores),
}
qrels = {"test": list(ir_measures.read_trec_qrels(str(PROC / "qrels_test.txt"))), "dev": list(ir_measures.read_trec_qrels(str(PROC / "qrels_dev.txt")))}
qrels["hand"] = qrels["test"]   # the hand-written ids are test ids
IDS = {sp: sorted({q.query_id for q in qrels[sp]}) for sp in ("test", "dev")}
FAM = sorted(set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(IDS["test"]) - set(FAM))
assert (len(IDS["test"]), len(IDS["dev"]), len(FAM), len(NONFAM)) == (836, 826, 323, 513)


def zscore(x):
    s = x.std(axis=1, keepdims=True)
    return (x - x.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def load(pipe, split, path):
    cdir, sdir = PIPES[pipe]
    rows = [json.loads(l) for l in open(cdir / f"cands_{split}_{path}.jsonl", encoding="utf-8")]
    z = np.load(sdir / f"scores_{split}_{path}.npz")
    qids = [r["query_id"] for r in rows]
    assert qids == [str(q) for q in z["query_ids"]] and all(r["candidates"] == [str(c) for c in cs] for r, cs in zip(rows, z["candidates"])), f"{pipe} {split}_{path}: candidates differ from the scores"
    first = np.array([r["first_stage"] for r in rows], dtype=np.float64)
    assert first.shape[1] == 50 and first.shape == z["scores"].shape
    return {"qids": qids, "cand": [r["candidates"] for r in rows], "first": first, "rr": z["scores"].astype(np.float64)}


SPLIT_PATHS = {"dev": PATHS, "test": PATHS, "hand": "AB"}
DATA = {(pipe, sp, p): load(pipe, sp, p) for pipe in PIPES for sp, ps in SPLIT_PATHS.items() for p in ps}


def per_query(pipe, split, path, w):
    d = DATA[(pipe, split, path)]
    score = (1 - w) * zscore(d["first"]) + w * zscore(d["rr"])
    order = np.argsort(-score, axis=1, kind="stable")
    docs = [ir_measures.ScoredDoc(q, d["cand"][i][j], 1.0 / (k + 1)) for i, q in enumerate(d["qids"]) for k, j in enumerate(order[i])]
    ids = d["qids"] if split == "hand" else IDS[split]
    out = {str(m): dict.fromkeys(ids, 0.0) for m in MEASURES}
    for m in ir_measures.iter_calc(MEASURES, [x for x in qrels[split] if x.query_id in set(ids)], docs):
        out[str(m.measure)][m.query_id] = m.value
    return out


def mean(d, ids=None):
    return float(np.mean([d[q] for q in (ids or d)]))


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
CHOSEN, CURVE = {}, {}
for pipe in PIPES:
    CURVE[pipe] = {w: float(np.mean([mean(per_query(pipe, "dev", p, w)["nDCG@10"]) for p in PATHS])) for w in WS}
    CHOSEN[pipe] = max(WS, key=lambda w: (round(CURVE[pipe][w], 12), -w))   # a tie goes to the smaller w
    print(f"{pipe}: chosen w = {CHOSEN[pipe]} (dev mean nDCG@10 {CURVE[pipe][CHOSEN[pipe]]:.4f}; w = 0 gives {CURVE[pipe][0.0]:.4f})", flush=True)
assert CHOSEN["new"] == 0.5, f"the new pipeline's dev rule gives w = {CHOSEN['new']}, the earlier study recorded 0.5"

# ---------------------------------------------------------------- test
PQ = {(pipe, p): per_query(pipe, "test", p, CHOSEN[pipe]) for pipe in PIPES for p in PATHS}
FIRST = {(pipe, p): per_query(pipe, "test", p, 0.0) for pipe in PIPES for p in PATHS}
for p in PATHS:
    assert abs(mean(PQ[("new", p)]["nDCG@10"]) - KNOWN_NEW[p]) < 0.0005, f"new pipeline path {p}: {mean(PQ[('new', p)]['nDCG@10']):.4f} differs from the recorded {KNOWN_NEW[p]}"
    if not ARGS.skip_known_check:
        got = mean(FIRST[("cf", p)]["nDCG@10"])
        assert abs(got - KNOWN_C2[p]) < 0.0005, f"CF first stage path {p}: {got:.4f} differs from the combination study's {KNOWN_C2[p]}"


def compare(path, ids):
    old, new = PQ[("new", path)]["nDCG@10"], PQ[("cf", path)]["nDCG@10"]
    d = np.array([new[q] - old[q] for q in ids])
    b = mean(old, ids)
    return {"old": b, "new": mean(new, ids), "change": float(d.mean()), "rel": float(d.mean() / b), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}


def family(rows):
    res = [(lab, p, compare(p, ids)) for lab, p, ids in rows]
    holm = holm_adjust([r["p"] for _, _, r in res])
    L = ["| Subset | Path | new pipeline (D-EN-ALL + re-ranker) | CF pipeline (C2 + re-ranker) | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for (lab, p, r), h in zip(res, holm):
        L.append(f"| {lab} | {p} | {r['old']:.4f} | {r['new']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, res, holm


CP1, r1, h1 = family([("all 836", p, IDS["test"]) for p in PATHS])
CP2, r2, h2 = family([(f"{lab} ({len(ids)})", p, ids) for lab, ids in (("family", FAM), ("non-family", NONFAM)) for p in PATHS])
b_idx = PATHS.index("B")
PASS = r1[b_idx][2]["change"] > 0 and h1[b_idx] < 0.05

# ---------------------------------------------------------------- report
SUBSETS = (("all 836", IDS["test"]), ("family 323", FAM), ("non-family 513", NONFAM))
out = ["# Pipeline with the combined first stage: C2 candidates + the fine-tuned re-ranker", "",
       "Generated by `scripts/cf_pipeline_study.py`. Do not edit by hand.", "",
       "Plan fixed in `docs/decisions.md` (2026-11-30, \"Pipeline with the combined first stage (CP)\") before the Colab notebook and this script were made. The re-ranker scored the candidates on Colab (`notebooks/cf_rerank_colab.ipynb`); nothing is run here.", "",
       "**New pipeline** (baseline) = D-EN-ALL (3-seed mean), whole statute, top 50, fine-tuned re-ranker (epoch 2), blend. **CF pipeline** = the three-model combination C2 (D-EN-ALL + D-MIX-ALL + D-GU-ALL, equal weights, chosen on dev in `results/combine_first_stage.md`), the same top 50 size, the **same** re-ranker, blend. "
       "Blend: per query both score lists are z-scored over the 50 candidates; score = (1 - w) * first stage + w * re-ranker; w in {0, 0.1, ..., 1}, chosen on dev for each pipeline by itself (best mean dev nDCG@10 over R, A, B; a tie goes to the smaller w). Paths: **R** masked English, **A** Gujarati translated back to English, **B** Gujarati; statutes English. "
       "nDCG@10 = how high the right statutes sit in the top 10 (1 = perfect). Test: paired randomisation test (100,000 sign flips, seed 0), Holm within each family.", "",
       "## 0. Checks", "",
       f"- The new pipeline's dev rule gives w = {CHOSEN['new']} (the earlier study recorded 0.5) and its test nDCG@10 is {mean(PQ[('new', 'R')]['nDCG@10']):.4f} / {mean(PQ[('new', 'A')]['nDCG@10']):.4f} / {mean(PQ[('new', 'B')]['nDCG@10']):.4f} (R / A / B; recorded 0.4649 / 0.4596 / 0.3789).",
       ("- The CF candidates' first stage alone reproduces the C2 numbers of `results/combine_first_stage.md` (" + " / ".join(f"{mean(FIRST[('cf', p)]['nDCG@10']):.4f}" for p in PATHS) + " against 0.3680 / 0.3665 / 0.3469).") if not ARGS.skip_known_check else "- The check against the combination study was skipped (`--skip-known-check`; stand-in files).",
       "- Every score file has the same questions and the same candidates, in the same order, as the candidate file.", "",
       "## 1. Dev curve of the blend weight (mean nDCG@10 over R, A, B; w = 0 is the first stage alone, w = 1 the re-ranker alone)", "",
       "| w | " + " | ".join(str(w) for w in WS) + " |", "|---|" + "---|" * len(WS)]
for pipe, name in (("new", "new pipeline"), ("cf", "CF pipeline")):
    out.append(f"| {name} | " + " | ".join(f"{CURVE[pipe][w]:.4f}" for w in WS) + " |")
out += ["", f"Chosen on dev: new pipeline w = {CHOSEN['new']}, CF pipeline **w = {CHOSEN['cf']}**.", "",
        "## 2. Test: mean nDCG@10 of the pipelines, all 836 queries", "",
        "| Pipeline | R | A | B | R@10 (R) | R@10 (B) | R@50 (B) |", "|---|---|---|---|---|---|---|"]
for pipe, nm, src in (("new", "new: first stage only (D-EN-ALL)", FIRST), ("new", "new: + re-ranker, blend", PQ), ("cf", "CF: first stage only (C2)", FIRST), ("cf", "CF: + re-ranker, blend", PQ)):
    out.append(f"| {nm} | " + " | ".join(f"{mean(src[(pipe, p)]['nDCG@10']):.4f}" for p in PATHS) + f" | {mean(src[(pipe, 'R')]['R@10']):.3f} | {mean(src[(pipe, 'B')]['R@10']):.3f} | {mean(src[(pipe, 'B')]['R@50']):.3f} |")
out += ["", "## CP1 (3): CF pipeline against the new pipeline, all 836 test queries", ""] + CP1
out += ["", f"**Pass rule (written in advance): \"the combined first stage improves the pipeline\" = positive change and Holm < 0.05 on path B in CP1.** Result: **{'YES' if PASS else 'NO'}** "
        f"(path B: change {r1[b_idx][2]['change']:+.4f}, Holm {h1[b_idx]:.3g}).", "",
        "## CP2 (6): the same on the family and non-family test queries", ""] + CP2
out += ["", "## 3. Hit@1 and Hit@5 (the share of questions, in %, with at least one correct statute in the top 1 / top 5; descriptive)", "",
        "| Subset | Pipeline | R Hit@1 | R Hit@5 | A Hit@1 | A Hit@5 | B Hit@1 | B Hit@5 |", "|---|---|---|---|---|---|---|---|"]
for lab, ids in SUBSETS:
    for pipe, nm in (("new", "new"), ("cf", "CF")):
        out.append(f"| {lab} | {nm}: blend | " + " | ".join(f"{100 * mean(PQ[(pipe, p)][f'Success@{k}'], ids):.1f}" for p in PATHS for k in (1, 5)) + " |")
out += ["", "## 4. The language gap after the blend (R minus B as a share of R; descriptive)", "", "| Subset | new pipeline | CF pipeline |", "|---|---|---|"]
for lab, ids in SUBSETS:
    g = [1 - mean(PQ[(pipe, "B")]["nDCG@10"], ids) / mean(PQ[(pipe, "R")]["nDCG@10"], ids) for pipe in ("new", "cf")]
    out.append(f"| {lab} | {g[0]:.1%} | {g[1]:.1%} |")
out += ["", "## 5. The 40 hand-written Gujarati queries (descriptive, n = 40; one question = 2.5 points of Hit@k)", "",
        "A = their back-translation to English, B = the Gujarati text. The blend weight is the dev-chosen one of each pipeline.", "",
        "| Pipeline | Path | nDCG@10 | R@50 | Hit@1 | Hit@5 |", "|---|---|---|---|---|---|"]
for pipe, nm in (("new", "new"), ("cf", "CF")):
    for p in "AB":
        for w, lab in ((0.0, "first stage only"), (CHOSEN[pipe], "blend")):
            pq = per_query(pipe, "hand", p, w)
            out.append(f"| {nm}: {lab} | {p} | {mean(pq['nDCG@10']):.4f} | {mean(pq['R@50']):.3f} | {100 * mean(pq['Success@1']):.1f} | {100 * mean(pq['Success@5']):.1f} |")
out += ["", "## Caveats (to repeat wherever these numbers are used)", "",
        "- C2 averages three models and most of the first-stage gain comes from D-MIX-ALL (`results/combine_first_stage.md`). This run cannot say whether the average adds anything over D-MIX-ALL alone inside the pipeline; that would need a second scoring run on D-MIX-ALL's candidates.",
        "- One re-ranker (epoch 2, trained on English questions only), one seed; the blend weight was chosen on dev for each pipeline; K = 50 caps recall.",
        "- gte was chosen on test scores; 98% of the test questions' correct statutes occur in the training pairs; the Gujarati test queries and their translations come from one translator, so the hand-written 40 are the only check on real Gujarati (n = 40, untested).",
        "- The dev numbers of the first-stage models are slightly optimistic (the epochs were chosen on dev)."]
ARGS.out.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"CP1: " + "; ".join(f"{p} {r[2]['old']:.4f} -> {r[2]['new']:.4f} ({r[2]['rel']:+.1%}, Holm {h:.3g})" for p, r, h in zip(PATHS, r1, h1)))
print(f"pass rule: {'YES' if PASS else 'NO'}")
print(f"{ARGS.out}: written")
