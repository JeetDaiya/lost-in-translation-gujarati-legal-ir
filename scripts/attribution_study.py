"""2x2 attribution of the gain: which part helped, the finder (embedding) or the sorter (re-ranker)? Local, no model is run. Writes results/attribution.md.

Plan fixed in docs/decisions.md (2026-11-29, "2x2 attribution of the gain") before this script was written or run.
  Finder F0 = untuned gte (one model; candidates data/processed/attrib_f0/ from scripts/attrib_candidates.py)
         F1 = D-EN-ALL, mean of 3 seeds (candidates data/processed/rerank_ft/)          both: whole statute, English statutes, top K = 50
  Sorter S0 = untrained bge-reranker-v2-m3          S1 = the fine-tuned re-ranker, epoch 2
  Cells: F1S1 = data/processed/rerank_ft_out/scores/e2/ (exists); F0S0, F0S1, F1S0 = data/processed/attrib_out/<cell>/ (scored on Kaggle, notebooks/attribution_kaggle.ipynb)
  Blend: per query both score lists are z-scored over the 50 candidates; score = (1 - w) * finder + w * sorter; w in {0, 0.1, ..., 1} chosen on dev SEPARATELY FOR EACH CELL
         (best mean dev nDCG@10 over R, A, B, a tie goes to the smaller w); then applied once to test.
  Families (test, per-query nDCG@10, paired randomisation test, 100,000 sign flips, seed 0, a separate Holm per family; all 836 queries):
    AT1 (12) four single-step contrasts on R, A, B: F1S0 vs F0S0, F1S1 vs F0S1 (training the finder), F0S1 vs F0S0, F1S1 vs F1S0 (training the sorter)
    AT2 (3)  both trained against neither: F1S1 vs F0S0
    AT3 (3)  interaction: per query (F1S1 - F0S1) - (F1S0 - F0S0), tested against zero
  Pass rules: "training the finder helps" = positive change and Holm < 0.05 on R in BOTH finder contrasts of AT1; "training the sorter helps" = the same in both sorter contrasts.

Usage: ../venv/bin/python scripts/attribution_study.py [--out FILE]
(--proc and --skip-known-check exist only for the test on synthetic data; the real run uses the defaults)
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, nDCG

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--proc", type=Path, default=ROOT / "data" / "processed")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "attribution.md")
ap.add_argument("--skip-known-check", action="store_true", help="synthetic test only: do not require w = 0.5 for the existing cell F1S1")
ARGS = ap.parse_args()
PROC = ARGS.proc
N_PERM, SEED = 100_000, 0
WS = [round(0.1 * i, 1) for i in range(11)]
PATHS = "RAB"
MEASURES = [nDCG @ 10, R @ 10, R @ 50]
CELLS = ["F0S0", "F0S1", "F1S0", "F1S1"]
FINDER_DIR = {"F0": PROC / "attrib_f0", "F1": PROC / "rerank_ft"}
SCORE_DIR = {"F0S0": PROC / "attrib_out" / "F0S0", "F0S1": PROC / "attrib_out" / "F0S1", "F1S0": PROC / "attrib_out" / "F1S0",
             "F1S1": PROC / "rerank_ft_out" / "scores" / "e2"}
qrels = {"test": list(ir_measures.read_trec_qrels(str(PROC / "qrels_test.txt"))), "dev": list(ir_measures.read_trec_qrels(str(PROC / "qrels_dev.txt")))}
IDS = {sp: sorted({q.query_id for q in qrels[sp]}) for sp in qrels}
assert (len(IDS["test"]), len(IDS["dev"])) == (836, 826)


def zscore(x):
    s = x.std(axis=1, keepdims=True)
    return (x - x.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def load(cell, split, path):
    rows = [json.loads(l) for l in open(FINDER_DIR[cell[:2]] / f"cands_{split}_{path}.jsonl", encoding="utf-8")]
    z = np.load(SCORE_DIR[cell] / f"scores_{split}_{path}.npz")
    qids = [r["query_id"] for r in rows]
    assert qids == [str(q) for q in z["query_ids"]] and all(r["candidates"] == [str(c) for c in cs] for r, cs in zip(rows, z["candidates"])), f"{cell} {split}_{path}: candidates differ"
    first = np.array([r["first_stage"] for r in rows], dtype=np.float64)
    assert first.shape[1] == 50 and len(qids) == len(IDS[split]) and z["scores"].shape == first.shape
    return {"qids": qids, "cand": [r["candidates"] for r in rows], "first": first, "rr": z["scores"].astype(np.float64)}


DATA = {(c, sp, p): load(c, sp, p) for c in CELLS for sp in ("dev", "test") for p in PATHS}
for sp in ("dev", "test"):   # the two finders must give the candidates of their own list; both cells of one finder must agree exactly
    for p in PATHS:
        for f in ("F0", "F1"):
            a, b = DATA[(f + "S0", sp, p)], DATA[(f + "S1", sp, p)]
            assert a["qids"] == b["qids"] and a["cand"] == b["cand"] and np.array_equal(a["first"], b["first"]), f"{f} {sp}_{p}: the two cells do not share candidates"
_cache = {}


def per_query(cell, split, path, w):
    key = (cell, split, path, w)
    if key not in _cache:
        d = DATA[(cell, split, path)]
        score = (1 - w) * zscore(d["first"]) + w * zscore(d["rr"])
        order = np.argsort(-score, axis=1, kind="stable")
        docs = [ir_measures.ScoredDoc(q, d["cand"][i][j], 1.0 / (k + 1)) for i, q in enumerate(d["qids"]) for k, j in enumerate(order[i])]
        out = {str(m): dict.fromkeys(IDS[split], 0.0) for m in MEASURES}
        for m in ir_measures.iter_calc(MEASURES, qrels[split], docs):
            out[str(m.measure)][m.query_id] = m.value
        _cache[key] = out
    return _cache[key]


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


# ---------------------------------------------------------------- w chosen on dev, for each cell by itself
CHOSEN, dev_curve = {}, {}
for c in CELLS:
    curve = {w: float(np.mean([mean(per_query(c, "dev", p, w)["nDCG@10"], IDS["dev"]) for p in PATHS])) for w in WS}
    dev_curve[c] = curve
    CHOSEN[c] = max(WS, key=lambda w: (round(curve[w], 12), -w))   # a tie goes to the smaller w
    print(f"{c}: chosen w = {CHOSEN[c]} (dev mean nDCG@10 {curve[CHOSEN[c]]:.4f}; w = 0 gives {curve[0.0]:.4f}, w = 1 gives {curve[1.0]:.4f})", flush=True)
if not ARGS.skip_known_check:
    assert CHOSEN["F1S1"] == 0.5, f"F1S1: the dev rule gives w = {CHOSEN['F1S1']}, the earlier plan recorded 0.5"

PQ = {(c, p): per_query(c, "test", p, CHOSEN[c])["nDCG@10"] for c in CELLS for p in PATHS}
if not ARGS.skip_known_check:
    assert abs(mean(PQ[("F1S1", "R")], IDS["test"]) - 0.4649) < 0.0005, "F1S1 on R should reproduce results/pipeline_compare.md (0.4649)"


def contrast(a, b, path):
    """per-query nDCG@10 of cell a minus cell b at their own weights"""
    d = np.array([PQ[(a, path)][q] - PQ[(b, path)][q] for q in IDS["test"]])
    base = mean(PQ[(b, path)], IDS["test"])
    return {"a": mean(PQ[(a, path)], IDS["test"]), "b": base, "change": float(d.mean()), "rel": float(d.mean() / base), "better": int((d > 1e-12).sum()),
            "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}


def table(rows, head_a="trained", head_b="reference"):
    res = [(lab, p, contrast(a, b, p)) for lab, a, b, p in rows]
    holm = holm_adjust([r["p"] for _, _, r in res])
    L = [f"| Contrast | Path | {head_b} | {head_a} | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for (lab, p, r), h in zip(res, holm):
        L.append(f"| {lab} | {p} | {r['b']:.4f} | {r['a']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, res, holm


AT1_DEF = [("train the finder, sorter untrained (F1S0 vs F0S0)", "F1S0", "F0S0"), ("train the finder, sorter trained (F1S1 vs F0S1)", "F1S1", "F0S1"),
           ("train the sorter, finder untuned (F0S1 vs F0S0)", "F0S1", "F0S0"), ("train the sorter, finder trained (F1S1 vs F1S0)", "F1S1", "F1S0")]
AT1, r1, h1 = table([(lab, a, b, p) for lab, a, b in AT1_DEF for p in PATHS])
AT2, r2, h2 = table([("both trained against neither (F1S1 vs F0S0)", "F1S1", "F0S0", p) for p in PATHS])
inter, res3 = {}, []
for p in PATHS:
    d = np.array([(PQ[("F1S1", p)][q] - PQ[("F0S1", p)][q]) - (PQ[("F1S0", p)][q] - PQ[("F0S0", p)][q]) for q in IDS["test"]])
    res3.append((p, float(d.mean()), int((d > 1e-12).sum()), int((d < -1e-12).sum()), sign_flip_p(d)))
h3 = holm_adjust([r[4] for r in res3])
AT3 = ["| Path | interaction (mean per query) | positive / negative queries | p (rand) | p (Holm) |", "|---|---|---|---|---|"]
for (p, m, pos, neg, pv), h in zip(res3, h3):
    AT3.append(f"| {p} | {m:+.4f} | {pos} / {neg} | {fmt_p(pv)} | {h:.3g} |")
AT3 += ["", f"{sum(h < 0.05 for h in h3)} of {len(h3)} comparisons significant after Holm."]

idx = lambda lab_i, p: r1[lab_i * 3 + PATHS.index(p)]   # noqa: E731  (AT1 row of contrast lab_i on path p)
fin_ok = all(idx(i, "R")[2]["change"] > 0 and h1[i * 3] < 0.05 for i in (0, 1))
sor_ok = all(idx(i, "R")[2]["change"] > 0 and h1[i * 3] < 0.05 for i in (2, 3))

# ---------------------------------------------------------------- descriptive tables
mt = lambda c, p, w, m="nDCG@10": mean(per_query(c, "test", p, w)[m], IDS["test"])   # noqa: E731
T_cells = ["| Cell (finder + sorter) | w | R | A | B | R@10 (R) | R@50 (R), the candidate ceiling |", "|---|---|---|---|---|---|---|"]
for c in CELLS:
    T_cells.append(f"| {c} | {CHOSEN[c]} | " + " | ".join(f"{mt(c, p, CHOSEN[c]):.4f}" for p in PATHS) + f" | {mt(c, 'R', CHOSEN[c], 'R@10'):.3f} | {mt(c, 'R', CHOSEN[c], 'R@50'):.3f} |")
T_alone = ["| Cell | finder alone (w = 0) R / A / B | sorter alone (w = 1) R / A / B | fixed w = 0.5 R / A / B |", "|---|---|---|---|"]
for c in CELLS:
    T_alone.append(f"| {c} | " + " | ".join(" / ".join(f"{mt(c, p, w):.4f}" for p in PATHS) for w in (0.0, 1.0, 0.5)) + " |")
dec = {p: (mt("F1S0", p, CHOSEN["F1S0"]) - mt("F0S0", p, CHOSEN["F0S0"]),            # finder step, sorter untrained
          mt("F0S1", p, CHOSEN["F0S1"]) - mt("F0S0", p, CHOSEN["F0S0"]))              # sorter step, finder untuned
       for p in PATHS}
T_dec = ["| Path | total gain F1S1 - F0S0 | finder step (F1S0 - F0S0) | sorter step (F0S1 - F0S0) | interaction (the rest) |", "|---|---|---|---|---|"]
for p in PATHS:
    tot = mt("F1S1", p, CHOSEN["F1S1"]) - mt("F0S0", p, CHOSEN["F0S0"])
    T_dec.append(f"| {p} | {tot:+.4f} | {dec[p][0]:+.4f} | {dec[p][1]:+.4f} | {tot - dec[p][0] - dec[p][1]:+.4f} |")
T_curve = ["| w | " + " | ".join(str(w) for w in WS) + " |", "|---|" + "---|" * len(WS)] + [f"| {c} | " + " | ".join(f"{dev_curve[c][w]:.4f}" for w in WS) + " |" for c in CELLS]

exp1 = mt("F1S0", "R", CHOSEN["F1S0"]) > mt("F0S1", "R", CHOSEN["F0S1"])
exp2 = all(r[2]["change"] > 0 for r in r1)
exp3 = res3[0][1] < 0
exp4 = mt("F0S0", "R", CHOSEN["F0S0"]) - mt("F0S0", "R", 0.0)

L = ["# 2x2 attribution: finder (embedding) against sorter (re-ranker)", "", "Generated by `scripts/attribution_study.py`. Do not edit by hand.", "",
     "Plan fixed in `docs/decisions.md` (2026-11-29, \"2x2 attribution of the gain\") before the script was written or run. No model is run here: the script reads the saved candidates and re-ranker scores of the four cells. "
     "Finder F0 = untuned gte, F1 = D-EN-ALL (mean of 3 seeds); sorter S0 = untrained `bge-reranker-v2-m3`, S1 = the fine-tuned re-ranker (epoch 2). Whole statute, English statutes, top 50 candidates, all 836 test queries. "
     "Each cell's blend weight w was chosen on the dev queries by the same rule (best mean dev nDCG@10 over R, A, B, a tie goes to the smaller w); w is the sorter's share. "
     "Paired randomisation test (100,000 sign flips, seed 0), a separate Holm per family.", "",
     "## Test: mean nDCG@10 of every cell (blend at the cell's own w)", ""] + T_cells + ["",
     "The last column is the share of queries whose answer is inside the 50 candidates at all (recall at 50): it is the most any sorter can reach on that finder.", "",
     "## Test: finder alone, sorter alone and a fixed weight (descriptive, a check that the weight rule does not decide the answer)", ""] + T_alone + ["",
     "## Test: where the total gain comes from (descriptive; the three parts add up to the total)", ""] + T_dec + ["",
     "## Dev curves of the blend weight (mean nDCG@10 over R, A, B; w = 0 finder alone, w = 1 sorter alone)", ""] + T_curve + ["",
     "## AT1 (12): four single-step contrasts, all 836 test queries", ""] + AT1 + ["",
     "## AT2 (3): both trained against neither", ""] + AT2 + ["",
     "## AT3 (3): interaction, (F1S1 - F0S1) - (F1S0 - F0S0), tested against zero", "",
     "A negative value means the two trainings overlap (part of what one fixes the other fixes too); positive means they reinforce each other; zero means the gains simply add.", ""] + AT3 + ["",
     f"**Pass rules (written in advance).** \"Training the finder helps\" = positive change and Holm < 0.05 on R in both finder contrasts of AT1: **{'YES' if fin_ok else 'NO'}**. "
     f"\"Training the sorter helps\" = the same in both sorter contrasts: **{'YES' if sor_ok else 'NO'}**.", "",
     "**Expectations written before the run (guesses), against the result:**",
     f"1. Training the finder gives the larger share (F1S0 above F0S1 on R): **{'held' if exp1 else 'did not hold'}** ({mt('F1S0', 'R', CHOSEN['F1S0']):.4f} against {mt('F0S1', 'R', CHOSEN['F0S1']):.4f}).",
     f"2. Both trainings help in every contrast (all 12 changes positive): **{'held' if exp2 else 'did not hold'}**.",
     f"3. The interaction is negative on R: **{'held' if exp3 else 'did not hold'}** ({res3[0][1]:+.4f}).",
     f"4. The untrained sorter adds only about +0.02 on the untuned finder (blend minus finder alone on R, F0S0): **{exp4:+.4f}**.", "",
     "## Caveats (to repeat wherever these numbers are used)", "",
     "- One seed for the sorter and one epoch choice (epoch 2 of 2 tried). F1 is a 3-seed ensemble and F0 a single model, a small advantage for F1 (about 0.008 on R).",
     "- A weak finder has a low recall at 50 (see the table above), which caps any sorter: part of the \"finder effect\" is the sorter being given better candidates. This is the design of the experiment, not a flaw, but it means the finder and sorter effects are not independent.",
     "- The attribution is for this recipe and this order of the stages; the interaction term says how far the parts add up. It is not a statement about fine-tuning in general.",
     "- gte was chosen on test scores earlier; train and test questions share 98% of their statutes; path E is not part of this study."]
ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("## Test: mean nDCG@10 of every cell (blend at the cell's own w)"):L.index("## Dev curves of the blend weight (mean nDCG@10 over R, A, B; w = 0 finder alone, w = 1 sorter alone)")]))
print(f"\nfinder helps: {fin_ok}   sorter helps: {sor_ok}\nwritten to {ARGS.out}")
