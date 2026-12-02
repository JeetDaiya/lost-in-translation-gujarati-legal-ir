"""Popularity prior (PP): a bonus for statutes that are frequent in the training labels, added to the blended score of the CF pipeline. Local, no model is run. Writes results/popularity_prior.md.

Plan fixed in docs/decisions.md (2026-12-01, "Popularity prior (PP)") before this script was written or run.
  Base pipeline = CF pipeline (C2 candidates + fine-tuned re-ranker, w = 0.5, see results/cf_pipeline.md); files: data/processed/cf_cands/ and data/processed/cf_out/.
  prior(s) = log(1 + number of train queries that list s)   (data/processed/qrels_train.txt only; nothing from dev or test)
  score = (1 - w) * z(first stage) + w * z(re-ranker) + lambda * z(prior), z = per-query z-score over the 50 candidates; w = 0.5 fixed; lambda in {0, 0.1, ..., 1}
  lambda chosen on dev: best mean dev nDCG@10 over R, A, B; a tie goes to the smaller lambda. lambda = 0 must reproduce the CF pipeline (0.4893 / 0.4863 / 0.4495, within 0.0005).
  Families (test, paired randomisation test, 100,000 sign flips, seed 0, separate Holm per family): PP1 (3) R, A, B on all 836; PP2 (6) the same on family 323 / non-family 513.
  Pass rule: "the popularity prior helps" = positive change and Holm < 0.05 on path B in PP1.
Descriptive: dev curve of lambda, Hit@1 / Hit@5, language gap, the candidates ranked by the prior alone, the 40 hand-written queries.

Usage: ../venv/bin/python scripts/popularity_prior_study.py
"""
import json
from collections import Counter
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import Success, nDCG

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "popularity_prior.md"
CANDS, SCORES = PROC / "cf_cands", PROC / "cf_out"
N_PERM, SEED, W = 100_000, 0, 0.5
LAMS = [round(0.1 * i, 1) for i in range(11)]
PATHS = "RAB"
MEASURES = [nDCG @ 10, Success @ 1, Success @ 5]
KNOWN_CF = {"R": 0.4893, "A": 0.4863, "B": 0.4495}   # results/cf_pipeline.md

qrels = {"test": list(ir_measures.read_trec_qrels(str(PROC / "qrels_test.txt"))), "dev": list(ir_measures.read_trec_qrels(str(PROC / "qrels_dev.txt")))}
qrels["hand"] = qrels["test"]
IDS = {sp: sorted({q.query_id for q in qrels[sp]}) for sp in ("test", "dev")}
FAM = sorted(set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(IDS["test"]) - set(FAM))
assert (len(IDS["test"]), len(IDS["dev"]), len(FAM), len(NONFAM)) == (836, 826, 323, 513)

# ---------------------------------------------------------------- the prior, from the train labels only
train_rows = [l.split() for l in (PROC / "qrels_train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
train_q = {r[0] for r in train_rows}
assert len(train_rows) == 14057 and len(train_q) == 6465 and all(q.startswith("train-") for q in train_q), "the train qrels differ from the recorded 6,465 queries / 14,057 labels"
assert not train_q & (set(IDS["test"]) | set(IDS["dev"])), "a dev or test query id is in the train qrels"
COUNT = Counter(r[2] for r in train_rows if int(r[3]) > 0)
PRIOR = lambda s: np.log1p(COUNT.get(s, 0))   # noqa: E731
top = COUNT.most_common(5)


def zscore(x):
    s = x.std(axis=1, keepdims=True)
    return (x - x.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def load(split, path):
    rows = [json.loads(l) for l in open(CANDS / f"cands_{split}_{path}.jsonl", encoding="utf-8")]
    z = np.load(SCORES / f"scores_{split}_{path}.npz")
    qids = [r["query_id"] for r in rows]
    assert qids == [str(q) for q in z["query_ids"]] and all(r["candidates"] == [str(c) for c in cs] for r, cs in zip(rows, z["candidates"])), f"{split}_{path}: candidates differ from the scores"
    first = np.array([r["first_stage"] for r in rows], dtype=np.float64)
    assert first.shape == z["scores"].shape and first.shape[1] == 50
    prior = np.array([[PRIOR(s) for s in r["candidates"]] for r in rows], dtype=np.float64)
    return {"qids": qids, "cand": [r["candidates"] for r in rows], "first": zscore(first), "rr": zscore(z["scores"].astype(np.float64)), "prior": zscore(prior)}


SPLIT_PATHS = {"dev": PATHS, "test": PATHS, "hand": "AB"}
DATA = {(sp, p): load(sp, p) for sp, ps in SPLIT_PATHS.items() for p in ps}


def per_query(split, path, lam, prior_only=False):
    d = DATA[(split, path)]
    score = d["prior"] if prior_only else (1 - W) * d["first"] + W * d["rr"] + lam * d["prior"]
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


# ---------------------------------------------------------------- choose lambda on dev
CURVE = {lam: float(np.mean([mean(per_query("dev", p, lam)["nDCG@10"]) for p in PATHS])) for lam in LAMS}
LAM = max(LAMS, key=lambda l: (round(CURVE[l], 12), -l))
print(f"chosen lambda = {LAM} (dev mean nDCG@10 {CURVE[LAM]:.4f}; lambda = 0 gives {CURVE[0.0]:.4f})", flush=True)

# ---------------------------------------------------------------- test
BASE = {p: per_query("test", p, 0.0) for p in PATHS}
WITH = {p: per_query("test", p, LAM) for p in PATHS}
ONLY = {p: per_query("test", p, 0.0, prior_only=True) for p in PATHS}
for p in PATHS:
    got = mean(BASE[p]["nDCG@10"])
    assert abs(got - KNOWN_CF[p]) < 0.0005, f"lambda = 0 on path {p}: {got:.4f} differs from the CF pipeline's {KNOWN_CF[p]}"


def compare(path, ids):
    old, new = BASE[path]["nDCG@10"], WITH[path]["nDCG@10"]
    d = np.array([new[q] - old[q] for q in ids])
    b = mean(old, ids)
    return {"old": b, "new": mean(new, ids), "change": float(d.mean()), "rel": float(d.mean() / b), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}


def family(rows):
    res = [(lab, p, compare(p, ids)) for lab, p, ids in rows]
    holm = holm_adjust([r["p"] for _, _, r in res])
    L = ["| Subset | Path | CF pipeline (lambda = 0) | with the prior | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for (lab, p, r), h in zip(res, holm):
        L.append(f"| {lab} | {p} | {r['old']:.4f} | {r['new']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, res, holm


PP1, r1, h1 = family([("all 836", p, IDS["test"]) for p in PATHS])
PP2, r2, h2 = family([(f"{lab} ({len(ids)})", p, ids) for lab, ids in (("family", FAM), ("non-family", NONFAM)) for p in PATHS])
pb = r1[PATHS.index("B")][2]
PASS = pb["change"] > 0 and h1[PATHS.index("B")] < 0.05
print("PP1:", "; ".join(f"{p} {r['old']:.4f} -> {r['new']:.4f} ({r['rel']:+.1%}, Holm {h:.3g})" for (_, p, r), h in zip(r1, h1)))
print("pass rule:", "YES" if PASS else "NO", flush=True)


def hits(pq, ids):
    return f"{100 * mean(pq['Success@1'], ids):.1f} / {100 * mean(pq['Success@5'], ids):.1f}"


def gap(pqs, ids):
    r_, b_ = mean(pqs["R"]["nDCG@10"], ids), mean(pqs["B"]["nDCG@10"], ids)
    return f"{(r_ - b_) / r_:.1%}"


# ---------------------------------------------------------------- report
subsets = [("all 836", IDS["test"]), (f"family {len(FAM)}", FAM), (f"non-family {len(NONFAM)}", NONFAM)]
O = ["# Popularity prior on the CF pipeline", "", "Generated by `scripts/popularity_prior_study.py`. Do not edit by hand.", "",
     "Plan fixed in `docs/decisions.md` (2026-12-01, \"Popularity prior (PP)\") before this script was written or run. Nothing is trained or scored here: the script reads the CF pipeline's candidates and re-ranker scores (`data/processed/cf_cands/`, `data/processed/cf_out/`).", "",
     "**Prior** of a statute = log(1 + the number of the 6,465 train queries that list it), taken from `qrels_train.txt` only (no dev or test query is in that file: checked). Per query it is z-scored over the 50 candidates like the other two lists. **Score** = (1 - w) * first stage + w * re-ranker + lambda * prior, with w = 0.5 fixed (the CF pipeline's weight) and lambda chosen on dev (best mean dev nDCG@10 over R, A, B, a tie goes to the smaller lambda). lambda = 0 is the CF pipeline and reproduces its recorded test numbers (0.4893 / 0.4863 / 0.4495). The prior only re-orders the 50 candidates, so recall at 50 does not change. Test: paired randomisation test (100,000 sign flips, seed 0), Holm within each family.", "",
     "The five most frequent statutes in the train labels: " + ", ".join(f"{s} ({c})" for s, c in top) + f"; {len(COUNT)} distinct statutes occur in the train labels.", "",
     "## 1. Dev curve of lambda (mean nDCG@10 over R, A, B; lambda = 0 is the CF pipeline)", "",
     "| lambda | " + " | ".join(f"{l:.1f}" for l in LAMS) + " |", "|---|" + "---|" * len(LAMS),
     "| dev nDCG@10 | " + " | ".join(f"{CURVE[l]:.4f}" for l in LAMS) + " |", "", f"Chosen on dev: **lambda = {LAM}**.", "",
     "## PP1 (3): with the prior against without it, all 836 test queries", ""] + PP1 + [
     "", f"**Pass rule (written in advance): \"the popularity prior helps\" = positive change and Holm < 0.05 on path B in PP1.** Result: **{'YES' if PASS else 'NO'}** (path B: change {pb['change']:+.4f}, Holm {h1[PATHS.index('B')]:.3g}).", "",
     "## PP2 (6): the same on the family and non-family test queries", ""] + PP2 + [
     "", "## Hit@1 / Hit@5 (the share of questions, in %, with a correct statute in the top 1 / top 5; descriptive)", "",
     "| Subset | Pipeline | R | A | B |", "|---|---|---|---|---|"]
for lab, ids in subsets:
    O.append(f"| {lab} | CF pipeline | " + " | ".join(hits(BASE[p], ids) for p in PATHS) + " |")
    O.append(f"| {lab} | with the prior | " + " | ".join(hits(WITH[p], ids) for p in PATHS) + " |")
O += ["", "## The 50 candidates ranked by the prior alone (descriptive: how much the popularity of the statute explains by itself)", "",
      "| Subset | R | A | B |", "|---|---|---|---|"]
for lab, ids in subsets:
    O.append(f"| {lab}: prior only | " + " | ".join(f"{mean(ONLY[p]['nDCG@10'], ids):.4f}" for p in PATHS) + " |")
    O.append(f"| {lab}: CF pipeline | " + " | ".join(f"{mean(BASE[p]['nDCG@10'], ids):.4f}" for p in PATHS) + " |")
O += ["", "## The language gap after the blend (R minus B as a share of R; descriptive)", "", "| Subset | CF pipeline | with the prior |", "|---|---|---|"]
for lab, ids in subsets:
    O.append(f"| {lab} | {gap(BASE, ids)} | {gap(WITH, ids)} |")
O += ["", "## The 40 hand-written Gujarati queries (descriptive, n = 40; one question = 2.5 points of Hit@k)", "", "A = back-translation to English, B = the Gujarati text.", "",
      "| Pipeline | Path | nDCG@10 | Hit@1 | Hit@5 |", "|---|---|---|---|---|"]
for p in "AB":
    for name, lam in (("CF pipeline", 0.0), ("with the prior", LAM)):
        pq = per_query("hand", p, lam)
        O.append(f"| {name} | {p} | {mean(pq['nDCG@10']):.4f} | {100 * mean(pq['Success@1']):.1f} | {100 * mean(pq['Success@5']):.1f} |")
O += ["", "## Caveats (to repeat wherever these numbers are used)", "",
      "- The prior is learned from the training labels, and 98% of the test questions' correct statutes occur in the training pairs. Part of any gain is therefore the train/test label overlap (statutes that are common in training are common in the test set too), not a better understanding of the question. It would not carry over to a new set of laws, or to real users whose problems are distributed differently.",
      "- A prior favours frequent statutes and can push a rare correct statute down; the family / non-family table shows where that happens.",
      "- w = 0.5 was not re-tuned with the prior; lambda was chosen on dev only; one re-ranker, one seed; K = 50 caps recall; gte was chosen on test scores; the Gujarati train and test questions come from one translator (the hand-written 40 are the only check, n = 40, untested).",
      "- The headline pipeline stays the CF pipeline without the prior unless a report shows both."]
OUT.write_text("\n".join(O) + "\n", encoding="utf-8")
print(f"{OUT}: written")
