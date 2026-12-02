"""Micro and macro F1 at the top k statutes, in the way of the ILSIC paper (arXiv 2602.00881, section 4.1 and 4.3, table 3).

Prediction of a query = its top k statutes. k is chosen on the 826 DEV queries, per model, on the English path R: the k from 1 to 10 with the highest
micro F1 (a tie goes to the smaller k); the paper does not say which metric picked k, so the whole dev and test curves are printed too. The same k is
then used on the other paths (A, B, E) and on the test set, which is looked at once.
  micro   counts pooled over all queries: P = TP / (k * N), R = TP / (all gold labels), F1 = harmonic mean of P and R
  macro   (the paper's macro, read from its table: macro P equals micro P for BM25, SBERT and SAILER, which only happens if macro = the mean over
          QUERIES of the per-query P, R, F1) per-query F1 = 2 * TP / (k + number of gold statutes), averaged over the queries
  macro-S (the paper's sentence "equal weight to each statute") mean over statutes of F1_s = 2 * TP_s / (predicted_s + gold_s), over the statutes
          that occur in the gold labels or in the predictions
Plan and rules: docs/decisions.md, 2026-11-28 row. No significance test (user decision). Reads the vectors in data/processed/enc_ft (made on Kaggle,
see scripts/finetune_study.py) and our BM25 test runs in runs/ (used only at the paper's k = 5, as a check of this code against the paper's 3.81 / 3.84).
Writes results/f1_study.md. Needs numpy, ir_measures and chromadb (the project environment).

Usage: python scripts/f1_study.py [--enc-dir data/processed/enc_ft] [--out FILE]
"""
import argparse
from collections import Counter
from pathlib import Path

import ir_measures
import numpy as np

from vector_store import statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--enc-dir", type=Path, default=PROCESSED / "enc_ft")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "f1_study.md")
ARGS = ap.parse_args()
VARIANTS, SEEDS, KS = ["D-EN", "D-GU", "D-MIX"], [42, 43, 44], list(range(1, 11))
PATHS = {"R": ("en", "en"), "A": ("gu2en", "en"), "B": ("gu", "en"), "E": ("gu", "gu")}
PAPER = [  # ILSIC paper, table 3, ILSIC-Lay test, in %; transcribed from the HTML version (precision m, mu; recall m, mu; F1 m, mu) and its k
    ("BM25 (paper, k=5)", (2.81, 2.81, 7.79, 6.05, 3.81, 3.84)),
    ("SBERT all-mpnet-base-v2 (paper, k=3)", (8.05, 8.05, 13.94, 10.24, 9.19, 9.02)),
    ("SAILER (paper, k=6)", (4.37, 4.37, 13.45, 10.92, 6.03, 6.24)),
]


def gold_of(name):
    g = {}
    for q in ir_measures.read_trec_qrels(str(PROCESSED / name)):
        if q.relevance > 0:
            g.setdefault(q.query_id, set()).add(q.doc_id)
    return g


GOLD = {"test": gold_of("qrels_test.txt"), "dev": gold_of("qrels_dev.txt")}
ALL = sorted(GOLD["test"])
FAM = sorted(set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split()))
DEV = sorted(GOLD["dev"])
assert (len(ALL), len(FAM), len(DEV)) == (836, 323, 826)


def metrics(top, gold, ids):
    """top {qid: [statute ids best first, exactly k]} -> dict of micro P R F, macro (query mean) P R F, macro-S F"""
    tp = {q: len(set(top[q]) & gold[q]) for q in ids}
    n_pred = {q: len(top[q]) for q in ids}
    n_gold = {q: len(gold[q]) for q in ids}
    TP, NP, NG = sum(tp.values()), sum(n_pred.values()), sum(n_gold.values())
    out = {"mP": TP / NP, "mR": TP / NG, "mF": 2 * TP / (NP + NG)}
    out["MP"] = float(np.mean([tp[q] / n_pred[q] for q in ids]))
    out["MR"] = float(np.mean([tp[q] / n_gold[q] for q in ids]))
    out["MF"] = float(np.mean([2 * tp[q] / (n_pred[q] + n_gold[q]) for q in ids]))
    pred_s, gold_s, tp_s = Counter(), Counter(), Counter()
    for q in ids:
        pred_s.update(top[q]); gold_s.update(gold[q]); tp_s.update(set(top[q]) & gold[q])
    stat = set(pred_s) | set(gold_s)
    out["SF"] = float(np.mean([2 * tp_s[s] / (pred_s[s] + gold_s[s]) for s in stat]))
    out["n_statutes"] = len(stat)
    return out


_corpus = {}


def corpus(d, c):
    if (str(d), c) not in _corpus:
        vec = np.load(d / f"{c}_limit_statutes.npy").astype(np.float32)
        sids = [l.rstrip("\n").split("\t")[1] for l in open(d / f"{c}_limit_chunks.tsv", encoding="utf-8")][1:]
        assert len(sids) == len(vec)
        _corpus[(str(d), c)] = (vec, sids)
    return _corpus[(str(d), c)]


def search(d, split, qs, c):
    prefix = "dev_" if split == "dev" else ""
    q = np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32)
    qids = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
    assert sorted(qids) == (DEV if split == "dev" else ALL)
    vec, sids = corpus(d, c)
    ranking = statute_ranking(q @ vec.T, sids, depth=max(KS), rule="best")
    return {qids[i]: [s for s, _ in hits] for i, hits in ranking.items()}


def read_run(path):
    r = {}
    for line in open(path, encoding="utf-8"):
        q, _, d, rank, _, _ = line.split()
        r.setdefault(q, []).append((int(rank), d))
    return {q: [d for _, d in sorted(v)] for q, v in r.items()}


def cut(rank, k):
    return {q: v[:k] for q, v in rank.items()}


# ---------------------------------------------------------------- rankings of every model
ranks = {}   # (source, split, path) -> {qid: [top 10 statutes]}
sources = {"gte": ARGS.enc_dir / "gte"} | {f"{v}_s{s}": ARGS.enc_dir / f"{v}_s{s}" for v in VARIANTS for s in SEEDS}
for name, d in sources.items():
    for split, plist in (("test", "RABE"), ("dev", "RAB")):
        for p in plist:
            qs, c = PATHS[p]
            ranks[(name, split, p)] = search(d, split, qs, c)
    print(f"{name}: searched", flush=True)


def seeds_of(v):
    return [v] if v == "gte" else [f"{v}_s{s}" for s in SEEDS]


def score(v, split, path, k, ids, gold):
    """metrics of variant v at k: mean over its seeds (and the range of micro F1 over the seeds)"""
    ms = [metrics(cut(ranks[(src, split, path)], k), gold, ids) for src in seeds_of(v)]
    keys = ("mP", "mR", "mF", "MP", "MR", "MF", "SF")
    out = {x: float(np.mean([m[x] for m in ms])) for x in keys}
    out["mF_min"], out["mF_max"] = min(m["mF"] for m in ms), max(m["mF"] for m in ms)
    return out


MODELS = ["gte"] + VARIANTS
NAME = lambda v: "untuned gte" if v == "gte" else v

# ---------------------------------------------------------------- k on dev
dev_curve = {v: {k: score(v, "dev", "R", k, DEV, GOLD["dev"]) for k in KS} for v in MODELS}
best_k = {v: min(KS, key=lambda k: (-round(dev_curve[v][k]["mF"], 12), k)) for v in MODELS}
print("k chosen on dev (path R, micro F1):", best_k)

# ---------------------------------------------------------------- BM25 check against the paper
bm25 = {}
for label, f in (("our BM25, masked + spacing fix (R path)", "bm25_en_masked_spacefix_test.txt"), ("our BM25, raw English queries", "bm25_en_test.txt")):
    r = read_run(ROOT / "runs" / f)
    assert set(r) == set(ALL), f
    bm25[label] = metrics(cut(r, 5), GOLD["test"], ALL)

pc = lambda x: f"{100 * x:.2f}"
L = ["# Micro and macro F1 at the top k statutes (the ILSIC paper's evaluation)", "",
     "Generated by `scripts/f1_study.py`. Do not edit by hand. Plan and rules: `docs/decisions.md`, 2026-11-28.", "",
     "The prediction of a query is its top **k** statutes. **micro** = counts pooled over all queries. **macro** = the mean over queries of the per-query precision, recall and F1 "
     "(read from the paper's own table: its macro precision equals its micro precision for BM25, SBERT and SAILER, which only happens with a per-query average). "
     "**macro-S** = the mean over statutes of the per-statute F1 (the paper's sentence \"equal weight to each statute\"; over the statutes that occur in the gold labels or in the predictions). "
     "All numbers are in %. Test = 836 queries (as the paper) unless stated; no significance test. The paper does not say which metric picked its k; here k is the one with the best micro F1 on the 826 dev queries, "
     "per model, on path R, and the full curves are below.", "",
     "## 1. k chosen on dev (path R, micro F1, mean of the 3 seeds)", "",
     "| Model | " + " | ".join(f"k={k}" for k in KS) + " | chosen k |", "|---|" + "---|" * (len(KS) + 1)]
for v in MODELS:
    L.append(f"| {NAME(v)} | " + " | ".join(pc(dev_curve[v][k]["mF"]) for k in KS) + f" | **{best_k[v]}** |")


def row(label, m):
    return f"| {label} | {pc(m['mP'])} | {pc(m['mR'])} | {pc(m['mF'])} | {pc(m['MP'])} | {pc(m['MR'])} | {pc(m['MF'])} | {pc(m['SF'])} |"


HEAD = "| Model | micro P | micro R | micro F1 | macro P | macro R | macro F1 | macro-S F1 |\n|---|---|---|---|---|---|---|---|"
L += ["", "## 2. Check of this code against the paper: BM25 at the paper's k = 5, all 836 test queries", "",
      "Our BM25 runs have no dev run, so they are scored at the paper's k only. They need not match the paper (other BM25 settings, other query masking), but they should be in the same range as its BM25 (macro F1 3.81, micro F1 3.84). "
      "Also, for a fixed k, macro P must equal micro P in this code, as in the paper's table.", "", HEAD]
for label, vals in PAPER[:1]:
    L.append(f"| {label} | {vals[1]:.2f} | {vals[3]:.2f} | {vals[5]:.2f} | {vals[0]:.2f} | {vals[2]:.2f} | {vals[4]:.2f} | not given |")
for label, m in bm25.items():
    L.append(row(label + ", k=5", m))
    assert abs(m["mP"] - m["MP"]) < 1e-9, "macro P must equal micro P at a fixed k"
L += ["", "(macro P = micro P holds for our BM25 at fixed k, as it does in the paper's table: the evidence for reading the paper's macro as a per-query average.)"]

for title, ids, gold, split in (("3. Headline: all 836 test queries, k chosen on dev, path R", ALL, GOLD["test"], "test"),
                               ("4. The 323 family test queries, k chosen on dev, path R", FAM, GOLD["test"], "test")):
    L += ["", f"## {title}", "", "Reference rows from the paper (table 3, ILSIC-Lay test, all 836 queries) first; precision, recall and F1, macro then micro in the paper's order, reordered here as micro then macro."
          if split == "test" and ids is ALL else "", "", HEAD]
    if ids is ALL:
        for label, vals in PAPER:
            L.append(f"| {label} | {vals[1]:.2f} | {vals[3]:.2f} | {vals[5]:.2f} | {vals[0]:.2f} | {vals[2]:.2f} | {vals[4]:.2f} | not given |")
    for v in MODELS:
        m = score(v, split, "R", best_k[v], ids, gold)
        L.append(row(f"{NAME(v)}, k={best_k[v]}" + ("" if v == "gte" else f" (micro F1 range over seeds {pc(m['mF_min'])} to {pc(m['mF_max'])})"), m))

for ids, nm in ((ALL, "all 836 test queries"), (FAM, "the 323 family test queries")):
    L += ["", f"## 5. All paths at the dev-chosen k ({nm})", "", "The language question: the same k (chosen on dev for R) on every path. micro F1 / macro F1 / macro-S F1.", "",
          "| Model | k | R | A | B | E |", "|---|---|---|---|---|---|"]
    for v in MODELS:
        cells = []
        for p in "RABE":
            m = score(v, "test", p, best_k[v], ids, GOLD["test"])
            cells.append(f"{pc(m['mF'])} / {pc(m['MF'])} / {pc(m['SF'])}")
        L.append(f"| {NAME(v)} | {best_k[v]} | " + " | ".join(cells) + " |")

L += ["", "## 6. Test curves over k (all 836 queries, path R, micro F1 / macro F1)", "", "| Model | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
for v in MODELS:
    cells = []
    for k in KS:
        m = score(v, "test", "R", k, ALL, GOLD["test"])
        cells.append(f"{pc(m['mF'])} / {pc(m['MF'])}")
    L.append(f"| {NAME(v)} | " + " | ".join(cells) + " |")

L += ["", "## Caveats", "",
      "- The paper's k, formulas and the metric that chose k are not stated; the choices here are in `docs/decisions.md` (2026-11-28). The paper's values were transcribed from its HTML version and are internally consistent (micro F1 = harmonic mean of micro P and R), but should be re-checked against the PDF before they are quoted.",
      "- Our R path uses masked English queries with the spacing fix; the paper's queries were masked with another tool. The paper's SBERT is the off-the-shelf all-mpnet-base-v2; our models are gte-multilingual-base, and D-EN, D-GU and D-MIX were fine-tuned on the train queries of this dataset (family-law subset), so the comparison with the paper's baselines is not like for like.",
      "- At a fixed k, F1 is low by construction: 46% of the test questions have exactly one gold statute (mean 2.36). nDCG@10 stays the main measure of the ranking.",
      "- micro F1 is dominated by the popular statutes (498A, CrPC 125, HMA 13); macro-S shows how the rare statutes fare.",
      "- No significance test was run (decision of 2026-11-28); differences of a point or two between models are within the seed range shown in section 3.",
      "- gte-multilingual-base was chosen on test scores; k was chosen on dev only."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("## ") or l.startswith("| untuned") or l.startswith("| D-") or l.startswith("| our BM25") or l.startswith("| BM25") or l.startswith("| SBERT")))
print(f"\n{ARGS.out}: written")
