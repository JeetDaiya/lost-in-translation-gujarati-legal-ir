"""Hand-written Gujarati queries (H) against the machine-translated ones (MT), on the same 40 test queries.

H = the 40 queries the team translated by hand (data/processed/queries_hand_gu.tsv, IDs in hand_test_ids.txt).
MT = the same 40 queries from the machine-translated test set (queries_test_gu.tsv); their runs already exist for
all 836 test queries, so they are simply cut to these 40 IDs.
R = the English reference run (masked, spacing fixed), also cut to the 40.
Strategies, for e5-base, e5-large, bge-m3 and gte-multilingual-base:
  A = Gujarati translated to English (IndicTrans2 1B), English statutes   (runs dense_<m>_gu2en_1B / dense_<m>_hand_gu2en_1B)
  B = Gujarati against the English statutes                               (dense_<m>_gu / dense_<m>_hand_gu)
  E = Gujarati against the Gujarati statutes                              (dense_<m>_gu_gustat / dense_<m>_hand_gu_gustat)

Confirmatory comparisons (fixed in docs/decisions.md BEFORE the hand-written runs existed), Holm-adjusted together:
  4 models x 3 strategies: H against MT (does hand-written Gujarati behave like machine-made Gujarati?)  = 12
  4 models x 3 strategies: H against R  (the language gap with hand-written Gujarati)                    = 12
  4 models: A against B, both H                                                                          =  4
  total 28. The test is a paired randomisation test (sign flips, 100,000 permutations, seed 0) on per-query nDCG@10.
Exploratory (own Holm, not used for claims): every Reciprocal Rank Fusion (k=60, depth 100) of a B or A run with
an E run in which gte-multilingual-base is on either side, for H, with the same fusion on MT shown beside it.

Reads runs/dense_*.txt (the 12 new hand runs and truncation files, plus the existing MT and R runs),
data/processed/{qrels_test.txt,hand_test_ids.txt,family_test_ids.txt}.
Writes results/dense_hand_queries.md. Needs ir_measures and numpy (the project environment).

Usage: python scripts/evaluate_hand.py
"""
import json
import sys
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import AP, RR, R, nDCG

from fuse import fuse, read_run
from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "results" / "dense_hand_queries.md"
N_PERM, SEED = 100_000, 0

MODELS = {"e5-base": "e5base", "e5-large": "e5large", "bge-m3": "bgem3", "gte": "gte"}
STRATS = ("A", "B", "E")
MT_RUN = {"A": "dense_{}_gu2en_1B", "B": "dense_{}_gu", "E": "dense_{}_gu_gustat"}
H_RUN = {"A": "dense_{}_hand_gu2en_1B", "B": "dense_{}_hand_gu", "E": "dense_{}_hand_gu_gustat"}
R_RUN = "dense_{}_en_masked_spacefix"
MEASURES = {"nDCG@10": nDCG @ 10, "R@10": R @ 10, "MAP": AP, "MRR@10": RR @ 10}

ids = PROCESSED.joinpath("hand_test_ids.txt").read_text(encoding="utf-8").split()
assert len(ids) == 40 and len(set(ids)) == 40
family = set(PROCESSED.joinpath("family_test_ids.txt").read_text(encoding="utf-8").split())
qrels = [q for q in ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")) if q.query_id in set(ids)]
assert {q.query_id for q in qrels} == set(ids)

missing = [f"runs/{n}_test.txt" for tag in MODELS.values() for n in [h.format(tag) for h in H_RUN.values()]
           if not (ROOT / "runs" / f"{n}_test.txt").exists()]
if missing:
    sys.exit("Missing hand-written runs (run notebooks/dense_colab_hand.ipynb and copy runs/ back):\n  " + "\n  ".join(missing))


def load(name):
    """runs/<name>_test.txt cut to the 40 IDs: {query: {statute: rank}}"""
    ranks = read_run(name)
    assert set(ids) <= set(ranks), f"{name}: some of the 40 query IDs are missing"
    return {q: ranks[q] for q in ids}


def scores(ranked):
    """ranked: {query: {statute: rank}} or {query: [(statute, score), ...] best first} -> {measure: {query: value}}
    Scored by position (1/rank), so exact ties in a fused score never decide the order."""
    docs = []
    for q, hits in ranked.items():
        if isinstance(hits, dict):
            pairs = [(s, 1.0 / r) for s, r in hits.items()]
        else:
            pairs = [(s, 1.0 / (i + 1)) for i, (s, _) in enumerate(hits)]
        docs += [ir_measures.ScoredDoc(q, s, sc) for s, sc in pairs]
    out = {n: dict.fromkeys(ids, 0.0) for n in MEASURES}
    names = {str(m): n for n, m in MEASURES.items()}
    for m in ir_measures.iter_calc(list(MEASURES.values()), qrels, docs):
        out[names[str(m.measure)]][m.query_id] = m.value
    return out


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


def mean(sc, name="nDCG@10"):
    return float(np.mean([sc[name][q] for q in ids]))


def compare(base, other):
    """Change when moving from `base` to `other` on per-query nDCG@10: (base mean, other mean, change, relative, wins, losses, p)"""
    d = np.array([other["nDCG@10"][q] - base["nDCG@10"][q] for q in ids])
    b = mean(base)
    return (b, mean(other), d.mean(), d.mean() / b if b else float("nan"), int((d > 1e-12).sum()),
            int((d < -1e-12).sum()), sign_flip_p(d))


ranked, sc = {}, {}
for m, tag in MODELS.items():
    ranked[(m, "R")] = load(R_RUN.format(tag))
    for s in STRATS:
        ranked[(m, s, "MT")] = load(MT_RUN[s].format(tag))
        ranked[(m, s, "H")] = load(H_RUN[s].format(tag))
for k, v in ranked.items():
    sc[k] = scores(v)

# ---- confirmatory comparisons (28)
conf = []  # (group, model, label, base key, other key)
for m in MODELS:
    for s in STRATS:
        conf.append(("H vs MT", m, f"{s}", (m, s, "MT"), (m, s, "H")))
for m in MODELS:
    for s in STRATS:
        conf.append(("H vs English (R)", m, f"{s}", (m, "R"), (m, s, "H")))
for m in MODELS:
    conf.append(("A vs B, both hand-written", m, "A vs B", (m, "B", "H"), (m, "A", "H")))
assert len(conf) == 28
conf_res = [compare(sc[b], sc[o]) for _, _, _, b, o in conf]
conf_holm = holm_adjust([r[-1] for r in conf_res])

# ---- exploratory gte fusions
runs = {k: v for k, v in ranked.items()}
expl = []  # (first strat, first model, E model)
for first in ("B", "A"):
    for fm in MODELS:
        for em in MODELS:
            if "gte" in (fm, em):
                expl.append((first, fm, em))
assert len(expl) == 14
expl_rows = []
for first, fm, em in expl:
    row = {"first": first, "fm": fm, "em": em}
    for src in ("H", "MT"):
        a, e = runs[(fm, first, src)], runs[(em, "E", src)]
        row[src] = scores(fuse([a, e]))
        row[src + "_better"] = (sc[(fm, first, src)] if mean(sc[(fm, first, src)]) >= mean(sc[(em, "E", src)])
                                else sc[(em, "E", src)])
    expl_rows.append(row)
pvals = []
for row in expl_rows:
    row["gain"] = compare(row["H_better"], row["H"])
    row["vs_en"] = compare(sc[("gte", "R")], row["H"])
    pvals += [row["gain"][-1], row["vs_en"][-1]]
expl_holm = holm_adjust(pvals)

# ---- report
n_family = sum(q in family for q in ids)
L = ["# Hand-written Gujarati queries (H) against machine-translated ones (MT), 40 test queries", "",
     "Generated by `scripts/evaluate_hand.py`. Do not edit by hand.", "",
     f"**H** = the 40 test queries the team translated into Gujarati by hand (`data/processed/queries_hand_gu.tsv`; picked at "
     f"random, seed 42, stratified by family-law topic, so {n_family} of 40 are in the family subset). **MT** = the same 40 queries from the "
     "machine-translated test set (IndicTrans2 1B), cut out of the existing runs. **R** = English queries (masked, spacing fixed), "
     "the no-language-gap reference. A = Gujarati translated to English by IndicTrans2 1B then searched in the English statutes; "
     "B = Gujarati against the English statutes; E = Gujarati against the Gujarati statutes (machine-translated). "
     "Same settings as the earlier dense runs (no chunking, top 100, fp16).", "",
     "**Read this with care:** 40 queries is small. nDCG@10 per query is very skewed (many zeros), so only large differences "
     "can reach significance; a non-significant difference means \"cannot tell\", not \"the same\". The hand-written Gujarati was "
     "translated from the English text by team members, so it is hand-translated, not written from scratch by someone describing "
     "their own problem. The MT and H queries have the same English source, so they are paired.", "",
     "## nDCG@10 and other measures (mean over the 40 queries)", "",
     "| Model | Run | nDCG@10 | R@10 | MAP | MRR@10 |", "|---|---|---|---|---|---|"]
for m in MODELS:
    keys = [(m, "R")] + [(m, s, src) for s in STRATS for src in ("MT", "H")]
    for k in keys:
        name = "R (English)" if k[1] == "R" else f"{k[1]} {k[2]}"
        L.append(f"| {m} | {name} | " + " | ".join(f"{mean(sc[k], n):.4f}" for n in MEASURES) + " |")

L += ["", "## Confirmatory comparisons (28, fixed in advance, Holm-adjusted together)", "",
      "Change = other − base on mean nDCG@10 (negative = the second run is worse); rel. = change / base; "
      "better/worse = number of the 40 queries where the second run scored higher/lower; p = paired randomisation "
      f"test ({N_PERM:,} sign flips, seed {SEED}), two-sided; **Holm** = p adjusted over all 28 comparisons "
      "(below 0.05 = still significant after correction; `scripts/holm.py`).", ""]
group = None
for (g, m, label, b, o), r, h in zip(conf, conf_res, conf_holm):
    if g != group:
        group = g
        base_name = {"H vs MT": "MT", "H vs English (R)": "R"}.get(g, "B (H)")
        other_name = {"H vs MT": "H", "H vs English (R)": "H"}.get(g, "A (H)")
        L += ["", f"### {g}", "", f"| Model | Strategy | {base_name} (base) | {other_name} (other) | change (rel.) | better / worse | p (rand) | p (Holm) |",
              "|---|---|---|---|---|---|---|---|"]
    L.append(f"| {m} | {label} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:+.4f} ({r[3]:+.1%}) | {r[4]} / {r[5]} | "
             f"{fmt_p(r[6])} | {h:.3g} |")

L += ["", "## Exploratory: fusions involving gte (Reciprocal Rank Fusion, k=60), hand-written queries", "",
      "Each row fuses one model's B (or A) run with one model's E run, where gte is on either side (14 fusions). "
      "**Exploratory**: these are not used for claims. Gain = (fusion − the better of its two inputs) on nDCG@10, H queries; "
      "\"vs gte English\" compares the fusion with gte's English run on the same 40. p = randomisation test; "
      "Holm is adjusted over the 28 p-values in this table only. \"Same fusion on MT\" is the fusion of the machine-translated "
      "versions of the same two runs.", "",
      "| First | E | nDCG@10 (H) | better input (H) | gain (rel.) | p | Holm | gte English | vs English (rel.) | p | Holm | same fusion on MT |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for i, row in enumerate(expl_rows):
    g, e = row["gain"], row["vs_en"]
    L.append(f"| {row['first']} {row['fm']} | {row['em']} | {mean(row['H']):.4f} | {mean(row['H_better']):.4f} | "
             f"{g[2]:+.4f} ({g[3]:+.1%}) | {fmt_p(g[6])} | {expl_holm[2 * i]:.3g} | {e[0]:.4f} | "
             f"{e[2]:+.4f} ({e[3]:+.1%}) | {fmt_p(e[6])} | {expl_holm[2 * i + 1]:.3g} | {mean(row['MT']):.4f} |")

L += ["", "## Truncation (from `runs/dense_*_hand_*_truncation.json`)", "",
      "Queries longer than the model's limit are cut by the model (counted with the model's own tokenizer).", "",
      "| Run | Model | Max length | Queries over limit | Longest query (tokens) |", "|---|---|---|---|---|"]
for m, tag in MODELS.items():
    for s in STRATS:
        name = H_RUN[s].format(tag)
        t = json.loads((ROOT / "runs" / f"{name}_truncation.json").read_text(encoding="utf-8"))
        assert t["queries"] == 40, f"{name}: expected 40 queries"
        L.append(f"| {name} | {t['model'].split('/')[-1]} | {t['max_seq_length']} | {t['queries_over_limit']} / 40 | "
                 f"{t['longest_query_tokens']} |")

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
print(f"\n{OUT.relative_to(ROOT)}: written")
