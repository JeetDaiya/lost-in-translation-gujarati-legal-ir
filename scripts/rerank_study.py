"""Re-ranker study, step 3 (local): does re-ranking the first-stage top 100 with bge-reranker-v2-m3 help? Writes results/rerank_study.md.

Reads data/processed/rerank/cands_<split>_<strategy>.jsonl (first-stage candidates, best first; scripts/rerank_candidates.py) and
scores_<split>_<strategy>.npz (re-ranker scores for the same candidates; scripts/rerank_bge.py, Colab). "First stage" = the candidates in their
original order; "re-ranked" = the same 100 statutes sorted by the re-ranker score (ties keep the first-stage order). Same candidates, so
only the order of the top 100 differs: R@100 is identical, nDCG@10 and R@10 can change.

Comparisons fixed in docs/decisions.md (2026-11-19, "Re-ranker study") before any score existed; paired randomisation test on per-query
nDCG@10 (100,000 sign flips, seed 0), a separate Holm per family:
  F7  test split (836 queries): re-ranked vs first stage, strategies R, A, B, E                  = 4
  F8  DEV split (826 queries):  re-ranked vs first stage, strategies R, A, B  (pass rule below)  = 3
      pass rule: confirmed if all three are positive and Holm < 0.05; partly confirmed if some are; not confirmed if none.
  Exploratory (one Holm over the block, no claims): the 323 family-subset test queries; the language gap before and after; R@10 and R@100.

Usage: ../venv/bin/python scripts/rerank_study.py [--dir DIR] [--out FILE]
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
ap.add_argument("--dir", type=Path, default=PROC / "rerank")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "rerank_study.md")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0

SPLITS = {"test": {"n": 836, "strats": ["R", "A", "B", "E"], "qrels": "qrels_test.txt"},
          "dev": {"n": 826, "strats": ["R", "A", "B"], "qrels": "qrels_dev.txt"}}
NAMES = {"R": "R: English queries, English statutes", "A": "A: back-translated queries, English statutes",
         "B": "B: Gujarati queries, English statutes", "E": "E: Gujarati queries, Gujarati statutes"}
for sp, v in SPLITS.items():
    v["qrels"] = list(ir_measures.read_trec_qrels(str(PROC / v["qrels"])))
    v["ids"] = sorted({r.query_id for r in v["qrels"]})
    assert len(v["ids"]) == v["n"], (sp, len(v["ids"]))
FAMILY = set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split())


def metrics(ranking, split):
    """ranking: {query id: [statute ids, best first]} -> ({id: nDCG@10}, {id: R@10}, {id: R@100})"""
    sp = SPLITS[split]
    docs = [ir_measures.ScoredDoc(q, s, 1.0 / (i + 1)) for q, ids in ranking.items() for i, s in enumerate(ids)]
    out = {m: dict.fromkeys(sp["ids"], 0.0) for m in ("nd", "r10", "r100")}
    for m in ir_measures.iter_calc([nDCG @ 10, R @ 10, R @ 100], sp["qrels"], docs):
        out[{"nDCG@10": "nd", "R@10": "r10", "R@100": "r100"}[str(m.measure)]][m.query_id] = m.value
    return out["nd"], out["r10"], out["r100"]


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


def compare(base, other, ids):
    d = np.array([other[q] - base[q] for q in ids])
    b = float(np.mean([base[q] for q in ids]))
    return {"base": b, "other": float(np.mean([other[q] for q in ids])), "change": float(d.mean()),
            "rel": float(d.mean() / b) if b else float("nan"), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
            "p": sign_flip_p(d)}


# ---------------------------------------------------------------- load every set and build both rankings
data = {}   # (split, strat) -> {"first": (nd, r10, r100), "rerank": (nd, r10, r100)}
for split, sp in SPLITS.items():
    for strat in sp["strats"]:
        cpath, spath = ARGS.dir / f"cands_{split}_{strat}.jsonl", ARGS.dir / f"scores_{split}_{strat}.npz"
        if not (cpath.exists() and spath.exists()):
            print(f"{split} {strat}: missing {'scores' if cpath.exists() else 'candidates'}, skipped")
            continue
        cands = [json.loads(l) for l in open(cpath, encoding="utf-8")]
        z = np.load(spath)
        scores = z["scores"]
        assert [c["query_id"] for c in cands] == list(z["query_ids"]), f"{split} {strat}: query order differs"
        assert all(c["candidates"] == list(row) for c, row in zip(cands, z["candidates"])), f"{split} {strat}: candidates differ"
        assert scores.shape == (sp["n"], 100) and np.isfinite(scores).all(), (split, strat, scores.shape)
        first = {c["query_id"]: c["candidates"] for c in cands}
        rerank = {c["query_id"]: [c["candidates"][j] for j in np.argsort(-scores[i], kind="stable")] for i, c in enumerate(cands)}
        data[(split, strat)] = {"first": metrics(first, split), "rerank": metrics(rerank, split), "settings": json.loads(str(z["settings"]))}
        print(f"{split} {strat}: first stage {np.mean(list(data[(split, strat)]['first'][0].values())):.4f} -> "
              f"re-ranked {np.mean(list(data[(split, strat)]['rerank'][0].values())):.4f}", flush=True)


def mean(split, strat, which, k=0, ids=None):
    d = data[(split, strat)][which][k]
    return float(np.mean([d[q] for q in (ids or SPLITS[split]["ids"])]))


def family_table(split, strats, title, note, ids=None):
    rows = [(s, compare(data[(split, s)]["first"][0], data[(split, s)]["rerank"][0], ids or SPLITS[split]["ids"])) for s in strats if (split, s) in data]
    holm = holm_adjust([r["p"] for _, r in rows])
    L = ["", f"## {title}", "", note, "", "| Strategy | first stage | re-ranked | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for (s, r), h in zip(rows, holm):
        L.append(f"| {NAMES[s]} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, rows, holm


L = ["# Re-ranker study: bge-reranker-v2-m3, zero-shot, on the gte c128t top 100", "",
     "Generated by `scripts/rerank_study.py`. Do not edit by hand.", "",
     "First stage = gte with 128-token pieces and the Act name and title in front (c128t), rule best, top 100 statutes. Re-ranker = `BAAI/bge-reranker-v2-m3` (fp16, no training), "
     "reading the query (never cut except above 1,500 tokens) and the statute header plus the first 512 tokens of its text, at most 2,048 tokens per pair. "
     "Strategies: **R** = masked English queries vs English statutes, **A** = Gujarati queries translated back to English vs English statutes, **B** = Gujarati queries vs English statutes, "
     "**E** = Gujarati queries vs Gujarati statutes (machine-translated, with the Gujarati header). The re-ranker sees the same 100 candidates, only their order changes. "
     "Plan, families and the pass rule for F8 were fixed in `docs/decisions.md` (2026-11-19, \"Re-ranker study\") before any score existed. "
     f"Change = re-ranked − first stage on mean nDCG@10; better/worse = number of queries that scored higher/lower; p = paired randomisation test ({N_PERM:,} sign flips, seed {SEED}); "
     "**Holm** = adjusted within the family only (below 0.05 = significant after correction)."]

L += ["", "## Mean nDCG@10, R@10 and R@100", ""]
for split, sp in SPLITS.items():
    got = [s for s in sp["strats"] if (split, s) in data]
    if not got:
        continue
    L += [f"### {split} split ({sp['n']} queries)", "", "| Strategy | nDCG@10 first stage | nDCG@10 re-ranked | R@10 first stage | R@10 re-ranked | R@100 (both: same 100 candidates) |", "|---|---|---|---|---|---|"]
    for s in got:
        L.append(f"| {NAMES[s]} | {mean(split, s, 'first'):.4f} | {mean(split, s, 'rerank'):.4f} | {mean(split, s, 'first', 1):.4f} | "
                 f"{mean(split, s, 'rerank', 1):.4f} | {mean(split, s, 'first', 2):.4f} |")
    L.append("")

t7, rows7, holm7 = family_table("test", ["R", "A", "B", "E"], "F7: does re-ranking help? (test split, 4 comparisons)",
                                "Re-ranked against the first-stage order of the same 100 candidates, all 836 test queries.")
L += t7
if any(("dev", s) in data for s in "RAB"):
    t8, rows8, holm8 = family_table("dev", ["R", "A", "B"], "F8: does it hold on the dev queries? (dev split, 3 comparisons)",
                                    "The same comparison on the 826 dev queries. Pass rule (fixed in advance): confirmed if all three are positive and Holm < 0.05; partly confirmed if some are; not confirmed if none.")
    ok = [(r["change"] > 0 and h < 0.05) for (_, r), h in zip(rows8, holm8)]
    verdict = "CONFIRMED" if all(ok) else ("PARTLY CONFIRMED" if any(ok) else "NOT CONFIRMED")
    L += t8 + ["", f"**F8 verdict by the pre-declared rule: {verdict}** ({sum(ok)} of {len(ok)} positive and Holm < 0.05)."]

# ---------------------------------------------------------------- exploratory
L += ["", "## Exploratory (no claims)", ""]
fam = [q for q in SPLITS["test"]["ids"] if q in FAMILY]
tf, _, _ = family_table("test", ["R", "A", "B", "E"], "Family-law subset (test, 323 queries, own Holm over these 4)",
                        "The same comparison on the 323 test queries whose answer cites a family-law statute.", ids=fam)
L += tf[1:]
if all(("test", s) in data for s in "RABE"):
    L += ["", "### Language gap before and after re-ranking (test, mean nDCG@10)", "",
          "Drop = 1 − (strategy / R): how much of the English-query score is lost. A smaller drop after re-ranking means the re-ranker closes part of the gap.", "",
          "| Strategy | first stage | drop vs R | re-ranked | drop vs R |", "|---|---|---|---|---|"]
    r1, r2 = mean("test", "R", "first"), mean("test", "R", "rerank")
    for s in "RABE":
        a, b = mean("test", s, "first"), mean("test", s, "rerank")
        L.append(f"| {NAMES[s]} | {a:.4f} | {1 - a / r1:.1%} | {b:.4f} | {1 - b / r2:.1%} |")
    st = data[("test", "E")]["settings"]
    L += ["", f"Pairs cut for length (test E): {st['pairs_text_shortened']} statute texts shortened for the 2,048-token pair cap, {st['queries_cut']} queries cut at 1,500 tokens; "
          f"median pair {st['median_pair_tokens']} tokens. Model {st['model']}, {st['dtype']}, transformers {st['transformers']}."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("#") or "significant after Holm" in l or "verdict" in l))
print(f"\n{ARGS.out}: written")
