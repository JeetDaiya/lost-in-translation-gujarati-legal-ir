"""Prefix study: does putting the statute's name and/or title in front of every 128-token piece help, and does it hold on new queries?

Reads the vectors saved by scripts/encode_chunks.py (Colab) from data/processed/enc/<model>/ and searches them through ChromaDB
(scripts/vector_store.py, inner-product collections), exactly as scripts/chunk_study.py does. Rule best = highest chunk score; top2 = mean
of the two highest. Strategies: R = masked English queries vs English statutes, A = Gujarati back-translated to English vs English statutes,
B = Gujarati queries vs English statutes, E = Gujarati queries vs Gujarati statutes. Configurations: limit (pieces as long as the model allows),
c128 (128-token pieces, no prefix), c128n (prefix = "Section N of <Act>"), c128h (prefix = the section title), c128t (both); for Gujarati
statutes c128t = "<Act> ની કલમ N. <title>" (machine-translated headers, scripts/make_headers.py).

Comparisons fixed in docs/decisions.md (2026-11-18, "Prefix study") before any of these vectors existed; paired randomisation test on
per-query nDCG@10 (100,000 sign flips, seed 0), a separate Holm per family:
  F4  test split (836 queries): 4 models x R, A, B x {c128n, c128h} vs c128, rule best                      = 24
  F5  DEV split (826 queries), gte: c128t+best vs limit+best, R, A, B  (replication; pass rule in decisions.md) =  3
  F6  test split, Gujarati statutes (E): c128t+best vs c128+best, 4 models                                  =  4
  Exploratory (one Holm over the block, no claims): the same with top2; c128t vs c128n and vs c128h; c128t vs limit on test;
  c128t vs c128 on dev.

Writes results/prefix_study.md. Needs ir_measures, numpy, chromadb (the project environment). --models restricts the models (for testing
only; the family sizes above need all four).

Usage: python scripts/prefix_study.py [--enc-dir DIR] [--out FILE] [--models gte bgem3 e5large e5base]
"""
import argparse
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, nDCG

from holm import holm_adjust
from vector_store import add_collection, chunk_scores, statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--enc-dir", type=Path, default=PROCESSED / "enc")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "prefix_study.md")
ap.add_argument("--models", nargs="+", default=["e5base", "e5large", "bgem3", "gte"], choices=["e5base", "e5large", "bgem3", "gte"])
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0

TAGS = {"e5base": "e5-base", "e5large": "e5-large", "bgem3": "bge-m3", "gte": "gte"}
MODELS = ARGS.models
FULL = len(MODELS) == 4
CFGS = {"en": ["limit", "c128", "c128n", "c128h", "c128t"], "gu": ["limit", "c128", "c128t"]}
RULES = ["best", "top2"]
STRATS = {"R": ("en", "en"), "A": ("gu2en", "en"), "B": ("gu", "en"), "E": ("gu", "gu")}  # strategy -> (query set, corpus)
SPLITS = {"test": {"prefix": "", "n": 836, "strats": ["R", "A", "B", "E"]},
          "dev": {"prefix": "dev_", "n": 826, "strats": ["R", "A", "B"]}}  # dev: English statutes only, gte only
for sp, name in (("test", "qrels_test.txt"), ("dev", "qrels_dev.txt")):
    SPLITS[sp]["qrels"] = list(ir_measures.read_trec_qrels(str(PROCESSED / name)))
    SPLITS[sp]["ids"] = sorted({r.query_id for r in SPLITS[sp]["qrels"]})
    assert len(SPLITS[sp]["ids"]) == SPLITS[sp]["n"], (sp, len(SPLITS[sp]["ids"]))


def per_query(rank, split):
    """rank: {query id: [statute id, ...] best first} -> {query id: nDCG@10}"""
    sp = SPLITS[split]
    docs = [ir_measures.ScoredDoc(q, s, 1.0 / (i + 1)) for q, ids in rank.items() for i, s in enumerate(ids)]
    nd = dict.fromkeys(sp["ids"], 0.0)
    for m in ir_measures.iter_calc([nDCG @ 10], sp["qrels"], docs):
        nd[m.query_id] = m.value
    return nd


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


def compare(base, other, split):
    ids = SPLITS[split]["ids"]
    d = np.array([other[q] - base[q] for q in ids])
    b = float(np.mean([base[q] for q in ids]))
    return {"base": b, "other": float(np.mean([other[q] for q in ids])), "change": float(d.mean()),
            "rel": float(d.mean() / b) if b else float("nan"), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
            "p": sign_flip_p(d)}


# ---------------------------------------------------------------- search every (split, model, strategy, configuration) through Chroma
res = {}   # (split, tag, strat, cfg, rule) -> {query id: nDCG@10}
for tag in MODELS:
    d = ARGS.enc_dir / tag
    for split, sp in SPLITS.items():
        if not (d / f"queries_{sp['prefix']}en.npy").exists():
            print(f"{tag}: no {split} query vectors, skipped")
            continue
        qvec, qids = {}, {}
        for qs in ("en", "gu", "gu2en"):
            qvec[qs] = np.load(d / f"queries_{sp['prefix']}{qs}.npy")
            qids[qs] = (d / f"queries_{sp['prefix']}{qs}_ids.txt").read_text(encoding="utf-8").split()
            # row order may differ between query sets; rows are mapped to IDs below
            assert sorted(qids[qs]) == sp["ids"] and len(qvec[qs]) == sp["n"], f"{tag}: query IDs of {split}/{qs} do not match the qrels"
        for corpus in ("en", "gu"):
            if split == "dev" and corpus == "gu":
                continue
            for cfg in CFGS[corpus]:
                vec = np.load(d / f"{corpus}_{cfg}_statutes.npy")
                rows = [l.rstrip("\n").split("\t") for l in open(d / f"{corpus}_{cfg}_chunks.tsv", encoding="utf-8")][1:]
                sids, spans = [r[1] for r in rows], [(int(r[2]), int(r[3])) for r in rows]
                assert len(sids) == len(vec)
                col = add_collection(f"enc_{tag}_{corpus}_{cfg}", vec, sids, spans, space="ip")
                for strat in sp["strats"]:
                    qs, cp = STRATS[strat]
                    if cp != corpus:
                        continue
                    scores = chunk_scores(col, qvec[qs])
                    for rule in RULES:
                        ranking = statute_ranking(scores, sids, rule=rule)
                        res[(split, tag, strat, cfg, rule)] = per_query({qids[qs][i]: [s for s, _ in hits] for i, hits in ranking.items()}, split)
                print(f"{split} {tag} {corpus} {cfg}: {len(sids)} chunks searched", flush=True)


# ---------------------------------------------------------------- comparisons
def key(split, tag, strat, cfg, rule="best"):
    return res[(split, tag, strat, cfg, rule)]


def pair(split, tag, strat, label, base, other):
    """base, other: (cfg, rule)"""
    return ((tag, strat, split), label, key(split, tag, strat, *base), key(split, tag, strat, *other))


F4 = [pair("test", t, s, f"{cfg} vs c128 (rule best)", ("c128", "best"), (cfg, "best"))
      for t in MODELS for s in ("R", "A", "B") for cfg in ("c128n", "c128h")]
F5 = [pair("dev", "gte", s, "c128t+best vs limit+best (dev)", ("limit", "best"), ("c128t", "best")) for s in ("R", "A", "B")] if "gte" in MODELS else []
F6 = [pair("test", t, "E", "c128t vs c128 (rule best, Gujarati statutes)", ("c128", "best"), ("c128t", "best")) for t in MODELS]
EXP = ([pair("test", t, s, f"{cfg} vs c128 (rule top2)", ("c128", "top2"), (cfg, "top2")) for t in MODELS for s in ("R", "A", "B") for cfg in ("c128n", "c128h")]
       + [pair("test", t, s, "c128t+best vs limit+best", ("limit", "best"), ("c128t", "best")) for t in MODELS for s in ("R", "A", "B", "E")]
       + [pair("test", t, "E", "c128t vs c128 (rule top2, Gujarati statutes)", ("c128", "top2"), ("c128t", "top2")) for t in MODELS]
       + [pair("test", t, s, f"c128t vs {cfg} (both vs one part, rule best)", (cfg, "best"), ("c128t", "best"))
          for t in MODELS for s in ("R", "A", "B") for cfg in ("c128n", "c128h")]
       + ([pair("dev", "gte", s, "c128t vs c128 (rule best, dev)", ("c128", "best"), ("c128t", "best")) for s in ("R", "A", "B")]
          + [pair("dev", "gte", s, "c128t+top2 vs limit+best (dev)", ("limit", "best"), ("c128t", "top2")) for s in ("R", "A", "B")] if "gte" in MODELS else []))
if FULL:
    assert (len(F4), len(F5), len(F6)) == (24, 3, 4), (len(F4), len(F5), len(F6))


def family_table(rows, title, note):
    out = [(k, c, compare(b, o, k[2])) for k, c, b, o in rows]
    holm = holm_adjust([r["p"] for _, _, r in out])
    L = ["", f"## {title}", "", note, "",
         "| Model | Strategy | Comparison | base | other | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|---|"]
    for ((t, s, _), c, r), h in zip(out, holm):
        L.append(f"| {TAGS[t]} | {s} | {c} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | "
                 f"{r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    n_sig = sum(h < 0.05 for h in holm)
    L += ["", f"{n_sig} of {len(holm)} comparisons significant after Holm."]
    return L, out, holm


L = ["# Prefix study: name and title in front of every 128-token piece (test and dev splits)", "",
     "Generated by `scripts/prefix_study.py`. Do not edit by hand.", "",
     "Vectors encoded on Colab (`scripts/encode_chunks.py`), searched through inner-product ChromaDB collections. Strategies: **R** = masked English queries vs English statutes, "
     "**A** = Gujarati queries translated back to English vs English statutes, **B** = Gujarati queries vs English statutes, **E** = Gujarati queries vs Gujarati statutes. "
     "Configurations: **limit** = pieces as long as the model allows, **c128** = 128-token pieces without prefix, **c128n** = prefix \"Section N of <Act>\" only, **c128h** = prefix = the section title only, "
     "**c128t** = both. For the Gujarati statutes c128t = \"<Act in Gujarati> ની કલમ N. <title in Gujarati>\" with headers machine-translated by IndicTrans2-1B. "
     "Rules: **best** = highest piece score, **top2** = mean of the two highest. Plan, families and the pass rule for F5 were fixed in `docs/decisions.md` (2026-11-18, \"Prefix study\") before the vectors existed. "
     "Change = other − base on mean nDCG@10; better/worse = number of queries where the other scored higher/lower; p = paired randomisation test "
     f"({N_PERM:,} sign flips, seed {SEED}); **Holm** = adjusted within the family only (below 0.05 = significant after correction)."]

L += ["", "## Mean nDCG@10", ""]
for split, sp in SPLITS.items():
    for tag in MODELS:
        if (split, tag, "R", "limit", "best") not in res:
            continue
        L += [f"### {split} split ({sp['n']} queries), {TAGS[tag]}", "", "| Strategy | Config | best | top2 |", "|---|---|---|---|"]
        for strat in sp["strats"]:
            for cfg in CFGS[STRATS[strat][1]]:
                if (split, tag, strat, cfg, "best") in res:
                    L.append(f"| {strat} | {cfg} | {np.mean(list(key(split, tag, strat, cfg, 'best').values())):.4f} | "
                             f"{np.mean(list(key(split, tag, strat, cfg, 'top2').values())):.4f} |")
        L.append("")

t4, _, _ = family_table(F4, "F4: which part of the prefix helps? (English statutes, test split, 24 comparisons)",
                        "c128n (name only) and c128h (title only), each against c128 (no prefix), rule best, 4 models x R, A, B.")
L += t4
if F5:
    t5, out5, holm5 = family_table(F5, "F5: does the title result hold on new queries? (gte, dev split, 3 comparisons)",
                                   "c128t+best against limit+best on the 826 dev queries, which were not used for any choice here. Pass rule (fixed in advance): confirmed if all three are positive and Holm < 0.05; partly confirmed if some are; not confirmed if none.")
    ok = [(r["change"] > 0 and h < 0.05) for (_, _, r), h in zip(out5, holm5)]
    verdict = "CONFIRMED" if all(ok) else ("PARTLY CONFIRMED" if any(ok) else "NOT CONFIRMED")
    L += t5 + ["", f"**F5 verdict by the pre-declared rule: {verdict}** ({sum(ok)} of 3 positive and Holm < 0.05)."]
t6, _, _ = family_table(F6, "F6: the same prefix on Gujarati statutes (strategy E, test split, 4 comparisons)",
                        "c128t (Gujarati name + title) against c128, rule best, Gujarati queries vs Gujarati statutes.")
L += t6
te, _, _ = family_table(EXP, "Exploratory (one Holm over this block; not used for claims)",
                        "top2 versions of F4 and F6; the full prefix vs each single part; c128t vs limit on test (R, A, B, E); dev: c128t vs c128 and c128t+top2 vs limit.")
L += te

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("#") or "significant after Holm" in l or "verdict" in l))
print(f"\n{ARGS.out}: written")
