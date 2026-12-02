"""Chunk study on the Gujarati pipeline: chunk size and chunk-score aggregation, searched through ChromaDB.

Reads the vectors saved by scripts/encode_chunks.py (Colab) from data/processed/enc/<model>/ : the 836 test queries in three
versions and the statute chunks of the English and Gujarati statutes in configurations limit / c128 / c256 / c128t.
Strategies: R = masked English queries vs English statutes, A = Gujarati translated back to English vs English statutes,
B = Gujarati queries vs English statutes, E = Gujarati queries vs Gujarati statutes. Models: e5-base, e5-large, bge-m3, gte.
Every (model, corpus, configuration) goes into its own inner-product ChromaDB collection (scripts/vector_store.py); all chunk scores
are asked from Chroma, then turned into a ranking of statutes with the rule best (highest chunk) or top2 (mean of the two highest).

Comparisons fixed in docs/decisions.md (2026-11-18), all 836 queries, paired randomisation test on per-query nDCG@10
(100,000 sign flips, seed 0), a separate Holm per family:
  F1 chunking vs none (16): limit+best vs the published unchunked run, 4 models x R, A, B, E
  F2 top-2 on Gujarati (6): limit+top2 vs limit+best, e5-base and e5-large x A, B, E
  F3 chunk size (32): c128+best, c128+top2, c256+best, c256+top2 each vs limit+best, 4 models x A, B
  Exploratory (raw p, one Holm over the block, no claims): R and E in the F3 pattern; top2 vs best inside c128 and c256;
  the title arm c128t vs c128 (English statutes: R, A, B); F2 for bge-m3 and gte.
Also reported, not tested: the share of top-10 statutes that have several chunks (length-bias hypothesis).

Reads data/processed/enc/, runs/dense_*.txt (the published unchunked runs), data/processed/{qrels_test,family_test_ids}.
Writes results/chunk_study.md. Needs ir_measures, numpy, chromadb (the project environment).

Usage: python scripts/chunk_study.py [--enc-dir DIR] [--out FILE]
"""
import argparse
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, nDCG

from fuse import read_run
from holm import holm_adjust
from vector_store import add_collection, chunk_scores, statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--enc-dir", type=Path, default=PROCESSED / "enc")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "chunk_study.md")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0

TAGS = {"e5base": "e5-base", "e5large": "e5-large", "bgem3": "bge-m3", "gte": "gte"}
STRATS = {"R": ("en", "en"), "A": ("gu2en", "en"), "B": ("gu", "en"), "E": ("gu", "gu")}  # strategy -> (query set, corpus)
PUBLISHED = {"R": "dense_{}_en_masked_spacefix", "A": "dense_{}_gu2en_1B", "B": "dense_{}_gu", "E": "dense_{}_gu_gustat"}
CFGS = {"en": ["limit", "c128", "c256", "c128t"], "gu": ["limit", "c128", "c256"]}
RULES = ["best", "top2"]

qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
all_ids = sorted({r.query_id for r in qrels})
family = set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split())
FAMILY = [q for q in all_ids if q in family]
assert len(all_ids) == 836 and len(FAMILY) == 323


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


def compare(base, other):
    d = np.array([other[q] - base[q] for q in all_ids])
    b = float(np.mean([base[q] for q in all_ids]))
    return {"base": b, "other": float(np.mean([other[q] for q in all_ids])), "change": float(d.mean()),
            "rel": float(d.mean() / b) if b else float("nan"), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
            "p": sign_flip_p(d)}


# ---------------------------------------------------------------- search every (model, strategy, configuration) through Chroma
res = {}     # (tag, strat, cfg, rule) -> (nDCG per query, R@10 per query)
multi = {}   # (tag, strat, cfg, rule) -> mean share of the top-10 statutes that have several chunks
info = {}    # (tag, corpus, cfg) -> (chunks, multi-chunk statutes)
for tag in TAGS:
    d = ARGS.enc_dir / tag
    qvec, qids = {}, {}
    for qs in ("en", "gu", "gu2en"):
        qvec[qs] = np.load(d / f"queries_{qs}.npy")
        qids[qs] = (d / f"queries_{qs}_ids.txt").read_text(encoding="utf-8").split()
        # row order may differ between query sets (the Gujarati files are not in ID order); rows are mapped to IDs below
        assert sorted(qids[qs]) == all_ids and len(qvec[qs]) == 836, f"{tag}: query IDs of set {qs} are not the 836 test IDs"
    for corpus in ("en", "gu"):
        for cfg in CFGS[corpus]:
            vec = np.load(d / f"{corpus}_{cfg}_statutes.npy")
            rows = [l.rstrip("\n").split("\t") for l in open(d / f"{corpus}_{cfg}_chunks.tsv", encoding="utf-8")][1:]
            sids, spans = [r[1] for r in rows], [(int(r[2]), int(r[3])) for r in rows]
            assert len(sids) == len(vec)
            counts = {}
            for s in sids:
                counts[s] = counts.get(s, 0) + 1
            multi_set = {s for s, c in counts.items() if c > 1}
            info[(tag, corpus, cfg)] = (len(sids), len(multi_set))
            col = add_collection(f"enc_{tag}_{corpus}_{cfg}", vec, sids, spans, space="ip")
            for strat, (qs, cp) in STRATS.items():
                if cp != corpus:
                    continue
                scores = chunk_scores(col, qvec[qs])
                for rule in RULES:
                    ranking = statute_ranking(scores, sids, rule=rule)
                    rank = {qids[qs][i]: [s for s, _ in hits] for i, hits in ranking.items()}
                    res[(tag, strat, cfg, rule)] = per_query(rank)
                    multi[(tag, strat, cfg, rule)] = float(np.mean([np.mean([s in multi_set for s in ids[:10]]) for ids in rank.values()]))
            print(f"{tag} {corpus} {cfg}: {len(sids)} chunks ({len(multi_set)} statutes in several chunks) searched", flush=True)
    for strat in STRATS:
        pub = read_run(PUBLISHED[strat].format(tag))
        res[(tag, strat, "published", "unchunked")] = per_query({q: sorted(pub[q], key=pub[q].get) for q in all_ids})

# ---------------------------------------------------------------- comparisons
def key(tag, strat, cfg, rule):
    return res[(tag, strat, cfg, rule)][0]


F1 = [((t, s), "limit+best vs published unchunked", key(t, s, "published", "unchunked"), key(t, s, "limit", "best"))
      for t in TAGS for s in STRATS]
F2 = [((t, s), "limit+top2 vs limit+best", key(t, s, "limit", "best"), key(t, s, "limit", "top2"))
      for t in ("e5base", "e5large") for s in ("A", "B", "E")]
F3 = [((t, s), f"{cfg}+{rule} vs limit+best", key(t, s, "limit", "best"), key(t, s, cfg, rule))
      for t in TAGS for s in ("A", "B") for cfg in ("c128", "c256") for rule in RULES]
EXP = ([((t, s), f"{cfg}+{rule} vs limit+best", key(t, s, "limit", "best"), key(t, s, cfg, rule))
        for t in TAGS for s in ("R", "E") for cfg in ("c128", "c256") for rule in RULES]
       + [((t, s), f"{cfg}: top2 vs best", key(t, s, cfg, "best"), key(t, s, cfg, "top2"))
          for t in TAGS for s in STRATS for cfg in ("c128", "c256")]
       + [((t, s), f"c128t+{rule} vs c128+{rule} (title)", key(t, s, "c128", rule), key(t, s, "c128t", rule))
          for t in TAGS for s in ("R", "A", "B") for rule in RULES]
       + [((t, s), "limit+top2 vs limit+best", key(t, s, "limit", "best"), key(t, s, "limit", "top2"))
          for t in ("bgem3", "gte") for s in ("A", "B", "E")])
assert (len(F1), len(F2), len(F3)) == (16, 6, 32), (len(F1), len(F2), len(F3))


def family_table(rows, title, note):
    out = [(k, c, compare(b, o)) for k, c, b, o in rows]
    holm = holm_adjust([r["p"] for _, _, r in out])
    L = ["", f"## {title}", "", note, "",
         "| Model | Strategy | Comparison | base | other | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|---|"]
    for ((t, s), c, r), h in zip(out, holm):
        L.append(f"| {TAGS[t]} | {s} | {c} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | "
                 f"{r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    n_sig = sum(h < 0.05 for h in holm)
    L += ["", f"{n_sig} of {len(holm)} comparisons significant after Holm."]
    return L


L = ["# Chunk study on the Gujarati pipeline: chunk size and aggregation (test split, 836 queries)", "",
     "Generated by `scripts/chunk_study.py`. Do not edit by hand.", "",
     "Vectors encoded on Colab (`scripts/encode_chunks.py`), searched through inner-product ChromaDB collections. Strategies: **R** = masked English queries vs English statutes, "
     "**A** = Gujarati queries translated back to English vs English statutes, **B** = Gujarati queries vs English statutes, **E** = Gujarati queries vs Gujarati statutes. "
     "Configurations: **limit** = chunks as long as the model allows (128-token overlap; for bge-m3 and gte almost every statute stays whole), **c128** / **c256** = chunks of 128 / 256 text tokens "
     "(overlap a quarter), **c128t** = c128 with the statute's name and title in front (English statutes only). Rules: **best** = highest chunk score, **top2** = mean of the two highest. "
     "**published** = the unchunked run from the earlier reports. Queries are never chunked. Plan and comparison families were fixed in `docs/decisions.md` (2026-11-18) before the vectors existed. "
     "Change = other − base on mean nDCG@10; better/worse = number of the 836 queries where the other scored higher/lower; p = paired randomisation test "
     f"({N_PERM:,} sign flips, seed {SEED}); **Holm** = adjusted within the family only (below 0.05 = significant after correction)."]

L += ["", "## Chunk counts", "", "| Model | Corpus | Config | Chunks | Statutes in several chunks |", "|---|---|---|---|---|"]
for (tag, corpus, cfg), (n, m) in info.items():
    L.append(f"| {TAGS[tag]} | {corpus} | {cfg} | {n} | {m} |")

L += ["", "## Mean scores (all 836 queries; family = the 323 family queries)", "",
      "\"multi share\" = mean share of the top-10 statutes that have several chunks in that configuration (diagnostic for the length-bias hypothesis; not tested).", ""]
for tag in TAGS:
    L += [f"### {TAGS[tag]}", "", "| Strategy | Config | Rule | nDCG@10 all | nDCG@10 family | R@10 all | multi share |", "|---|---|---|---|---|---|---|"]
    for strat, (_, corpus) in STRATS.items():
        pub = res[(tag, strat, "published", "unchunked")]
        L.append(f"| {strat} | published | unchunked | {np.mean(list(pub[0].values())):.4f} | {np.mean([pub[0][q] for q in FAMILY]):.4f} | "
                 f"{np.mean(list(pub[1].values())):.4f} | - |")
        for cfg in CFGS[corpus]:
            for rule in RULES:
                nd, r10 = res[(tag, strat, cfg, rule)]
                L.append(f"| {strat} | {cfg} | {rule} | {np.mean(list(nd.values())):.4f} | {np.mean([nd[q] for q in FAMILY]):.4f} | "
                         f"{np.mean(list(r10.values())):.4f} | {multi[(tag, strat, cfg, rule)]:.2f} |")
    L.append("")

L += family_table(F1, "F1: does chunking at the model limit change anything? (16 comparisons)",
                  "limit+best (chunked) against the published unchunked run of the same strategy, same queries. For bge-m3 and gte almost no statute is chunked at 8,192 tokens, so little change is expected.")
L += family_table(F2, "F2: top-2 on Gujarati queries, chunked at the model limit (6 comparisons)",
                  "limit+top2 against limit+best, e5-base and e5-large, strategies A, B, E.")
L += family_table(F3, "F3: chunk size (32 comparisons)", "c128 and c256, best and top2, each against limit+best, strategies A and B.")
L += family_table(EXP, "Exploratory (one Holm over this block; not used for claims)",
                  "R and E in the chunk-size pattern; top2 vs best inside c128 and c256; the title arm (English statutes only); top2 for bge-m3 and gte at the limit.")

args_out = ARGS.out
args_out.parent.mkdir(parents=True, exist_ok=True)
args_out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[-40:]))
print(f"\n{args_out}: written")
