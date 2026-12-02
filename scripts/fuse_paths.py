"""FU: fusing paths A and B in the first stage (local, no GPU, no training). Writes results/fuse_paths.md.

Plan fixed in docs/decisions.md (2026-11-30, "Fusing paths A and B (FU)") before this script was written or run.
Idea: every query exists twice, as the Gujarati text (path B) and as its English back-translation (path A). Each version gives a score for every statute;
fusing the two score lists may beat either one alone. Two finders, treated separately: E = D-EN-ALL, M = D-MIX-ALL (3-seed ensembles, English statutes, whole-statute format, rule best).
  Score of a statute = mean over the 3 seeds of the query-statute inner product, then the best piece of the statute (567 statutes).
  Fusion 1, weighted mix:  per query z-score both 567-statute lists, fused = (1 - l) * z(A) + l * z(B), l in {0, 0.1, ..., 1}; l chosen on dev (best mean nDCG@10, a tie goes to the smaller l).
  Fusion 2, RRF (reciprocal rank fusion): score = 1/(60 + rank in A) + 1/(60 + rank in B), no weight.
  Family FU1 (4, test, all 836, paired randomisation test, 100,000 sign flips, seed 0, one Holm): per finder, the mix at the dev-chosen l against A alone and against B alone.
  Pass rule: "fusing helps" = positive change and Holm < 0.05 against A alone, for at least one finder.
  Descriptive: dev curve over l, RRF against the mix, nDCG@10 / R@10 / R@50 on all 836, family 323, non-family 513, the 40 hand-written queries, counts of queries where fusion wins or loses.
First stage only (no re-ranker). Nothing is chosen on test.

Reads  data/processed/enc_ft_all/D-EN-ALL_s{42,43,44}/ and data/processed/enc_ft_all_gu/D-MIX-ALL_s{42,43,44}/ (vectors made on Kaggle),
       qrels_test.txt, qrels_dev.txt, family_test_ids.txt, hand_test_ids.txt, results/pipeline_compare.md (reference numbers for the check)
Writes results/fuse_paths.md (and prints a short summary)

Usage: ../venv/bin/python scripts/fuse_paths.py [--out FILE]
"""
import argparse
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, ScoredDoc, nDCG

from holm import holm_adjust
from vector_store import statute_starts

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "results" / "fuse_paths.md")
ARGS = ap.parse_args()
SEEDS = [42, 43, 44]
N_PERM, SEED, TOP = 100_000, 0, 100          # the first 100 statutes of each ranking are evaluated
LS = [round(0.1 * i, 1) for i in range(11)]
FINDERS = {"E": ("D-EN-ALL", PROC / "enc_ft_all"), "M": ("D-MIX-ALL", PROC / "enc_ft_all_gu")}
# split -> (vector-file prefix, qrels file); the sets are en (R), gu (B), gu2en (A)
SPLITS = {"test": ("", "qrels_test.txt"), "dev": ("dev_", "qrels_dev.txt"), "hand": ("hand_", "qrels_test.txt")}
MEASURES = [nDCG @ 10, R @ 10, R @ 50]
QRELS = {sp: list(ir_measures.read_trec_qrels(str(PROC / f))) for sp, (_, f) in SPLITS.items()}
IDS = {"test": sorted({q.query_id for q in QRELS["test"]}), "dev": sorted({q.query_id for q in QRELS["dev"]})}
IDS["hand"] = sorted(set((PROC / "hand_test_ids.txt").read_text(encoding="utf-8").split()))
FAM = sorted(set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(IDS["test"]) - set(FAM))
assert (len(IDS["test"]), len(IDS["dev"]), len(IDS["hand"]), len(FAM), len(NONFAM)) == (836, 826, 40, 323, 513)
assert set(IDS["hand"]) <= set(IDS["test"])
CHECKS = []   # lines of the "checks" section


# ---------------------------------------------------------------- scores
def load_finder(code):
    """Per split and path: (query ids, 567-statute score matrix of the 3-seed ensemble, list of single-seed 567-statute matrices)."""
    name, base = FINDERS[code]
    dirs = [base / f"{name}_s{s}" for s in SEEDS]
    assert all(d.is_dir() for d in dirs), f"missing {[str(d) for d in dirs if not d.is_dir()]}"
    stat = [l.rstrip("\n").split("\t")[1] for l in open(dirs[0] / "en_limit_chunks.tsv", encoding="utf-8")][1:]
    for d in dirs[1:]:
        assert [l.split("\t")[1] for l in open(d / "en_limit_chunks.tsv", encoding="utf-8")][1:] == stat
    starts, ids = statute_starts(stat)
    assert len(ids) == 567 and len(stat) == 572, (len(ids), len(stat))
    vec = [np.load(d / "en_limit_statutes.npy").astype(np.float32) for d in dirs]
    out = {}
    for split, (prefix, _) in SPLITS.items():
        for path, qs in (("A", "gu2en"), ("B", "gu")):
            qids = None
            qvec = []
            for d in dirs:
                got = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
                qids = qids or got
                assert got == qids
                qvec.append(np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32))
            singles = [np.maximum.reduceat(q @ v.T, starts, axis=1) for q, v in zip(qvec, vec)]   # one model: best piece per statute
            ensemble = np.mean([q @ v.T for q, v in zip(qvec, vec)], axis=0)   # mean over seeds, piece level
            out[(split, path)] = (qids, np.maximum.reduceat(ensemble, starts, axis=1), singles)   # then best piece per statute
    # A and B must hold the same queries; put B in the order of A
    for split in SPLITS:
        qa, sa, _ = out[(split, "A")]
        qb, sb, sbs = out[(split, "B")]
        assert len(qa) == len(IDS[split]) and set(qa) == set(qb) == set(IDS[split]), (code, split)
        if qa != qb:
            order = [qb.index(q) for q in qa]
            out[(split, "B")] = (qa, sb[order], [s[order] for s in sbs])
    return ids, out


def zscore(x):
    s = x.std(axis=1, keepdims=True)
    return (x - x.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def rank_of(x):
    return np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1, kind="stable") + 1   # 1 = best statute


def mix(a, b, l):
    return (1 - l) * zscore(a) + l * zscore(b)


def rrf(a, b):
    return 1.0 / (60 + rank_of(a)) + 1.0 / (60 + rank_of(b))


def per_query(scores, qids, stat_ids, split, depth=TOP):
    """{measure name: {query id: value}} for a (queries x 567) score matrix, from the top `depth` statutes of each query."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
    docs = [ScoredDoc(q, stat_ids[j], 1.0 / (k + 1)) for q, row in zip(qids, top) for k, j in enumerate(row)]
    out = {str(m): dict.fromkeys(IDS[split], 0.0) for m in MEASURES}
    for m in ir_measures.iter_calc(MEASURES, [x for x in QRELS[split] if x.query_id in set(IDS[split])], docs):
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


# ---------------------------------------------------------------- run
DATA, STAT = {}, None
for code in FINDERS:
    ids, DATA[code] = load_finder(code)
    STAT = STAT or ids
    assert ids == STAT


def pq(code, split, kind, l=None):
    """per-query metrics of a fusion: kind = 'mix' (weight l) or 'rrf'."""
    qids, a, _ = DATA[code][(split, "A")]
    _, b, _ = DATA[code][(split, "B")]
    return per_query(mix(a, b, l) if kind == "mix" else rrf(a, b), qids, STAT, split)


# dev curve and the dev rule for l
DEV = {c: {l: pq(c, "dev", "mix", l)["nDCG@10"] for l in LS} for c in FINDERS}
DEVMEAN = {c: {l: mean(DEV[c][l], IDS["dev"]) for l in LS} for c in FINDERS}
CHOSEN = {c: max(LS, key=lambda l: (round(DEVMEAN[c][l], 12), -l)) for c in FINDERS}
DEV_RRF = {c: mean(pq(c, "dev", "rrf")["nDCG@10"], IDS["dev"]) for c in FINDERS}
for c in FINDERS:
    print(f"{c}: chosen l = {CHOSEN[c]} (dev nDCG@10 {DEVMEAN[c][CHOSEN[c]]:.4f}; l = 0 {DEVMEAN[c][0.0]:.4f}, l = 1 {DEVMEAN[c][1.0]:.4f}, l = 0.5 {DEVMEAN[c][0.5]:.4f}; RRF {DEV_RRF[c]:.4f})", flush=True)

# test: A, B, mix at chosen l, mix at 0.5, RRF, for every split we report
VARS = {}   # (code, split, variant) -> per-query metrics
for c in FINDERS:
    for sp in ("test", "hand"):
        VARS[(c, sp, "A")] = pq(c, sp, "mix", 0.0)
        VARS[(c, sp, "B")] = pq(c, sp, "mix", 1.0)
        VARS[(c, sp, "mix")] = pq(c, sp, "mix", CHOSEN[c])
        VARS[(c, sp, "mix05")] = pq(c, sp, "mix", 0.5)
        VARS[(c, sp, "rrf")] = pq(c, sp, "rrf")

# ---------------------------------------------------------------- checks
ref = {}
for line in open(ROOT / "results" / "pipeline_compare.md", encoding="utf-8"):
    cells = [x.strip() for x in line.strip().strip("|").split("|")]
    if cells[0] == "new: first stage only" and len(cells) > 3:
        ref = {"R": float(cells[1]), "A": float(cells[2]), "B": float(cells[3])}
assert ref, "reference row not found in results/pipeline_compare.md"
CHECK_OK = True
for p, key in (("A", "A"), ("B", "B")):
    got = mean(VARS[("E", "test", key)]["nDCG@10"], IDS["test"])
    # same, but over the full 567-statute ranking instead of the top 100
    qids, a, _ = DATA["E"][("test", p)]
    full = mean(per_query(a, qids, STAT, "test", depth=567)["nDCG@10"], IDS["test"])
    ok = abs(got - ref[p]) <= 0.001
    CHECK_OK &= ok
    CHECKS.append(f"- E, l = {0 if p == 'A' else 1} ({'A' if p == 'A' else 'B'} alone), all 836: nDCG@10 {got:.4f} (top {TOP}), {full:.4f} (full ranking of 567); reference first stage of the D-EN-ALL ensemble in `results/pipeline_compare.md` (top 50): {ref[p]:.4f}. "
                  f"Difference {got - ref[p]:+.4f} -> {'OK' if ok else 'FAILED'} (tolerance 0.001).")
# single-seed context
for c, (name, _) in FINDERS.items():
    for p in "AB":
        qids, _, singles = DATA[c][("test", p)]
        m = float(np.mean([mean(per_query(s, qids, STAT, "test")["nDCG@10"], IDS["test"]) for s in singles]))
        CHECKS.append(f"- {name}, {p} alone, mean of the 3 single-seed models, all 836: nDCG@10 {m:.4f}; the 3-seed ensemble gives {mean(VARS[(c, 'test', p)]['nDCG@10'], IDS['test']):.4f}. "
                      f"(`results/finetune_all_gu.md`, single seeds, all 836: {name} A / B = " + {"E": "0.3349 / 0.2687", "M": "0.3414 / 0.3224"}[c] + ".)")
CHECKS.append("- Every query set has the same 836 / 826 / 40 ids in the A and B vector files (B put into A's order by id where the order differed); 567 statutes from 572 pieces (S194 and S204 have several pieces, rule best); the family (323) and non-family (513) id lists add up to the 836 test ids.")
if not CHECK_OK:
    print("\n".join(CHECKS))
    raise SystemExit("CHECK FAILED: l = 0 or l = 1 does not reproduce the D-EN-ALL first-stage numbers; stopping.")

# ---------------------------------------------------------------- FU1
SUBSETS = [("all 836", IDS["test"]), (f"family ({len(FAM)})", FAM), (f"non-family ({len(NONFAM)})", NONFAM)]
fu1 = []   # (finder, other, result)
for c in FINDERS:
    for other in "AB":
        base, new = VARS[(c, "test", other)]["nDCG@10"], VARS[(c, "test", "mix")]["nDCG@10"]
        d = np.array([new[q] - base[q] for q in IDS["test"]])
        b = mean(base, IDS["test"])
        fu1.append((c, other, {"base": b, "new": mean(new, IDS["test"]), "change": float(d.mean()), "rel": float(d.mean() / b),
                               "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}))
holm = holm_adjust([r["p"] for _, _, r in fu1])
passed_by = [c for (c, o, r), h in zip(fu1, holm) if o == "A" and r["change"] > 0 and h < 0.05]
passed = bool(passed_by)

# ---------------------------------------------------------------- markdown
L = ["# FU: fusing paths A and B in the first stage", "", "Generated by `scripts/fuse_paths.py`. Do not edit by hand.", "",
     "Plan fixed in `docs/decisions.md` (2026-11-30, \"Fusing paths A and B (FU)\") before the script was written or run. First stage only (no re-ranker); local, no GPU; nothing is chosen on test. "
     "Finders: **E** = D-EN-ALL, **M** = D-MIX-ALL, each a 3-seed ensemble (score = mean over seeds 42, 43, 44 of the query-statute inner product), English statutes, whole-statute format, rule best (567 statutes). "
     "**A** = vector of the English back-translation of the Gujarati query, **B** = vector of the Gujarati text. "
     "**Weighted mix**: per query, z-score the A and B lists over all 567 statutes (subtract the query's mean, divide by its standard deviation), fused = (1 - l) * z(A) + l * z(B); l = 0 is A alone, l = 1 is B alone; l is chosen on dev (best mean nDCG@10, tie goes to the smaller l). "
     f"**RRF** (reciprocal rank fusion): score = 1/(60 + rank in A) + 1/(60 + rank in B). The top {TOP} statutes of each ranking are evaluated (nDCG@10 and R@10 do not depend on the depth beyond 10; R@50 needs 50). "
     "nDCG@10 = ranking quality in the top 10, higher is better; R@k = share of a query's correct statutes found in the top k.", "",
     "## 1. Checks", ""] + CHECKS + ["",
     "## 2. Dev curve: mean dev nDCG@10 of the weighted mix over l (826 dev queries)", "",
     "| l | " + " | ".join(str(l) for l in LS) + " | RRF |", "|---|" + "---|" * (len(LS) + 1)]
for c, (name, _) in FINDERS.items():
    L.append(f"| {c} ({name}) | " + " | ".join(f"{DEVMEAN[c][l]:.4f}" for l in LS) + f" | {DEV_RRF[c]:.4f} |")
L += ["", "## 3. Chosen l (best dev nDCG@10; a tie goes to the smaller l)", "", "| Finder | chosen l | dev nDCG@10 at l | dev A alone (l = 0) | dev B alone (l = 1) | dev at l = 0.5 |", "|---|---|---|---|---|---|"]
for c, (name, _) in FINDERS.items():
    L.append(f"| {c} ({name}) | {CHOSEN[c]} | {DEVMEAN[c][CHOSEN[c]]:.4f} | {DEVMEAN[c][0.0]:.4f} | {DEVMEAN[c][1.0]:.4f} | {DEVMEAN[c][0.5]:.4f} |")
L += ["", "## 4. FU1 (4): weighted mix at the dev-chosen l against A alone and against B alone, nDCG@10, all 836 test queries", "",
      f"Paired randomisation test on per-query nDCG@10 ({N_PERM:,} sign flips, seed {SEED}), one Holm over the 4 comparisons.", "",
      "| Finder | l | other | other alone | mix | change (rel.) | mix better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|---|"]
for (c, o, r), h in zip(fu1, holm):
    L.append(f"| {c} | {CHOSEN[c]} | {o} alone | {r['base']:.4f} | {r['new']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
L += ["", f"{sum(h < 0.05 for h in holm)} of 4 comparisons significant after Holm."]
for c in FINDERS:
    if CHOSEN[c] == 0.0:
        L.append(f"Note: for finder {c} the dev rule chose l = 0, so its \"mix\" is A alone: the comparison with A is an identical ranking (change 0, p = 1), and its comparison with B is A against B.")
L += ["",
      "## 5. Pass rule (written in advance)", "",
      f"**\"Fusing A and B helps\" = positive change and Holm < 0.05 against A alone for at least one finder.** Result: **{'YES' if passed else 'NO'}**"
      + (f" (finder {', '.join(passed_by)})." if passed else ".") + " "
      + "; ".join(f"{c}: change {r['change']:+.4f}, Holm {h:.3g}" for (c, o, r), h in zip(fu1, holm) if o == "A") + ".", "",
      "## 6. Descriptive: A, B, weighted mix and RRF (test)", "",
      "nDCG@10, R@10, R@50 averaged over queries. \"mix\" uses the dev-chosen l of the finder; \"mix l=0.5\" is the equal-weight mix. No test was run on the RRF rows.", ""]
names = {"A": "A alone", "B": "B alone", "mix": "weighted mix (dev l)", "mix05": "mix l=0.5", "rrf": "RRF"}
for lab, ids in SUBSETS:
    L += [f"### {lab} test queries", "", "| Finder | Variant | nDCG@10 | R@10 | R@50 |", "|---|---|---|---|---|"]
    for c in FINDERS:
        for v in names:
            m = VARS[(c, "test", v)]
            tag = f" (l = {CHOSEN[c]})" if v == "mix" else ""
            L.append(f"| {c} | {names[v]}{tag} | {mean(m['nDCG@10'], ids):.4f} | {mean(m['R@10'], ids):.3f} | {mean(m['R@50'], ids):.3f} |")
    L.append("")
L += ["## 7. RRF against the weighted mix (descriptive, all 836 test queries, nDCG@10)", "", "| Finder | weighted mix (dev l) | RRF | RRF minus mix | RRF better / worse per query |", "|---|---|---|---|---|"]
for c in FINDERS:
    mx, rr = VARS[(c, "test", "mix")]["nDCG@10"], VARS[(c, "test", "rrf")]["nDCG@10"]
    d = np.array([rr[q] - mx[q] for q in IDS["test"]])
    L.append(f"| {c} | {mean(mx, IDS['test']):.4f} | {mean(rr, IDS['test']):.4f} | {d.mean():+.4f} | {int((d > 1e-12).sum())} / {int((d < -1e-12).sum())} |")
L += ["", "## 8. The 40 hand-written Gujarati queries (descriptive, n = 40)", "",
      "A = back-translation of the hand-written text, B = the hand-written Gujarati text, mix at the dev-chosen l. With 40 queries the differences are within noise.", "",
      "| Finder | Variant | nDCG@10 | R@10 | R@50 |", "|---|---|---|---|---|"]
for c in FINDERS:
    for v in ("A", "B", "mix", "rrf"):
        m = VARS[(c, "hand", v)]
        tag = f" (l = {CHOSEN[c]})" if v == "mix" else ""
        L.append(f"| {c} | {names[v]}{tag} | {mean(m['nDCG@10'], IDS['hand']):.4f} | {mean(m['R@10'], IDS['hand']):.3f} | {mean(m['R@50'], IDS['hand']):.3f} |")
L += ["", "## 9. Where fusion wins and loses (per-query nDCG@10, weighted mix at the dev-chosen l; ties = equal nDCG@10)", "",
      "| Finder | Subset | mix beats A | mix loses to A | tie with A | mix beats B | mix loses to B | tie with B |", "|---|---|---|---|---|---|---|---|"]
for c in FINDERS:
    for lab, ids in SUBSETS + [("hand-written (40)", IDS["hand"])]:
        sp = "hand" if lab.startswith("hand") else "test"
        row = []
        for o in "AB":
            d = np.array([VARS[(c, sp, "mix")]["nDCG@10"][q] - VARS[(c, sp, o)]["nDCG@10"][q] for q in ids])
            row += [int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((abs(d) <= 1e-12).sum())]
        L.append(f"| {c} | {lab} | " + " | ".join(map(str, row)) + " |")
L += ["", "## 10. Caveats (to repeat wherever these numbers are used)", "",
      "- Fusion needs the English translation at query time (one extra IndicTrans2 call per query).",
      "- The Gujarati test queries and their back-translations come from the same translation system (IndicTrans2); the 40 hand-written queries are the only check on real Gujarati, and n = 40 is too small to conclude anything.",
      "- l was chosen on dev; the dev curve is in-sample for l. Test numbers at that l are the honest ones.",
      "- First stage only: a re-ranker on fused candidates is not part of this study (it reads the query text, so it would need a rule for which text it reads).",
      "- The Holm correction covers the 4 FU1 comparisons only; the subset tables, RRF rows and l = 0.5 rows are descriptive, without tests.",
      "- Train and test questions share 98% of their statutes; labels are noisy (lawyers' answers); the three seeds are one training recipe, not independent systems."]
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")

print("\n".join(CHECKS))
print(f"\nFU1 (Holm over 4):")
for (c, o, r), h in zip(fu1, holm):
    print(f"  {c} mix(l={CHOSEN[c]}) vs {o}: {r['base']:.4f} -> {r['new']:.4f} ({r['change']:+.4f}, {r['rel']:+.1%}); better/worse {r['better']}/{r['worse']}; p {fmt_p(r['p'])}, Holm {h:.3g}")
print(f"pass rule: {'YES' if passed else 'NO'}")
print(f"\nwritten to {ARGS.out}")
