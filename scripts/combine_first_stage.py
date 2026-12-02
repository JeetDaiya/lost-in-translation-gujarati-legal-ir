"""CF: combining first-stage models (local, no GPU, no new training). Writes results/combine_first_stage.md and the candidates of the chosen combination.

Plan fixed in docs/decisions.md (2026-11-30, "Combining first-stage models (CF)") before this script was written or run. Nothing is chosen on test.
  Models (each a 3-seed ensemble: a statute's score = mean over seeds 42, 43, 44 of the query . statute inner product; English statutes, whole-statute format, rule "best"):
    E = D-EN-ALL (the finder of the 0.4649 pipeline, the baseline)   M = D-MIX-ALL   G = D-GU-ALL
  A combination's score = the mean of its models' ensemble scores (equal weights), taken on the piece scores, then "best piece per statute" as in scripts/rerank_ft_candidates.py.
  Combinations fixed in advance: C1 = E + M, C2 = E + M + G; references: E alone, M alone (G alone is descriptive).
  Choice on dev only: the combination with the best mean dev nDCG@10 over R, A, B among C1 and C2; a tie goes to the one with fewer models.
  Paths: R = masked English queries, A = Gujarati translated back to English, B = Gujarati; the statutes are English for all three.
  Family CF1 (3; test, all 836 queries; paired randomisation test, 100,000 sign flips, seed 0; one Holm): the chosen combination against E on R, A, B.
  Pass rule: "combining helps the first stage" = positive change and Holm < 0.05 on path B in CF1.
  Descriptive only (no test): nDCG@10, R@10, R@50, R@100 of E, M, G, C1, C2 on test (all 836, family 323, non-family 513) and dev; the 40 hand-written queries (A and B);
  M alone against E on B.
  No re-ranker is run here: the effect on the whole pipeline is NOT measured.

Reads  data/processed/enc_ft_all/D-EN-ALL_s<seed>/, data/processed/enc_ft_all_gu/D-GU-ALL_s<seed>/ and D-MIX-ALL_s<seed>/ (vectors made on Kaggle), the query files and qrels in data/processed/
Writes results/combine_first_stage.md
       data/processed/cf_cands/  (git-ignored)  cands_<split>_<path>.jsonl (split test, dev, hand; top 50 of the chosen combination, same format as data/processed/rerank_ft/) and statutes_en.jsonl

Usage: ../venv/bin/python scripts/combine_first_stage.py [--out FILE] [--cand-dir DIR]
"""
import argparse
import json
import shutil
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, ScoredDoc, nDCG

from holm import holm_adjust
from text_norm import fix_spacing
from vector_store import statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "results" / "combine_first_stage.md")
ap.add_argument("--cand-dir", type=Path, default=PROC / "cf_cands")
ARGS = ap.parse_args()
N_PERM, SEED, DEPTH = 100_000, 0, 50
SEEDS = [42, 43, 44]
DIRS = {"E": ("enc_ft_all", "D-EN-ALL"), "M": ("enc_ft_all_gu", "D-MIX-ALL"), "G": ("enc_ft_all_gu", "D-GU-ALL")}
COMBOS = {"E": "E", "M": "M", "G": "G", "C1": "E + M", "C2": "E + M + G"}
MODELS_OF = {"E": "E", "M": "M", "G": "G", "C1": "EM", "C2": "EMG"}
PATHS = {"R": "en", "A": "gu2en", "B": "gu"}   # path -> query vector set
MEASURES = [nDCG @ 10, R @ 10, R @ 50, R @ 100]
ND = "nDCG@10"
# split -> (vector-file prefix, query file base, qrels file, number of queries)
SPLITS = {"test": ("", "queries_test", "qrels_test.txt", 836), "dev": ("dev_", "queries_dev", "qrels_dev.txt", 826), "hand": ("hand_", "queries_hand", "qrels_test.txt", 40)}

qrels = {n: list(ir_measures.read_trec_qrels(str(PROC / f))) for n, f in (("test", "qrels_test.txt"), ("dev", "qrels_dev.txt"))}
qrels["hand"] = qrels["test"]
ALL = sorted({q.query_id for q in qrels["test"]})
DEV = sorted({q.query_id for q in qrels["dev"]})
FAM = sorted(set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(ALL) - set(FAM))
HAND = sorted((PROC / "hand_test_ids.txt").read_text(encoding="utf-8").split())
assert (len(ALL), len(DEV), len(FAM), len(NONFAM), len(HAND)) == (836, 826, 323, 513, 40)
IDS = {"test": ALL, "dev": DEV, "hand": HAND}


# ---------------------------------------------------------------- loading the vectors
def model_dir(m, seed):
    return PROC / DIRS[m][0] / f"{DIRS[m][1]}_s{seed}"


def read_stat_ids(d):
    return [l.rstrip("\n").split("\t")[1] for l in open(d / "en_limit_chunks.tsv", encoding="utf-8")][1:]


STAT = read_stat_ids(model_dir("E", 42))   # one id per piece (572 pieces, 567 statutes)
for m in DIRS:
    for s in SEEDS:
        assert model_dir(m, s).is_dir(), f"missing {model_dir(m, s)}"
        assert read_stat_ids(model_dir(m, s)) == STAT, f"{m} seed {s}: pieces differ from E seed 42"
VEC = {(m, s): np.load(model_dir(m, s) / "en_limit_statutes.npy").astype(np.float32) for m in DIRS for s in SEEDS}
assert len(set(STAT)) == 567 and len(STAT) == 572

_cache = {}


def seed_scores(m, s, split, path):
    """query x piece inner products of one trained model (one seed)"""
    key = (m, s, split, path)
    if key not in _cache:
        prefix, qs = SPLITS[split][0], PATHS[path]
        d = model_dir(m, s)
        ids = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
        q = np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32)
        assert len(ids) == len(q) == SPLITS[split][3] and sorted(ids) == IDS[split], f"{m} s{s} {split}_{path}: query ids do not match the qrels"
        _cache[key] = (ids, q @ VEC[(m, s)].T)
    return _cache[key]


def model_scores(m, split, path):
    """ensemble of one model = mean over its 3 seeds"""
    parts = [seed_scores(m, s, split, path) for s in SEEDS]
    assert all(p[0] == parts[0][0] for p in parts), f"{m} {split}_{path}: query order differs between seeds"
    return parts[0][0], np.mean([p[1] for p in parts], axis=0)


def combo_scores(c, split, path):
    """combination = mean of its models' ensemble scores"""
    parts = [model_scores(m, split, path) for m in MODELS_OF[c]]
    assert all(p[0] == parts[0][0] for p in parts), f"{c} {split}_{path}: query order differs between models"
    return parts[0][0], np.mean([p[1] for p in parts], axis=0)


def rank(scores, depth):
    return statute_ranking(scores, STAT, depth=depth, rule="best")


def per_query(ranking_by_qid, split, ids):
    docs = [ScoredDoc(q, s, 1.0 / (i + 1)) for q, ss in ranking_by_qid.items() for i, s in enumerate(ss)]
    out = {str(m): dict.fromkeys(ids, 0.0) for m in MEASURES}
    keep = set(ids)
    for m in ir_measures.iter_calc(MEASURES, [x for x in qrels[split] if x.query_id in keep], docs):
        out[str(m.measure)][m.query_id] = m.value
    return out


_pq = {}


def pq(c, split, path):
    """per-query metrics of a combination on a split/path (ranking depth 100, so R@100 is available)"""
    key = (c, split, path)
    if key not in _pq:
        qids, sc = combo_scores(c, split, path)
        r = rank(sc, 100)
        _pq[key] = per_query({qids[i]: [s for s, _ in hits] for i, hits in r.items()}, split, IDS[split])
    return _pq[key]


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


def compare(base, other, ids, test=True):
    d = np.array([other[q] - base[q] for q in ids])
    b = mean(base, ids)
    return {"base": b, "other": mean(other, ids), "change": float(d.mean()), "rel": float(d.mean() / b), "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
            "p": sign_flip_p(d) if test else None}


L = ["# CF: combining first-stage models (E = D-EN-ALL, M = D-MIX-ALL, G = D-GU-ALL)", "", "Generated by `scripts/combine_first_stage.py`. Do not edit by hand.", "",
     "Plan fixed in `docs/decisions.md` (2026-11-30, \"Combining first-stage models (CF)\") before the script was written or run. No model is run and no re-ranker is run: the script reads the saved Kaggle vectors "
     "and averages scores. **The effect on the whole pipeline (after the re-ranker blend) is NOT measured here.**", "",
     "Each model is a 3-seed ensemble (mean over seeds 42, 43, 44 of the query-statute inner product); English statutes, whole-statute format, best piece per statute (S194 and S204 have several pieces: 572 pieces for 567 statutes). "
     "A combination's score = the mean of its models' ensemble scores (equal weights). **E** = D-EN-ALL (the baseline, the finder of the 0.4649 pipeline), **M** = D-MIX-ALL, **G** = D-GU-ALL, **C1** = E + M, **C2** = E + M + G. "
     "Paths: **R** masked English queries, **A** Gujarati translated back to English, **B** Gujarati; statutes English for all. nDCG@10 = how high the right statutes sit in the top 10 (1 = perfect); "
     "R@k = recall at k = the share of a query's right statutes found in the top k (mean over queries)."]

# ---------------------------------------------------------------- 0. checks
L += ["", "## 0. Checks", ""]
L.append(f"- All 9 model folders (3 models x 3 seeds) list the same 572 pieces of the same 567 statutes in the same order; the query ids of every set match the qrels (test 836, dev 826, hand 40) and agree between seeds and models.")
want = {"R": 0.3467, "A": 0.3462, "B": 0.2752}
chk = {}
for p in "RAB":
    got = mean(pq("E", "test", p)[ND], ALL)
    chk[p] = got
    assert abs(got - want[p]) <= 0.001, f"E alone does not reproduce the D-EN-ALL ensemble on path {p}: {got:.4f} vs {want[p]}"
L.append("- **E alone reproduces the D-EN-ALL ensemble first stage** (`results/rerank_ft.md`, `results/pipeline_compare.md`, \"new: first stage only\"), test all 836, nDCG@10 R / A / B: "
         + " / ".join(f"{chk[p]:.4f}" for p in "RAB") + " against 0.3467 / 0.3462 / 0.2752 (tolerance 0.001): PASSED.")
# E's top-50 lists against the existing files of the fine-tuned pipeline
same = {}
for split in SPLITS:
    for p in ("AB" if split == "hand" else "RAB"):
        old = [json.loads(l) for l in open(PROC / "rerank_ft" / f"cands_{split}_{p}.jsonl", encoding="utf-8")]
        qids, sc = combo_scores("E", split, p)
        r = rank(sc, DEPTH)
        assert [o["query_id"] for o in old] == [qids[i] for i in r], f"E {split}_{p}: query order differs from rerank_ft"
        same[(split, p)] = (sum(o["candidates"] == [s for s, _ in r[i]] for i, o in enumerate(old)), len(old))
L.append("- E's top-50 candidate lists against `data/processed/rerank_ft/` (same queries, same order of statutes): "
         + "; ".join(f"{s}_{p} {a} of {b}" for (s, p), (a, b) in same.items()) + ".")
# M and G against results/finetune_all_gu.md (single-seed means; the ensemble is a little higher)
ref = {"M": (0.3424, 0.3414, 0.3224), "G": (0.3224, 0.3201, 0.3146), "E": (0.3389, 0.3349, 0.2687)}
L += ["- M, G (and E) against `results/finetune_all_gu.md` (test, all 836, nDCG@10 R / A / B; that file reports the mean of the three single seeds, the ensemble is expected to be a little higher; reported, not forced):", "",
      "| Model | single-seed mean (this script) | `finetune_all_gu.md` | ensemble (this script) |", "|---|---|---|---|"]
for m in "EMG":
    singles = []
    for p in "RAB":
        vals = []
        for s in SEEDS:
            ids, sc = seed_scores(m, s, "test", p)
            r = rank(sc, 100)
            vals.append(mean(per_query({ids[i]: [x for x, _ in hits] for i, hits in r.items()}, "test", ALL)[ND], ALL))
        singles.append(float(np.mean(vals)))
    L.append(f"| {m} | " + " / ".join(f"{x:.4f}" for x in singles) + " | " + " / ".join(f"{x:.4f}" for x in ref[m]) + " | " + " / ".join(f"{mean(pq(m, 'test', p)[ND], ALL):.4f}" for p in "RAB") + " |")
    print(f"check {m}: single-seed mean {[round(x, 4) for x in singles]} vs file {ref[m]}", flush=True)

# ---------------------------------------------------------------- 1. dev choice
dev_mean = {c: {p: mean(pq(c, "dev", p)[ND], DEV) for p in "RAB"} for c in COMBOS}
dev_avg = {c: float(np.mean(list(dev_mean[c].values()))) for c in COMBOS}
CHOSEN = max(("C1", "C2"), key=lambda c: (round(dev_avg[c], 12), -len(MODELS_OF[c])))   # a tie goes to the combination with fewer models
L += ["", "## 1. Dev choice (826 dev queries; nDCG@10)", "",
      "The rule: among C1 and C2, the combination with the best mean dev nDCG@10 over R, A, B; a tie goes to the one with fewer models. The dev numbers of the models are slightly optimistic (the epochs were chosen on dev, seed 42). E, M, G are shown for reference.", "",
      "| Combination | models | R | A | B | mean R, A, B |", "|---|---|---|---|---|---|"]
for c in COMBOS:
    L.append(f"| {c}{' (candidate)' if c in ('C1', 'C2') else ''}{' **chosen**' if c == CHOSEN else ''} | {COMBOS[c]} | " + " | ".join(f"{dev_mean[c][p]:.4f}" for p in "RAB") + f" | {dev_avg[c]:.4f} |")
L += ["", f"**Chosen on dev: {CHOSEN} ({COMBOS[CHOSEN]}).** Nothing was chosen on test."]

# ---------------------------------------------------------------- 2. CF1
cf1 = [(p, compare(pq("E", "test", p)[ND], pq(CHOSEN, "test", p)[ND], ALL)) for p in "RAB"]
holm = holm_adjust([r["p"] for _, r in cf1])
passed = cf1[2][1]["change"] > 0 and holm[2] < 0.05
L += ["", f"## 2. CF1 (3): {CHOSEN} ({COMBOS[CHOSEN]}) against E (D-EN-ALL), all 836 test queries", "",
      f"Paired randomisation test on the per-query nDCG@10 ({N_PERM:,} random sign flips of the per-query differences, seed {SEED}); one Holm correction over the 3 comparisons (Holm = a correction that keeps the chance of any false alarm at 5% when several tests are run). change = other minus base.", "",
      "| Comparison | Path | base (E) | other | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
for (p, r), h in zip(cf1, holm):
    L.append(f"| {CHOSEN} vs E (all 836) | {p} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
L += ["", f"{sum(h < 0.05 for h in holm)} of 3 comparisons significant after Holm.", "",
      f"**Pass rule (written in advance): \"combining helps the first stage\" = positive change and Holm < 0.05 on path B in CF1.** Result: **{'YES' if passed else 'NO'}** (path B: change {cf1[2][1]['change']:+.4f}, Holm {holm[2]:.3g})."]

# ---------------------------------------------------------------- 3. descriptive tables
L += ["", "## 3. nDCG@10, R@10, R@50, R@100 of E, M, G and the combinations (descriptive, no test)"]
for split, ids, nm in (("test", ALL, "test, all 836 queries"), ("test", FAM, "test, 323 family queries"), ("test", NONFAM, "test, 513 non-family queries"), ("dev", DEV, "dev, 826 queries")):
    L += ["", f"### {nm}", "", "| Combination | Path | nDCG@10 | R@10 | R@50 | R@100 |", "|---|---|---|---|---|---|"]
    for c in COMBOS:
        for p in "RAB":
            d = pq(c, split, p)
            L.append(f"| {c} ({COMBOS[c]}){' **chosen**' if c == CHOSEN else ''} | {p} | {mean(d[ND], ids):.4f} | " + " | ".join(f"{mean(d[m], ids):.3f}" for m in ("R@10", "R@50", "R@100")) + " |")

# M alone against E on B (descriptive)
L += ["", "### M alone against E on path B (descriptive, no test)", "", "| Subset | E | M | change (rel.) | M better / worse |", "|---|---|---|---|---|"]
for ids, nm in ((ALL, "all 836"), (FAM, "family 323"), (NONFAM, "non-family 513")):
    r = compare(pq("E", "test", "B")[ND], pq("M", "test", "B")[ND], ids, test=False)
    L.append(f"| {nm} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} |")
L += ["", f"### {CHOSEN} against M and against E (descriptive, no test; test, all 836)", "", "| Path | E | M | " + CHOSEN + f" | {CHOSEN} - E | {CHOSEN} - M |", "|---|---|---|---|---|---|"]
for p in "RAB":
    e, m_, c = (mean(pq(x, "test", p)[ND], ALL) for x in ("E", "M", CHOSEN))
    L.append(f"| {p} | {e:.4f} | {m_:.4f} | {c:.4f} | {c - e:+.4f} | {c - m_:+.4f} |")

# ---------------------------------------------------------------- 4. hand-written
L += ["", "## 4. The 40 hand-written Gujarati queries (descriptive, n = 40)", "",
      "H = the queries written by the team (path A: their back-translation, path B: the Gujarati text); MT = the machine translation of the same 40 test questions (their rows in the test set). With n = 40 these numbers are very noisy.", "",
      "| Combination | Path | H nDCG@10 | H R@10 | H R@50 | MT nDCG@10 | MT R@50 |", "|---|---|---|---|---|---|---|"]
for c in COMBOS:
    for p in "AB":
        h, mt = pq(c, "hand", p), pq(c, "test", p)
        L.append(f"| {c} ({COMBOS[c]}){' **chosen**' if c == CHOSEN else ''} | {p} | {mean(h[ND], HAND):.4f} | {mean(h['R@10'], HAND):.3f} | {mean(h['R@50'], HAND):.3f} | {mean(mt[ND], HAND):.4f} | {mean(mt['R@50'], HAND):.3f} |")

# ---------------------------------------------------------------- 5. expectations
rise = {p: (mean(pq(CHOSEN, "test", p)["R@50"], ALL) - mean(pq("E", "test", p)["R@50"], ALL)) for p in "RAB"}
rise_m = {p: (mean(pq(CHOSEN, "test", p)["R@50"], ALL) - mean(pq("M", "test", p)["R@50"], ALL)) for p in "RAB"}
nd = {p: {c: mean(pq(c, "test", p)[ND], ALL) for c in ("E", "M", CHOSEN)} for p in "RAB"}
exp1 = all(nd[p][CHOSEN] >= max(nd[p]["E"], nd[p]["M"]) for p in "RAB")
exp2 = all(0.01 <= rise[p] <= 0.02 for p in "RAB")
gain_e, gain_m = nd["B"][CHOSEN] - nd["B"]["E"], nd["B"][CHOSEN] - nd["B"]["M"]
exp3 = gain_e > 0 and 0 <= gain_m < 0.01
L += ["", "## 5. The three expectations written before the run (descriptive; test, all 836)", "",
      f"1. *The combination is at least as good as the better of E and M on every path* (nDCG@10): **{'held' if exp1 else 'did not hold'}**. "
      + "; ".join(f"{p}: {CHOSEN} {nd[p][CHOSEN]:.4f} vs best of E, M {max(nd[p]['E'], nd[p]['M']):.4f}" for p in "RAB") + ".",
      f"2. *R@50 rises by 1 to 2 points* (read here as: 0.010 to 0.020 over E on each path): **{'held' if exp2 else 'did not hold'}**. R@50 change of {CHOSEN} over E: "
      + ", ".join(f"{p} {rise[p]:+.3f}" for p in "RAB") + "; over M: " + ", ".join(f"{p} {rise_m[p]:+.3f}" for p in "RAB") + ".",
      f"3. *B gains over E, but the gain over M alone is small* (read here as: positive over E, between 0 and +0.010 nDCG@10 over M): **{'held' if exp3 else 'did not hold'}**. Path B: {CHOSEN} - E {gain_e:+.4f}, {CHOSEN} - M {gain_m:+.4f}.",
      "",
      "(The two numeric readings in 2 and 3 are the script's reading of the plan's wording; the plain numbers are given so the reader can judge.)"]

L += ["", "## Caveats (to repeat wherever these numbers are used)", "",
      "- This is the first stage only. A better first stage (more of the right statutes in the top 50) does not by itself mean a better pipeline: the re-ranker blend after it is not run here.",
      "- `gte-multilingual-base` was chosen because it scored best on the test split. The three models share the same base model and the same train questions, so their mistakes are correlated and averaging them gains less than averaging independent models would.",
      "- Train and test cite the same 567 statutes and 98% of the test questions' statutes occur in the train pairs (label overlap).",
      "- The dev numbers used for the choice are slightly optimistic for the models (their epochs were chosen on dev with seed 42). D-MIX-ALL was at the last epoch tried (5) and may be under-trained.",
      "- The Gujarati training questions are machine translations by the same system as the test queries of paths A and B, so part of M's and G's gain on B can be translation style; the 40 hand-written queries are the only check and are descriptive (n = 40).",
      "- The family and non-family splits are defined by the cited statutes (`is_family()`), not by a legal-area label. Equal weights were fixed in advance; other weights were not tried.",
      "- Combining is done on the piece scores (the two statutes with several pieces take the best piece of the averaged score); for the other 565 statutes this is identical to averaging per statute."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- candidates of the chosen combination
def read_queries(fname, spacing):
    rows = [l.rstrip("\n").split("\t", 1) for l in open(PROC / fname, encoding="utf-8")]
    assert rows[0][0] == "query_id", rows[0]
    return {i: (fix_spacing(t) if spacing else t) for i, t in rows[1:]}


def query_file(split, path):
    base = SPLITS[split][1]
    if split == "hand":
        return f"{base}_{'gu2en' if path == 'A' else 'gu'}.tsv", False
    return f"{base}_{'masked' if path == 'R' else PATHS[path]}.tsv", path == "R"


ARGS.cand_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(PROC / "rerank_ft" / "statutes_en.jsonl", ARGS.cand_dir / "statutes_en.jsonl")
written = []
for split in SPLITS:
    for p in ("AB" if split == "hand" else "RAB"):
        texts = read_queries(*query_file(split, p))
        qids, sc = combo_scores(CHOSEN, split, p)
        assert set(qids) <= set(texts)
        r = rank(sc, DEPTH)
        with open(ARGS.cand_dir / f"cands_{split}_{p}.jsonl", "w", encoding="utf-8") as f:
            for i, hits in r.items():
                f.write(json.dumps({"query_id": qids[i], "query": texts[qids[i]], "candidates": [s for s, _ in hits], "first_stage": [round(x, 6) for _, x in hits]}, ensure_ascii=False) + "\n")
        # same queries, same texts, same order as the files of the fine-tuned pipeline
        old = [json.loads(l) for l in open(PROC / "rerank_ft" / f"cands_{split}_{p}.jsonl", encoding="utf-8")]
        new = [json.loads(l) for l in open(ARGS.cand_dir / f"cands_{split}_{p}.jsonl", encoding="utf-8")]
        assert [(o["query_id"], o["query"]) for o in old] == [(n["query_id"], n["query"]) for n in new], f"{split}_{p}: queries differ from rerank_ft"
        written.append(f"cands_{split}_{p}.jsonl ({len(new)})")

print("\n".join(l for l in L if l.startswith(("## ", "**Chosen", "**Pass rule", "- **E alone")) or "significant after Holm" in l or l.startswith(("| C1", "| C2", "| E (", "| M (", "| G (", f"| {CHOSEN} vs E"))))
print(f"\nwrote {ARGS.out}")
print(f"wrote {ARGS.cand_dir}: statutes_en.jsonl, " + ", ".join(written))
