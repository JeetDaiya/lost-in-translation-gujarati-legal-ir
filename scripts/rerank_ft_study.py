"""Does the fine-tuned re-ranker (bge-reranker-v2-m3, English version) beat the first stage? Plan and pass rules: docs/decisions.md, 2026-11-29, "Fine-tuning the re-ranker".

Reads  data/processed/rerank_ft/cands_<split>_<path>.jsonl     the first-stage candidates (D-EN-ALL, mean of 3 seeds, top 50) with their scores (scripts/rerank_ft_candidates.py)
       data/processed/rerank_ft_out/scores/e<k>/scores_<set>.npz  the re-ranker's scores (made on Kaggle by notebooks/rerank_ft_kaggle.ipynb): dev for epochs 1 and 2,
                                                                  test and hand-written for the epoch chosen on dev
       data/processed/rerank_ft_out/chosen_epoch.json
Three rankings per set: FS = the first-stage order, RR = the re-ranker alone (the 50 candidates sorted by its score), BL = the blend: per query both score lists are
z-scored over the 50 candidates and score = (1 - w) * FS + w * RR, with w in {0, 0.1, ..., 1} chosen on the DEV queries only (best mean dev nDCG@10 over R, A, B for the
chosen epoch, a tie goes to the smaller w) and applied once to the test queries. Epoch: re-computed here by the rule (higher mean dev nDCG@10 of RR over R, A, B; a tie
goes to epoch 1) and must equal the one the notebook used.
Families (test, per-query nDCG@10, paired randomisation test with 100,000 sign flips, seed 0, a separate Holm per family):
  RF1 (3) RR vs FS on R, A, B, all 836    RF2 (3) BL vs FS on R, A, B, all 836    RF3 (3) BL vs RR on R, A, B, all 836
  RF4 (6) BL vs FS on the 323 family and the 513 non-family queries, R, A, B
Pass rules (written in advance): "the fine-tuned re-ranker alone helps" = positive change and Holm < 0.05 on path R in RF1; "re-ranking with the blend helps" = the same on path R in RF2.
Descriptive, no test: nDCG@10 and R@10 per path and subset, the language gap, the dev curves over w and epochs, the 40 hand-written queries (H) against the machine-translated ones (MT).
Writes results/rerank_ft.md. Needs ir_measures and numpy.   Usage: python scripts/rerank_ft_study.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, ScoredDoc, nDCG

from holm import holm_adjust

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--cands-dir", type=Path, default=PROC / "rerank_ft")
ap.add_argument("--scores-dir", type=Path, default=PROC / "rerank_ft_out")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "rerank_ft.md")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0
WS = [round(0.1 * i, 1) for i in range(11)]
PATHS = "RAB"
MEASURES = [nDCG @ 10, R @ 10]

qrels = {"test": list(ir_measures.read_trec_qrels(str(PROC / "qrels_test.txt"))), "dev": list(ir_measures.read_trec_qrels(str(PROC / "qrels_dev.txt")))}
ALL = sorted({q.query_id for q in qrels["test"]})
DEV = sorted({q.query_id for q in qrels["dev"]})
FAM = sorted(set((PROC / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(ALL) - set(FAM))
HAND = sorted((PROC / "hand_test_ids.txt").read_text(encoding="utf-8").split())
assert (len(ALL), len(DEV), len(FAM), len(NONFAM), len(HAND)) == (836, 826, 323, 513, 40)
IDS = {"test": ALL, "dev": DEV, "hand": HAND}


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-9)


cands = {}    # (split, path) -> dict(query_ids, cand (n x K) array of statute ids, first (n x K))
for split in ("test", "dev", "hand"):
    for p in ("AB" if split == "hand" else PATHS):
        rows = read_jsonl(ARGS.cands_dir / f"cands_{split}_{p}.jsonl")
        cands[(split, p)] = {"qids": [r["query_id"] for r in rows], "cand": np.array([r["candidates"] for r in rows]), "first": np.array([r["first_stage"] for r in rows], dtype=np.float64)}


def rr_scores(epoch, split, p):
    z = np.load(ARGS.scores_dir / "scores" / f"e{epoch}" / f"scores_{split}_{p}.npz")
    c = cands[(split, p)]
    assert [str(q) for q in z["query_ids"]] == c["qids"] and (z["candidates"] == c["cand"]).all(), f"{split}_{p} epoch {epoch}: candidates differ from the first stage's"
    return z["scores"].astype(np.float64)


def ranking(split, p, score):
    """score (n x K) -> {qid: [statute ids best first]}; ties keep the first-stage order"""
    c = cands[(split, p)]
    order = np.argsort(-score, axis=1, kind="stable")
    return {q: [str(c["cand"][i][j]) for j in order[i]] for i, q in enumerate(c["qids"])}


def per_query(split, rank):
    ids = IDS[split]
    q = qrels["dev" if split == "dev" else "test"]
    docs = [ScoredDoc(qq, s, 1.0 / (i + 1)) for qq, ss in rank.items() for i, s in enumerate(ss)]
    out = {str(m): dict.fromkeys(ids, 0.0) for m in MEASURES}
    for m in ir_measures.iter_calc(MEASURES, [x for x in q if x.query_id in set(ids)], docs):
        out[str(m.measure)][m.query_id] = m.value
    return out


def blend(split, p, epoch, w):
    return (1 - w) * zscore(cands[(split, p)]["first"]) + w * zscore(rr_scores(epoch, split, p))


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


def compare(base, other, ids):
    d = np.array([other[q] - base[q] for q in ids])
    b = mean(base, ids)
    return {"base": b, "other": mean(other, ids), "change": float(d.mean()), "rel": float(d.mean() / b) if b else float("nan"),
            "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}


def family_table(rows, title, note):
    out = [(lab, compare(b, o, ids)) for lab, b, o, ids in rows]
    holm = holm_adjust([r["p"] for _, r in out])
    L = ["", f"## {title}", "", note, "", "| Comparison | Path | base | other | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for (lab, r), h in zip(out, holm):
        L.append(f"| {lab[0]} | {lab[1]} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, out, holm


# ---------------------------------------------------------------- epoch and weight, both from dev only
EPOCHS = sorted(int(p.name[1:]) for p in (ARGS.scores_dir / "scores").glob("e*") if (p / "scores_dev_R.npz").exists())
assert EPOCHS, "no dev scores found"
dev_alone = {k: {p: mean(per_query("dev", ranking("dev", p, rr_scores(k, "dev", p)))["nDCG@10"], DEV) for p in PATHS} for k in EPOCHS}
dev_fs = {p: mean(per_query("dev", ranking("dev", p, cands[("dev", p)]["first"]))["nDCG@10"], DEV) for p in PATHS}
chosen = min(EPOCHS, key=lambda k: (-round(np.mean(list(dev_alone[k].values())), 12), k))
notebook_choice = json.loads((ARGS.scores_dir / "chosen_epoch.json").read_text())["chosen"]
assert chosen == notebook_choice, f"the epoch rule gives {chosen}, the notebook used {notebook_choice}"
dev_blend = {w: {p: mean(per_query("dev", ranking("dev", p, blend("dev", p, chosen, w)))["nDCG@10"], DEV) for p in PATHS} for w in WS}
best_mean = max(np.mean(list(dev_blend[w].values())) for w in WS)
W = min(w for w in WS if np.mean(list(dev_blend[w].values())) >= best_mean - 1e-12)
print(f"epoch chosen on dev: {chosen}; blend weight chosen on dev: {W}")

# ---------------------------------------------------------------- test
res = {}   # (path, kind) -> {"nDCG@10": {qid: v}, "R@10": {...}}  kind FS RR BL
for p in PATHS:
    for kind, score in (("FS", cands[("test", p)]["first"]), ("RR", rr_scores(chosen, "test", p)), ("BL", blend("test", p, chosen, W))):
        res[(p, kind)] = per_query("test", ranking("test", p, score))
ND, RC = "nDCG@10", "R@10"
get = lambda p, kind, m=ND: res[(p, kind)][m]
KIND = {"FS": "first stage (D-EN-ALL ensemble)", "RR": "re-ranker alone", "BL": f"blend (w = {W})"}

RF1 = [((f"re-ranker alone vs first stage (all 836)", p), get(p, "FS"), get(p, "RR"), ALL) for p in PATHS]
RF2 = [((f"blend vs first stage (all 836)", p), get(p, "FS"), get(p, "BL"), ALL) for p in PATHS]
RF3 = [((f"blend vs re-ranker alone (all 836)", p), get(p, "RR"), get(p, "BL"), ALL) for p in PATHS]
RF4 = [((f"blend vs first stage ({nm})", p), get(p, "FS"), get(p, "BL"), ids) for nm, ids in (("323 family", FAM), ("513 non-family", NONFAM)) for p in PATHS]
assert (len(RF1), len(RF2), len(RF3), len(RF4)) == (3, 3, 3, 6)

L = ["# Fine-tuned re-ranker (bge-reranker-v2-m3, English version) on top of D-EN-ALL", "",
     "Generated by `scripts/rerank_ft_study.py`. Do not edit by hand.", "",
     "First stage: D-EN-ALL, whole-statute format, a statute's score = the mean over the 3 seeds, top 50 per query (`scripts/rerank_ft_candidates.py`). Re-ranker: `BAAI/bge-reranker-v2-m3` fine-tuned "
     "on the 6,465 train questions (1 relevant + 7 wrong statutes per group, wrong ones from the untuned gte's top 30), one seed. **FS** = first-stage order, **RR** = the 50 candidates sorted by the re-ranker, "
     f"**BL** = blend with weight w = **{W}** on the re-ranker (z-scored per query; w chosen on dev). Epoch chosen on dev: **{chosen}**. Paths: **R** masked English queries; **A** Gujarati translated back to English; "
     "**B** Gujarati queries; statutes English. nDCG@10 per query. Test = paired randomisation test (100,000 sign flips, seed 0), **Holm** within each family. "
     "Plan, families, pass rules and expectations: `docs/decisions.md` (2026-11-29, \"Fine-tuning the re-ranker\")."]

L += ["", "## 0. Checks and choices made on dev", "",
      "The epoch rule (higher mean dev nDCG@10 of the re-ranker alone over R, A, B; a tie goes to the smaller epoch) and the blend weight rule use dev queries only.", "",
      "| | R | A | B | mean |", "|---|---|---|---|---|", f"| first stage (dev) | {dev_fs['R']:.4f} | {dev_fs['A']:.4f} | {dev_fs['B']:.4f} | {np.mean(list(dev_fs.values())):.4f} |"]
for k in EPOCHS:
    L.append(f"| re-ranker alone, epoch {k}{' (chosen)' if k == chosen else ''} (dev) | " + " | ".join(f"{dev_alone[k][p]:.4f}" for p in PATHS) + f" | {np.mean(list(dev_alone[k].values())):.4f} |")
L += ["", f"Blend, chosen epoch {chosen}, dev nDCG@10 over w (w = 0 is the first stage, w = 1 the re-ranker alone; the weight is chosen on these same dev queries, so they are in-sample):", "",
      "| w | " + " | ".join(f"{w:.1f}" for w in WS) + " |", "|---|" + "---|" * len(WS)]
for p in PATHS:
    L.append(f"| {p} | " + " | ".join(f"{dev_blend[w][p]:.4f}" for w in WS) + " |")
L.append("| mean | " + " | ".join(f"{np.mean(list(dev_blend[w].values())):.4f}" for w in WS) + " |")
L += ["", f"Chosen: epoch **{chosen}**, w = **{W}**. The first-stage numbers on test reproduce `results/finetune_all.md` only approximately (this is the 3-seed ensemble; the single-seed mean is lower)."]

L += ["", "## 1. Headline: mean nDCG@10 on the test queries"]
for ids, nm in ((ALL, "all 836 test queries"), (FAM, "323 family test queries"), (NONFAM, "513 non-family test queries")):
    L += ["", f"### {nm}", "", "| Ranking | R | A | B | R@10 (R) | R@10 (B) |", "|---|---|---|---|---|---|"]
    for kind in ("FS", "RR", "BL"):
        L.append(f"| {KIND[kind]} | " + " | ".join(f"{mean(get(p, kind), ids):.4f}" for p in PATHS) + f" | {mean(get('R', kind, RC), ids):.3f} | {mean(get('B', kind, RC), ids):.3f} |")

fam = {}
for key, rows, title, note in (
        ("RF1", RF1, "RF1 (3): the re-ranker alone against the first stage, all 836 test queries", "change = re-ranker alone minus first stage."),
        ("RF2", RF2, "RF2 (3): the blend against the first stage, all 836 test queries", f"change = blend (w = {W}, chosen on dev) minus first stage."),
        ("RF3", RF3, "RF3 (3): the blend against the re-ranker alone, all 836 test queries", "Does the first stage still add anything to the re-ranker? change = blend minus re-ranker alone."),
        ("RF4", RF4, "RF4 (6): the blend against the first stage, family and non-family test queries", "Where does a gain, if any, come from?")):
    t, out, holm = family_table(rows, title, note)
    L += t
    fam[key] = (out, holm)


def passed(key):
    out, holm = fam[key]
    r, h = [(r, h) for (lab, r), h in zip(out, holm) if lab[1] == "R"][0]
    return r["change"] > 0 and h < 0.05, r, h


for key, label in (("RF1", "the fine-tuned re-ranker alone helps"), ("RF2", "re-ranking with the blend helps")):
    ok, r, h = passed(key)
    L += ["", f"**Pass rule (written in advance): \"{label}\" = positive change and Holm < 0.05 on path R in {key}.** Result: **{'YES' if ok else 'NO'}** (change {r['change']:+.4f}, Holm {h:.3g})."]

L += ["", "## 2. The language gap (descriptive; all 836 test queries)", "", "Gap = nDCG@10 of R minus nDCG@10 of the Gujarati path, as a share of R.", "",
      "| Ranking | R | A | B | gap R - A | gap R - B | share of R |", "|---|---|---|---|---|---|---|"]
for kind in ("FS", "RR", "BL"):
    r, a, b = (mean(get(p, kind), ALL) for p in PATHS)
    L.append(f"| {KIND[kind]} | {r:.4f} | {a:.4f} | {b:.4f} | {r - a:+.4f} | {r - b:+.4f} | {(r - b) / r:.1%} |")

# ---- hand-written queries
hand = {}
for p in "AB":
    c = cands[("hand", p)]
    for kind, score in (("FS", c["first"]), ("RR", rr_scores(chosen, "hand", p)), ("BL", blend("hand", p, chosen, W))):
        hand[(p, kind)] = per_query("hand", ranking("hand", p, score))[ND]
L += ["", "## 3. The 40 hand-written Gujarati queries (H) against the machine-translated ones (MT) of the same 40 questions (descriptive, n = 40)", "",
      "H = Gujarati written by the team; MT = machine translation of the same question (taken from the test run of the same path). The re-ranker was trained on English questions only.", "",
      "| Ranking | Path | H | MT | H - MT |", "|---|---|---|---|---|"]
for kind in ("FS", "RR", "BL"):
    for p in "AB":
        h, mt = mean(hand[(p, kind)], HAND), mean(get(p, kind), HAND)
        L.append(f"| {KIND[kind]} | {p} | {h:.4f} | {mt:.4f} | {h - mt:+.4f} |")

L += ["", "## Caveats (to repeat wherever these numbers are used)", "",
      "- One training seed, one first stage: the numbers carry the seed noise of one run. The first stage is an ensemble of 3 embedding seeds, a little stronger than a single seed.",
      "- The wrong statutes used in training came from the untuned gte, not from the model whose list is re-ranked. The re-ranker only re-orders the top 50 (R@50 about 0.81 on R), so it cannot recover a statute below rank 50.",
      "- English training questions and English statutes only: a gain on B comes through the multilingual base model. The blend weight and the epoch were chosen on dev; dev numbers for them are in-sample.",
      "- Train and test cite the same 567 statutes (98% of the test questions' statutes occur in the train pairs), so a re-ranker may learn the popular statutes. gte was chosen on test scores. Labels are noisy (lawyers' answers).",
      "- The zero-shot re-ranker (`docs/results.md`, 2026-11-19) used the c128t gte first stage, top 100 and a different first stage's numbers; only the direction is comparable, not the values."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("## ") or "significant after Holm" in l or l.startswith("**Pass rule") or (l.startswith("| ") and (" vs " in l or l.startswith("| first stage") or l.startswith("| re-ranker") or l.startswith("| blend")))))
print(f"\n{ARGS.out}: written")
