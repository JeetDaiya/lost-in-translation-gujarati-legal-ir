"""Fine-tuning study: do the fine-tuned gte models (D-EN, D-GU, D-MIX) beat the untuned gte, and does Gujarati training help the Gujarati questions?

Reads the vectors made on Kaggle by notebooks/finetune_stageB_kaggle.ipynb (data/processed/enc_ft/<model>_s<seed>/ and enc_ft/gte = the UNTUNED gte encoded
in the same Kaggle environment) and searches them with a plain matrix product (the same inner product as the ChromaDB "ip" runs), best chunk per statute.
Paths: R = masked English queries (spacing fixed) vs English statutes, A = Gujarati translated back to English vs English statutes, B = Gujarati queries vs
English statutes, E = Gujarati queries vs Gujarati statutes (the model was NOT trained for E). Formats: limit (whole statute, the headline) and c128t
(128-token pieces with the "<Act>. <title>" header; a lead only, its dev replication F5 was not confirmed).

Plan, families and pass rules were fixed in docs/decisions.md (2026-11-26, corrected 2026-11-27) before any run. Unit of analysis: per-query nDCG@10 averaged over
the 3 seeds (42, 43, 44); paired randomisation test (100,000 sign flips, seed 0); a separate Holm correction per family:
  FT1 (12)  D-EN, D-GU, D-MIX vs untuned gte on R, A, B, E, whole-statute format, family test queries (323)
  FT2 (3)   language of training, path B: D-GU vs D-EN, D-MIX vs D-EN, D-MIX vs D-GU (family 323, whole-statute format)
  FT3 (9)   D models vs untuned on R, A, B in the c128t format (family 323)
  FT4 (9)   D models vs untuned on R, A, B on the 513 NON-family test queries (whole-statute format): does it hurt outside the training area?
Descriptive only (no test): the language gap before and after, recall at 10/50/100, all-836 numbers, spread over seeds, dev numbers of the final models,
the 40 hand-written Gujarati queries (H) against the machine-translated ones (MT) of the same 40 queries.
Pass rules (written in advance): "fine-tuning helps path X" = positive change and Holm < 0.05 in FT1; "Gujarati training helps the language gap" =
D-GU or D-MIX beats D-EN on B with Holm < 0.05 in FT2.

Writes results/finetune.md. Needs ir_measures, numpy and chromadb (vector_store.statute_ranking), i.e. the project environment.
Usage: python scripts/finetune_study.py [--enc-dir data/processed/enc_ft] [--colab-dir data/processed/enc/gte] [--out FILE]
"""
import argparse
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, ScoredDoc, nDCG

from holm import holm_adjust
from vector_store import statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--enc-dir", type=Path, default=PROCESSED / "enc_ft")
ap.add_argument("--colab-dir", type=Path, default=PROCESSED / "enc" / "gte", help="untuned gte encoded on Colab earlier (reproduction check only)")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "finetune.md")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0
VARIANTS, SEEDS = ["D-EN", "D-GU", "D-MIX"], [42, 43, 44]
PATHS = {"R": ("en", "en"), "A": ("gu2en", "en"), "B": ("gu", "en"), "E": ("gu", "gu")}   # path -> (query set, corpus)
MEASURES = [nDCG @ 10, R @ 10, R @ 50, R @ 100]
ND = "nDCG@10"

# ---------------------------------------------------------------- ids and qrels
qrels_test = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
qrels_dev = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_dev.txt")))
ALL = sorted({q.query_id for q in qrels_test})
FAM = sorted(set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(ALL) - set(FAM))
HAND = sorted((PROCESSED / "hand_test_ids.txt").read_text(encoding="utf-8").split())
DEV = sorted({q.query_id for q in qrels_dev})
assert (len(ALL), len(FAM), len(NONFAM), len(HAND), len(DEV)) == (836, 323, 513, 40, 826), (len(ALL), len(FAM), len(NONFAM), len(HAND), len(DEV))
assert set(FAM) <= set(ALL) and set(HAND) <= set(ALL)
SPLITS = {"test": ("", qrels_test, ALL), "dev": ("dev_", qrels_dev, DEV), "hand": ("hand_", qrels_test, HAND)}
# which (format, path) pairs are computed for each split
PLAN = {"test": [(f, p) for f in ("limit", "c128t") for p in PATHS], "dev": [("limit", p) for p in "RAB"], "hand": [("limit", p) for p in "AB"]}


def per_query(rank, qrels, ids):
    """rank {qid: [statute ids, best first]} -> {measure name: {qid: value}} (queries without a result score 0)"""
    docs = [ScoredDoc(q, s, 1.0 / (i + 1)) for q, ss in rank.items() for i, s in enumerate(ss)]
    out = {str(m): dict.fromkeys(ids, 0.0) for m in MEASURES}
    for m in ir_measures.iter_calc(MEASURES, [x for x in qrels if x.query_id in set(ids)], docs):
        out[str(m.measure)][m.query_id] = m.value
    return out


_corpus = {}


def corpus(d, c, fmt):
    key = (str(d), c, fmt)
    if key not in _corpus:
        vec = np.load(d / f"{c}_{fmt}_statutes.npy").astype(np.float32)
        rows = [l.rstrip("\n").split("\t") for l in open(d / f"{c}_{fmt}_chunks.tsv", encoding="utf-8")][1:]
        sids = [r[1] for r in rows]
        assert len(sids) == len(vec)
        _corpus[key] = (vec, sids)
    return _corpus[key]


def search(d, split, qs, c, fmt):
    prefix = SPLITS[split][0]
    q = np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32)
    qids = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
    assert sorted(qids) == SPLITS[split][2] and len(q) == len(SPLITS[split][2]), f"{d.name}: query ids of {split}/{qs} do not match the qrels"
    vec, sids = corpus(d, c, fmt)
    ranking = statute_ranking(q @ vec.T, sids, depth=100, rule="best")
    return {qids[i]: [s for s, _ in hits] for i, hits in ranking.items()}


# ---------------------------------------------------------------- search everything
res = {}   # (source, split, fmt, path) -> {measure: {qid: value}}
sources = {"gte": ARGS.enc_dir / "gte"} | {f"{v}_s{s}": ARGS.enc_dir / f"{v}_s{s}" for v in VARIANTS for s in SEEDS}
for name, d in sources.items():
    assert d.is_dir(), f"missing {d}"
    for split, plan in PLAN.items():
        for fmt, p in plan:
            qs, c = PATHS[p]
            res[(name, split, fmt, p)] = per_query(search(d, split, qs, c, fmt), SPLITS[split][1], SPLITS[split][2])
    print(f"{name}: searched", flush=True)
for fmt, p in PLAN["test"]:      # the Colab-encoded untuned gte: only to check that the Kaggle baseline reproduces the old numbers
    qs, c = PATHS[p]
    res[("gte-colab", "test", fmt, p)] = per_query(search(ARGS.colab_dir, "test", qs, c, fmt), qrels_test, ALL)


def avg(v, split, fmt, p, m=ND):
    """per-query value of variant v (a D model: mean of its 3 seeds; 'gte' / 'gte-colab': the single run)"""
    if v in ("gte", "gte-colab"):
        return res[(v, split, fmt, p)][m]
    per = [res[(f"{v}_s{s}", split, fmt, p)][m] for s in SEEDS]
    return {q: float(np.mean([x[q] for x in per])) for q in per[0]}


def mean(d, ids):
    return float(np.mean([d[q] for q in ids]))


def sign_flip_p(diff):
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
    b = mean(base, ids)
    return {"base": b, "other": mean(other, ids), "change": float(d.mean()), "rel": float(d.mean() / b) if b else float("nan"),
            "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "p": sign_flip_p(d)}


def family_table(rows, title, note):
    """rows: [(label columns tuple, base per-query dict, other per-query dict, ids)]"""
    out = [(lab, compare(b, o, ids)) for lab, b, o, ids in rows]
    holm = holm_adjust([r["p"] for _, r in out])
    L = ["", f"## {title}", "", note, "", "| Model / comparison | Path | base | other | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for (lab, r), h in zip(out, holm):
        L.append(f"| {lab[0]} | {lab[1]} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, out, holm


# ---------------------------------------------------------------- the families
untuned = lambda fmt, p: avg("gte", "test", fmt, p)
FT1 = [((f"{v} vs untuned", p), untuned("limit", p), avg(v, "test", "limit", p), FAM) for v in VARIANTS for p in "RABE"]
FT2 = [((f"{a} vs {b}", "B"), avg(b, "test", "limit", "B"), avg(a, "test", "limit", "B"), FAM) for a, b in (("D-GU", "D-EN"), ("D-MIX", "D-EN"), ("D-MIX", "D-GU"))]
FT3 = [((f"{v} vs untuned (c128t)", p), untuned("c128t", p), avg(v, "test", "c128t", p), FAM) for v in VARIANTS for p in "RAB"]
FT4 = [((f"{v} vs untuned (513 non-family)", p), untuned("limit", p), avg(v, "test", "limit", p), NONFAM) for v in VARIANTS for p in "RAB"]
assert (len(FT1), len(FT2), len(FT3), len(FT4)) == (12, 3, 9, 9)

L = ["# Fine-tuning gte-multilingual-base on the family train queries", "",
     "Generated by `scripts/finetune_study.py`. Do not edit by hand.", "",
     "Models: **D-EN** (trained on the masked English queries), **D-GU** (machine-translated Gujarati queries), **D-MIX** (both); statutes always English, plain batches of 64, "
     "epochs chosen on dev (D-EN 2, D-GU 2, D-MIX 1), seeds 42, 43, 44 (the seed-42 model is a fresh run, see `docs/decisions.md`). **Untuned** = `gte-multilingual-base` encoded in the same "
     "Kaggle environment. Paths: **R** masked English queries vs English statutes; **A** Gujarati translated back to English vs English statutes; **B** Gujarati vs English statutes; "
     "**E** Gujarati vs Gujarati statutes (not trained for). Formats: **limit** = whole statute (headline), **c128t** = 128-token pieces with the statute header (a lead only: its dev replication F5 was not confirmed). "
     f"Numbers are nDCG@10 per query averaged over the 3 seeds, then over the queries; headline subset = the 323 family test queries. Test = paired randomisation test ({N_PERM:,} sign flips, seed {SEED}), "
     "**Holm** adjusted within each family only (below 0.05 = significant after correction). Plan, families and pass rules: `docs/decisions.md` (2026-11-26, corrected 2026-11-27)."]

# ---- 0. the untuned baseline must reproduce the old numbers
EXPECT = {("limit", "all"): {"R": 0.1989, "A": 0.2014, "B": 0.1746, "E": 0.1596}, ("c128t", "all"): {"R": 0.2228, "A": 0.2225, "B": 0.1903, "E": 0.1756},
          ("limit", "fam"): {"R": 0.2200, "A": 0.2275, "B": 0.1915, "E": 0.1808}}
L += ["", "## 0. Check: does the untuned baseline reproduce the earlier numbers?", "",
      "nDCG@10 of the untuned gte. *Earlier* = the numbers in `docs/results.md` (vectors encoded on Colab with transformers 4.x); *Colab vectors* = the same earlier vectors searched by this script; "
      "*Kaggle* = the untuned model encoded in the same environment as the fine-tuned ones (the baseline used below). A clear difference between the last two would mean the library version matters.", "",
      "| Format | Queries | Path | Earlier | Colab vectors | Kaggle | Kaggle - Colab |", "|---|---|---|---|---|---|---|"]
worst = 0.0
for (fmt, sub), exp in EXPECT.items():
    ids = ALL if sub == "all" else FAM
    for p in "RABE":
        c, k = mean(avg("gte-colab", "test", fmt, p), ids), mean(avg("gte", "test", fmt, p), ids)
        worst = max(worst, abs(c - exp[p]))
        L.append(f"| {fmt} | {'all 836' if sub == 'all' else 'family 323'} | {p} | {exp[p]:.4f} | {c:.4f} | {k:.4f} | {k - c:+.4f} |")
L += ["", f"Largest difference between the Colab vectors searched here and the earlier numbers: {worst:.4f} " + ("(reproduced)." if worst < 0.002 else "**(NOT reproduced: check before trusting anything below)**.")]

# ---- 1. headline table
L += ["", "## 1. Headline: mean nDCG@10, 323 family test queries, whole-statute format", "", "| Model | R | A | B | E |", "|---|---|---|---|---|",
      "| untuned gte | " + " | ".join(f"{mean(untuned('limit', p), FAM):.4f}" for p in "RABE") + " |"]
for v in VARIANTS:
    L.append(f"| {v} | " + " | ".join(f"{mean(avg(v, 'test', 'limit', p), FAM):.4f}" for p in "RABE") + " |")

t1, out1, holm1 = family_table(FT1, "FT1 (12): fine-tuned vs untuned, same path, 323 family test queries, whole-statute format",
                               "Each D model against the untuned gte on the same path. Path E (Gujarati statutes) was not trained for.")
L += t1
helps = {p: [lab[0].split()[0] for (lab, r), h in zip(out1, holm1) if lab[1] == p and r["change"] > 0 and h < 0.05] for p in "RABE"}
L += ["", "**Pass rule 1 (written in advance): \"fine-tuning helps path X\" = positive change and Holm < 0.05 in FT1.** Result: " +
      "; ".join(f"path {p}: {', '.join(helps[p]) if helps[p] else 'no model'}" for p in "RABE") + "."]

t2, out2, holm2 = family_table(FT2, "FT2 (3): does the language of training matter? Path B, 323 family test queries, whole-statute format",
                               "base = the second model, other = the first (change = first - second).")
L += t2
ok2 = [(lab[0], r["change"] > 0 and h < 0.05) for (lab, r), h in zip(out2, holm2) if lab[0].split()[0] in ("D-GU", "D-MIX") and lab[0].endswith("D-EN")]
L += ["", "**Pass rule 2 (written in advance): \"Gujarati training helps the language gap\" = D-GU or D-MIX beats D-EN on B with Holm < 0.05 in FT2.** Result: "
      + ("**YES**" if any(x for _, x in ok2) else "**NO**") + " (" + "; ".join(f"{n}: {'yes' if x else 'no'}" for n, x in ok2) + ")."]

t3, _, _ = family_table(FT3, "FT3 (9): the same in the c128t format (a lead: its dev replication was not confirmed)", "Each D model in the c128t format against the untuned gte in the c128t format.")
L += t3
t4, _, _ = family_table(FT4, "FT4 (9): does fine-tuning hurt outside the training area? The 513 non-family test queries, whole-statute format",
                        "The models were trained on family-law queries only; these test queries cite other statutes.")
L += t4

# ---- 2. language gap
L += ["", "## 2. The language gap before and after (descriptive; 323 family test queries, whole-statute format)", "",
      "Gap = nDCG@10 of R minus nDCG@10 of the Gujarati path, as a share of R. A smaller gap means the Gujarati questions lose less.", "",
      "| Model | R | A | B | gap R - A | gap R - B | gap R - B as share of R |", "|---|---|---|---|---|---|---|"]
for v in ["gte"] + VARIANTS:
    r, a, b = (mean(avg(v, "test", "limit", p), FAM) for p in "RAB")
    L.append(f"| {'untuned gte' if v == 'gte' else v} | {r:.4f} | {a:.4f} | {b:.4f} | {r - a:+.4f} | {r - b:+.4f} | {(r - b) / r:.1%} |")

# ---- 3. recall
L += ["", "## 3. Recall at 10, 50 and 100 (descriptive; mean over queries; whole-statute format)", "",
      "Recall@K = the share of a query's relevant statutes found in the top K. The re-ranking study showed that a re-ranker can only reorder the first-stage top 100, so a model that pulls more statutes into the top 50 or 100 matters.", ""]
for sub, ids, nm in (("fam", FAM, "323 family test queries"), ("all", ALL, "all 836 test queries")):
    L += [f"### {nm}", "", "| Model | Path | R@10 | R@50 | R@100 | nDCG@10 |", "|---|---|---|---|---|---|"]
    for p in "RABE":
        for v in ["gte"] + VARIANTS:
            L.append(f"| {'untuned gte' if v == 'gte' else v} | {p} | " + " | ".join(f"{mean(avg(v, 'test', 'limit', p, m), ids):.3f}" for m in ("R@10", "R@50", "R@100")) + f" | {mean(avg(v, 'test', 'limit', p), ids):.4f} |")
    L.append("")

# ---- 4. all-836 and c128t numbers
L += ["## 4. All 836 test queries and the c128t format (descriptive)", "", "| Format | Model | R | A | B | E |", "|---|---|---|---|---|---|"]
for fmt in ("limit", "c128t"):
    for v in ["gte"] + VARIANTS:
        L.append(f"| {fmt} | {'untuned gte' if v == 'gte' else v} | " + " | ".join(f"{mean(avg(v, 'test', fmt, p), ALL):.4f}" for p in "RABE") + " |")

# ---- 5. seeds
L += ["", "## 5. Spread over the three seeds (descriptive; 323 family test queries, whole-statute format)", "",
      "Mean nDCG@10 of each seed separately. If the spread is as large as a difference between two models, that difference is not reliable.", "",
      "| Model | Path | seed 42 | seed 43 | seed 44 | range |", "|---|---|---|---|---|---|"]
for v in VARIANTS:
    for p in "RABE":
        xs = [mean(res[(f"{v}_s{s}", "test", "limit", p)][ND], FAM) for s in SEEDS]
        L.append(f"| {v} | {p} | " + " | ".join(f"{x:.4f}" for x in xs) + f" | {max(xs) - min(xs):.4f} |")

# ---- 6. dev
L += ["", "## 6. Dev queries (826), whole-statute format, the final models (descriptive)", "",
      "The epochs were chosen on dev with seed 42 (`results/finetune_epochs.md`), so these dev numbers are optimistic for the chosen epochs.", "", "| Model | R | A | B |", "|---|---|---|---|"]
for v in ["gte"] + VARIANTS:
    L.append(f"| {'untuned gte' if v == 'gte' else v} | " + " | ".join(f"{mean(avg(v, 'dev', 'limit', p), DEV):.4f}" for p in "RAB") + " |")

# ---- 7. hand-written
L += ["", "## 7. The 40 hand-written Gujarati queries (H) against the machine-translated ones (MT) of the same 40 questions (descriptive, n = 40)", "",
      "H = Gujarati written by the team; MT = the machine translation of the same question that the models were trained on in style. A model that gained on MT but not on H may have learned the translation system's style, not Gujarati.", "",
      "| Model | Path | H | MT | H - MT |", "|---|---|---|---|---|"]
for v in ["gte"] + VARIANTS:
    for p in "AB":
        h, mt = mean(avg(v, "hand", "limit", p), HAND), mean(avg(v, "test", "limit", p), HAND)
        L.append(f"| {'untuned gte' if v == 'gte' else v} | {p} | {h:.4f} | {mt:.4f} | {h - mt:+.4f} |")
L += ["", "Change by fine-tuning on the 40 questions (H, path B): " + "; ".join(
    f"{v} {mean(avg(v, 'hand', 'limit', 'B'), HAND) - mean(avg('gte', 'hand', 'limit', 'B'), HAND):+.4f}" for v in VARIANTS) + " (MT, path B): " + "; ".join(
    f"{v} {mean(avg(v, 'test', 'limit', 'B'), HAND) - mean(avg('gte', 'test', 'limit', 'B'), HAND):+.4f}" for v in VARIANTS) + "."]

L += ["", "## Caveats (to repeat wherever these numbers are used)", "",
      "- `gte-multilingual-base` was chosen because it scored best on the test split; the other models have no dev vectors, so \"also best on dev\" cannot be checked.",
      "- The training and test Gujarati questions come from the same machine-translation system, so a gain of D-GU on path B may be translation style; section 7 (hand-written queries, n = 40) is the only check.",
      "- Path E (Gujarati statutes) was not trained for; the statute side of training is always English.",
      "- The popular statutes dominate the pairs (498A 703, CrPC 125 581, HMA 13 562 of 6,647); the model may mostly have learned which statutes are cited often. Only 567 statutes exist, and train and test cite the same statutes.",
      "- Batches were plain random batches of 64, so a popular statute can appear several times in one batch and counts as a wrong answer there (`NO_DUPLICATES` did not take effect; `docs/decisions.md`, correction of 2026-11-27).",
      "- The epoch of each model was chosen on dev with seed 42 only (the curves are flat); the seed-42 model here is a fresh run, not the checkpoint scored on dev.",
      "- The c128t comparison (FT3) is a lead as long as its dev replication F5 stays unconfirmed."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("## ") or "significant after Holm" in l or l.startswith("**Pass rule") or l.startswith("| untuned") or l.startswith("| D-") and l.count("|") == 6))
print(f"\n{ARGS.out}: written")
