"""More training data: does D-EN-ALL (trained on all 6,465 English train queries) beat D-EN (trained on the 2,384 family ones) and the untuned gte?

Reads the vectors made on Kaggle by notebooks/finetune_all_stageB_kaggle.ipynb (data/processed/enc_ft_all/D-EN-ALL_s<seed>/) and, from the first study,
the untuned gte and D-EN (data/processed/enc_ft/gte, enc_ft/D-EN_s<seed>), all encoded in the same Kaggle environment. Search = plain matrix product, best chunk
per statute (as scripts/finetune_study.py). Paths: R = masked English queries vs English statutes, A = Gujarati translated back to English vs English statutes,
B = Gujarati vs English statutes, E = Gujarati vs Gujarati statutes (not trained for). Format: whole statute ("limit", the headline); c128t is descriptive.

Plan, families and the pass rule were fixed in docs/decisions.md (row 2026-11-28 "More training data") before the run. Unit of analysis: per-query nDCG@10 averaged over
the 3 seeds (42, 43, 44); paired randomisation test (100,000 sign flips, seed 0); a separate Holm correction per family:
  FA1 (3)  D-EN-ALL vs D-EN on R, A, B, all 836 test queries
  FA2 (3)  the same on the 323 family test queries
  FA3 (3)  the same on the 513 non-family test queries
  FA4 (4)  D-EN-ALL vs the untuned gte on R, A, B, E, all 836 test queries
Pass rule (written in advance): "more training data helps" = D-EN-ALL beats D-EN on path R over all 836 queries with a positive change and Holm < 0.05 in FA1.
Descriptive only (no test): the same in the c128t format, recall at 10/50/100, the language gap, micro and macro F1 at the dev-chosen k (as scripts/f1_study.py),
the 40 hand-written queries, the seed spread, dev numbers.

Writes results/finetune_all.md. Needs ir_measures, numpy and chromadb (vector_store.statute_ranking), i.e. the project environment.
Usage: python scripts/finetune_all_study.py [--out FILE]
"""
import argparse
from collections import Counter
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, ScoredDoc, nDCG

from holm import holm_adjust
from vector_store import statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--first-dir", type=Path, default=PROCESSED / "enc_ft", help="untuned gte and D-EN of the first study")
ap.add_argument("--all-dir", type=Path, default=PROCESSED / "enc_ft_all", help="D-EN-ALL")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "finetune_all.md")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0
SEEDS = [42, 43, 44]
MODELS = ["gte", "D-EN", "D-EN-ALL"]
NAME = {"gte": "untuned gte", "D-EN": "D-EN (family only)", "D-EN-ALL": "D-EN-ALL (all train)"}
PATHS = {"R": ("en", "en"), "A": ("gu2en", "en"), "B": ("gu", "en"), "E": ("gu", "gu")}   # path -> (query set, corpus)
MEASURES = [nDCG @ 10, R @ 10, R @ 50, R @ 100]
ND = "nDCG@10"
KS = list(range(1, 11))

# ---------------------------------------------------------------- ids and qrels
qrels_test = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
qrels_dev = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_dev.txt")))
ALL = sorted({q.query_id for q in qrels_test})
FAM = sorted(set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split()))
NONFAM = sorted(set(ALL) - set(FAM))
HAND = sorted((PROCESSED / "hand_test_ids.txt").read_text(encoding="utf-8").split())
DEV = sorted({q.query_id for q in qrels_dev})
assert (len(ALL), len(FAM), len(NONFAM), len(HAND), len(DEV)) == (836, 323, 513, 40, 826)
SPLITS = {"test": ("", qrels_test, ALL), "dev": ("dev_", qrels_dev, DEV), "hand": ("hand_", qrels_test, HAND)}
PLAN = {"test": [(f, p) for f in ("limit", "c128t") for p in PATHS], "dev": [("limit", p) for p in "RAB"], "hand": [("limit", p) for p in "AB"]}


def gold_of(qrels):
    g = {}
    for q in qrels:
        if q.relevance > 0:
            g.setdefault(q.query_id, set()).add(q.doc_id)
    return g


GOLD = {"test": gold_of(qrels_test), "dev": gold_of(qrels_dev)}


def per_query(rank, qrels, ids):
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


def search(d, split, qs, c, fmt, depth=100):
    prefix = SPLITS[split][0]
    q = np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32)
    qids = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
    assert sorted(qids) == SPLITS[split][2] and len(q) == len(SPLITS[split][2]), f"{d.name}: query ids of {split}/{qs} do not match the qrels"
    vec, sids = corpus(d, c, fmt)
    ranking = statute_ranking(q @ vec.T, sids, depth=depth, rule="best")
    return {qids[i]: [s for s, _ in hits] for i, hits in ranking.items()}


# ---------------------------------------------------------------- search everything
def source_dir(model, seed):
    if model == "gte":
        return ARGS.first_dir / "gte"
    return (ARGS.all_dir if model == "D-EN-ALL" else ARGS.first_dir) / f"{model}_s{seed}"


def sources(model):
    return {"gte": [("gte", source_dir("gte", None))]}.get(model) or [(f"{model}_s{s}", source_dir(model, s)) for s in SEEDS]


res = {}     # (source, split, fmt, path) -> {measure: {qid: value}}
rank10 = {}  # (source, split, path) -> {qid: top 10 statutes} (limit format; for F1)
for model in MODELS:
    for name, d in sources(model):
        assert d.is_dir(), f"missing {d}"
        for split, plan in PLAN.items():
            for fmt, p in plan:
                qs, c = PATHS[p]
                r = search(d, split, qs, c, fmt)
                res[(name, split, fmt, p)] = per_query(r, SPLITS[split][1], SPLITS[split][2])
                if fmt == "limit" and split in ("test", "dev"):
                    rank10[(name, split, p)] = {q: v[:max(KS)] for q, v in r.items()}
        print(f"{name}: searched", flush=True)


def avg(v, split, fmt, p, m=ND):
    """per-query value of model v (mean of its 3 seeds; the untuned gte is a single run)"""
    per = [res[(n, split, fmt, p)][m] for n, _ in sources(v)]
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
    out = [(lab, compare(b, o, ids)) for lab, b, o, ids in rows]
    holm = holm_adjust([r["p"] for _, r in out])
    L = ["", f"## {title}", "", note, "", "| Comparison | Path | base | other | change (rel.) | better / worse | p (rand) | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for (lab, r), h in zip(out, holm):
        L.append(f"| {lab[0]} | {lab[1]} | {r['base']:.4f} | {r['other']:.4f} | {r['change']:+.4f} ({r['rel']:+.1%}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | {h:.3g} |")
    L += ["", f"{sum(h < 0.05 for h in holm)} of {len(holm)} comparisons significant after Holm."]
    return L, out, holm


# ---------------------------------------------------------------- the families
lim = lambda v, p: avg(v, "test", "limit", p)
FA1 = [(("D-EN-ALL vs D-EN (all 836)", p), lim("D-EN", p), lim("D-EN-ALL", p), ALL) for p in "RAB"]
FA2 = [(("D-EN-ALL vs D-EN (323 family)", p), lim("D-EN", p), lim("D-EN-ALL", p), FAM) for p in "RAB"]
FA3 = [(("D-EN-ALL vs D-EN (513 non-family)", p), lim("D-EN", p), lim("D-EN-ALL", p), NONFAM) for p in "RAB"]
FA4 = [(("D-EN-ALL vs untuned gte (all 836)", p), lim("gte", p), lim("D-EN-ALL", p), ALL) for p in "RABE"]
assert (len(FA1), len(FA2), len(FA3), len(FA4)) == (3, 3, 3, 4)

L = ["# More training data: D-EN-ALL against D-EN and the untuned gte", "",
     "Generated by `scripts/finetune_all_study.py`. Do not edit by hand.", "",
     "Models: **D-EN-ALL** = `gte-multilingual-base` fine-tuned on **all 6,465** masked English train queries (14,057 pairs, 535 statutes), **D-EN** = the same recipe on the 2,384 family train queries only "
     "(6,647 pairs, 306 statutes), **untuned gte** = the base model. Statutes always English, plain batches of 64, 2 epochs for both fine-tuned models (chosen on dev), seeds 42, 43, 44 "
     "(the seed-42 model is a fresh run in both). All vectors come from the same Kaggle environment. Paths: **R** masked English queries vs English statutes; **A** Gujarati translated back "
     "to English vs English statutes; **B** Gujarati vs English statutes; **E** Gujarati vs Gujarati statutes (not trained for). Format: whole statute unless stated. Numbers are nDCG@10 per query "
     f"averaged over the 3 seeds, then over the queries. Test = paired randomisation test ({N_PERM:,} sign flips, seed {SEED}), **Holm** adjusted within each family only. "
     "Plan, families, pass rule and expectations: `docs/decisions.md` (2026-11-28, \"More training data\")."]

# ---- 0. checks
L += ["", "## 0. Checks", ""]
for model in ("D-EN", "D-EN-ALL"):
    import json
    infos = [json.load(open((ARGS.all_dir if model == "D-EN-ALL" else ARGS.first_dir) / f"{model}_s{s}_train_info.json")) for s in SEEDS]
    spe = {tuple(i["steps_per_epoch_trained"]) for i in infos}
    L.append(f"- {model}: pairs {infos[0]['data']['pairs']}, statutes {infos[0]['data']['distinct_statutes']}, queries {infos[0]['data']['queries']}, epochs {infos[0]['epochs']}, "
             f"steps per epoch trained {sorted(spe)} (expected {infos[0]['steps_per_epoch_expected']}), warmup {infos[0]['settings'].get('warmup_steps')}, "
             f"train seconds {[round(i['seconds']) for i in infos]}, peak GPU GB {infos[0]['peak_gpu_memory_gb']}, train-ID hash {infos[0]['data']['train_id_sha256'][:12]}.")
    assert all(tuple(i["steps_per_epoch_trained"]) == (i["steps_per_epoch_expected"],) * i["epochs"] for i in infos), f"{model}: steps per epoch differ from the expected"
L += ["- The first-study numbers are reproduced here from the same files as `results/finetune.md` (D-EN, family 323, path R/A/B/E: "
      + " / ".join(f"{mean(lim('D-EN', p), FAM):.4f}" for p in "RABE") + "; the earlier report has 0.2796 / 0.2729 / 0.2114 / 0.1969)."]
for p, exp in zip("RABE", (0.2796, 0.2729, 0.2114, 0.1969)):
    assert abs(mean(lim("D-EN", p), FAM) - exp) < 5e-4, f"D-EN path {p} does not reproduce the first study"

# ---- 1. headline
L += ["", "## 1. Headline: mean nDCG@10, whole-statute format"]
for ids, nm in ((ALL, "all 836 test queries"), (FAM, "323 family test queries"), (NONFAM, "513 non-family test queries")):
    L += ["", f"### {nm}", "", "| Model | R | A | B | E |", "|---|---|---|---|---|"]
    for v in MODELS:
        L.append(f"| {NAME[v]} | " + " | ".join(f"{mean(lim(v, p), ids):.4f}" for p in "RABE") + " |")

fams = {}
for key, rows, title, note in (
        ("FA1", FA1, "FA1 (3): D-EN-ALL vs D-EN, all 836 test queries", "Does training on all the train questions beat training on the family ones only? change = D-EN-ALL minus D-EN."),
        ("FA2", FA2, "FA2 (3): D-EN-ALL vs D-EN, the 323 family test queries", "The family queries: their statutes were already covered by D-EN's training data (97%)."),
        ("FA3", FA3, "FA3 (3): D-EN-ALL vs D-EN, the 513 non-family test queries", "The non-family queries: D-EN saw examples for only 68% of their statutes, D-EN-ALL for 98%."),
        ("FA4", FA4, "FA4 (4): D-EN-ALL vs the untuned gte, all 836 test queries", "Path E (Gujarati statutes) was not trained for.")):
    t, out, holm = family_table(rows, title, note)
    L += t
    fams[key] = (out, holm)

out1, holm1 = fams["FA1"]
r_row = [(r, h) for (lab, r), h in zip(out1, holm1) if lab[1] == "R"][0]
passed = r_row[0]["change"] > 0 and r_row[1] < 0.05
L += ["", f"**Pass rule (written in advance): \"more training data helps\" = D-EN-ALL beats D-EN on path R over all 836 queries with a positive change and Holm < 0.05 in FA1.** "
      f"Result: **{'YES' if passed else 'NO'}** (change {r_row[0]['change']:+.4f}, Holm {r_row[1]:.3g})."]

# ---- 2. language gap
L += ["", "## 2. The language gap before and after (descriptive, whole-statute format)", "",
      "Gap = nDCG@10 of R minus nDCG@10 of the Gujarati path, as a share of R. A smaller gap means the Gujarati questions lose less.", "",
      "| Queries | Model | R | A | B | gap R - A | gap R - B | gap R - B as share of R |", "|---|---|---|---|---|---|---|---|"]
for ids, nm in ((ALL, "all 836"), (FAM, "family 323"), (NONFAM, "non-family 513")):
    for v in MODELS:
        r, a, b = (mean(lim(v, p), ids) for p in "RAB")
        L.append(f"| {nm} | {NAME[v]} | {r:.4f} | {a:.4f} | {b:.4f} | {r - a:+.4f} | {r - b:+.4f} | {(r - b) / r:.1%} |")

# ---- 3. recall
L += ["", "## 3. Recall at 10, 50 and 100 (descriptive; mean over queries; whole-statute format)", ""]
for ids, nm in ((ALL, "all 836 test queries"), (FAM, "323 family test queries"), (NONFAM, "513 non-family test queries")):
    L += [f"### {nm}", "", "| Model | Path | R@10 | R@50 | R@100 | nDCG@10 |", "|---|---|---|---|---|---|"]
    for p in "RAB":
        for v in MODELS:
            L.append(f"| {NAME[v]} | {p} | " + " | ".join(f"{mean(avg(v, 'test', 'limit', p, m), ids):.3f}" for m in ("R@10", "R@50", "R@100")) + f" | {mean(lim(v, p), ids):.4f} |")
    L.append("")

# ---- 4. c128t
L += ["## 4. The c128t format (descriptive; a lead only, its dev replication F5 was not confirmed)", "", "| Queries | Model | R | A | B | E |", "|---|---|---|---|---|---|"]
for ids, nm in ((ALL, "all 836"), (FAM, "family 323"), (NONFAM, "non-family 513")):
    for v in MODELS:
        L.append(f"| {nm} | {NAME[v]} | " + " | ".join(f"{mean(avg(v, 'test', 'c128t', p), ids):.4f}" for p in "RABE") + " |")

# ---- 5. seeds
L += ["", "## 5. Spread over the three seeds (descriptive; all 836 test queries, whole-statute format)", "",
      "Mean nDCG@10 of each seed separately. If the spread is as large as a difference between two models, that difference is not reliable.", "",
      "| Model | Path | seed 42 | seed 43 | seed 44 | range |", "|---|---|---|---|---|---|"]
for v in ("D-EN", "D-EN-ALL"):
    for p in "RABE":
        xs = [mean(res[(f"{v}_s{s}", "test", "limit", p)][ND], ALL) for s in SEEDS]
        L.append(f"| {v} | {p} | " + " | ".join(f"{x:.4f}" for x in xs) + f" | {max(xs) - min(xs):.4f} |")

# ---- 6. dev
L += ["", "## 6. Dev queries (826), whole-statute format, the final models (descriptive)", "",
      "The epochs were chosen on dev with seed 42 (`results/finetune_epochs_all.md`), so these dev numbers are optimistic for the chosen epochs.", "", "| Model | R | A | B |", "|---|---|---|---|"]
for v in MODELS:
    L.append(f"| {NAME[v]} | " + " | ".join(f"{mean(avg(v, 'dev', 'limit', p), DEV):.4f}" for p in "RAB") + " |")

# ---- 7. hand-written
L += ["", "## 7. The 40 hand-written Gujarati queries (H) against the machine-translated ones (MT) of the same 40 questions (descriptive, n = 40)", "",
      "H = Gujarati written by the team; MT = the machine translation of the same question. Both models here were trained on English questions only, so a drop on H and MT alike would not be a translation-style effect.", "",
      "| Model | Path | H | MT | H - MT |", "|---|---|---|---|---|"]
for v in MODELS:
    for p in "AB":
        h, mt = mean(avg(v, "hand", "limit", p), HAND), mean(avg(v, "test", "limit", p), HAND)
        L.append(f"| {NAME[v]} | {p} | {h:.4f} | {mt:.4f} | {h - mt:+.4f} |")


# ---- 8. F1
def metrics(top, gold, ids):
    tp = {q: len(set(top[q]) & gold[q]) for q in ids}
    n_pred = {q: len(top[q]) for q in ids}
    n_gold = {q: len(gold[q]) for q in ids}
    TP, NP, NG = sum(tp.values()), sum(n_pred.values()), sum(n_gold.values())
    out = {"mP": TP / NP, "mR": TP / NG, "mF": 2 * TP / (NP + NG)}
    out["MF"] = float(np.mean([2 * tp[q] / (n_pred[q] + n_gold[q]) for q in ids]))
    pred_s, gold_s, tp_s = Counter(), Counter(), Counter()
    for q in ids:
        pred_s.update(top[q]); gold_s.update(gold[q]); tp_s.update(set(top[q]) & gold[q])
    out["SF"] = float(np.mean([2 * tp_s[s] / (pred_s[s] + gold_s[s]) for s in set(pred_s) | set(gold_s)]))
    return out


def f1(v, split, path, k, ids):
    ms = [metrics({q: x[:k] for q, x in rank10[(n, split, path)].items()}, GOLD[split], ids) for n, _ in sources(v)]
    return {x: float(np.mean([m[x] for m in ms])) for x in ("mF", "MF", "SF")}


dev_curve = {v: {k: f1(v, "dev", "R", k, DEV)["mF"] for k in KS} for v in MODELS}
best_k = {v: min(KS, key=lambda k: (-round(dev_curve[v][k], 12), k)) for v in MODELS}
pc = lambda x: f"{100 * x:.2f}"
L += ["", "## 8. Micro and macro F1 at the top k (descriptive; as `results/f1_study.md`)", "",
      "k = the k from 1 to 10 with the best micro F1 on the 826 dev queries, path R, per model; the same k on the test set. micro F1 / macro F1 / macro-S F1 in %.", "",
      "| Model | k (dev) | R | A | B | E |", "|---|---|---|---|---|---|"]
for ids, nm in ((ALL, "all 836"), (FAM, "family 323"), (NONFAM, "non-family 513")):
    L.append(f"| **{nm}** | | | | | |")
    for v in MODELS:
        cells = []
        for p in "RABE":
            m = f1(v, "test", p, best_k[v], ids)
            cells.append(f"{pc(m['mF'])} / {pc(m['MF'])} / {pc(m['SF'])}")
        L.append(f"| {NAME[v]} | {best_k[v]} | " + " | ".join(cells) + " |")
L += ["", "The paper's reference rows (ILSIC-Lay test, 836 queries, micro / macro F1): BM25 3.84 / 3.81, SBERT 9.02 / 9.19.", "",
      "| Model | " + " | ".join(f"dev k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
for v in MODELS:
    L.append(f"| {NAME[v]} (micro F1, dev, path R) | " + " | ".join(pc(dev_curve[v][k]) for k in KS) + " |")

L += ["", "## Caveats (to repeat wherever these numbers are used)", "",
      "- `gte-multilingual-base` was chosen because it scored best on the test split; the other models have no dev vectors, so \"also best on dev\" cannot be checked.",
      "- D-EN-ALL saw English questions only. Path B gains, if any, come through the shared multilingual space; Gujarati was not used in this plan.",
      "- The popular statutes dominate the pairs; the model may mostly learn which statutes are cited often. Train and test cite the same 567 statutes, and 98% of the test questions' statutes occur in the train pairs of D-EN-ALL, so part of the gain is label overlap, which the dataset allows but which will not hold for a statute with no examples.",
      "- Batches were plain random batches of 64, so a popular statute can appear several times in one batch and counts as a wrong answer there (`docs/decisions.md`, correction of 2026-11-27).",
      "- The epoch of D-EN-ALL was chosen on dev with seed 42 only (the curve is flat from epoch 2 to 3); the seed-42 model here is a fresh run.",
      "- The family and non-family splits are defined by the cited statutes (`is_family()`), not by a legal-area label."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("## ") or "significant after Holm" in l or l.startswith("**Pass rule") or l.startswith("| untuned") or l.startswith("| D-")
                or (l.startswith("| D-EN-ALL vs") and l.count("|") == 10)))
print(f"\n{ARGS.out}: written")
