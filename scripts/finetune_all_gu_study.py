"""Plan 2: does training on the Gujarati questions help? D-GU-ALL and D-MIX-ALL against D-EN-ALL (and the untuned gte for reference).

Reads the vectors made on Kaggle by notebooks/finetune_all_gu_stageB_kaggle.ipynb (data/processed/enc_ft_all_gu/D-GU-ALL_s<seed>/, D-MIX-ALL_s<seed>/), D-EN-ALL from
plan 1 (data/processed/enc_ft_all/) and the untuned gte (data/processed/enc_ft/gte), all encoded in the same Kaggle environment. Search = plain matrix product, best chunk
per statute. Paths: R = masked English queries vs English statutes, A = Gujarati translated back to English vs English statutes, B = Gujarati vs English statutes,
E = Gujarati vs Gujarati statutes (not trained for). Format: whole statute ("limit", the headline); c128t is descriptive.

D-GU-ALL = trained on the Gujarati machine translations of all 6,465 train questions (14,057 pairs), D-MIX-ALL = on the English and the Gujarati versions (28,114 pairs).

Plan, families and the pass rule were fixed in docs/decisions.md (row 2026-11-29 "Plan 2 of more training data") before any translation or run. Unit of analysis: per-query nDCG@10
averaged over the 3 seeds (42, 43, 44); paired randomisation test (100,000 sign flips, seed 0); a separate Holm correction per family; baseline D-EN-ALL:
  GA1 (3)  path B, all 836 test queries: D-GU-ALL vs D-EN-ALL, D-MIX-ALL vs D-EN-ALL, D-MIX-ALL vs D-GU-ALL
  GA2 (3)  the same on the 323 family test queries
  GA3 (3)  the same on the 513 non-family test queries
  GA4 (4)  does Gujarati training cost English accuracy? D-GU-ALL vs D-EN-ALL and D-MIX-ALL vs D-EN-ALL on R and A, all 836 queries
Pass rule (written in advance): "Gujarati training still helps with all the data" = D-GU-ALL or D-MIX-ALL beats D-EN-ALL on path B over all 836 queries with a positive
change and Holm < 0.05 in GA1.
Descriptive only (no test): the same in the c128t format, recall at 10/50/100, the language gap, micro and macro F1 at the dev-chosen k, the 40 hand-written queries (H against
the machine translation, the translation-style check), the seed spread, dev numbers.

Writes results/finetune_all_gu.md. Needs ir_measures, numpy and chromadb (vector_store.statute_ranking), i.e. the project environment.
Usage: python scripts/finetune_all_gu_study.py [--out FILE]   (--first-dir, --all-dir, --gu-dir and --skip-plan-check exist for the test on stand-in data only)
"""
import argparse
import json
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
ap.add_argument("--first-dir", type=Path, default=PROCESSED / "enc_ft", help="untuned gte")
ap.add_argument("--all-dir", type=Path, default=PROCESSED / "enc_ft_all", help="D-EN-ALL")
ap.add_argument("--gu-dir", type=Path, default=PROCESSED / "enc_ft_all_gu", help="D-GU-ALL and D-MIX-ALL")
ap.add_argument("--out", type=Path, default=ROOT / "results" / "finetune_all_gu.md")
ap.add_argument("--skip-plan-check", action="store_true", help="test on stand-in data only: do not require the planned pair counts, epochs and D-EN-ALL numbers")
ARGS = ap.parse_args()
N_PERM, SEED = 100_000, 0
SEEDS = [42, 43, 44]
MODELS = ["gte", "D-EN-ALL", "D-GU-ALL", "D-MIX-ALL"]
NAME = {"gte": "untuned gte", "D-EN-ALL": "D-EN-ALL (English)", "D-GU-ALL": "D-GU-ALL (Gujarati)", "D-MIX-ALL": "D-MIX-ALL (both)"}
PLANNED = {"D-GU-ALL": dict(pairs=14057, steps=220, warmup=110, epochs=2), "D-MIX-ALL": dict(pairs=28114, steps=440, warmup=220, epochs=5)}   # stage A, results/finetune_epochs_all_gu.md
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
def sources(model):
    if model == "gte":
        return [("gte", ARGS.first_dir / "gte")]
    base = ARGS.all_dir if model == "D-EN-ALL" else ARGS.gu_dir
    return [(f"{model}_s{s}", base / f"{model}_s{s}") for s in SEEDS]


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
lim = lambda v, p: avg(v, "test", "limit", p)   # noqa: E731
EN, GU, MIX = "D-EN-ALL", "D-GU-ALL", "D-MIX-ALL"


def ga_rows(ids, label):
    return [((f"{GU} vs {EN} ({label})", "B"), lim(EN, "B"), lim(GU, "B"), ids), ((f"{MIX} vs {EN} ({label})", "B"), lim(EN, "B"), lim(MIX, "B"), ids),
            ((f"{MIX} vs {GU} ({label})", "B"), lim(GU, "B"), lim(MIX, "B"), ids)]


GA1, GA2, GA3 = ga_rows(ALL, "all 836"), ga_rows(FAM, "323 family"), ga_rows(NONFAM, "513 non-family")
GA4 = [((f"{m} vs {EN} (all 836)", p), lim(EN, p), lim(m, p), ALL) for m in (GU, MIX) for p in "RA"]
assert (len(GA1), len(GA2), len(GA3), len(GA4)) == (3, 3, 3, 4)

L = ["# Plan 2: Gujarati training data (D-GU-ALL, D-MIX-ALL) against D-EN-ALL", "",
     "Generated by `scripts/finetune_all_gu_study.py`. Do not edit by hand.", "",
     "Models: **D-EN-ALL** = `gte-multilingual-base` fine-tuned on all 6,465 masked English train questions (14,057 pairs); **D-GU-ALL** = the same recipe on the **Gujarati machine translations** of the same 6,465 questions "
     "(14,057 pairs; the 2,384 family ones and the 4,081 non-family ones, both IndicTrans2 1B); **D-MIX-ALL** = on both versions (28,114 pairs). **Untuned gte** = the base model. Statutes always English, plain batches of 64, "
     "epochs chosen on dev (D-EN-ALL 2, D-GU-ALL 2, D-MIX-ALL 5), seeds 42, 43, 44. All vectors come from the same Kaggle environment. Paths: **R** masked English queries vs English statutes; **A** Gujarati translated back "
     "to English vs English statutes; **B** Gujarati vs English statutes; **E** Gujarati vs Gujarati statutes (not trained for). Format: whole statute unless stated. Numbers are nDCG@10 per query "
     f"averaged over the 3 seeds, then over the queries. Test = paired randomisation test ({N_PERM:,} sign flips, seed {SEED}), **Holm** adjusted within each family only. "
     "Plan, families, pass rule and expectations: `docs/decisions.md` (2026-11-29, \"Plan 2 of more training data\")."]

# ---- 0. checks
L += ["", "## 0. Checks", ""]
chosen = json.loads((ARGS.gu_dir / "chosen_epochs.json").read_text())
infos = {}
for model in (EN, GU, MIX):
    base = ARGS.all_dir if model == EN else ARGS.gu_dir
    infos[model] = [json.load(open(base / f"{model}_s{s}_train_info.json")) for s in SEEDS]
    i0 = infos[model][0]
    spe = {tuple(i["steps_per_epoch_trained"]) for i in infos[model]}
    L.append(f"- {model}: pairs {i0['data']['pairs']}, statutes {i0['data']['distinct_statutes']}, queries {i0['data']['queries']}, epochs {i0['epochs']}, steps per epoch trained {sorted(spe)} "
             f"(expected {i0['steps_per_epoch_expected']}), warmup {i0['settings'].get('warmup_steps')}, train seconds {[round(i['seconds']) for i in infos[model]]}, "
             f"peak GPU GB {i0['peak_gpu_memory_gb']}, train-ID hash {i0['data']['train_id_sha256'][:12]}.")
    assert all(tuple(i["steps_per_epoch_trained"]) == (i["steps_per_epoch_expected"],) * i["epochs"] for i in infos[model]), f"{model}: steps per epoch differ from the expected"
    assert len({i["data"]["train_id_sha256"] for i in infos[model]}) == 1 and len({i["epochs"] for i in infos[model]}) == 1
assert len({infos[m][0]["data"]["train_id_sha256"] for m in (EN, GU, MIX)}) == 1, "the three models were not trained on the same train questions"
if not ARGS.skip_plan_check:
    for m, want in PLANNED.items():
        i0 = infos[m][0]
        got = dict(pairs=i0["data"]["pairs"], steps=i0["steps_per_epoch_expected"], warmup=i0["settings"].get("warmup_steps"), epochs=i0["epochs"])
        assert got == want, f"{m}: {got} differs from the plan {want}"
    assert chosen == {"gu": 2, "mix": 5}, chosen
    for p, exp in zip("RABE", (0.3389, 0.3349, 0.2687, 0.2151)):
        assert abs(mean(lim(EN, p), ALL) - exp) < 5e-4, f"D-EN-ALL path {p} does not reproduce results/finetune_all.md"
L += ["- Same 6,465 train questions for all three models (same train-ID hash)."]
if not ARGS.skip_plan_check:
    L += ["- Planned pairs, steps, warmup and epochs reproduced for D-GU-ALL and D-MIX-ALL; D-EN-ALL reproduces `results/finetune_all.md` "
          "(all 836, R / A / B / E: " + " / ".join(f"{mean(lim(EN, p), ALL):.4f}" for p in "RABE") + ")."]

# ---- 1. headline
L += ["", "## 1. Headline: mean nDCG@10, whole-statute format"]
for ids, nm in ((ALL, "all 836 test queries"), (FAM, "323 family test queries"), (NONFAM, "513 non-family test queries")):
    L += ["", f"### {nm}", "", "| Model | R | A | B | E |", "|---|---|---|---|---|"]
    for v in MODELS:
        L.append(f"| {NAME[v]} | " + " | ".join(f"{mean(lim(v, p), ids):.4f}" for p in "RABE") + " |")

fams = {}
for key, rows, title, note in (
        ("GA1", GA1, "GA1 (3): path B, all 836 test queries", "Gujarati questions against English statutes. change = other minus base. Does training on Gujarati questions help path B?"),
        ("GA2", GA2, "GA2 (3): path B, the 323 family test queries", "The family queries."),
        ("GA3", GA3, "GA3 (3): path B, the 513 non-family test queries", "The non-family queries."),
        ("GA4", GA4, "GA4 (4): does Gujarati training cost English accuracy? R and A, all 836 test queries", "change = D-GU-ALL / D-MIX-ALL minus D-EN-ALL on the English (R) and back-translated (A) questions.")):
    t, out, holm = family_table(rows, title, note)
    L += t
    fams[key] = (out, holm)

out1, holm1 = fams["GA1"]
hits = [(lab[0], r, h) for (lab, r), h in zip(out1, holm1) if lab[0].startswith((GU + " vs " + EN, MIX + " vs " + EN))]
passed = any(r["change"] > 0 and h < 0.05 for _, r, h in hits)
L += ["", "**Pass rule (written in advance): \"Gujarati training still helps with all the data\" = D-GU-ALL or D-MIX-ALL beats D-EN-ALL on path B over all 836 queries with a positive change and Holm < 0.05 in GA1.** "
      f"Result: **{'YES' if passed else 'NO'}** (" + "; ".join(f"{lab.split(' (')[0]}: change {r['change']:+.4f}, Holm {h:.3g}" for lab, r, h in hits) + ")."]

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
for v in (EN, GU, MIX):
    for p in "RABE":
        xs = [mean(res[(f"{v}_s{s}", "test", "limit", p)][ND], ALL) for s in SEEDS]
        L.append(f"| {v} | {p} | " + " | ".join(f"{x:.4f}" for x in xs) + f" | {max(xs) - min(xs):.4f} |")

# ---- 6. dev
L += ["", "## 6. Dev queries (826), whole-statute format, the final models (descriptive)", "",
      "The epochs were chosen on dev with seed 42 (`results/finetune_epochs_all.md`, `results/finetune_epochs_all_gu.md`), so these dev numbers are optimistic for the chosen epochs.", "", "| Model | R | A | B |", "|---|---|---|---|"]
for v in MODELS:
    L.append(f"| {NAME[v]} | " + " | ".join(f"{mean(avg(v, 'dev', 'limit', p), DEV):.4f}" for p in "RAB") + " |")

# ---- 7. hand-written
L += ["", "## 7. The 40 hand-written Gujarati queries (H) against the machine-translated ones (MT) of the same 40 questions (descriptive, n = 40)", "",
      "H = Gujarati written by the team; MT = the machine translation of the same question. D-GU-ALL and D-MIX-ALL were trained on machine-translated Gujarati, the style of MT: if they gain more on MT than on H, "
      "part of their gain is translation style and not understanding of Gujarati. D-EN-ALL, trained on English only, is the reference for the H - MT difference.", "",
      "| Model | Path | H | MT | H - MT |", "|---|---|---|---|---|"]
for v in MODELS:
    for p in "AB":
        h, mt = mean(avg(v, "hand", "limit", p), HAND), mean(avg(v, "test", "limit", p), HAND)
        L.append(f"| {NAME[v]} | {p} | {h:.4f} | {mt:.4f} | {h - mt:+.4f} |")
L += ["", "Gain over D-EN-ALL on path B, on the same 40 questions:", "", "| Model | gain on H | gain on MT |", "|---|---|---|"]
for v in (GU, MIX):
    L.append(f"| {NAME[v]} | {mean(avg(v, 'hand', 'limit', 'B'), HAND) - mean(avg(EN, 'hand', 'limit', 'B'), HAND):+.4f} | "
             f"{mean(avg(v, 'test', 'limit', 'B'), HAND) - mean(avg(EN, 'test', 'limit', 'B'), HAND):+.4f} |")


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


# the k is chosen on dev for path B (the path this plan is about); the same k is used on all four paths
dev_curve = {v: {k: f1(v, "dev", "B", k, DEV)["mF"] for k in KS} for v in MODELS}
best_k = {v: min(KS, key=lambda k: (-round(dev_curve[v][k], 12), k)) for v in MODELS}
pc = lambda x: f"{100 * x:.2f}"   # noqa: E731
L += ["", "## 8. Micro and macro F1 at the top k (descriptive; as `results/f1_study.md`)", "",
      "k = the k from 1 to 10 with the best micro F1 on the 826 dev queries, **path B**, per model; the same k on the test set. micro F1 / macro F1 / macro-S F1 in %. "
      "(The earlier studies chose k on path R; here the Gujarati path is the point of the plan. R and A are given for completeness.)", "",
      "| Model | k (dev) | R | A | B | E |", "|---|---|---|---|---|---|"]
for ids, nm in ((ALL, "all 836"), (FAM, "family 323"), (NONFAM, "non-family 513")):
    L.append(f"| **{nm}** | | | | | |")
    for v in MODELS:
        cells = []
        for p in "RABE":
            m = f1(v, "test", p, best_k[v], ids)
            cells.append(f"{pc(m['mF'])} / {pc(m['MF'])} / {pc(m['SF'])}")
        L.append(f"| {NAME[v]} | {best_k[v]} | " + " | ".join(cells) + " |")
L += ["", "| Model | " + " | ".join(f"dev k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
for v in MODELS:
    L.append(f"| {NAME[v]} (micro F1, dev, path B) | " + " | ".join(pc(dev_curve[v][k]) for k in KS) + " |")

L += ["", "## Caveats (to repeat wherever these numbers are used)", "",
      "- `gte-multilingual-base` was chosen because it scored best on the test split; the other models have no dev vectors, so \"also best on dev\" cannot be checked.",
      "- The Gujarati training questions are machine translations by the same system (IndicTrans2 1B) as the test queries of paths A and B, so a gain on B can be translation style and not understanding of Gujarati. "
      "The 40 hand-written queries (section 7) are the only check, and with n = 40 they are descriptive only. The translations were not corrected; 11 of 6,465 had loops of question marks that were collapsed (`docs/log.md`, 2026-11-29).",
      "- The popular statutes dominate the pairs; the model may mostly learn which statutes are cited often. Train and test cite the same 567 statutes, and 98% of the test questions' statutes occur in the train pairs, so part of the gain is label overlap, which the dataset allows but which will not hold for a statute with no examples.",
      "- Batches were plain random batches of 64, so a popular statute can appear several times in one batch and counts as a wrong answer there (`docs/decisions.md`, correction of 2026-11-27). D-MIX-ALL contains each question twice (once per language), so a question's two versions can sit in one batch and count against each other.",
      "- The epochs were chosen on dev with seed 42 only: D-GU-ALL is flat from epoch 2 to 5 (0.3323 to 0.3304), D-MIX-ALL was still rising at epoch 5, the last one tried, so it may be under-trained. The seed-42 models here are fresh runs. D-MIX-ALL has twice as many steps as D-GU-ALL and D-EN-ALL at the chosen epochs, so a gain of D-MIX-ALL is also more training.",
      "- The family and non-family splits are defined by the cited statutes (`is_family()`), not by a legal-area label."]

ARGS.out.parent.mkdir(parents=True, exist_ok=True)
ARGS.out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(l for l in L if l.startswith("## ") or "significant after Holm" in l or l.startswith("**Pass rule") or l.startswith("| untuned") or l.startswith("| D-")))
print(f"\n{ARGS.out}: written")
