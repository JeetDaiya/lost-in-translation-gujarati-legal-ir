"""2x2 attribution, step 1 (local): the first-stage candidates of the UNTUNED finder F0 (gte-multilingual-base), top 50, whole-statute format.

Plan: docs/decisions.md, 2026-11-29, "2x2 attribution of the gain". The other finder F1 (D-EN-ALL, 3-seed mean) already has its candidates in data/processed/rerank_ft/.
Everything else is the same as there: English statutes, rule best (a statute's score = its best piece; only S194 and S204 have several pieces), top K = 50,
paths R (masked English queries, spacing fix), A (Gujarati back-translated), B (Gujarati), sets test (836) and dev (826).

Reads  data/processed/enc/gte/ (the untuned gte vectors from Colab: en_limit_*, queries_*), the query files, qrels, statutes.tsv, statute_texts.jsonl
Writes data/processed/attrib_f0/ (git-ignored; goes into the Kaggle Dataset)
  statutes_en.jsonl                    identical to data/processed/rerank_ft/statutes_en.jsonl (checked)
  cands_<split>_<path>.jsonl           {query_id, query, candidates: [statute ids, best first], first_stage: [scores]}   split = test or dev
Prints the first-stage nDCG@10, R@10 and R@50 of every set and checks the all-836 nDCG@10 against the untuned whole-statute baseline already recorded
(runs/dense_gte_*_test.txt: R 0.1989, A 0.2014, B 0.1746); the script stops if it differs by more than 0.001
(the saved runs come from scripts/dense.py, these vectors from scripts/encode_chunks.py: same model and fp16, a different code path; the observed gap is 0.0005 on R).

Usage: ../venv/bin/python scripts/attrib_candidates.py [--depth 50]
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, ScoredDoc, nDCG

from text_norm import fix_spacing
from vector_store import statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--enc-dir", type=Path, default=PROC / "enc" / "gte")
ap.add_argument("--out-dir", type=Path, default=PROC / "attrib_f0")
ap.add_argument("--depth", type=int, default=50)
ARGS = ap.parse_args()
PATHS = {"R": "en", "A": "gu2en", "B": "gu"}   # path -> query vector set (statutes are English for all three)
SPLITS = {"test": ("", "queries_test", "qrels_test.txt", 836), "dev": ("dev_", "queries_dev", "qrels_dev.txt", 826)}
KNOWN = {"R": 0.1989, "A": 0.2014, "B": 0.1746}   # untuned whole-statute gte, all 836 test queries, nDCG@10 (docs/results.md)


def read_queries(fname, spacing):
    rows = [l.rstrip("\n").split("\t", 1) for l in open(PROC / fname, encoding="utf-8")]
    assert rows[0][0] == "query_id", rows[0]
    return {i: (fix_spacing(t) if spacing else t) for i, t in rows[1:]}


def query_file(split, path):
    return f"{SPLITS[split][1]}_{'masked' if path == 'R' else PATHS[path]}.tsv", path == "R"


def metrics(ranking, qrels, ids):
    docs = [ScoredDoc(q, s, 1.0 / (i + 1)) for q, cands in ranking.items() for i, s in enumerate(cands)]
    out = {str(m): dict.fromkeys(ids, 0.0) for m in (nDCG @ 10, R @ 10, R @ 50)}
    for m in ir_measures.iter_calc([nDCG @ 10, R @ 10, R @ 50], [x for x in qrels if x.query_id in set(ids)], docs):
        out[str(m.measure)][m.query_id] = m.value
    return {k: float(np.mean(list(v.values()))) for k, v in out.items()}


def main():
    ARGS.out_dir.mkdir(parents=True, exist_ok=True)
    same = (PROC / "rerank_ft" / "statutes_en.jsonl").read_bytes()
    (ARGS.out_dir / "statutes_en.jsonl").write_bytes(same)
    print(f"statutes_en.jsonl: copied from rerank_ft ({len(same.splitlines())} statutes)")
    d = ARGS.enc_dir
    stat = [l.rstrip("\n").split("\t")[1] for l in open(d / "en_limit_chunks.tsv", encoding="utf-8")][1:]
    assert len(set(stat)) == 567, "the whole-statute format must cover all 567 statutes"
    vec = np.load(d / "en_limit_statutes.npy").astype(np.float32)
    assert len(vec) == len(stat) == 572
    print(f"{'set':10s} {'queries':>7s} | untuned gte nDCG@10  R@10   R@50")
    for split, (prefix, _, qrels_name, n) in SPLITS.items():
        qrels = list(ir_measures.read_trec_qrels(str(PROC / qrels_name)))
        for path in "RAB":
            qs = PATHS[path]
            texts = read_queries(*query_file(split, path))
            qids = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
            qvec = np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32)
            assert len(qids) == n == len(qvec) and set(qids) <= set(texts), (split, path, len(qids))
            rank = statute_ranking(qvec @ vec.T, stat, depth=ARGS.depth, rule="best")
            with open(ARGS.out_dir / f"cands_{split}_{path}.jsonl", "w", encoding="utf-8") as f:
                for i, hits in rank.items():
                    f.write(json.dumps({"query_id": qids[i], "query": texts[qids[i]], "candidates": [s for s, _ in hits],
                                        "first_stage": [round(x, 6) for _, x in hits]}, ensure_ascii=False) + "\n")
            m = metrics({qids[i]: [s for s, _ in h] for i, h in rank.items()}, qrels, sorted(qids))
            print(f"{split + '_' + path:10s} {n:7d} | {m['nDCG@10']:.4f}              {m['R@10']:.3f}  {m['R@50']:.3f}")
            if split == "test":
                assert abs(m["nDCG@10"] - KNOWN[path]) < 0.001, f"test_{path}: {m['nDCG@10']:.4f} differs from the recorded untuned baseline {KNOWN[path]}"
    print(f"\nthe three test rows match the recorded untuned baseline (0.1989 / 0.2014 / 0.1746) within 0.001\nwritten to {ARGS.out_dir}")


if __name__ == "__main__":
    main()
