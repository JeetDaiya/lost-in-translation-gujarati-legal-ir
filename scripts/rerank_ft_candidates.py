"""Re-ranker fine-tuning, step 1 (local): the first-stage candidates the fine-tuned re-ranker will re-order.

Plan: docs/decisions.md, 2026-11-29, "Fine-tuning the re-ranker". First stage = D-EN-ALL, whole-statute format, English statutes; a statute's score is the MEAN over the
three seeds (42, 43, 44) of the inner product between query and statute vector (an ensemble of the three models); top K = 50 statutes per query.
Sets: test (836 queries) and dev (826) for the paths R (masked English queries, spacing fix), A (Gujarati queries translated back to English), B (Gujarati queries);
plus the 40 hand-written queries (hand_A = their back-translation, hand_B = the Gujarati text); the hand-written ids are test ids, the vectors are the hand-query vectors.

Reads  data/processed/enc_ft_all/D-EN-ALL_s<seed>/ (made on Kaggle), the query files and qrels in data/processed/, statutes.tsv, statute_texts.jsonl
Writes data/processed/rerank_ft/  (git-ignored; goes into the Kaggle Dataset)
  statutes_en.jsonl                    {statute_id, header, text}   header = "<Act>. <title>" (the zero-shot study's header, from scripts/rerank_candidates.py)
  cands_<split>_<path>.jsonl           {query_id, query, candidates: [statute ids, best first], first_stage: [scores]}   split = test, dev or hand
Prints the first-stage nDCG@10, R@10 and R@50 of every set (the ensemble, and the mean of the single seeds for comparison).

Usage: ../venv/bin/python scripts/rerank_ft_candidates.py [--depth 50]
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
ap.add_argument("--enc-dir", type=Path, default=PROC / "enc_ft_all")
ap.add_argument("--out-dir", type=Path, default=PROC / "rerank_ft")
ap.add_argument("--depth", type=int, default=50)
ARGS = ap.parse_args()
SEEDS = [42, 43, 44]
PATHS = {"R": "en", "A": "gu2en", "B": "gu"}   # path -> query vector set (statutes are English for all three)
# (split, vector-file prefix, query file, spacing fix per path, qrels)
SPLITS = {"test": ("", "queries_test", "qrels_test.txt", 836), "dev": ("dev_", "queries_dev", "qrels_dev.txt", 826), "hand": ("hand_", "queries_hand", "qrels_test.txt", 40)}


def read_queries(fname, spacing):
    rows = [l.rstrip("\n").split("\t", 1) for l in open(PROC / fname, encoding="utf-8")]
    assert rows[0][0] == "query_id", rows[0]
    return {i: (fix_spacing(t) if spacing else t) for i, t in rows[1:]}


def query_file(split, path):
    base = SPLITS[split][1]
    if split == "hand":
        assert path != "R"
        return f"{base}_{'gu2en' if path == 'A' else 'gu'}.tsv", False
    return f"{base}_{'masked' if path == 'R' else PATHS[path]}.tsv", path == "R"


def write_statutes():
    st = [l.rstrip("\n").split("\t") for l in open(PROC / "statutes.tsv", encoding="utf-8")]
    assert st[0] == ["statute_id", "full_name", "act", "section", "title"], st[0]
    header = {r[0]: f"{r[1]}. {r[4]}" for r in st[1:]}
    docs = [json.loads(l) for l in open(PROC / "statute_texts.jsonl", encoding="utf-8")]
    assert len(docs) == 567 and {d["statute_id"] for d in docs} == set(header)
    with open(ARGS.out_dir / "statutes_en.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"statute_id": d["statute_id"], "header": header[d["statute_id"]], "text": d["text"]}, ensure_ascii=False) + "\n")
    print(f"statutes_en.jsonl: {len(docs)} statutes")


def metrics(ranking, qrels, ids):
    docs = [ScoredDoc(q, s, 1.0 / (i + 1)) for q, cands in ranking.items() for i, s in enumerate(cands)]
    out = {str(m): dict.fromkeys(ids, 0.0) for m in (nDCG @ 10, R @ 10, R @ 50)}
    for m in ir_measures.iter_calc([nDCG @ 10, R @ 10, R @ 50], [x for x in qrels if x.query_id in set(ids)], docs):
        out[str(m.measure)][m.query_id] = m.value
    return {k: float(np.mean(list(v.values()))) for k, v in out.items()}


def main():
    ARGS.out_dir.mkdir(parents=True, exist_ok=True)
    write_statutes()
    dirs = [ARGS.enc_dir / f"D-EN-ALL_s{s}" for s in SEEDS]
    assert all(d.is_dir() for d in dirs), f"missing {[str(d) for d in dirs if not d.is_dir()]}"
    stat = [l.rstrip("\n").split("\t")[1] for l in open(dirs[0] / "en_limit_chunks.tsv", encoding="utf-8")][1:]
    assert len(set(stat)) == 567, "the whole-statute format must cover all 567 statutes"   # 572 vectors: S194 and S204 are over the 8,192-token limit and have several pieces; rule best
    vec = [np.load(d / "en_limit_statutes.npy").astype(np.float32) for d in dirs]
    for d in dirs[1:]:
        assert [l.split("\t")[1] for l in open(d / "en_limit_chunks.tsv", encoding="utf-8")][1:] == stat
    print(f"{'set':10s} {'queries':>7s} | ensemble nDCG@10  R@10   R@50 | mean of single seeds nDCG@10")
    for split, (prefix, _, qrels_name, n) in SPLITS.items():
        qrels = list(ir_measures.read_trec_qrels(str(PROC / qrels_name)))
        for path in ("A", "B") if split == "hand" else "RAB":
            qs = PATHS[path]
            texts = read_queries(*query_file(split, path))
            qvec, qids = [], None
            for d in dirs:
                ids = (d / f"queries_{prefix}{qs}_ids.txt").read_text(encoding="utf-8").split()
                qids = qids or ids
                assert ids == qids
                qvec.append(np.load(d / f"queries_{prefix}{qs}.npy").astype(np.float32))
            assert len(qids) == n and set(qids) <= set(texts), (split, path, len(qids))
            scores = np.mean([q @ v.T for q, v in zip(qvec, vec)], axis=0)
            rank = statute_ranking(scores, stat, depth=ARGS.depth, rule="best")
            with open(ARGS.out_dir / f"cands_{split}_{path}.jsonl", "w", encoding="utf-8") as f:
                for i, hits in rank.items():
                    f.write(json.dumps({"query_id": qids[i], "query": texts[qids[i]], "candidates": [s for s, _ in hits],
                                        "first_stage": [round(x, 6) for _, x in hits]}, ensure_ascii=False) + "\n")
            ids_eval = sorted(qids)
            ens = metrics({qids[i]: [s for s, _ in h] for i, h in rank.items()}, qrels, ids_eval)
            singles = [metrics({qids[i]: [s for s, _ in h] for i, h in statute_ranking(q @ v.T, stat, depth=ARGS.depth, rule="best").items()}, qrels, ids_eval)["nDCG@10"]
                       for q, v in zip(qvec, vec)]
            print(f"{split + '_' + path:10s} {n:7d} | {ens['nDCG@10']:.4f}            {ens['R@10']:.3f}  {ens['R@50']:.3f} | {np.mean(singles):.4f}")
    print(f"\nwritten to {ARGS.out_dir}")


if __name__ == "__main__":
    main()
