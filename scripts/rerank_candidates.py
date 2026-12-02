"""Re-ranker study, step 1 (local): export the first-stage candidates and the statute texts the re-ranker will read.

First stage (fixed in docs/decisions.md, 2026-11-19, "Re-ranker study"): gte, 128-token pieces with the Act name and title in front (c128t),
rule best (a statute scores like its best piece), top 100 statutes per query. Vectors come from scripts/encode_chunks.py (data/processed/enc/gte/)
and are searched through inner-product ChromaDB collections, exactly as scripts/prefix_study.py does.

Strategies: R = masked English queries (spacing fix) vs English statutes, A = Gujarati queries translated back to English vs English statutes,
B = Gujarati queries vs English statutes, E = Gujarati queries vs Gujarati statutes. Splits: test (836 queries; R, A, B, E) and dev (826; R, A, B).

Writes into data/processed/rerank/ (git-ignored; copy the folder to Google Drive for the Colab step):
  statutes_en.jsonl, statutes_gu.jsonl   {statute_id, header, text}  header = "<Act>. <title>" / the Gujarati prefix, text = the statute text
  cands_<split>_<strategy>.jsonl         {query_id, query, candidates: [statute ids, best first], first_stage: [scores]}   one line per query
It also prints the first-stage nDCG@10 of every set; these must equal the c128t + best numbers in results/prefix_study.md.

Usage: ../venv/bin/python scripts/rerank_candidates.py
"""
import argparse
import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import nDCG

from text_norm import fix_spacing
from vector_store import add_collection, chunk_scores, statute_ranking

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ap = argparse.ArgumentParser()
ap.add_argument("--enc-dir", type=Path, default=PROC / "enc" / "gte")
ap.add_argument("--out-dir", type=Path, default=PROC / "rerank")
ap.add_argument("--depth", type=int, default=100)
ARGS = ap.parse_args()

STRATS = {"R": ("en", "en"), "A": ("gu2en", "en"), "B": ("gu", "en"), "E": ("gu", "gu")}  # strategy -> (query set, corpus)
SPLITS = {"test": {"prefix": "", "n": 836, "strats": ["R", "A", "B", "E"], "qrels": "qrels_test.txt"},
          "dev": {"prefix": "dev_", "n": 826, "strats": ["R", "A", "B"], "qrels": "qrels_dev.txt"}}
QUERY_FILES = {("test", "en"): ("queries_test_masked.tsv", True), ("test", "gu"): ("queries_test_gu.tsv", False),
               ("test", "gu2en"): ("queries_test_gu2en.tsv", False), ("dev", "en"): ("queries_dev_masked.tsv", True),
               ("dev", "gu"): ("queries_dev_gu.tsv", False), ("dev", "gu2en"): ("queries_dev_gu2en.tsv", False)}  # (split, set) -> (file, spacing fix)


def read_queries(split, qs):
    fname, spacing = QUERY_FILES[(split, qs)]
    rows = [l.rstrip("\n").split("\t", 1) for l in open(PROC / fname, encoding="utf-8")]
    assert rows[0][0] == "query_id", rows[0]
    return {i: (fix_spacing(t) if spacing else t) for i, t in rows[1:]}


def write_statutes():
    st = [l.rstrip("\n").split("\t") for l in open(PROC / "statutes.tsv", encoding="utf-8")]
    assert st[0] == ["statute_id", "full_name", "act", "section", "title"], st[0]
    en_header = {r[0]: f"{r[1]}. {r[4]}" for r in st[1:]}  # as in scripts/encode_chunks.py, c128t
    gu_header = {r[0]: r[1] for r in (l.rstrip("\n").split("\t") for l in open(PROC / "statute_prefix_gu.tsv", encoding="utf-8").readlines()[1:])}
    for corpus, fname, header in (("en", "statute_texts.jsonl", en_header), ("gu", "statute_texts_gu.jsonl", gu_header)):
        docs = [json.loads(l) for l in open(PROC / fname, encoding="utf-8")]
        assert len(docs) == 567 and {d["statute_id"] for d in docs} == set(header), (corpus, len(docs))
        with open(ARGS.out_dir / f"statutes_{corpus}.jsonl", "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"statute_id": d["statute_id"], "header": header[d["statute_id"]], "text": d["text"]}, ensure_ascii=False) + "\n")
        print(f"statutes_{corpus}.jsonl: {len(docs)} statutes")


def first_stage_ndcg(split, ranking):
    qrels = list(ir_measures.read_trec_qrels(str(PROC / SPLITS[split]["qrels"])))
    ids = sorted({r.query_id for r in qrels})
    docs = [ir_measures.ScoredDoc(q, s, 1.0 / (i + 1)) for q, cands in ranking.items() for i, s in enumerate(cands)]
    nd = dict.fromkeys(ids, 0.0)
    for m in ir_measures.iter_calc([nDCG @ 10], qrels, docs):
        nd[m.query_id] = m.value
    return float(np.mean(list(nd.values())))


def main():
    ARGS.out_dir.mkdir(parents=True, exist_ok=True)
    write_statutes()
    for split, sp in SPLITS.items():
        qvec, qids, qtext = {}, {}, {}
        for qs in ("en", "gu", "gu2en"):
            qvec[qs] = np.load(ARGS.enc_dir / f"queries_{sp['prefix']}{qs}.npy")
            qids[qs] = (ARGS.enc_dir / f"queries_{sp['prefix']}{qs}_ids.txt").read_text(encoding="utf-8").split()
            qtext[qs] = read_queries(split, qs)
            assert set(qids[qs]) == set(qtext[qs]) and len(qvec[qs]) == sp["n"], f"{split}/{qs}: query IDs or count do not match"
        for corpus in ("en", "gu"):
            if not any(STRATS[s][1] == corpus for s in sp["strats"]):
                continue
            vec = np.load(ARGS.enc_dir / f"{corpus}_c128t_statutes.npy")
            rows = [l.rstrip("\n").split("\t") for l in open(ARGS.enc_dir / f"{corpus}_c128t_chunks.tsv", encoding="utf-8")][1:]
            sids, spans = [r[1] for r in rows], [(int(r[2]), int(r[3])) for r in rows]
            assert len(sids) == len(vec)
            col = add_collection(f"enc_gte_{corpus}_c128t", vec, sids, spans, space="ip")
            for strat in sp["strats"]:
                qs, cp = STRATS[strat]
                if cp != corpus:
                    continue
                ranking = statute_ranking(chunk_scores(col, qvec[qs]), sids, depth=ARGS.depth, rule="best")
                order = sorted(range(len(qids[qs])), key=lambda i: qids[qs][i])
                ranked = {qids[qs][i]: ranking[i] for i in order}
                with open(ARGS.out_dir / f"cands_{split}_{strat}.jsonl", "w", encoding="utf-8") as f:
                    for q, hits in ranked.items():
                        assert len(hits) == ARGS.depth, (q, len(hits))
                        f.write(json.dumps({"query_id": q, "query": qtext[qs][q], "candidates": [s for s, _ in hits],
                                            "first_stage": [round(x, 6) for _, x in hits]}, ensure_ascii=False) + "\n")
                nd = first_stage_ndcg(split, {q: [s for s, _ in h] for q, h in ranked.items()})
                print(f"{split} {strat}: {len(ranked)} queries x {ARGS.depth} candidates; first-stage nDCG@10 = {nd:.4f}", flush=True)
    print(f"\nwritten to {ARGS.out_dir}")


if __name__ == "__main__":
    main()
