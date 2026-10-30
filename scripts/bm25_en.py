"""English BM25 baseline with Pyserini (default settings: k1=0.9, b=0.4, Porter stemming, stopwords).

Reads data/processed/statute_texts.jsonl, queries_test.tsv, qrels_test.txt, family_test_ids.txt,
leaky_test_ids.txt.
Writes:
  data/processed/bm25_en_index/   Lucene index, one document per statute (id = statute_id)
  runs/bm25_en_v2_test.txt        TREC run, top 100 statutes per test query
  results/bm25_en_test.tsv        scores of v1 and v2 for all/family test queries, each also
                                  split into clean (no gold section number in the query) and leaky

Versions (same method and settings; only the statute texts differ):
  v1  bm25_en     texts as "498A.Husband ..."; can no longer be regenerated, the run file is kept
  v2  bm25_en_v2  texts as "498A. Husband ..." (space after the section number, build_ids.py)

Usage: python scripts/build_ids.py, python scripts/flag_leaky.py, then python scripts/bm25_en.py

Other query files (same index and settings), writes runs/<run-name>_test.txt only and does not
touch the v1/v2 results table:
  python scripts/bm25_en.py --queries data/processed/queries_test_masked.tsv --run-name bm25_en_masked
  python scripts/bm25_en.py --queries ... --run-name ... --fix-spacing   # add a space after "years.my"
"""
import argparse
import json
import shutil
from pathlib import Path

import ir_measures
from ir_measures import AP, R, nDCG
from pyserini.index.lucene import LuceneIndexer
from pyserini.search.lucene import LuceneSearcher
from jnius import autoclass  # must come after pyserini, which sets up the Java classpath

from text_norm import fix_spacing

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
INDEX = PROCESSED / "bm25_en_index"
RUN_NAME = "bm25_en_v2"
V1_RUN_PATH = ROOT / "runs" / "bm25_en_test.txt"  # frozen v1 run, evaluated alongside
RESULTS_PATH = ROOT / "results" / "bm25_en_test.tsv"
TOP_K = 100

ap = argparse.ArgumentParser()
ap.add_argument("--queries", type=Path, default=PROCESSED / "queries_test.tsv",
                help="TSV with header, then query_id<TAB>text (default: queries_test.tsv)")
ap.add_argument("--run-name", default=RUN_NAME,
                help="name in the run file and in runs/<name>_test.txt (required with --queries/--fix-spacing)")
ap.add_argument("--fix-spacing", action="store_true",
                help="add a space after a full stop/comma glued to the next word (default: off)")
args = ap.parse_args()
CUSTOM = args.run_name != RUN_NAME
if (args.queries != PROCESSED / "queries_test.tsv" or args.fix_spacing) and not CUSTOM:
    ap.error("--queries/--fix-spacing need their own --run-name, so the v2 baseline is not overwritten")
RUN_NAME = args.run_name
RUN_PATH = ROOT / "runs" / f"{RUN_NAME}_test.txt"

# ---------------------------------------------------------------- 1. Index
shutil.rmtree(INDEX, ignore_errors=True)  # rebuild from scratch on every run
indexer = LuceneIndexer(str(INDEX), threads=1)
with open(PROCESSED / "statute_texts.jsonl", encoding="utf-8") as f:
    for line in f:
        doc = json.loads(line)
        indexer.add_doc_dict({"id": doc["statute_id"], "contents": doc["text"]})
indexer.close()

# ---------------------------------------------------------------- 2-3. Search and write run
# Lucene rejects queries with more than 1,024 distinct terms (after stopword removal and
# stemming). No current query reaches it (max 928, dev-0271), but raise the limit as a safeguard
# so a query is never cut short or crashes.
autoclass("org.apache.lucene.search.IndexSearcher").setMaxClauseCount(100_000)
searcher = LuceneSearcher(str(INDEX))
print(f"{INDEX.relative_to(ROOT)}: {searcher.num_docs} statutes indexed")

with open(args.queries, encoding="utf-8") as f:
    next(f)  # header
    queries = [line.rstrip("\n").split("\t", 1) for line in f]
if args.fix_spacing:
    queries = [(query_id, fix_spacing(text)) for query_id, text in queries]

RUN_PATH.parent.mkdir(exist_ok=True)
n_hits = []
with open(RUN_PATH, "w", encoding="utf-8") as f:
    for query_id, text in queries:
        hits = searcher.search(text, k=TOP_K)
        n_hits.append(len(hits))
        for rank, hit in enumerate(hits, start=1):
            f.write(f"{query_id} Q0 {hit.docid} {rank} {hit.score:.6f} {RUN_NAME}\n")
# BM25 only returns statutes sharing at least one term with the query, so a few short
# queries can get fewer than 100 results.
print(f"{RUN_PATH.relative_to(ROOT)}: {len(queries)} queries; "
      f"{sum(n < TOP_K for n in n_hits)} got fewer than {TOP_K} results (min {min(n_hits)})")

# ---------------------------------------------------------------- 4-5. Evaluate and save
if CUSTOM:
    raise SystemExit("custom run: evaluate it with scripts/evaluate_gap.py")
measures = [nDCG @ 10, R @ 10, R @ 100, AP]
qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
runs = [("bm25_en", V1_RUN_PATH), (RUN_NAME, RUN_PATH)]
family = set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split())
leaky = set((PROCESSED / "leaky_test_ids.txt").read_text(encoding="utf-8").split())
subsets = [
    ("all", lambda q: True),
    ("all_clean", lambda q: q not in leaky),
    ("all_leaky", lambda q: q in leaky),
    ("family", lambda q: q in family),
    ("family_clean", lambda q: q in family and q not in leaky),
    ("family_leaky", lambda q: q in family and q in leaky),
]

RESULTS_PATH.parent.mkdir(exist_ok=True)
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    f.write("run\tsubset\tqueries\tnDCG@10\tR@10\tR@100\tMAP\n")
    for subset, keep in subsets:
        sub_qrels = [r for r in qrels if keep(r.query_id)]
        n = len({r.query_id for r in sub_qrels})
        for run_name, run_path in runs:
            sub_run = [r for r in ir_measures.read_trec_run(str(run_path)) if keep(r.query_id)]
            scores = ir_measures.calc_aggregate(measures, sub_qrels, sub_run)
            values = [f"{scores[m]:.4f}" for m in measures]
            f.write("\t".join([run_name, subset, str(n)] + values) + "\n")
            print(f"{run_name:10s} {subset:12s} ({n:3d} queries): "
                  + "  ".join(f"{name}={v}" for name, v in zip(["nDCG@10", "R@10", "R@100", "MAP"], values)))
print(f"{RESULTS_PATH.relative_to(ROOT)}: written")
