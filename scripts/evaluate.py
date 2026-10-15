"""Evaluate TREC run files on the test split, with the same 6 subsets as bm25_en.py
(all / all_clean / all_leaky / family / family_clean / family_leaky).

With --long FILE (a list of query IDs, e.g. the queries a 512-token model truncated, written by
dense.py), two more subsets are added: long (IDs in FILE) and short (all other test queries).

Reads data/processed/qrels_test.txt, family_test_ids.txt, leaky_test_ids.txt and the run files.
Writes results/eval_<run file name>.tsv per run (columns: run, subset, queries, nDCG@10, R@10, R@100, MAP).

Usage: python scripts/evaluate.py runs/bge-m3_en_test.txt [more runs ...] [--long FILE]
"""
import argparse
from pathlib import Path

import ir_measures
from ir_measures import AP, R, nDCG

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", type=Path)
parser.add_argument("--long", type=Path, help="file with one query ID per line")
args = parser.parse_args()

measures = [nDCG @ 10, R @ 10, R @ 100, AP]
qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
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
if args.long:
    long_ids = set(args.long.read_text(encoding="utf-8").split())
    subsets += [("long", lambda q: q in long_ids), ("short", lambda q: q not in long_ids)]
    print(f"long subset: {len(long_ids)} query IDs from {args.long}")

(ROOT / "results").mkdir(exist_ok=True)
for run_path in args.runs:
    run = list(ir_measures.read_trec_run(str(run_path)))
    run_name = run_path.stem.removesuffix("_test")  # runs/bge-m3_en_test.txt -> bge-m3_en
    out_path = ROOT / "results" / f"eval_{run_path.stem}.tsv"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("run\tsubset\tqueries\tnDCG@10\tR@10\tR@100\tMAP\n")
        for subset, keep in subsets:
            sub_qrels = [r for r in qrels if keep(r.query_id)]
            n = len({r.query_id for r in sub_qrels})
            sub_run = [r for r in run if keep(r.query_id)]
            scores = ir_measures.calc_aggregate(measures, sub_qrels, sub_run)
            values = [f"{scores[m]:.4f}" for m in measures]
            f.write("\t".join([run_name, subset, str(n)] + values) + "\n")
            print(f"{run_name:24s} {subset:12s} ({n:3d} queries): "
                  + "  ".join(f"{name}={v}" for name, v in zip(["nDCG@10", "R@10", "R@100", "MAP"], values)))
    print(f"{out_path.relative_to(ROOT)}: written")
