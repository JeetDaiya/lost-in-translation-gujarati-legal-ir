"""For one statute: at what rank does each run put it, on the test queries where it is gold?
Default statute: S258 = IPC 498A (cruelty by husband or relatives), gold for 95 test queries.

Reads data/processed/qrels_test.txt, family_test_ids.txt, leaky_test_ids.txt and the run files.
Writes results/ranks_<statute>_test.tsv: query_id, family (0/1), leaky (0/1), then the rank in
each run (empty = not in that run's top 100). Prints a summary per run.

Usage: python scripts/statute_ranks.py runs/bm25_en_v2_test.txt runs/bge-m3_en_test.txt [--statute S258]
"""
import argparse
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", type=Path)
parser.add_argument("--statute", default="S258")
args = parser.parse_args()

with open(PROCESSED / "qrels_test.txt", encoding="utf-8") as f:
    gold_queries = sorted({line.split()[0] for line in f if line.split()[2] == args.statute})
family = set((PROCESSED / "family_test_ids.txt").read_text(encoding="utf-8").split())
leaky = set((PROCESSED / "leaky_test_ids.txt").read_text(encoding="utf-8").split())

ranks = {}  # run name -> {query_id: rank}
for run_path in args.runs:
    name = run_path.stem.removesuffix("_test")
    ranks[name] = {}
    with open(run_path, encoding="utf-8") as f:
        for line in f:
            query_id, _, statute, rank, _, _ = line.split()
            if statute == args.statute:
                ranks[name][query_id] = int(rank)

out_path = ROOT / "results" / f"ranks_{args.statute}_test.tsv"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\t".join(["query_id", "family", "leaky"] + list(ranks)) + "\n")
    for q in gold_queries:
        f.write("\t".join([q, str(int(q in family)), str(int(q in leaky))]
                          + [str(r.get(q, "")) for r in ranks.values()]) + "\n")

print(f"{args.statute} is gold for {len(gold_queries)} test queries")
for name, r in ranks.items():
    found = [r[q] for q in gold_queries if q in r]
    print(f"{name:24s} rank 1: {sum(x == 1 for x in found):3d}  top 10: {sum(x <= 10 for x in found):3d}  "
          f"top 100: {len(found):3d}  median rank when in top 100: "
          f"{statistics.median(found) if found else '-'}")
print(f"{out_path.relative_to(ROOT)}: written")
