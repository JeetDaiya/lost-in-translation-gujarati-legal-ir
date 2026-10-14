# How to run

All commands are run from the project folder (`Project/`) unless noted. Every script
can be re-run safely and prints a short summary of what it wrote.

## Setup (once)
Needs Python 3.12 and Java 21+ (for Pyserini). After cloning the repo:
```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt    # ir-measures 0.4.3, pyserini 2.4.0
```
The raw data and all `data/processed/` files are in the repo. The only thing left out is the
Lucene index `data/processed/bm25_en_index/`, which `bm25_en.py` rebuilds on every run.

## 1. Build IDs, qrels and queries
```
python scripts/build_ids.py
```
Reads `data/raw/` (read-only) and writes everything in `data/processed/` (see
[data.md](data.md)), plus the sanity-check run `runs/overlap_dummy_test.txt` and its scores.
Expected output: 567 statutes, 6465/826/836 queries, 323 family test queries.
It stops with `ERROR:` if a count or a label mapping is wrong.

## 2. Evaluate a run
Every method writes a TREC run file to `runs/`. To score one on all test queries:
```
python -c "
import ir_measures
from ir_measures import nDCG, R, AP
qrels = ir_measures.read_trec_qrels('data/processed/qrels_test.txt')
run = ir_measures.read_trec_run('runs/overlap_dummy_test.txt')
print(ir_measures.calc_aggregate([nDCG@10, R@10, AP], qrels, run))"
```
For the family subset, keep only the query IDs in `data/processed/family_test_ids.txt`
(see the end of `scripts/build_ids.py` for how). Record the scores in [results.md](results.md).

## 3. Dataset exploration (optional, already done)
Reproduces the numbers in `ilsic_exploration.md`:
```
cd scripts
python 01_inventory.py      # files, schemas, examples
python 02_analysis.py       # counts, family subset, statistics; OVERWRITES scripts/results.json
python 03_extra_checks.py   # duplicate labels, lettered-section collapse, label-noise examples
```
These read `data/raw` directly. To use another copy of the data, set `ILSIC_DIR`
(`00_prepare.sh` makes an extracted copy from the original zip).

## Methods
Add each new method here: the command, what it writes, and how long it takes.

### Flag leaky queries (run before evaluating any method)
```
python scripts/flag_leaky.py       # writes data/processed/leaky_test_ids.txt, prints 5 examples
```

### BM25, English queries (baseline)
```
python scripts/bm25_en.py          # needs build_ids.py outputs; about 10 seconds
```
Builds the Lucene index `data/processed/bm25_en_index/` (rebuilt from scratch every time),
searches all 836 test queries (top 100), and writes `runs/bm25_en_v2_test.txt`. It then scores
both v1 (`runs/bm25_en_test.txt`, frozen) and v2 on 6 subsets (all / all_clean / all_leaky /
family / family_clean / family_leaky) and writes `results/bm25_en_test.tsv` (with a `run` column). Uses Pyserini 2.4.0 (already in `../venv`, needs Java 21+).
The Java log lines (INFO/WARN) it prints are normal.

**Needs internet:** importing Pyserini 2.4.0 downloads index metadata from
`raw.githubusercontent.com`, even though we don't use it. If it fails with
`URLError ... handshake operation timed out`, the cause is Claude Code's sandboxed network,
not GitHub. **Run Pyserini scripts in a separate terminal** (outside Claude Code). Commands
with the `!` prefix inside Claude Code also go through the sandbox and fail.
