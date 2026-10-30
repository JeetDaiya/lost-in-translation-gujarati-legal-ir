# IT550 Project: Gujarati legal statute retrieval

Course project for IT550 (Information Retrieval). Given a layperson's legal question in
Gujarati, retrieve the relevant Indian statute sections (English). Data: ILSIC-Lay
(arXiv 2602.00881). Starting domain: family and inheritance law.

## Start here
- `CLAUDE.md`: project summary, conventions and working rules (also read by Claude Code)
- `docs/README.md`: index of the docs (data formats, decisions, results, work log)
- `docs/how_to_run.md`: setup and the commands to rebuild data and run each method
- `ilsic_exploration.md`: detailed findings about the dataset

## Quick setup
```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # Pyserini also needs Java 21+
python scripts/build_ids.py         # should print 567 statutes, 6465/826/836 queries
```

## Layout
```
data/raw/         original ILSIC files (read-only, never modify)
data/processed/   generated files (IDs, qrels, queries, masked and translated queries)
scripts/          re-runnable Python scripts
notebooks/        Colab notebooks that run scripts/translate.py (needs a GPU)
runs/             TREC run files, one per method
results/          evaluation outputs
docs/             background, data formats, decisions, results, how-to-run, work log
```

## Keep this repository private
The ILSIC data has no clear licence for redistribution (see `ilsic_exploration.md`), and the
layperson queries contain real names. Don't make the repo public.
