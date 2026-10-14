# Docs index

Start here. Each file has one job:

| File | Read it when… |
|---|---|
| [background.md](background.md) | you need the project idea, research question, scope or constraints |
| [data.md](data.md) | you want to know what a file in `data/processed/` contains, how IDs work, or how a known data problem is handled |
| [how_to_run.md](how_to_run.md) | you want to (re)build data, run a method, or evaluate it |
| [results.md](results.md) | you want the scores of every method so far |
| [decisions.md](decisions.md) | you are about to change how data is processed or evaluated (check it first), or want the list of open questions |
| [log.md](log.md) | you want to know what was done, when, and how it was checked |
| [glossary.md](glossary.md) | an IR term is unclear (qrels, nDCG, BM25, …) |

Detailed dataset findings live in [`../ilsic_exploration.md`](../ilsic_exploration.md).

## Keeping the docs current
- After each task: add a dated entry to `log.md`.
- New method evaluated: add a row to `results.md` and its command to `how_to_run.md`.
- New choice made: add it to `decisions.md` (and remove it from "Open" if it was there).
- New file in `data/processed/`: describe it in `data.md`.
- New IR term used: add it to `glossary.md`.
