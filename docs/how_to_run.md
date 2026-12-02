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

### Mask personal details in queries
```
python scripts/mask_pii.py data/processed/queries_test.tsv data/processed/queries_dev.tsv \
    data/processed/queries_train.tsv --review-dir ~/it550_masking_review --no-spacy
```
Writes `queries_{split}_masked.tsv` next to each input and prints how many queries changed and
how many `[NAME]`/`[EMAIL]`/`[PHONE]` it inserted. **Always pass `--no-spacy`:** the committed masked
files are the regex-only output (spaCy was rejected, see [data.md](data.md)), and without the flag the script
tries to import spaCy (not in `requirements.txt`) and masks many more words. The review folder holds
the **original** personal details, so keep it outside the repo and delete it after checking.

### Translate queries (Colab, IndicTrans2)
`scripts/translate.py` needs a GPU and `transformers`, so it runs on Google Colab, not locally.
The notebooks in `notebooks/` do the setup and call it:

| Notebook | Does |
|---|---|
| `translate_colab.ipynb` | English → Gujarati, test (`queries_test_masked.tsv` → `queries_test_gu.tsv`) |
| `dev_translate.ipynb` | English → Gujarati, dev |
| `gujToEng.ipynb` | Gujarati → English with the 1B model, test and dev |
| `statuteTranslation.ipynb` | English → Gujarati, all 567 statutes (`statute_texts.jsonl` → `statute_texts_gu.jsonl`, with `--id-field statute_id --text-field text --items-per-chunk 4 --batch-size 4`; batch size 16 ran out of GPU memory). Afterwards run `python scripts/fix_statute_numbers.py` locally (expected: S261 and S386 fixed on a fresh translation, 0 on a re-run) |

They expect Google Drive folder `MyDrive/IT550/` with `scripts/translate.py`, `input/` (the
files to translate) and `output/`, plus a Colab secret `HF_TOKEN`. Copy the results from `output/`
into `data/processed/`. The core command:
```
python scripts/translate.py --input in.tsv --output out.tsv \
    --model ai4bharat/indictrans2-en-indic-1B --src eng_Latn --tgt guj_Gujr --no-cache
```
Gujarati → English: `--model ai4bharat/indictrans2-indic-en-1B --src guj_Gujr --tgt eng_Latn`
(200M: `ai4bharat/indictrans2-indic-en-dist-200M`; no notebook for the 200M run is in the repo).
Re-running with the same `--output` resumes (done IDs are skipped). The 200M test run took 1,421 s on a T4.
Check the output with the counts in the log entries (rows, IDs present, no stuck or empty rows).

Settings that matter (all in the notebooks / `translate.py`):
- Install `"transformers>=4.51,<5"`: Nisarg reports version 5 breaks IndicTransToolkit.
- `--no-cache`: Nisarg reports a known incompatibility in IndicTrans2's model code needs it.
- Beam size 5; float16 on the GPU. Sentences are split with NLTK (English) or the Indic NLP Library
  (Gujarati); a very long run-on sentence is cut into pieces of 100 words.
- Only for English input, `translate.py` first collapses runs of dots and adds a space after a full
  stop that is glued to the next word (`years.my` → `years. my`, leaving abbreviations, domains and
  decimals alone). Gujarati → English input is not touched. So the Gujarati queries come from slightly
  cleaned English, while the BM25 baseline uses the raw English (see the open question in decisions.md).
- Nisarg reports model revision `89cd0007fd7b9e0693a2fd4404d187e07dac79fd` for en→gu 1B and about
  2 sentences/s (about 6 s per query). Neither is recorded in the repo.

### Sample queries for hand translation
```
python scripts/sample_handtrans.py    # writes data/processed/handtrans_sample.tsv (40 test queries, seed 42)
```

### BM25, English queries (baseline)
```
python scripts/bm25_en.py          # needs build_ids.py outputs; about 10 seconds
```
Builds the Lucene index `data/processed/bm25_en_index/` (rebuilt from scratch every time),
searches all 836 test queries (top 100), and writes `runs/bm25_en_v2_test.txt`. It then scores
both v1 (`runs/bm25_en_test.txt`, frozen) and v2 on 6 subsets (all / all_clean / all_leaky /
family / family_clean / family_leaky) and writes `results/bm25_en_test.tsv` (with a `run` column). Uses Pyserini 2.4.0 (installed by `requirements.txt`, needs Java 21+).
The Java log lines (INFO/WARN) it prints are normal.

**Needs internet:** importing Pyserini 2.4.0 downloads index metadata from
`raw.githubusercontent.com`, even though we don't use it. If it fails with
`URLError ... handshake operation timed out`, the cause is Claude Code's sandboxed network,
not GitHub. **Run Pyserini scripts in a separate terminal** (outside Claude Code). Commands
with the `!` prefix inside Claude Code also go through the sandbox and fail. (On 2026-10-30 it worked
inside the sandbox 4 times out of 5, and the failed run worked when repeated, so the timeout is intermittent.)

### BM25 language gap (English vs English → Gujarati → English)
Runs the same BM25 on other query files. `bm25_en.py` takes `--queries FILE`, `--run-name NAME` and
`--fix-spacing` (adds a space after a full stop or comma glued to the next word, rule in `scripts/text_norm.py`,
identical to `translate.py`). A custom `--run-name` is required with the other two options, writes only
`runs/NAME_test.txt` and skips the v1/v2 results table. Each call rebuilds the index (about 10 seconds), so run them one at a time:
```
python scripts/bm25_en.py --queries data/processed/queries_test_masked.tsv --run-name bm25_en_masked
python scripts/bm25_en.py --queries data/processed/queries_test_masked.tsv --run-name bm25_en_masked_spacefix --fix-spacing
python scripts/bm25_en.py --queries data/processed/queries_test_gu2en.tsv --run-name bm25_gu2en_1B
python scripts/bm25_en.py --queries data/processed/queries_test_gu2en_200m.tsv --run-name bm25_gu2en_200M
python scripts/evaluate_gap.py     # needs the 4 runs above + runs/bm25_en_v2_test.txt (the unmasked baseline)
```
`evaluate_gap.py` stops if R1u does not reproduce `results/bm25_en_test.tsv`, or if a run is missing queries.
It writes `results/language_gap_bm25.md` (6 metrics on 4 query subsets, English-vs-translated gaps, paired t-test
and randomisation test on per-query nDCG@10; about 20 seconds). Re-running it gives the same p-values (fixed seed).

### Dense retrieval, English queries (bge-m3, multilingual-e5-large, bge-large-en-v1.5)
Encoding runs on **Google Colab** (T4 GPU). Evaluation runs locally.

1. Put the project folder on Google Drive (e.g. `MyDrive/Project`, by uploading it or by cloning
   the repo there). Only `scripts/dense.py`, `data/processed/statute_texts.jsonl` and
   `data/processed/queries_test.tsv` are needed. Keep it on Drive so that a Colab disconnect
   doesn't delete finished output (`/content` is wiped on disconnect).
2. In Colab: Runtime → Change runtime type → T4 GPU. Then:
   ```
   from google.colab import drive; drive.mount('/content/drive')
   !python /content/drive/MyDrive/Project/scripts/dense.py --data_dir /content/drive/MyDrive/Project --model BAAI/bge-m3
   ```
   `--model` takes one or more of `BAAI/bge-m3`, `intfloat/multilingual-e5-large`,
   `BAAI/bge-large-en-v1.5`. Each model's output is saved before the next one starts. Re-running
   reuses cached embeddings (only the run file is rewritten). sentence-transformers is
   preinstalled on Colab. It prints the GPU name, how many statutes were chunked, how many queries
   were truncated, and the time per model. If it fails with `CUDA out of memory`, lower
   `TOKENS_PER_BATCH` in `dense.py`.
3. Copy back to the local project: `runs/<name>_en_test.txt` and `data/processed/emb/<name>/`
   (`<name>` = `bge-m3`, `multilingual-e5-large` or `bge-large-en-v1.5`). Copy **both**: downloading only
   the `emb` folder from Drive leaves the run files behind, and it lands in `data/` rather than
   `data/processed/` unless you put it there.
4. Evaluate locally:
   ```
   python scripts/evaluate.py runs/bge-m3_en_test.txt           # 6 subsets -> results/eval_bge-m3_en_test.tsv
   cat data/processed/emb/{multilingual-e5-large,bge-large-en-v1.5}/truncated_en_test_ids.txt | sort -u > data/processed/long_en_test_ids.txt
   python scripts/evaluate.py runs/bm25_en_v2_test.txt runs/bge-m3_en_test.txt runs/multilingual-e5-large_en_test.txt \
       runs/bge-large-en-v1.5_en_test.txt --long data/processed/long_en_test_ids.txt   # + long/short subsets
   python scripts/statute_ranks.py runs/bm25_en_v2_test.txt runs/bge-m3_en_test.txt   # IPC 498A (S258) ranks
   ```
   `evaluate.py` reproduces `results/bm25_en_test.tsv` exactly for the BM25 runs (checked 2026-10-14).
   `statute_ranks.py` writes `results/ranks_S258_test.tsv`; use `--statute` for another statute.

### Dense language gap (multilingual-e5-base, Indic SBERT; English, En→Gu→En and Gujarati queries)
Encoding on Colab with `notebooks/dense_colab.ipynb`, which runs `scripts/dense.py` in custom mode once per run
(R2, A2, A2-200M, B1, B1-indic, R2-indic). On Drive (`MyDrive/IT550_dense/`) it needs `scripts/dense.py`,
`scripts/text_norm.py`, `data/statute_texts.jsonl` and the query files `queries_test_masked.tsv`,
`queries_test_gu2en.tsv` (or `_1B.tsv`), `queries_test_gu2en_200m.tsv`, `queries_test_gu.tsv`. Run cell 1, restart the session,
then the rest; a run whose output already exists is skipped. Copy `runs/dense_*_test.txt` and
`runs/dense_*_truncation.json` back into the project's `runs/` (the `cache/` folder stays on Drive). One run, by hand:
```
python scripts/dense.py --model intfloat/multilingual-e5-base --queries data/queries_test_gu.tsv \
    --corpus data/statute_texts.jsonl --query-prefix "query: " --passage-prefix "passage: " \
    --run-name dense_e5base_gu --output runs/dense_e5base_gu_test.txt --cache-dir cache
```
Then locally (needs the BM25 runs from the section above):
```
python scripts/evaluate_gap.py --report dense     # -> results/dense_runs.md
```

### Dense language gap, bge-m3 and e5-large
Same as the section above, but with `notebooks/dense_colab_main_model.ipynb` (A2, B1 and the English reference for
`BAAI/bge-m3` and `intfloat/multilingual-e5-large`; run files `dense_bgem3_*` and `dense_e5large_*`). It needs the same
files on Drive. bge-m3 takes no prefixes and reads 8,192 tokens; e5-large uses the `query: ` / `passage: ` prefixes and 512.
Then locally (needs the e5-base and BM25 runs from the sections above):
```
python scripts/evaluate_gap.py --report main      # -> results/dense_main_models.md
```

### Fusion of B and E (Reciprocal Rank Fusion)
Local, no GPU, standard library only. Needs the B and E run files (`dense_*_gu_test.txt`, `dense_*_gu_gustat_test.txt`):
```
python scripts/fuse.py                           # -> runs/fuse_*_test.txt (7 fused runs, top 100)
python scripts/evaluate_gap.py --report fusion   # -> results/dense_fusion.md
python scripts/fusion_grid.py                    # all 16 B x E fusions, in memory -> results/dense_fusion_grid.md (about 1 minute)
python scripts/fusion_grid.py A                  # all 16 A x E fusions (back-translated queries) -> results/dense_fusion_grid_A.md
```
To add a fusion, add a line to `FUSIONS` in `scripts/fuse.py` (output name → two input run names) and its label in
`RUNS_FUSION` / `PAIRS_FUSION` in `scripts/evaluate_gap.py`.

### Chunk study on the Gujarati pipeline (Colab encodes, local scoring through ChromaDB)
Plan and comparison families: `decisions.md`, 2026-11-18 ("Chunk study on the Gujarati pipeline"). Two steps:
1. **Colab**, `notebooks/encode_chunks_colab.ipynb` (runs `scripts/encode_chunks.py`; encodes only, nothing is scored). On Drive (`IT550_dense/`) it needs
   `scripts/encode_chunks.py`, `scripts/dense.py` (the version whose `chunk_text` takes an `overlap` argument), `scripts/text_norm.py` and in `data/`: `statute_texts.jsonl`,
   `statute_texts_gu.jsonl`, `statutes.tsv`, `queries_test_masked.tsv`, `queries_test_gu.tsv`, `queries_test_gu2en.tsv`. Run cell 1, restart, then the rest (one cell per model: gte, bge-m3, e5-large, e5-base).
   It writes `IT550_dense/enc/<model>/` (chunk and query vectors, `info.json`); each file is skipped if it exists, so re-run a cell after a disconnect. Copy the whole `enc/` folder to `data/processed/enc/` (git-ignored; large).
2. **Local**, after copying: `python scripts/chunk_study.py` -> `results/chunk_study.md` (builds one ChromaDB collection per model, corpus and configuration, searches them, runs the paired tests with a Holm per family).
   `--enc-dir` and `--out` change the input folder and the report. The plumbing was tested on synthetic random vectors (not committed).

### Prefix study (name/title in front of every piece; dev replication; Gujarati headers)
Plan and comparison families: `decisions.md`, 2026-11-18 ("Prefix study"). Steps:
1. **Local:** `python scripts/make_headers.py en` -> `data/processed/statute_headers_en.jsonl` (77 Act names + 567 titles to translate).
2. **Colab:** `notebooks/prefix_study_colab.ipynb`. Upload to Drive `IT550_dense/`: `scripts/translate.py`, the new `scripts/encode_chunks.py`, `data/statute_headers_en.jsonl`,
   `data/queries_dev_masked.tsv`, `data/queries_dev_gu.tsv`, `data/queries_dev_gu2en.tsv` (the other files are already there from the chunk study). Part 1 translates the headers;
   part 2 encodes the English arms (c128n, c128h) and the dev queries for gte; part 3 (after step 3) encodes the Gujarati statutes with the Gujarati prefix.
3. **Local, between parts 1 and 3:** copy `statute_headers_gu.jsonl` from Drive to `data/processed/`, run `python scripts/make_headers.py gu`, read the 77 Act names it prints and correct any bad
   one in the jsonl (edit the `text` of the `A..` record and run it again), then upload `data/processed/statute_prefix_gu.tsv` to Drive `IT550_dense/data/`.
4. **Local:** copy `IT550_dense/enc/` over `data/processed/enc/`, then `python scripts/prefix_study.py` -> `results/prefix_study.md` (about 10 to 15 minutes; rebuilds the Chroma collections).
   `--models`, `--enc-dir`, `--out` exist for testing; the plumbing was tested on a synthetic tree (gte only, random dev vectors), not committed.

### Re-ranker study (bge-reranker-v2-m3 on the gte top 100, zero-shot)
Plan and comparison families: `decisions.md`, 2026-11-19 ("Re-ranker study"). Steps:
1. **Local:** `python scripts/rerank_candidates.py` (about 1 minute; needs `data/processed/enc/gte/` and the project environment) -> `data/processed/rerank/` (git-ignored):
   the statute texts with their headers and the first-stage top 100 for test R, A, B, E and dev R, A, B. It prints the first-stage nDCG@10 of every set; they must equal the gte c128t numbers in
   `results/prefix_study.md` (test 0.2228, 0.2225, 0.1903, 0.1756; dev 0.2257, 0.2184, 0.1837).
2. **Colab:** `notebooks/rerank_colab.ipynb`. Upload to Drive `IT550_dense/`: `scripts/rerank_bge.py` and the whole `data/processed/rerank/` folder as `rerank/`. Run cell 1, restart, cells 2 and 3 (speed test on
   20 queries; it prints a rough time for the full run), then cell 4 (the seven sets; finished sets are skipped, so re-run it after a disconnect). Output: `rerank_out/scores_<set>.npz`.
3. **Local:** copy the `scores_*.npz` files into `data/processed/rerank/`, then `python scripts/rerank_study.py` -> `results/rerank_study.md` (paired tests with a Holm per family, the F8 verdict, the language gap).
   `--dir` and `--out` change the input folder and the report. The pair building, batching and the whole analysis were tested locally with a stub model and made-up scores (an identity score file gives
   exactly the first-stage numbers). The Drive download puts the scores in a `rerank_out/` subfolder: copy the seven `scores_<set>.npz` files (not the `_n20` speed-test files) one level up, next to `cands_*.jsonl`.
4. **Local, follow-up F9:** `python scripts/rerank_fusion.py` (about 1 minute, reads the same folder) -> `results/rerank_fusion.md`: mixes the first-stage and re-ranker scores (RRF with k = 60, and a blend whose weight is chosen
   on the dev queries only) and compares both with the first stage on test. Plan: `decisions.md`, 2026-11-19 ("outcome, and a follow-up fusion (F9)").

### Fine-tuning the embedding model (gte-multilingual-base; Kaggle trains, local scores) — plan in `decisions.md`, 2026-11-26 (corrected 2026-11-27)
Status: the first stage-A run was discarded (wrong batching and warmup, see `decisions.md`); stage A is re-run with the corrected script. Both notebooks are **commit runs**.
1. **Local, before anything (about 5 seconds):** `python scripts/finetune_pairs.py` -> all checks passed; 2,384 train IDs, 6,647 pairs (13,294 for D-MIX), 306 statutes. It stops if a train question is also a dev or test question.
2. **Kaggle Dataset (private).** Two folders (**not** named `scripts`, Kaggle reserves that name): `code/` = `finetune_embed.py finetune_pairs.py encode_chunks.py dense.py text_norm.py`; `data/` = `statute_texts.jsonl statute_texts_gu.jsonl
   statutes.tsv statute_prefix_gu.tsv qrels_{train,dev,test}.txt family_{train,dev,test}_ids.txt queries_train_masked.tsv queries_train_family_gu.tsv queries_dev_{masked,gu,gu2en}.tsv queries_test_{masked,gu,gu2en}.tsv queries_hand_{gu,gu2en}.tsv`.
   **After the 2026-11-27 correction:** open the Dataset > **New Version**, drag the whole `code` folder again (the files with the same path are replaced; do NOT drag single files, they would land outside `code/` and create a second copy), and check on the Data tab that `code/` has exactly 5 files.
   The notebooks stop with a clear message if the Dataset still holds the old `finetune_embed.py`.
3. **Stage A (seed 42, 5 epochs, every epoch saved; about 1.5 hours):** upload `notebooks/finetune_stageA_kaggle.ipynb` to Kaggle (New Notebook > File > Import notebook). Settings (right panel): Accelerator **GPU T4 x2**, Internet **On**, add the Dataset as input.
   Then **Save Version > Save & Run All (Commit)**. It runs on Kaggle's side: you can close the tab. When it is done, open the version > **Output** and download `enc_dev.zip` (small); Kaggle did **not** keep the 15 epoch checkpoints in the Output (only `enc_dev.zip` showed up), so stage B trains seed 42 again.
   **Local:** unzip `enc_dev.zip` into `data/processed/enc_dev/` and run `python scripts/finetune_epochs.py` -> `results/finetune_epochs.md` and a `CHOSEN = {...}` line (the epoch with the best mean dev nDCG@10 over R, A, B; a tie goes to fewer epochs; epoch 0 = untuned gte for reference).
4. **Stage B:** upload `notebooks/finetune_stageB_kaggle.ipynb`, write the `CHOSEN` numbers into its first code cell (stage A of 2026-11-27: `{"en": 2, "gu": 2, "mix": 1}`), input = **the Dataset only**, same settings (GPU T4 x2, Internet On), **Save & Run All (Commit)**.
   It trains seeds **42, 43 and 44** for the chosen epochs (nine runs of about 21 minutes, shared by the two GPUs), encodes all nine models and the untuned gte (test, dev and hand-written queries, whole-statute and c128t formats) and writes `finetune_results.zip`;
   download it from the version's Output and unzip it into `data/processed/enc_ft/`. About 2.5 to 3 hours (estimate).
5. Kaggle limits to remember: about 30 GPU hours a week (a commit run counts too); a run stops after about 12 hours; a session that is NOT saved as a version loses `/kaggle/working` when it times out (this happened once); a failed commit run still keeps what it wrote, so read its log first.

### Fine-tuning on all English train questions (D-EN-ALL, plan 1 of 2026-11-28; Kaggle trains, local scores) — plan in `decisions.md`, 2026-11-28
Status: **run 2026-11-28/29 (stage A and stage B on Kaggle, scored locally); results in `results/finetune_all.md`.** Plan 2 (translating the other 4,081 train questions to Gujarati) is NOT started and needs the user's approval.
1. **Local check (seconds):** `python scripts/finetune_pairs.py --scope all` -> 6,465 queries, 14,057 pairs, 535 statutes, no train question in dev or test (ids and texts). The default (`--scope family`) is unchanged (hash `a74989c3...`).
2. **Dataset:** open the private Dataset > **New Version** and drag the whole `code` folder again (`finetune_embed.py` and `finetune_pairs.py` changed: they now have `--scope`; do NOT drag single files). The notebooks stop with a clear message if the Dataset still holds the old scripts.
3. **Stage A:** upload `notebooks/finetune_all_stageA_kaggle.ipynb` (Accelerator GPU T4 x2, Internet On, the Dataset as input), **Save Version > Save & Run All (Commit)**. About 1.5 hours (one run of 5 epochs, about 15 minutes per epoch, plus a smoke test and the dev encoding). Download `enc_dev_all.zip` from the version's Output and unzip it into `data/processed/enc_dev_all/`.
   **Local:** `python scripts/finetune_epochs.py --suffix=-ALL --only en --enc-dir data/processed/enc_dev_all --out results/finetune_epochs_all.md` -> the epoch for stage B (`CHOSEN = {"en": k}`).
4. **Stage B:** upload `notebooks/finetune_all_stageB_kaggle.ipynb`, write the number into its first code cell, same settings, **Save & Run All (Commit)**. It trains seeds 42, 43, 44, encodes the three models (test, dev, hand-written; whole-statute and c128t) and writes `finetune_all_results.zip`; unzip it into `data/processed/enc_ft_all/`.
5. **Local scoring (about 30 seconds):** `python scripts/finetune_all_study.py` -> `results/finetune_all.md` (checks, headline tables, FA1 to FA4 with Holm, pass rule, language gap, recall, c128t, seeds, dev, hand-written, F1). It needs `data/processed/enc_ft/` (untuned gte and D-EN of the first study) and `data/processed/enc_ft_all/`, and stops if D-EN does not reproduce the first study's numbers or if a run's steps per epoch differ from the expected.

### Fine-tuning the re-ranker, English version (Kaggle trains and scores, local studies) — plan in `decisions.md`, 2026-11-29
Status: **done 2026-11-29** (Kaggle commit run, about 5.6 hours of training at 12.6 s per step, peak 12.5 GB; `rerank_ft_results.zip` unzipped into `data/processed/rerank_ft_out/`, `python scripts/rerank_ft_study.py` -> `results/rerank_ft.md` in about 10 seconds). Re-running needs the Kaggle run again; the steps below stay as they were.
1. **Local (done, seconds):** `python scripts/rerank_ft_candidates.py` -> `data/processed/rerank_ft/` (`statutes_en.jsonl` and `cands_{test,dev}_{R,A,B}.jsonl`, `cands_hand_{A,B}.jsonl`): the first stage = D-EN-ALL, mean over the 3 seeds, top 50. It prints the first-stage nDCG@10 of each set (test R 0.3467, A 0.3462, B 0.2752; the single-seed means 0.3389 / 0.3349 / 0.2687 reproduce `results/finetune_all.md`).
2. **Dataset:** upload as a new version: the `code` folder (new: `rerank_finetune.py`, `rerank_bge.py`; `finetune_pairs.py` changed) and a new folder `rerank_ft` (the 9 files above). Everything is already copied into `~/Desktop/kaggle_upload/`. The `data` folder is unchanged.
3. **Kaggle:** `notebooks/rerank_ft_kaggle.ipynb`, Accelerator GPU T4 x2, Internet On, the Dataset attached, **Save Version > Save & Run All (Commit)**. One run of about 6 to 8 hours (estimate): mines negatives, 10-step smoke test (stops if the projected training is over 6.5 hours), trains 2 epochs on GPU 0 (epoch 1 is scored on dev on GPU 1 meanwhile), applies the epoch rule on dev, scores test and the hand-written queries with the chosen epoch. Download `rerank_ft_results.zip` from the version's Output and unzip it into `data/processed/rerank_ft_out/` (it holds `scores/e1`, `scores/e2` or the chosen epoch, `chosen_epoch.json`, `train_info.json`, logs).
4. **Local study (about 20 seconds):** `python scripts/rerank_ft_study.py` -> `results/rerank_ft.md` (epoch and blend weight chosen on dev, RF1 to RF4 with Holm, pass rules, language gap, hand-written queries). It stops if its epoch choice differs from the notebook's.
5. The Gujarati version (re-ranker trained on D-GU-ALL-style Gujarati questions) needs the plan 2 translation and is not written; it is planned for a teammate's Kaggle account.

### Plan 2: Gujarati translation of the 4,081 non-family train questions, then D-GU-ALL and D-MIX-ALL — plan in `decisions.md`, 2026-11-29
Status: **translation done and merged 2026-11-29 (steps 1 to 4); steps 5 to 7 (Kaggle training) not started.** Free (Colab), no paid API. Lessons from the Colab run: the T4 ran out of compute after 2,688 questions and the output file was not on Drive at first (Drive syncs late; download it when `!wc -l` on the Colab side shows 4082); the script resumes from whatever the output file holds, so a stopped run costs only the missing questions.
1. **Local (done):** `python scripts/train_gu_all.py --ids` -> `data/processed/nonfamily_train_ids.txt` (4,081 ids).
2. **Drive:** copy `nonfamily_train_ids.txt` to `MyDrive/IT550/input/` (`queries_train_masked.tsv` and `scripts/translate.py` are already there from the family translation; the notebook prints how many lines contain `fix_dots` as a check that the script is the current one).
3. **Colab:** open `notebooks/NonFamily_Train_Translator.ipynb` (a copy of `Family_Train_Translator.ipynb` with the id list and the output name changed to `nonfamily_train_ids.txt` and `queries_train_nonfamily_gu.tsv`), Runtime > Change runtime type > T4 GPU, run all cells (the last cell resumes if the session stops: re-run it and it skips what is done). Output on Drive: `MyDrive/IT550/output/queries_train_nonfamily_gu.tsv`; copy it to `data/processed/`.
4. **Local check and merge:** `python scripts/train_gu_all.py --merge` -> checks 1 to 3 (stop on failure), reports 4 to 6, collapses every run of 4 or more '?' (translator loops) to one '?' and prints the changed rows (13 in our data), writes `data/processed/queries_train_all_gu.tsv` and `data/processed/nonfamily_gu_sample.tsv` (20 translations: read them, fill the last column with y/n, tell me the share). Then `python scripts/finetune_pairs.py --scope all` must still pass.
5. **Dataset:** copy `data/processed/queries_train_all_gu.tsv` into `~/Desktop/kaggle_upload/data/` and upload the `data` folder as a new Dataset version (the `code` folder is unchanged: `finetune_pairs.py` only changed in its printout; the training code already read the file).
6. **Stage A:** `notebooks/finetune_all_gu_stageA_kaggle.ipynb` (T4 x2, Internet On, the Dataset; Save & Run All (Commit)). D-GU-ALL on GPU 0 and D-MIX-ALL on GPU 1, seed 42, 5 epochs, about 5 to 6 hours. Download `enc_dev_all_gu.zip`, unzip into `data/processed/enc_dev_all_gu/`, then `python scripts/finetune_epochs.py --suffix=-ALL --only gu mix --enc-dir data/processed/enc_dev_all_gu --out results/finetune_epochs_all_gu.md` prints `CHOSEN = {"gu": k, "mix": k}`. **Done 2026-11-30: `CHOSEN = {"gu": 2, "mix": 5}`, already written into the stage B notebook.**
7. **Stage B:** `notebooks/finetune_all_gu_stageB_kaggle.ipynb`, fill `CHOSEN` in its first code cell, same settings, commit run (about 8 GPU hours at 2 epochs each). Download `finetune_all_gu_results.zip`, unzip into `data/processed/enc_ft_all_gu/`. Then `python scripts/finetune_all_gu_study.py` (about 40 to 75 seconds; **done 2026-11-30**, stage B took about 7.3 h wall-clock) -> `results/finetune_all_gu.md` (families GA1 to GA4; it stops if the pairs, steps, warmup, epochs or the D-EN-ALL numbers differ from the plan).
Dry run done (2026-11-29, a fake translation in a scratch folder, not the data): `--merge` and `finetune_pairs.py --scope all` give 14,057 / 14,057 / 28,114 pairs and 535 statutes once `queries_train_all_gu.tsv` exists.

### Micro and macro F1 at the top k statutes (the ILSIC paper's evaluation; local, 4 seconds) — plan in `decisions.md`, 2026-11-28
`python scripts/f1_study.py` -> `results/f1_study.md`. Needs the vectors in `data/processed/enc_ft/` (see the fine-tuning section) and our BM25 test runs in `runs/`. It chooses k on the dev queries (best micro F1, path R, per model), scores the test set once, and prints the whole k curves; no significance test. The paper's values are written into the script (table 3, transcribed from its HTML version).

### ChromaDB and chunk aggregation (local, English, 2026-10-14 vectors)
Needs `chromadb` (version 1.5.9 was used: `../venv/bin/pip install chromadb`), `ir_measures`, `numpy`; no GPU.
```
python scripts/vector_store.py          # build the Chroma collections in data/processed/chroma/ (git-ignored; about 3 s)
python scripts/chroma_equivalence.py    # -> results/chroma_equivalence.md and runs/chroma_*_en_test.txt (about 45 s; the runs are git-ignored)
python scripts/chunk_aggregation.py     # -> results/chunk_aggregation.md (about 35 s)
```
Run `vector_store.py` first; the other two read the collections. Re-running rebuilds everything with identical results.

### Hand-written Gujarati queries (H) against machine-translated ones (MT), 40 queries
Local, then Colab, then local:
```
python scripts/make_hand_queries.py     # hand_trans_gu.tsv -> queries_hand_gu.tsv, hand_test_ids.txt (checks 40 rows, one header)
```
Colab, `notebooks/dense_colab_hand.ipynb` (about 12 short runs plus one translation of 40 queries): needs on Drive (`IT550_dense/`)
`scripts/dense.py`, `scripts/text_norm.py`, `scripts/translate.py`, `data/queries_hand_gu.tsv`, `data/statute_texts.jsonl` and
`data/statute_texts_gu.jsonl`. Run cell 1, restart, then the rest. It writes `queries_hand_gu2en.tsv` to `data/` on Drive and the
12 runs `dense_{e5base,e5large,bgem3,gte}_hand_{gu,gu_gustat,gu2en_1B}_test.txt` (+ `_truncation.json`) to `runs/`.
Copy those back into the project's `runs/` and `queries_hand_gu2en.tsv` into `data/processed/` (new files only), then:
```
python scripts/evaluate_hand.py         # -> results/dense_hand_queries.md (28 confirmatory comparisons + gte fusions, about 1 minute)
```
The comparisons and the correction were fixed in `decisions.md` (2026-11-17) before the runs.

### Dense, Gujarati queries against Gujarati statutes (strategy E)
Colab, `notebooks/dense_colab_gu_statutes.ipynb`: bge-m3, e5-large and e5-base on `queries_test_gu.tsv` against
`statute_texts_gu.jsonl`. On Drive (`IT550_dense/`) it needs `scripts/dense.py`, `data/queries_test_gu.tsv` and
`data/statute_texts_gu.jsonl` (both data files are in `data/processed/`). Run cell 1, restart, then the rest.
Statute vectors are cached in `cache_gu/` (not `cache/`, which holds the English statutes). It also runs
`Alibaba-NLP/gte-multilingual-base` (with `--trust-remote-code`, which runs code from the model repo): E, and the
same Gujarati queries against the English statutes (needs `data/statute_texts.jsonl` on Drive). Its last two run
cells (10, 11) give gte its missing R and A rows: `dense_gte_en_masked_spacefix` (English queries, `--fix-spacing`) and
`dense_gte_gu2en_1B` (back-translated queries), both against the English statutes. They also need
`scripts/text_norm.py`, `data/queries_test_masked.tsv` and `data/queries_test_gu2en.tsv` on Drive. Copy
`runs/dense_*_gu_gustat_test.txt`, `runs/dense_gte_*_test.txt` and the matching `*_truncation.json` back into the
project's `runs/` (new files only; do not overwrite the existing run files). Then locally (needs the runs of the
sections above):
```
python scripts/evaluate_gap.py --report gustat    # -> results/dense_gu_statutes.md
```

### Rocchio pseudo-relevance feedback on the dense models
Needs dev query embeddings, made on Colab (statute embeddings are reused, so it takes about a minute per model).
Upload the current `scripts/dense.py` to Drive first:
```
!python /content/drive/MyDrive/Project/scripts/dense.py --data_dir /content/drive/MyDrive/Project \
    --model BAAI/bge-m3 intfloat/multilingual-e5-large BAAI/bge-large-en-v1.5 --splits dev
```
Copy back `data/processed/emb/<name>/` and `runs/<name>_en_dev.txt`. Then locally, per model (about 10 s):
```
python scripts/rocchio.py --model bge-m3        # dev grid -> results/rocchio_bge-m3_dev_grid.tsv,
                                                # chosen setting on test -> runs/bge-m3_rocchio_en_test.txt
python scripts/evaluate.py runs/bge-m3_rocchio_en_test.txt --long data/processed/long_en_test_ids.txt
```

### 2x2 attribution of the gain: finder or sorter? (Kaggle scores three cells, local study) — plan in `decisions.md`, 2026-11-29
Status: built 2026-11-30 and run 2026-12-01 (scored on the user's Kaggle account in about 2 h 45 min, not 3.3 h; scores in `data/processed/attrib_out/`, result in `results/attribution.md`). Cells: F0 = untuned gte, F1 = D-EN-ALL; S0 = untrained re-ranker, S1 = fine-tuned (epoch 2); F1S1 already exists.
1. **Local, done:** `python scripts/attrib_candidates.py` writes `data/processed/attrib_f0/` (untuned-gte top 50) and checks the baseline.
2. **Upload folder (outside the repository): `~/Desktop/kaggle_upload_attrib/`** with `code/` (4 scripts), `attrib_f0/`, `attrib_f1/` (the D-EN-ALL candidates, copied from `rerank_ft`), `s1_model/` (config, tokenizer, `model.safetensors` = the epoch-2 weights, 1.1 GB) and `s1_check/`. On the teammate's account: Datasets > New Dataset > upload the folder (private). Phone verification is needed for Internet.
3. **Kaggle:** upload `notebooks/attribution_kaggle.ipynb`, Accelerator **GPU T4 x2**, Internet **On**, the Dataset as input, **Save & Run All (Commit)**. About 3.3 hours for the three cells (estimate); `CELLS` in section 5 can be shortened if the quota is short. Download `attribution_scores.zip` from the version's Output and unzip it into `data/processed/attrib_out/` (it holds `F1S0/`, `F0S1/`, `F0S0/` and `logs/`).
4. **Local:** `python scripts/attribution_study.py` (about 1 minute) -> `results/attribution.md`. It stops if the existing cell F1S1 does not give w = 0.5 and 0.4649 on R.

### Whole pipeline before and after fine-tuning (local, 10 seconds) — plan in `decisions.md`, 2026-11-29
`python scripts/pipeline_compare.py` -> `results/pipeline_compare.md`. Needs `data/processed/rerank/` (zero-shot candidates and scores, Colab), `data/processed/rerank_ft/` and `data/processed/rerank_ft_out/` (fine-tuned re-ranker, Kaggle). It recomputes each pipeline's blend weight on dev (old 0.4, new 0.5) and stops if it differs from the plan.

### Hit@1 and Hit@5 of the two pipelines (local, 8 seconds) — plan in `decisions.md`, 2026-11-30
`python scripts/hit_at_k.py` -> `results/hit_at_k.md`. Same input files as `pipeline_compare.py`; needs the Success@k measure of `ir_measures` (already installed). Recomputes the blend weights on dev and stops if they are not 0.4 / 0.5. Descriptive, no test; `scripts/evaluate.py` is unchanged.

### Combining first-stage models and fusing paths A and B (local, 14 s and 6 s) — plans in `decisions.md`, 2026-11-30
`python scripts/combine_first_stage.py` -> `results/combine_first_stage.md` and the top-50 candidates of the dev-chosen combination in `data/processed/cf_cands/` (same format as `data/processed/rerank_ft/`, git-ignored). `python scripts/fuse_paths.py` -> `results/fuse_paths.md`. Both read the encoded vectors in `data/processed/enc_ft_all/` (D-EN-ALL) and `data/processed/enc_ft_all_gu/` (D-GU-ALL, D-MIX-ALL), 3 seeds each; no GPU; both stop if E alone does not reproduce the D-EN-ALL ensemble numbers (0.3467 / 0.3462 / 0.2752).

### Pipeline with the combined first stage (Colab scoring, local analysis) — plan in `decisions.md`, 2026-11-30
Status: built and run 2026-11-30 (scores in `data/processed/cf_out/`, result in `results/cf_pipeline.md`). **1.** On Drive, upload the folder `~/Desktop/colab_upload_cf/` as `MyDrive/IT550_cf/` (4 sub-folders and the notebook, 1.1 GB, mostly the re-ranker weights; it is a copy, nothing was moved). **2.** Open `cf_rerank_colab.ipynb` in Colab, Runtime = T4 GPU. Cell 1 (install), then *Runtime > Restart session*, then cells 2 (Drive and files), 3 (check; stops if the weights give different scores), 4 (the full run, about 2.2 hours by estimate; leave the tab open; re-run cells 2 and 4 after a disconnect, finished sets are skipped), 5 (list; says when all 8 sets are done). **3.** Download `IT550_cf/cf_out/` (8 small `.npz` files) into `data/processed/cf_out/`. **4.** `python scripts/cf_pipeline_study.py` (11 seconds) -> `results/cf_pipeline.md`. It stops if the new pipeline's weight or numbers differ from the record, or if the CF first stage does not reproduce the combination study.

### Popularity prior on the CF pipeline (local, no GPU) — plan in `decisions.md`, 2026-12-01
Status: run 2026-12-01. Needs the CF scores in `data/processed/cf_out/` and the candidates in `data/processed/cf_cands/` (see the section above) and `data/processed/qrels_train.txt`. Run `../venv/bin/python scripts/popularity_prior_study.py` (about 1 minute) -> `results/popularity_prior.md`. It stops if the train qrels do not hold 6,465 queries / 14,057 labels, if a dev or test id is in them, or if lambda = 0 does not reproduce the CF pipeline's 0.4893 / 0.4863 / 0.4495.
