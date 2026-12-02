"""Dense retrieval: encode statutes and English queries (test, and dev with --splits) with a sentence-transformers model,
rank statutes by cosine similarity, and write a TREC run (top 100). Meant for Google Colab (GPU).
Only encodes and writes; evaluate the run locally with scripts/evaluate.py.

Models (--model, one or more; each is saved before the next starts):
  BAAI/bge-m3                       max 8,192 tokens, no prefixes
  intfloat/multilingual-e5-large    max 512 tokens, "query: " / "passage: " prefixes
  BAAI/bge-large-en-v1.5            max 512 tokens, instruction before queries only

Long statutes: a statute longer than the model's limit is split into overlapping chunks, and it
gets the score of its best chunk. Long queries are truncated to the limit (counted and listed).

Reads (under --data_dir, the project folder):
  data/processed/statute_texts.jsonl, data/processed/queries_<split>.tsv (split = test, dev)
Writes, per model (<name> = the part after "/", e.g. bge-m3):
  data/processed/emb/<name>/statutes.npy            one normalised vector per chunk (float32)
  data/processed/emb/<name>/statute_chunks.tsv      chunk row -> statute_id, char span in the text
  data/processed/emb/<name>/queries_en_<split>.npy     one normalised vector per query
  data/processed/emb/<name>/queries_en_<split>_ids.txt query ID of each row
  data/processed/emb/<name>/truncated_en_<split>_ids.txt  queries longer than the model's limit
  data/processed/emb/<name>/info.json               settings, counts, input hashes, versions
  runs/<name>_en_<split>.txt                        TREC run, run name <name>_en
Embeddings are reused when info.json shows the same model and the same input file; otherwise
they are recomputed. The run is always rewritten (takes seconds).

Usage (Colab, after mounting Drive):
  python scripts/dense.py --data_dir /content/drive/MyDrive/Project --model BAAI/bge-m3
  python scripts/dense.py --data_dir ... --model BAAI/bge-m3 --splits dev   # dev queries only

Custom mode (any model, any query file; used for the language-gap runs). Selected by --queries.
Nothing above changes. No chunking: a statute or query longer than the model's max_seq_length is
cut by the model itself; this script only counts them (with the model's own tokenizer) and
saves the counts and the IDs next to the run file as <run-name>_truncation.json.
  python scripts/dense.py --model intfloat/multilingual-e5-base --queries data/queries_test_masked.tsv \
      --corpus data/statute_texts.jsonl --query-prefix "query: " --passage-prefix "passage: " --fix-spacing \
      --run-name dense_e5base_en_masked_spacefix --output runs/dense_e5base_en_masked_spacefix_test.txt \
      --cache-dir cache
Statute vectors are cached per model in <cache-dir>/<model name>/ and reused by later runs of the
same model (same corpus file, prefix and max length).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

MODELS = {
    "BAAI/bge-m3": {"query_prefix": "", "passage_prefix": ""},
    "intfloat/multilingual-e5-large": {"query_prefix": "query: ", "passage_prefix": "passage: "},
    "BAAI/bge-large-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
    },
}
TOP_K = 100
OVERLAP = 128        # tokens shared by neighbouring chunks of a long statute
TOKENS_PER_BATCH = 16_384  # batch size = this // max length (32 for 512-token models, 2 for bge-m3)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def chunk_text(text, tokenizer, budget, overlap=OVERLAP):
    """Split text into windows of at most `budget` tokens, `overlap` tokens apart (default OVERLAP).
    Returns (start_char, end_char) spans of the original text, so chunks keep its exact wording."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    n = len(offsets)
    if n <= budget:
        return [(0, len(text))]
    spans, start = [], 0
    while True:
        end = min(start + budget, n)
        spans.append((offsets[start][0], offsets[end - 1][1]))
        if end == n:
            return spans
        start += budget - overlap


def top_k_per_query(query_emb, chunk_emb, chunk_statute_ids, k):
    """Cosine scores (vectors are normalised, so a dot product), max over each statute's chunks.
    Chunks of one statute must be consecutive rows. Returns (statute_ids, per-query [(idx, score)])."""
    starts = [i for i in range(len(chunk_statute_ids))
              if i == 0 or chunk_statute_ids[i] != chunk_statute_ids[i - 1]]
    statute_ids = [chunk_statute_ids[i] for i in starts]
    scores = np.maximum.reduceat(query_emb @ chunk_emb.T, starts, axis=1)  # queries x statutes
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return statute_ids, [[(j, scores[q, j]) for j in order[q]] for q in range(len(scores))]


def run_model(model_name, root, splits):
    import torch
    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    name = model_name.split("/")[-1]
    cfg = MODELS[model_name]
    processed = root / "data" / "processed"
    emb_dir = processed / "emb" / name
    emb_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {model_name}")

    model = SentenceTransformer(model_name, device="cuda")
    model.half()  # fp16
    tokenizer = model.tokenizer
    max_len = model.max_seq_length
    batch_size = max(1, TOKENS_PER_BATCH // max_len)
    n_special = tokenizer.num_special_tokens_to_add()
    print(f"max length {max_len} tokens, batch size {batch_size}")

    # ------------------------------------------------------------ 1. Statutes (cached)
    statute_path = processed / "statute_texts.jsonl"
    with open(statute_path, encoding="utf-8") as f:
        statutes = [json.loads(line) for line in f]
    info_path = emb_dir / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    cache_ok = (info.get("model") == model_name and info.get("statute_hash") == file_hash(statute_path)
                and (emb_dir / "statutes.npy").exists())
    if cache_ok:
        chunk_emb = np.load(emb_dir / "statutes.npy")
        with open(emb_dir / "statute_chunks.tsv", encoding="utf-8") as f:
            next(f)
            chunk_ids = [line.split("\t")[1] for line in f]
        print(f"statutes: loaded {len(chunk_ids)} cached chunk vectors from {emb_dir.relative_to(root)}")
    else:
        # Chunk only statutes longer than the limit; the budget leaves room for the special tokens
        # and the passage prefix. Re-tokenising a chunk can differ by a token at its edges; the
        # model then drops that token, which the overlap covers.
        budget = max_len - n_special - len(tokenizer(cfg["passage_prefix"], add_special_tokens=False)["input_ids"])
        rows, chunked = [], []
        for doc in statutes:
            spans = chunk_text(doc["text"], tokenizer, budget)
            if len(spans) > 1:
                chunked.append((doc["statute_id"], len(spans)))
            rows += [(doc["statute_id"], s, e, doc["text"][s:e]) for s, e in spans]
        chunk_ids = [r[0] for r in rows]
        print(f"statutes: {len(statutes)}, of which {len(chunked)} longer than {budget} tokens were "
              f"chunked ({len(rows)} chunks in total)")
        if chunked and len(chunked) <= 10:
            print("  chunked: " + ", ".join(f"{sid} ({n} chunks)" for sid, n in chunked))
        chunk_emb = model.encode([cfg["passage_prefix"] + r[3] for r in rows], batch_size=batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=True).astype(np.float32)
        np.save(emb_dir / "statutes.npy", chunk_emb)
        with open(emb_dir / "statute_chunks.tsv", "w", encoding="utf-8") as f:
            f.write("row\tstatute_id\tstart_char\tend_char\n")
            for i, (sid, s, e, _) in enumerate(rows):
                f.write(f"{i}\t{sid}\t{s}\t{e}\n")
        info = {"model": model_name, "statute_hash": file_hash(statute_path), "max_len": max_len,
                "overlap": OVERLAP, "chunk_budget": budget, "statutes": len(statutes),
                "chunked_statutes": len(chunked), "chunks": len(rows)}
        info_path.write_text(json.dumps(info, indent=1))  # saved now, so a disconnect keeps them

    for split in splits:
        # -------------------------------------------------------- 2. English queries of this split (cached)
        query_path = processed / f"queries_{split}.tsv"
        with open(query_path, encoding="utf-8") as f:
            next(f)  # header
            queries = [line.rstrip("\n").split("\t", 1) for line in f]
        query_ids = [q for q, _ in queries]
        texts = [cfg["query_prefix"] + t for _, t in queries]
        lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=True, verbose=False)["input_ids"]]
        truncated = [q for q, n in zip(query_ids, lengths) if n > max_len]
        print(f"{split} queries: {len(queries)}, {len(truncated)} longer than {max_len} tokens are truncated "
              f"(longest {max(lengths)} tokens)")
        (emb_dir / f"truncated_en_{split}_ids.txt").write_text("".join(q + "\n" for q in truncated))
        if (info.get(f"query_en_{split}_hash") == file_hash(query_path)
                and (emb_dir / f"queries_en_{split}.npy").exists()):
            query_emb = np.load(emb_dir / f"queries_en_{split}.npy")
            print(f"{split} queries: loaded cached vectors")
        else:
            query_emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
            np.save(emb_dir / f"queries_en_{split}.npy", query_emb)
            (emb_dir / f"queries_en_{split}_ids.txt").write_text("".join(q + "\n" for q in query_ids))
            info.update({f"query_en_{split}_hash": file_hash(query_path), f"queries_en_{split}": len(queries),
                         f"truncated_en_{split}": len(truncated), "query_prefix": cfg["query_prefix"],
                         "passage_prefix": cfg["passage_prefix"], "gpu": torch.cuda.get_device_name(0),
                         "versions": {"sentence_transformers": sentence_transformers.__version__,
                                      "torch": torch.__version__}})
            info_path.write_text(json.dumps(info, indent=1))

        # -------------------------------------------------------- 3. Rank and write run
        run_name = f"{name}_en"
        run_path = root / "runs" / f"{run_name}_{split}.txt"
        run_path.parent.mkdir(exist_ok=True)
        statute_ids, hits = top_k_per_query(query_emb, chunk_emb, chunk_ids, TOP_K)
        with open(run_path, "w", encoding="utf-8") as f:
            for query_id, query_hits in zip(query_ids, hits):
                for rank, (j, score) in enumerate(query_hits, start=1):
                    f.write(f"{query_id} Q0 {statute_ids[j]} {rank} {score:.6f} {run_name}\n")
        print(f"{run_path.relative_to(root)}: {len(query_ids)} queries x top {TOP_K} "
              f"over {len(statute_ids)} statutes")
    print(f"{emb_dir.relative_to(root)}/: embeddings and info.json")
    print(f"time for {model_name}: {time.time() - t0:.0f} s")
    del model
    torch.cuda.empty_cache()


def read_tsv_queries(path):
    with open(path, encoding="utf-8") as f:
        next(f)  # header
        return [line.rstrip("\n").split("\t", 1) for line in f]


def token_lengths(tokenizer, texts):
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=True, verbose=False)["input_ids"]]


def run_custom(model, model_name, args):
    """One run of any sentence-transformers model on any query file; see the docstring.
    `model` is already loaded (fp16, on the GPU); nothing is truncated or chunked here."""
    t_start = time.time()
    name = model_name.split("/")[-1]
    tokenizer = model.tokenizer
    max_len = model.max_seq_length
    if not isinstance(max_len, int):
        sys.exit(f"ERROR: {model_name} has no max_seq_length ({max_len!r})")
    batch_size = args.batch_size or max(1, TOKENS_PER_BATCH // max_len)
    print(f"\n=== {model_name}: max_seq_length {max_len} tokens, batch size {batch_size}")

    # ---------------------------------------------------------------- statutes (cached per model)
    with open(args.corpus, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    statute_ids = [str(d[args.id_field]) for d in docs]
    if len(set(statute_ids)) != len(statute_ids) or not all(d[args.text_field].strip() for d in docs):
        sys.exit("ERROR: corpus has duplicate IDs or empty texts")
    passages = [args.passage_prefix + d[args.text_field] for d in docs]
    statute_lengths = token_lengths(tokenizer, passages)
    truncated_statutes = [s for s, n in zip(statute_ids, statute_lengths) if n > max_len]
    print(f"statutes: {len(docs)}, {len(truncated_statutes)} longer than {max_len} tokens "
          f"(longest {max(statute_lengths)})")

    cache_dir = args.cache_dir / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = {"model": model_name, "corpus_hash": file_hash(args.corpus), "passage_prefix": args.passage_prefix,
                 "max_len": max_len, "id_field": args.id_field, "text_field": args.text_field}
    key_path, npy_path = cache_dir / "statutes_nochunk.json", cache_dir / "statutes_nochunk.npy"
    t0 = time.time()
    if key_path.exists() and npy_path.exists() and json.loads(key_path.read_text()) == cache_key:
        statute_emb = np.load(npy_path)
        print(f"statutes: loaded cached vectors from {npy_path}")
    else:
        statute_emb = model.encode(passages, batch_size=batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
        np.save(npy_path, statute_emb)
        key_path.write_text(json.dumps(cache_key, indent=1))
    t_statutes = time.time() - t0
    print(f"statute encoding/loading: {t_statutes:.1f} s")

    # ---------------------------------------------------------------- queries
    queries = read_tsv_queries(args.queries)
    query_ids = [q for q, _ in queries]
    if args.fix_spacing:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from text_norm import fix_spacing  # same rule as translate.py
        queries = [(q, fix_spacing(t)) for q, t in queries]
    texts = [args.query_prefix + t for _, t in queries]
    query_lengths = token_lengths(tokenizer, texts)
    truncated_queries = [q for q, n in zip(query_ids, query_lengths) if n > max_len]
    print(f"queries: {len(queries)}, {len(truncated_queries)} longer than {max_len} tokens "
          f"(longest {max(query_lengths)})")
    t0 = time.time()
    query_emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    t_queries = time.time() - t0
    print(f"query encoding: {t_queries:.1f} s")

    # ---------------------------------------------------------------- rank and write
    depth = min(args.depth, len(statute_ids))
    ranked_ids, hits = top_k_per_query(query_emb, statute_emb, statute_ids, depth)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for query_id, query_hits in zip(query_ids, hits):
            for rank, (j, score) in enumerate(query_hits, start=1):
                f.write(f"{query_id} Q0 {ranked_ids[j]} {rank} {score:.6f} {args.run_name}\n")
    print(f"{args.output}: {len(query_ids)} queries x top {depth} over {len(ranked_ids)} statutes")

    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        torch_version = torch.__version__
    except ImportError:
        gpu = torch_version = None
    try:
        import sentence_transformers
        st_version = sentence_transformers.__version__
    except ImportError:
        st_version = None
    report = {"run_name": args.run_name, "model": model_name, "max_seq_length": max_len,
              "queries_file": str(args.queries), "fix_spacing": args.fix_spacing,
              "query_prefix": args.query_prefix, "passage_prefix": args.passage_prefix, "depth": depth,
              "queries": len(queries), "queries_over_limit": len(truncated_queries),
              "longest_query_tokens": max(query_lengths), "truncated_query_ids": truncated_queries,
              "statutes": len(docs), "statutes_over_limit": len(truncated_statutes),
              "longest_statute_tokens": max(statute_lengths), "truncated_statute_ids": truncated_statutes,
              "seconds_statutes": round(t_statutes, 1), "seconds_queries": round(t_queries, 1),
              "gpu": gpu, "versions": {"sentence_transformers": st_version, "torch": torch_version}}
    report_path = args.output.with_name(f"{args.run_name}_truncation.json")
    report_path.write_text(json.dumps(report, indent=1))
    print(f"{report_path}: written. total time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", required=True,
                        help=f"one or more of {list(MODELS)}; custom mode takes exactly one model name")
    parser.add_argument("--data_dir", type=Path,
                        help="project folder (contains data/processed/ and runs/); needed unless --queries is given")
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["test", "dev"],
                        help="which query sets to encode and rank (default: test)")
    custom = parser.add_argument_group("custom mode (selected by --queries)")
    custom.add_argument("--queries", type=Path, help="TSV with a header, then query_id<TAB>text")
    custom.add_argument("--corpus", type=Path, help="JSONL of statutes")
    custom.add_argument("--id-field", default="statute_id")
    custom.add_argument("--text-field", default="text")
    custom.add_argument("--query-prefix", default="")
    custom.add_argument("--passage-prefix", default="")
    custom.add_argument("--fix-spacing", action="store_true", help="apply scripts/text_norm.py to the queries")
    custom.add_argument("--run-name", help="name in the run file")
    custom.add_argument("--output", type=Path, help="TREC run file to write")
    custom.add_argument("--depth", type=int, default=TOP_K)
    custom.add_argument("--batch-size", type=int, help="default: %d // max_seq_length" % TOKENS_PER_BATCH)
    custom.add_argument("--cache-dir", type=Path, help="folder for the per-model statute vector cache")
    custom.add_argument("--trust-remote-code", action="store_true",
                        help="let the model's Hugging Face repo run its own Python code (gte-multilingual-base needs it)")
    args = parser.parse_args()

    if args.queries is None:
        if args.data_dir is None:
            parser.error("--data_dir is required (or give --queries for custom mode)")
        bad = [m for m in args.model if m not in MODELS]
        if bad:
            parser.error(f"unknown model {bad}; choose from {list(MODELS)}")
    else:
        missing = [o for o in ("corpus", "run_name", "output", "cache_dir") if getattr(args, o) is None]
        if missing or len(args.model) != 1:
            parser.error("custom mode needs --corpus, --run-name, --output, --cache-dir and exactly one --model")

    import torch
    if not torch.cuda.is_available():
        sys.exit("ERROR: no GPU found (in Colab: Runtime > Change runtime type > T4 GPU)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    if args.queries is None:
        for model_name in args.model:
            run_model(model_name, args.data_dir.resolve(), args.splits)
    else:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(args.model[0], device="cuda", trust_remote_code=args.trust_remote_code)
        st_model.half()  # fp16
        run_custom(st_model, args.model[0], args)
