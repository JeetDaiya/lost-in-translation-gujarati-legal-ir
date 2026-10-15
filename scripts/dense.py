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


def chunk_text(text, tokenizer, budget):
    """Split text into windows of at most `budget` tokens, OVERLAP tokens apart.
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
        start += budget - OVERLAP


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", required=True, choices=list(MODELS))
    parser.add_argument("--data_dir", required=True, type=Path,
                        help="project folder (contains data/processed/ and runs/)")
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["test", "dev"],
                        help="which query sets to encode and rank (default: test)")
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        sys.exit("ERROR: no GPU found (in Colab: Runtime > Change runtime type > T4 GPU)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    for model_name in args.model:
        run_model(model_name, args.data_dir.resolve(), args.splits)
