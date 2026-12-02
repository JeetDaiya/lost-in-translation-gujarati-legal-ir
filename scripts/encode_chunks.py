"""Encode statute chunks and queries with one model and SAVE the vectors (Colab, needs a GPU). Nothing is scored here;
scripts/chunk_study.py searches the saved vectors locally, through ChromaDB.

Per model it writes, under <out-dir>/<model tag>/ :
  <corpus>_<config>_statutes.npy    one L2-normalised vector per chunk (float32; fp16 encoding, like scripts/dense.py)
  <corpus>_<config>_chunks.tsv      row, statute_id, start_char, end_char (chunks of one statute are consecutive rows)
  queries_<set>.npy, queries_<set>_ids.txt   one vector per query
  info.json                         settings, chunk counts, token lengths, truncation counts, versions
Corpora: en = data/statute_texts.jsonl (English statutes), gu = data/statute_texts_gu.jsonl (Gujarati, IndicTrans2 1B).
Query sets (the 836 test queries): en = queries_test_masked.tsv with the spacing fix (strategy R), gu = queries_test_gu.tsv
(B and E), gu2en = queries_test_gu2en.tsv (A). dev_en, dev_gu, dev_gu2en are the same three for the 826 dev queries (--queries, off by default).
Same prefixes, fp16 and spacing fix as the earlier runs; queries are never chunked
(a query longer than the model's limit is cut by the model, as before).
Chunk configurations (docs/decisions.md, 2026-11-18):
  limit  chunks as long as the model allows (limit - special tokens - prefix), 128-token overlap: what scripts/dense.py did on 2026-10-14
         (for bge-m3 and gte, 8,192 tokens, almost every statute stays whole)
  c128, c256  chunks of 128 / 256 text tokens, overlap = a quarter of the size (32 / 64)
  c128t  like c128, with a header put in front of every chunk (header tokens come on top of the 128): English "<full name>. <title>", e.g.
         "Section 13 of The Hindu Marriage Act, 1955. Divorce. —"; Gujarati "<Act> ની કલમ <N>. <title>" from data/statute_prefix_gu.tsv
         (machine-translated headers, scripts/make_headers.py)
  c128n, c128h  like c128t with only the name part ("Section 13 of The Hindu Marriage Act, 1955") / only the title ("Divorce. —"); English only
Each file is skipped if it already exists with the same settings, so a disconnected run can simply be repeated.

Needs on the data side: statute_texts.jsonl, statute_texts_gu.jsonl, statutes.tsv, queries_test_masked.tsv, queries_test_gu.tsv,
queries_test_gu2en.tsv (all in --data-dir); for the Gujarati header config also statute_prefix_gu.tsv; for the dev sets queries_dev_masked.tsv,
queries_dev_gu.tsv, queries_dev_gu2en.tsv, and scripts/text_norm.py and scripts/dense.py next to this file.

Usage (Colab):  python scripts/encode_chunks.py --model gte --data-dir <folder with the data files> --out-dir <output folder>
  --model: one or more of e5base e5large bgem3 gte.  Optional: --configs limit c128 c256 c128t c128n c128h   --corpora en gu
  --queries en gu gu2en dev_en dev_gu dev_gu2en hand_gu hand_gu2en  (default: the three test sets; hand_* = the 40 hand-written test queries)
  --model-path FOLDER --tag NAME   encode with a fine-tuned model instead (no prefixes, trust_remote_code; the tag must be unique per model)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from dense import OVERLAP, TOKENS_PER_BATCH, chunk_text, file_hash

MODELS = {  # tag -> (Hugging Face name, query prefix, passage prefix, trust_remote_code)
    "e5base": ("intfloat/multilingual-e5-base", "query: ", "passage: ", False),
    "e5large": ("intfloat/multilingual-e5-large", "query: ", "passage: ", False),
    "bgem3": ("BAAI/bge-m3", "", "", False),
    "gte": ("Alibaba-NLP/gte-multilingual-base", "", "", True),
}
CORPORA = {"en": "statute_texts.jsonl", "gu": "statute_texts_gu.jsonl"}
QUERY_SETS = {"en": ("queries_test_masked.tsv", True, 836), "gu": ("queries_test_gu.tsv", False, 836),
              "gu2en": ("queries_test_gu2en.tsv", False, 836), "dev_en": ("queries_dev_masked.tsv", True, 826),
              "dev_gu": ("queries_dev_gu.tsv", False, 826), "dev_gu2en": ("queries_dev_gu2en.tsv", False, 826),
              "hand_gu": ("queries_hand_gu.tsv", False, 40), "hand_gu2en": ("queries_hand_gu2en.tsv", False, 40)}  # name -> (file, spacing fix, rows)
CONFIGS = {"limit": None, "c128": 128, "c256": 256, "c128t": 128, "c128n": 128, "c128h": 128}  # chunk size in text tokens; None = the model's limit
TITLE_CONFIGS = {"c128t", "c128n", "c128h"}  # a header goes in front of every chunk
GU_PREFIX = "statute_prefix_gu.tsv"


def chunk_spans(docs, tokenizer, budget, overlap):
    """[(statute_id, start_char, end_char), ...], chunks of one statute consecutive."""
    return [(d["statute_id"], s, e) for d in docs for s, e in chunk_text(d["text"], tokenizer, budget, overlap)]


def headers(data_dir, corpus, cfg):
    """statute_id -> the text put in front of every chunk. English: from statutes.tsv, c128t '<full name>. <title>', c128n the
    full name, c128h the title (as printed, trailing dash included). Gujarati (c128t): from statute_prefix_gu.tsv."""
    if corpus == "gu":
        return {r[0]: r[1] for r in (l.rstrip("\n").split("\t") for l in open(data_dir / GU_PREFIX, encoding="utf-8").readlines()[1:])}
    rows = [l.rstrip("\n").split("\t") for l in open(data_dir / "statutes.tsv", encoding="utf-8")][1:]
    return {r[0]: {"c128t": f"{r[1]}. {r[4]}", "c128n": r[1], "c128h": r[4]}[cfg] for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=[], choices=list(MODELS))
    ap.add_argument("--model-path", type=Path, help="a fine-tuned model folder (scripts/finetune_embed.py); needs --tag, no prefixes, trust_remote_code")
    ap.add_argument("--tag", help="output folder name for --model-path, unique per model (e.g. D-EN_s42_e3); the vectors go to <out-dir>/<tag>/")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--corpora", nargs="+", default=list(CORPORA), choices=list(CORPORA))
    ap.add_argument("--queries", nargs="+", default=["en", "gu", "gu2en"], choices=list(QUERY_SETS))
    args = ap.parse_args()
    if args.model_path:
        if not args.tag or args.tag in MODELS:
            ap.error("--model-path needs a --tag that is not one of the built-in model tags")
        MODELS[args.tag] = (str(args.model_path), "", "", True)
        args.model = args.model + [args.tag]
    if not args.model:
        ap.error("give --model or --model-path")

    import torch
    if not torch.cuda.is_available():
        sys.exit("ERROR: no GPU found (in Colab: Runtime > Change runtime type > T4 GPU)")
    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from text_norm import fix_spacing

    docs = {}
    for c in args.corpora:
        with open(args.data_dir / CORPORA[c], encoding="utf-8") as f:
            docs[c] = [json.loads(line) for line in f]
        assert len({d["statute_id"] for d in docs[c]}) == len(docs[c]) == 567 and all(d["text"].strip() for d in docs[c])

    for tag in args.model:
        t_model = time.time()
        name, qprefix, pprefix, trc = MODELS[tag]
        out = args.out_dir / tag
        out.mkdir(parents=True, exist_ok=True)
        info_path = out / "info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        model = SentenceTransformer(name, device="cuda", trust_remote_code=trc)
        model.half()  # fp16
        tok, max_len = model.tokenizer, model.max_seq_length
        n_special = tok.num_special_tokens_to_add()
        n_prefix = len(tok(pprefix, add_special_tokens=False)["input_ids"])
        info.update({"model": name, "max_len": max_len, "query_prefix": qprefix, "passage_prefix": pprefix})
        print(f"\n=== {name} ({tag}): max length {max_len} tokens")

        def lengths(texts):
            return [len(ids) for ids in tok(texts, add_special_tokens=True, verbose=False)["input_ids"]]

        # ------------------------------------------------------------ queries
        for qs in args.queries:
            fname, spacing, n_expected = QUERY_SETS[qs]
            if (out / f"queries_{qs}.npy").exists() and info.get(f"queries_{qs}", {}).get("hash") == file_hash(args.data_dir / fname):
                print(f"queries {qs}: already done")
                continue
            rows = [l.rstrip("\n").split("\t", 1) for l in open(args.data_dir / fname, encoding="utf-8")][1:]
            assert len(rows) == n_expected, f"{fname}: expected {n_expected} queries, got {len(rows)}"
            texts = [qprefix + (fix_spacing(t) if spacing else t) for _, t in rows]
            ln = lengths(texts)
            emb = model.encode(texts, batch_size=max(1, TOKENS_PER_BATCH // max_len), normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
            np.save(out / f"queries_{qs}.npy", emb)
            (out / f"queries_{qs}_ids.txt").write_text("".join(q + "\n" for q, _ in rows))
            info[f"queries_{qs}"] = {"hash": file_hash(args.data_dir / fname), "n": len(rows),
                                     "over_limit": sum(n > max_len for n in ln), "longest_tokens": max(ln)}
            info_path.write_text(json.dumps(info, indent=1))
            print(f"queries {qs}: {len(rows)} encoded, {info[f'queries_{qs}']['over_limit']} over the limit")

        # ------------------------------------------------------------ statute chunks
        for corpus in args.corpora:
            for cfg in args.configs:
                if cfg in TITLE_CONFIGS and corpus != "en" and cfg != "c128t":
                    continue  # Gujarati: only the full header (name + title)
                key = f"{corpus}_{cfg}"
                settings = {"corpus_hash": file_hash(args.data_dir / CORPORA[corpus]), "passage_prefix": pprefix, "max_len": max_len}
                if cfg in TITLE_CONFIGS and corpus == "gu":
                    settings["header_hash"] = file_hash(args.data_dir / GU_PREFIX)  # (English settings unchanged, so earlier files stay valid)
                if (out / f"{key}_statutes.npy").exists() and info.get(key, {}).get("settings") == settings:
                    print(f"{key}: already done")
                    continue
                size = CONFIGS[cfg]
                if size is None:
                    budget, overlap = max_len - n_special - n_prefix, OVERLAP
                else:
                    budget, overlap = size, size // 4
                spans = chunk_spans(docs[corpus], tok, budget, overlap)
                text_of = {d["statute_id"]: d["text"] for d in docs[corpus]}
                head = headers(args.data_dir, corpus, cfg) if cfg in TITLE_CONFIGS else None
                passages = [pprefix + (head[s] + "\n" if head else "") + text_of[s][a:b] for s, a, b in spans]
                ln = lengths(passages)
                over = sum(n > max_len for n in ln)
                counts = {}
                for s, _, _ in spans:
                    counts[s] = counts.get(s, 0) + 1
                multi = sum(c > 1 for c in counts.values())
                print(f"{key}: {len(spans)} chunks, {multi} statutes in several chunks, longest {max(ln)} tokens, {over} over the limit")
                emb = model.encode(passages, batch_size=max(1, TOKENS_PER_BATCH // min(max_len, max(ln))),
                                   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
                np.save(out / f"{key}_statutes.npy", emb)
                with open(out / f"{key}_chunks.tsv", "w", encoding="utf-8") as f:
                    f.write("row\tstatute_id\tstart_char\tend_char\n")
                    for i, (s, a, b) in enumerate(spans):
                        f.write(f"{i}\t{s}\t{a}\t{b}\n")
                info[key] = {"settings": settings, "budget_tokens": budget, "overlap_tokens": overlap, "chunks": len(spans),
                             "multi_chunk_statutes": multi, "longest_tokens": max(ln), "over_limit": over}
                info.update({"gpu": torch.cuda.get_device_name(0),
                             "versions": {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__}})
                info_path.write_text(json.dumps(info, indent=1))  # saved now, so a disconnect keeps what is done
        print(f"{tag}: done in {time.time() - t_model:.0f} s -> {out}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
