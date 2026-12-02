"""Re-ranker study, step 2 (Colab, needs a GPU): score the first-stage candidates with BAAI/bge-reranker-v2-m3, zero-shot.

A re-ranker reads a query and one statute TOGETHER and returns one relevance score (the model's raw logit; higher = more relevant). Nothing is
trained or tuned. Plan: docs/decisions.md, 2026-11-19, "Re-ranker study".

Input (from scripts/rerank_candidates.py, copied to Drive): <data-dir>/cands_<split>_<strategy>.jsonl, statutes_en.jsonl, statutes_gu.jsonl.
Pair = [CLS] query [SEP][SEP] header + statute text [SEP]:
  - the query is never chunked; only a monster query is cut, at QUERY_CAP = 1,500 tokens;
  - header = "<Act>. <title>" (English) or the Gujarati prefix (kept whole), then the statute text cut at its first TEXT_CUT = 512 tokens;
  - the whole pair is at most PAIR_MAX = 2,048 tokens (the statute text is shortened first if a long query needs the room).
Sets: test_R, test_A, test_B, test_E (836 queries x 100 candidates) and dev_R, dev_A, dev_B (826 x 100). One output file per set,
<out-dir>/scores_<set>.npz, written when the set is finished; a finished set is skipped on re-run (Colab can disconnect).

Speed test first:  python rerank_bge.py --data-dir D --out-dir O --sets test_R test_E --max-queries 20
(writes scores_<set>_n20.npz, prints pairs per second and an estimate for the full run).

Needs: torch, transformers, sentencepiece (Colab has them).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-reranker-v2-m3"
QUERY_CAP, TEXT_CUT, PAIR_MAX = 1500, 512, 2048
BATCH_TOKENS = 16384  # padded tokens per batch (batch size x longest pair)
ALL_SETS = ["test_R", "test_A", "test_B", "test_E", "dev_R", "dev_A", "dev_B"]
CORPUS = {"R": "en", "A": "en", "B": "en", "E": "gu"}  # strategy -> statute language
SPECIAL = 4  # <s> </s></s> </s>


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def encode_docs(tok, data_dir):
    """corpus -> {statute id: (header ids, text ids cut at TEXT_CUT)}. The text is pre-cut by characters (cheap) before tokenising."""
    docs = {}
    for corpus in ("en", "gu"):
        docs[corpus] = {}
        for d in read_jsonl(data_dir / f"statutes_{corpus}.jsonl"):
            h = tok(d["header"], add_special_tokens=False, verbose=False)["input_ids"]
            t = tok(d["text"][:20000], add_special_tokens=False, verbose=False)["input_ids"][:TEXT_CUT]
            docs[corpus][d["statute_id"]] = (h, t)
    return docs


def pair_ids(tok, q, h, t):
    """q, h, t = token id lists. Returns the model input and whether the statute text had to be shortened for the pair cap."""
    room = PAIR_MAX - SPECIAL - len(q) - len(h)
    cut = len(t) > max(room, 0)
    t = t[:max(room, 0)]
    return [tok.cls_token_id] + q + [tok.sep_token_id] * 2 + h + t + [tok.sep_token_id], cut


def batches(lengths, budget):
    """Index lists of similar length; batch size x longest <= budget (but at least one pair)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    cur = []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


def score_set(tok, score_fn, docs, cands, name, budget=BATCH_TOKENS, log_every=50):
    """cands: list of candidate records. score_fn(list of id lists) -> list of floats. Returns (scores (n, depth), stats)."""
    corpus = docs[CORPUS[name.split("_")[1]]]
    n, depth = len(cands), len(cands[0]["candidates"])
    pairs, n_cut_q, n_cut_t = [], 0, 0
    for r in cands:
        q = tok(r["query"], add_special_tokens=False, verbose=False)["input_ids"]
        if len(q) > QUERY_CAP:
            n_cut_q += 1
            q = q[:QUERY_CAP]
        for sid in r["candidates"]:
            h, t = corpus[sid]
            ids, cut = pair_ids(tok, q, h, t)
            n_cut_t += cut
            pairs.append(ids)
    lengths = [len(p) for p in pairs]
    out = np.zeros(len(pairs), dtype=np.float32)
    t0, done = time.time(), 0
    for b, idx in enumerate(batches(lengths, budget)):
        out[idx] = score_fn([pairs[i] for i in idx])
        done += len(idx)
        if b % log_every == 0:
            rate = done / (time.time() - t0)
            print(f"  {name}: {done}/{len(pairs)} pairs, {rate:.0f} pairs/s, about {(len(pairs) - done) / rate / 60:.0f} min left", flush=True)
    secs = time.time() - t0
    stats = {"queries": n, "pairs": len(pairs), "queries_cut": n_cut_q, "pairs_text_shortened": int(n_cut_t),
             "median_pair_tokens": int(np.median(lengths)), "max_pair_tokens": int(max(lengths)), "seconds": round(secs, 1),
             "pairs_per_second": round(len(pairs) / secs, 1)}
    return out.reshape(n, depth), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    ap.add_argument("--max-queries", type=int, default=0, help="speed test: only the first N queries of each set (0 = all)")
    ap.add_argument("--batch-tokens", type=int, default=BATCH_TOKENS)
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        sys.exit("ERROR: no GPU found (in Colab: Runtime > Change runtime type > T4 GPU)")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import transformers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    print(f"model {MODEL} (fp16) on {torch.cuda.get_device_name(0)}; transformers {transformers.__version__}", flush=True)
    docs = encode_docs(tok, args.data_dir)

    @torch.no_grad()
    def score_fn(id_lists):
        width = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(id_lists), width), dtype=torch.long)
        for i, x in enumerate(id_lists):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits
        return logits.view(-1).float().cpu().numpy()

    estimate = []
    for name in args.sets:
        suffix = f"_n{args.max_queries}" if args.max_queries else ""
        out = args.out_dir / f"scores_{name}{suffix}.npz"
        if out.exists():
            print(f"{name}: already done ({out.name})")
            continue
        cands = read_jsonl(args.data_dir / f"cands_{name}.jsonl")
        if args.max_queries:
            cands = cands[:args.max_queries]
        scores, st = score_set(tok, score_fn, docs, cands, name, budget=args.batch_tokens)
        np.savez(out, scores=scores, query_ids=np.array([r["query_id"] for r in cands]),
                 candidates=np.array([r["candidates"] for r in cands]),
                 settings=json.dumps({"model": MODEL, "dtype": "float16", "query_cap": QUERY_CAP, "text_cut": TEXT_CUT, "pair_max": PAIR_MAX,
                                      "transformers": transformers.__version__, **st}))
        print(f"{name}: {st}", flush=True)
        estimate.append((name, st))
    if args.max_queries and estimate:
        full = {"test": 836, "dev": 826}
        total = sum(st["seconds"] / st["queries"] * full[n.split("_")[0]] for n, st in estimate) / 60
        print(f"\nSpeed test done. Rough time for these sets on all queries: about {total:.0f} minutes.")
    print("done")


if __name__ == "__main__":
    main()
