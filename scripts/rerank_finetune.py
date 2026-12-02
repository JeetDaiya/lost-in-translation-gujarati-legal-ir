"""Fine-tune the re-ranker BAAI/bge-reranker-v2-m3 on the train questions (GPU; Kaggle). Plan: docs/decisions.md, 2026-11-29, "Fine-tuning the re-ranker".

A re-ranker reads a query and ONE statute together and returns one score. Zero-shot it hurt (docs/results.md, 2026-11-19); here it is trained on our pairs.
Four steps (sub-commands):

  mine    hard negatives: encode the 6,465 train questions and the 567 statutes with the UNTUNED gte (not D-EN-ALL: that model was trained on these
          questions, so its wrong answers for them would be too easy), keep for each question the first 30 statutes that are not relevant to it.
          Writes <out-dir>/negatives_train.json
  train   cross-encoder training. One group per question and epoch = one relevant statute (drawn at random) + 7 wrong ones (drawn at random from the 30
          mined); loss = softmax cross-entropy over the 8 scores (the relevant one must win). 8 groups per step, AdamW lr 2e-5, warmup 10% of 2 epochs in steps,
          then constant (so epoch 1 of a 2-epoch run is a 1-epoch run), fp16 autocast with fp32 weights, gradient checkpointing, query cut at 384 tokens in training.
          Saves <out-dir>/epoch_<k>/ (fp16) after every epoch and <out-dir>/train_info.json. --smoke: 10 steps, prints the speed and the projected time.
  score   score the first-stage candidates (cands_<set>.jsonl from scripts/rerank_ft_candidates.py) with a model folder; same pair format as the zero-shot study
          (scripts/rerank_bge.py): query, then "<Act>. <title>" and the first 512 tokens of the statute. Writes <out-dir>/scores_<set>.npz.
  choose  the epoch rule (decided before the run): the epoch with the higher mean dev nDCG@10 over R, A, B of the re-ranker alone over the top 50; a tie goes to the
          smaller epoch. Reads <scores-root>/e<k>/scores_dev_{R,A,B}.npz, prints "CHOSEN_EPOCH = k". No test score is read.

Needs torch, transformers (and sentence-transformers for `mine`), as on Kaggle. Usage examples are in notebooks/rerank_ft_kaggle.ipynb.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_pairs  # noqa: E402  (train ids, leakage checks)
from rerank_bge import MODEL, TEXT_CUT, pair_ids, read_jsonl, score_set  # noqa: E402
from text_norm import fix_spacing  # noqa: E402

GTE = "Alibaba-NLP/gte-multilingual-base"
N_NEG_POOL, N_NEG, GROUP = 30, 7, 8        # mined per question, drawn per group, pairs per group
TRAIN_QUERY_CAP = 384                      # tokens; training only (the scoring uses the zero-shot cap of 1,500)
REFERENCE_EPOCHS = 2                       # warmup = 10% of this many epochs of steps
GROUPS_PER_STEP = 8


def pool_negatives(qv, sv, qids, sids, gold, k=N_NEG_POOL):
    """qv (queries x dim), sv (statutes x dim): unit vectors. -> {query id: the first k statute ids, best first, none of them relevant to the query}"""
    scores = qv @ sv.T
    out = {}
    for i, q in enumerate(qids):
        g = set(gold[q])
        out[q] = [sids[j] for j in np.argsort(-scores[i], kind="stable") if sids[j] not in g][:k]
    return out


def mine(args):
    import torch
    from sentence_transformers import SentenceTransformer
    data = finetune_pairs.load(args.data_dir, "all")
    finetune_pairs.check(data, "all", "en")
    qids = list(data["train_en"])
    texts = [fix_spacing(data["train_en"][q]) for q in qids]
    statutes = read_jsonl(args.rerank_dir / "statutes_en.jsonl")
    sids = [d["statute_id"] for d in statutes]
    model = SentenceTransformer(GTE, trust_remote_code=True, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 1024
    qv = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    sv = model.encode([d["text"] for d in statutes], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    neg = pool_negatives(np.asarray(qv, dtype=np.float32), np.asarray(sv, dtype=np.float32), qids, sids, data["qrels_train"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "negatives_train.json").write_text(json.dumps(neg), encoding="utf-8")
    gold_rank = []   # how high the untuned gte ranks the first relevant statute (for the log)
    sc = np.asarray(qv, dtype=np.float32) @ np.asarray(sv, dtype=np.float32).T
    pos = {s: j for j, s in enumerate(sids)}
    for i, q in enumerate(qids):
        gold_rank.append(int((sc[i] > max(sc[i, pos[s]] for s in data["qrels_train"][q])).sum()) + 1)
    print(f"negatives_train.json: {len(neg)} questions x {N_NEG_POOL} negatives; untuned gte: median rank of the best relevant statute {int(np.median(gold_rank))}, "
          f"in the top 10 for {np.mean(np.array(gold_rank) <= 10):.0%} of the train questions")


def tokenise_docs(tok, rerank_dir):
    docs = {}
    for d in read_jsonl(rerank_dir / "statutes_en.jsonl"):
        h = tok(d["header"], add_special_tokens=False, verbose=False)["input_ids"]
        t = tok(d["text"][:20000], add_special_tokens=False, verbose=False)["input_ids"][:TEXT_CUT]
        docs[d["statute_id"]] = (h, t)
    return docs


def pad(tok, id_lists, torch, device):
    width = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), width), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, :len(x)] = torch.tensor(x)
        mask[i, :len(x)] = 1
    return ids.to(device), mask.to(device)


def train(args):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_constant_schedule_with_warmup
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    data = finetune_pairs.load(args.data_dir, "all")
    id_hash = finetune_pairs.check(data, "all", "en")
    qids = list(data["train_en"])
    gold = {q: sorted(set(data["qrels_train"][q])) for q in qids}
    neg = json.loads((args.out_dir / "negatives_train.json").read_text(encoding="utf-8"))
    assert set(neg) == set(qids) and all(len(v) >= N_NEG for v in neg.values())
    assert not any(set(neg[q]) & set(gold[q]) for q in qids), "a mined negative is relevant to its question"
    tok = AutoTokenizer.from_pretrained(args.model)
    docs = tokenise_docs(tok, args.rerank_dir)
    qtok = {q: tok(fix_spacing(data["train_en"][q]), add_special_tokens=False, verbose=False)["input_ids"][:TRAIN_QUERY_CAP] for q in qids}
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(dev).float()   # fp32 weights, fp16 only inside autocast
    model.gradient_checkpointing_enable()
    model.train()
    steps_per_epoch = math.ceil(len(qids) / GROUPS_PER_STEP)
    warmup = max(1, round(args.warmup * REFERENCE_EPOCHS * steps_per_epoch))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_constant_schedule_with_warmup(opt, warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"{len(qids)} train questions, {steps_per_epoch} steps per epoch of {GROUPS_PER_STEP} groups of {GROUP} pairs, warmup {warmup} steps, lr {args.lr}, "
          f"epochs {args.epochs}, device {dev}, transformers {transformers.__version__}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0, losses, epoch_losses, smoke_steps = time.time(), [], [], 10
    done = 0
    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed * 1000 + epoch)
        order = qids[:]
        rng.shuffle(order)
        run = []
        for step in range(steps_per_epoch):
            groups = order[step * GROUPS_PER_STEP:(step + 1) * GROUPS_PER_STEP]
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for m in range(0, len(groups), args.micro_groups):
                micro, pairs = groups[m:m + args.micro_groups], []
                for q in micro:
                    pos = rng.choice(gold[q])
                    for sid in [pos] + rng.sample(neg[q], N_NEG):
                        h, t = docs[sid]
                        pairs.append(pair_ids(tok, qtok[q], h, t)[0])
                ids, mask = pad(tok, pairs, torch, dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    logits = model(input_ids=ids, attention_mask=mask).logits.view(-1, GROUP).float()
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(micro), dtype=torch.long, device=dev), reduction="sum") / len(groups)
                scaler.scale(loss).backward()
                step_loss += float(loss)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run.append(step_loss)
            done += 1
            if done % 25 == 0 or args.smoke:
                el = time.time() - t0
                print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {np.mean(run[-25:]):.4f} | {el / done:.1f} s/step", flush=True)
            if args.smoke and done >= smoke_steps:
                el = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 1e9 if amp else 0.0
                total = el / done * steps_per_epoch * REFERENCE_EPOCHS / 3600
                print(f"SMOKE TEST PASSED: {done} steps, {el / done:.1f} s/step, peak GPU memory {peak:.1f} GB; "
                      f"projected training time for {REFERENCE_EPOCHS} epochs: {total:.1f} hours")
                return
        epoch_losses.append(float(np.mean(run)))
        folder = args.out_dir / f"epoch_{epoch}"
        sd = {k: v.detach().to(torch.float16) for k, v in model.state_dict().items()}
        model.save_pretrained(folder, state_dict=sd)
        tok.save_pretrained(folder)
        print(f"epoch {epoch} done: mean loss {epoch_losses[-1]:.4f}, saved {folder}", flush=True)
    info = {"model": args.model, "seed": args.seed, "epochs": args.epochs, "steps_per_epoch": steps_per_epoch, "groups_per_step": GROUPS_PER_STEP,
            "micro_groups": args.micro_groups, "group": GROUP, "negatives_pool": N_NEG_POOL, "lr": args.lr, "warmup_steps": warmup, "warmup_reference_epochs": REFERENCE_EPOCHS,
            "train_query_cap": TRAIN_QUERY_CAP, "text_cut": TEXT_CUT, "epoch_mean_loss": epoch_losses, "seconds": round(time.time() - t0),
            "train_ids": len(qids), "train_id_sha256": id_hash, "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if amp else 0.0,
            "transformers": transformers.__version__, "torch": torch.__version__}
    (args.out_dir / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("train_info.json written")


def score(args):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # cpu only for the local test with a tiny model
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    docs = {"en": tokenise_docs(tok, args.rerank_dir)}
    print(f"scoring with {args.model_dir} (fp16), transformers {transformers.__version__}", flush=True)

    @torch.no_grad()
    def score_fn(id_lists):
        ids, mask = pad(tok, id_lists, torch, dev)
        return model(input_ids=ids, attention_mask=mask).logits.view(-1).float().cpu().numpy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        out = args.out_dir / f"scores_{name}.npz"
        if out.exists():
            print(f"{name}: already done")
            continue
        cands = read_jsonl(args.rerank_dir / f"cands_{name}.jsonl")
        scores, st = score_set(tok, score_fn, docs, cands, name)
        np.savez(out, scores=scores, query_ids=np.array([r["query_id"] for r in cands]), candidates=np.array([r["candidates"] for r in cands]),
                 settings=json.dumps({"model": str(args.model_dir), "dtype": "float16", "transformers": transformers.__version__, **st}))
        print(f"{name}: {st}", flush=True)


def ndcg10(ranked, gold):
    """binary relevance, gain 1, discount 1/log2(rank + 1); ideal = min(10, number of relevant)"""
    dcg = sum(1.0 / math.log2(i + 2) for i, s in enumerate(ranked[:10]) if s in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(gold))))
    return dcg / ideal if ideal else 0.0


def dev_mean(folder, gold, sets=("dev_R", "dev_A", "dev_B")):
    per_set = {}
    for name in sets:
        z = np.load(folder / f"scores_{name}.npz")
        vals = []
        for q, cands, sc in zip(z["query_ids"], z["candidates"], z["scores"]):
            order = np.argsort(-sc, kind="stable")
            vals.append(ndcg10([str(cands[j]) for j in order], gold[str(q)]))
        assert len(vals) == len(gold) == 826, (name, len(vals))
        per_set[name] = float(np.mean(vals))
    return per_set, float(np.mean(list(per_set.values())))


def choose(args):
    gold = {}
    for line in open(args.data_dir / "qrels_dev.txt", encoding="utf-8"):
        q, _, s, rel = line.split()
        if int(rel) > 0:
            gold.setdefault(q, set()).add(s)
    best_k, best, table = None, -1.0, {}
    for k in args.epochs:
        per_set, m = dev_mean(args.scores_root / f"e{k}", gold)
        table[k] = {**per_set, "mean": m}
        print(f"epoch {k}: " + ", ".join(f"{n} {v:.4f}" for n, v in per_set.items()) + f", mean {m:.4f}")
        if m > best + 1e-12:
            best_k, best = k, m
    (args.scores_root / "chosen_epoch.json").write_text(json.dumps({"chosen": best_k, "dev": table}), encoding="utf-8")
    print(f"CHOSEN_EPOCH = {best_k}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mine", "train", "score", "choose"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", type=Path, help="data/processed (or the Kaggle Dataset folder): train queries, qrels, statute texts")
        p.add_argument("--rerank-dir", type=Path, help="folder with statutes_en.jsonl and cands_*.jsonl (data/processed/rerank_ft)")
        p.add_argument("--out-dir", type=Path)
        if name == "train":
            p.add_argument("--model", default=MODEL)
            p.add_argument("--epochs", type=int, default=2)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--lr", type=float, default=2e-5)
            p.add_argument("--warmup", type=float, default=0.1)
            p.add_argument("--micro-groups", type=int, default=1, help="groups per forward pass (8 pairs each); 8 groups are accumulated per optimizer step")
            p.add_argument("--smoke", action="store_true", help="10 steps, print speed and memory, save nothing")
        if name == "score":
            p.add_argument("--model-dir", type=Path, required=True)
            p.add_argument("--sets", nargs="+", required=True, help="e.g. dev_R dev_A dev_B test_R hand_A")
        if name == "choose":
            p.add_argument("--scores-root", type=Path, required=True, help="folder with e1/, e2/ ... each holding scores_dev_{R,A,B}.npz")
            p.add_argument("--epochs", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args()
    {"mine": mine, "train": train, "score": score, "choose": choose}[a.cmd](a)
