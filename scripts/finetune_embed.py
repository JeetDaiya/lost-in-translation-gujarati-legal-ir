"""Fine-tune Alibaba-NLP/gte-multilingual-base on the family train queries (Kaggle or Colab, needs a GPU).
Plan and fixed settings: docs/decisions.md, 2026-11-26. Pairs and checks: scripts/finetune_pairs.py.

One run = one variant + one seed:  D-EN (English queries), D-GU (Gujarati queries), D-MIX (both); statutes are always English.
Full fine-tuning with sentence-transformers: CachedMultipleNegativesRankingLoss, ordinary random batches of 64 (so a popular statute can
appear several times in one batch and then counts as a wrong answer for its own questions: a known weakness, see docs/decisions.md; the
library's NO_DUPLICATES sampler did NOT take effect in the first stage-A run, 2026-11-27, so it is not used), lr 2e-5, warmup = 10% of a
5-epoch run (REFERENCE_EPOCHS) in STEPS, whatever the number of epochs trained, then a CONSTANT learning rate (so the epoch-k model of a
longer run equals a k-epoch run), fp16, statutes cut at 512 tokens while training. No hard negatives. Test and dev queries are never used
(finetune_pairs.check stops the run otherwise).

After every epoch (or only the last, --save last) the model is saved as a complete sentence-transformers folder in fp16 with
max_seq_length 8192 (the length of the untuned gte runs), so scripts/encode_chunks.py --model-path can search it directly:
  <out-dir>/D-EN_s42/epoch_1 ... epoch_5, and <out-dir>/D-EN_s42/info.json (settings, package versions, pair counts, train-ID hash, loss log,
  real steps per epoch, seconds, peak GPU memory).

Usage (one process per GPU; --gpu is applied before torch is loaded):
  python scripts/finetune_embed.py --variant en --seed 42 --epochs 5 --out-dir /kaggle/working/ft --gpu 0 --data-dir <data/processed>
  python scripts/finetune_embed.py --smoke --variant en --out-dir /kaggle/working/ft_smoke     # 10 steps + save and reload check
A run whose last epoch folder and info.json exist is skipped.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finetune_pairs  # noqa: E402  (standard library only)

MODEL = "Alibaba-NLP/gte-multilingual-base"
REFERENCE_EPOCHS = 5     # the warmup is 10% of THIS many epochs of steps, also for runs of fewer epochs (same recipe for every epoch count)
TRAIN_MAX_LEN = 512      # statutes and queries are cut here while training
SEARCH_MAX_LEN = 8192    # what the untuned gte runs used; written into every saved model
NAMES = {"en": "D-EN", "gu": "D-GU", "mix": "D-MIX"}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=finetune_pairs.VARIANTS, required=True)
    ap.add_argument("--scope", choices=finetune_pairs.SCOPES, default="family",
                    help="family = the 2,384 family train queries; all = all 6,465 train queries (English only; the run is named D-EN-ALL_s<seed>)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data" / "processed", help="folder with the processed data files")
    ap.add_argument("--gpu", default="0", help="GPU index; set before torch loads, so two runs can use two GPUs")
    ap.add_argument("--save", choices=["all", "last"], default="all", help="save every epoch (seed 42, to choose the epoch on dev) or only the last")
    ap.add_argument("--mini-batch", type=int, default=16, help="CachedMultipleNegativesRankingLoss mini batch (memory only; the batch stays 64)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1, help="fraction of REFERENCE_EPOCHS epochs of steps (fixed number of steps)")
    ap.add_argument("--no-fp16", action="store_true", help="train in fp32 (if fp16 fails with gte's own model code)")
    ap.add_argument("--smoke", action="store_true", help="10 steps, then save, reload and compare; writes nothing else")
    return ap.parse_args()


def main():
    args = parse()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run_name = f"{NAMES[args.variant]}{'-ALL' if args.scope == 'all' else ''}_s{args.seed}" + ("_smoke" if args.smoke else "")
    run_dir = args.out_dir / run_name
    last = run_dir / f"epoch_{args.epochs}"
    if not args.smoke and (run_dir / "info.json").exists() and (last / "modules.json").exists():
        print(f"{run_name}: already done ({run_dir}), skipped")
        return

    # ---------------------------------------------------------------- data and checks (no torch yet)
    data = finetune_pairs.load(args.data_dir, args.scope)
    id_hash = finetune_pairs.check(data, args.scope, args.variant)
    pairs = finetune_pairs.build_pairs(data, args.variant)
    print(f"{run_name}: checks passed; {len({p[0] for p in pairs})} queries, {len(pairs)} pairs, "
          f"{len({p[3] for p in pairs})} distinct statutes, train-ID hash {id_hash[:16]}")

    import copy
    import torch
    import datasets
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    from transformers import TrainerCallback

    assert torch.cuda.is_available(), "no GPU"
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(0)}; torch {torch.__version__}, transformers {transformers.__version__}, "
          f"sentence-transformers {sentence_transformers.__version__}")

    def save_fp16(model, path):
        """Complete sentence-transformers folder in fp16, search length 8192; the training model is not touched."""
        m = copy.deepcopy(model)
        m.half()
        m.max_seq_length = SEARCH_MAX_LEN
        path.mkdir(parents=True, exist_ok=True)
        m.save(str(path))
        del m
        torch.cuda.empty_cache()

    class EpochSaver(TrainerCallback):
        def __init__(self):
            self.steps_at_epoch_end = []

        def on_epoch_end(self, args_, state, control, model=None, **kw):
            self.steps_at_epoch_end.append(state.global_step)
            k = len(self.steps_at_epoch_end)
            print(f"epoch {k} finished at step {state.global_step}", flush=True)
            if not args.smoke and (args.save == "all" or k == args.epochs):
                save_fp16(model, run_dir / f"epoch_{k}")

    model = SentenceTransformer(MODEL, trust_remote_code=True)
    # gte's own model code can load the weights in fp16, and fp16 mixed-precision training needs fp32 master weights
    # ("Attempting to unscale FP16 gradients", found by the Kaggle smoke test on 2026-11-26); autocast still computes in fp16
    model.float()
    print(f"weights dtype after loading: {next(model.parameters()).dtype}")
    model.max_seq_length = TRAIN_MAX_LEN
    train_ds = datasets.Dataset.from_dict({"anchor": [p[2] for p in pairs], "positive": [p[4] for p in pairs]})
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.mini_batch)
    steps_per_epoch = math.ceil(len(pairs) / args.batch_size)   # ordinary batches: every pair once per epoch
    warmup_steps = max(1, round(args.warmup * REFERENCE_EPOCHS * steps_per_epoch))
    print(f"expected {steps_per_epoch} steps per epoch; warmup {warmup_steps} steps ({args.warmup:.0%} of {REFERENCE_EPOCHS} epochs), "
          f"then constant learning rate")
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(run_dir / "_trainer"), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=warmup_steps, fp16=not args.no_fp16,
        seed=args.seed, data_seed=args.seed, save_strategy="no", logging_steps=10,
        report_to="none", max_steps=10 if args.smoke else -1, dataloader_num_workers=0)
    saver = EpochSaver()
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=train_ds, loss=loss, callbacks=[saver])

    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    steps = trainer.state.global_step
    print(f"trained {steps} steps in {seconds:.0f} s ({seconds / max(steps, 1):.2f} s/step), peak GPU memory {peak_gb:.1f} GB")
    if not args.smoke:
        trained = [b - a for a, b in zip([0] + saver.steps_at_epoch_end, saver.steps_at_epoch_end)]
        if trained != [steps_per_epoch] * args.epochs:
            print(f"WARNING: steps per epoch {trained} differ from the expected {steps_per_epoch}: the batches are not what this script assumes")

    if args.smoke:
        probe = ["divorce by mutual consent", "ભરણપોષણ માટે અરજી"]
        ref = model.encode(probe, normalize_embeddings=True, convert_to_numpy=True)
        save_fp16(model, run_dir / "smoke_model")
        back = SentenceTransformer(str(run_dir / "smoke_model"), trust_remote_code=True)
        out = back.encode(probe, normalize_embeddings=True, convert_to_numpy=True)
        cos = [float((a * b).sum()) for a, b in zip(ref, out)]
        print(f"reload check: max_seq_length {back.max_seq_length}, cosine to the in-memory model {cos[0]:.4f}, {cos[1]:.4f}")
        ok = all(c > 0.98 for c in cos) and back.max_seq_length == SEARCH_MAX_LEN
        print("SMOKE TEST " + ("PASSED" if ok else "FAILED: the reloaded model differs from the trained one"))
        seen = steps * args.batch_size   # pairs trained in the timed steps
        total = len(pairs)
        print(f"time per pair {seconds / seen:.3f} s (timed on {steps} steps = {seen} pairs, start-up included) -> about "
              f"{seconds / seen * total / 60:.0f} min per epoch, {seconds / seen * total * args.epochs / 60:.0f} min for {args.epochs} epochs")
        return

    if not (last / "modules.json").exists():  # the last epoch end did not trigger the callback: save what we have
        print("WARNING: the last epoch was not saved by the callback; saving the final model")
        save_fp16(model, last)
    info = {"run": run_name, "variant": args.variant, "scope": args.scope, "seed": args.seed, "model": MODEL, "epochs": args.epochs, "save": args.save,
            "settings": {"batch_size": args.batch_size, "lr": args.lr, "lr_schedule": "constant after warmup", "warmup_fraction": args.warmup,
                         "warmup_reference_epochs": REFERENCE_EPOCHS, "warmup_steps": warmup_steps, "fp16": not args.no_fp16, "mini_batch_size": args.mini_batch,
                         "train_max_seq_length": TRAIN_MAX_LEN, "saved_max_seq_length": SEARCH_MAX_LEN, "loss": "CachedMultipleNegativesRankingLoss",
                         "batch_sampler": "default random batches (the same statute can appear several times in a batch)", "hard_negatives": False, "trust_remote_code": True},
            "data": {"queries": len({p[0] for p in pairs}), "pairs": len(pairs), "distinct_statutes": len({p[3] for p in pairs}),
                     "train_id_sha256": id_hash},
            "steps_per_epoch_expected": steps_per_epoch, "steps_at_epoch_end": saver.steps_at_epoch_end,
            "steps_per_epoch_trained": [b - a for a, b in zip([0] + saver.steps_at_epoch_end, saver.steps_at_epoch_end)],
            "seconds": round(seconds, 1), "peak_gpu_memory_gb": round(peak_gb, 2), "gpu": torch.cuda.get_device_name(0),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "sentence_transformers": sentence_transformers.__version__, "datasets": datasets.__version__},
            "loss_log": [{"step": r["step"], "loss": r["loss"]} for r in trainer.state.log_history if "loss" in r]}
    (run_dir / "info.json").write_text(json.dumps(info, indent=1))
    shutil.rmtree(run_dir / "_trainer", ignore_errors=True)
    print(f"{run_dir}: written (epochs saved: {sorted(p.name for p in run_dir.glob('epoch_*'))})")


if __name__ == "__main__":
    main()
