"""Translate queries (TSV) or statutes (JSONL) with IndicTrans2.

Examples
  # English -> Gujarati, family test queries only
  python translate.py --input queries_test_masked.tsv --output queries_test_gu.tsv \
      --model ai4bharat/indictrans2-en-indic-1B --src eng_Latn --tgt guj_Gujr \
      --ids family_test_ids.txt

  # Statutes (JSONL)
  python translate.py --input statute_texts.jsonl --output statute_texts_gu.jsonl \
      --model ai4bharat/indictrans2-en-indic-1B --src eng_Latn --tgt guj_Gujr \
      --id-field id --text-field contents

Re-running with the same --output resumes: items already in the output are skipped.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:
    from IndicTransToolkit import IndicProcessor

ID_RE = re.compile(r"^(train|dev|test)-\d+$")
MAX_WORDS_PER_PIECE = 100  # long run-on sentences are cut into pieces of this size

# Forum text often has no space after a full stop ("years.my"), which stops
# sentence splitting and leaves English words untranslated. Add the space,
# but leave abbreviations (b.tech, i.e., Rs.500) and domains (.com) alone.
GLUED = re.compile(r"([A-Za-z0-9]{2})([.?!,])(?!(?:com|in|org|net|co)\b)([A-Za-z])")


def fix_spacing(text):
    return GLUED.sub(r"\1\2 \3", text)

# Runs of dots ("....") in the input make the model emit hundreds of dots and
# drop the rest of the sentence, so collapse them to one full stop first.
DOTS = re.compile(r"\s*(?:\.\s*){2,}|…")

def fix_dots(text):
    return DOTS.sub(". ", text)

# A stuck output: a long run of dots, or the same word 5+ times in a row.
DEGENERATE = re.compile(r"\.{10,}|(\S{2,}\s+)\1{4,}")

def is_degenerate(text):
    return bool(DEGENERATE.search(text))

def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def make_splitter(src):
    """Return a function that splits text into translatable pieces."""
    if src == "eng_Latn":
        import nltk
        for res in ("punkt_tab", "punkt"):
            try:
                nltk.data.find(f"tokenizers/{res}")
            except LookupError:
                nltk.download(res, quiet=True)
        from nltk.tokenize import sent_tokenize
        split = sent_tokenize
    else:
        from indicnlp.tokenize import sentence_tokenize
        lang = {"guj_Gujr": "gu"}[src]
        split = lambda t: sentence_tokenize.sentence_split(t, lang=lang)

    def pieces(text):
        out = []
        for s in split(text):
            words = s.split()
            for i in range(0, len(words), MAX_WORDS_PER_PIECE):
                chunk = " ".join(words[i:i + MAX_WORDS_PER_PIECE])
                if chunk:
                    out.append(chunk)
        return out

    return pieces


def read_items(path, fmt, id_field, text_field):
    items, header = [], None
    if fmt == "tsv":
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines and not ID_RE.match(lines[0].split("\t", 1)[0]):
            header, lines = lines[0], lines[1:]
        for line in lines:
            qid, text = line.split("\t", 1)
            items.append({"id": qid, "text": text})
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                items.append({"id": str(rec[id_field]), "text": rec[text_field], "rec": rec})
    return items, header


def done_ids(path, fmt, id_field):
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ids.add(line.split("\t", 1)[0] if fmt == "tsv" else str(json.loads(line)[id_field]))
    return ids


def write_item(f, fmt, item, translation, text_field):
    translation = translation.replace("\t", " ").replace("\n", " ")
    if fmt == "tsv":
        f.write(f"{item['id']}\t{translation}\n")
    else:
        rec = dict(item["rec"])
        rec[text_field] = translation
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()


def translate_batch(sents, tok, model, ip, args, device, **gen_extra):
    batch = ip.preprocess_batch(sents, src_lang=args.src, tgt_lang=args.tgt)
    enc = tok(batch, truncation=True, padding="longest", return_tensors="pt",
              return_attention_mask=True).to(device)
    with torch.no_grad():
        out = model.generate(**enc, use_cache=not args.no_cache, min_length=0,
                             max_length=256, num_beams=args.beams, num_return_sequences=1,
                             **gen_extra)
    dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return ip.postprocess_batch(dec, lang=args.tgt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", required=True, help="eng_Latn or guj_Gujr")
    ap.add_argument("--tgt", required=True, help="eng_Latn or guj_Gujr")
    ap.add_argument("--ids", type=Path, help="file with one ID per line: translate only these")
    ap.add_argument("--limit", type=int, help="only the first N selected items (for testing)")
    ap.add_argument("--max-words", type=int, help="cut each text to its first N words first")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--text-field", default="contents")
    ap.add_argument("--batch-size", type=int, default=16, help="sentences per batch")
    ap.add_argument("--items-per-chunk", type=int, default=16, help="items saved together")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--no-cache", action="store_true", help="use if generate() errors on cache")
    args = ap.parse_args()

    fmt = "jsonl" if args.input.suffix == ".jsonl" else "tsv"
    items, header = read_items(args.input, fmt, args.id_field, args.text_field)
    if args.ids:
        wanted = set(args.ids.read_text().split())
        items = [it for it in items if it["id"] in wanted]
    if args.limit:
        items = items[:args.limit]
    done = done_ids(args.output, fmt, args.id_field)
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} selected, {len(items) - len(todo)} already done, "
          f"{len(todo)} to translate", file=sys.stderr)
    if not todo:
        return

    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=dtype).to(device).eval()
    ip = IndicProcessor(inference=True)
    pieces = make_splitter(args.src)

    new_file = not args.output.exists()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0, n_sents, n_items, n_retried = time.time(), 0, 0, 0
    with args.output.open("a", encoding="utf-8") as f:
        if new_file and header is not None and fmt == "tsv":
            f.write(header + "\n")
        for c in range(0, len(todo), args.items_per_chunk):
            chunk = todo[c:c + args.items_per_chunk]
            owners, sents = [], []
            for k, it in enumerate(chunk):
                text = it["text"]
                if args.src == "eng_Latn":
                    text = fix_spacing(fix_dots(text))
                if args.max_words:
                    text = " ".join(text.split()[:args.max_words])
                for s in (pieces(text) if text.strip() else []):
                    owners.append(k)
                    sents.append(s)
            # Longest first, so similar lengths share a batch (faster)
            order = sorted(range(len(sents)), key=lambda i: len(sents[i]), reverse=True)
            trans = [None] * len(sents)
            for b in range(0, len(order), args.batch_size):
                idx = order[b:b + args.batch_size]
                for i, o in zip(idx, translate_batch([sents[i] for i in idx], tok, model, ip, args, device)):
                    trans[i] = o
            # Retry stuck sentences once, forbidding any repeated 3-word sequence.
            # Only these sentences get the extra setting; the rest are unchanged.
            stuck = [i for i, t in enumerate(trans) if is_degenerate(t)]
            for b in range(0, len(stuck), args.batch_size):
                idx = stuck[b:b + args.batch_size]
                for i, o in zip(idx, translate_batch([sents[i] for i in idx], tok, model, ip,
                                                     args, device, no_repeat_ngram_size=3)):
                    trans[i] = o
            n_retried += len(stuck)
            per_item = [[] for _ in chunk]
            for k, t in zip(owners, trans):
                per_item[k].append(t)
            for it, parts in zip(chunk, per_item):
                write_item(f, fmt, it, " ".join(parts), args.text_field)

            n_sents += len(sents)
            n_items += len(chunk)
            el = time.time() - t0
            print(f"  {n_items}/{len(todo)} items | {n_sents} sentences | {el:.0f}s | "
                  f"{n_sents / el:.2f} sent/s", file=sys.stderr)

    print(f"Done: {n_items} items, {n_sents} sentences in {time.time() - t0:.0f}s "
          f"on {device} ({args.model}, beams={args.beams}); "
          f"{n_retried} stuck sentences retried", file=sys.stderr)


if __name__ == "__main__":
    main()