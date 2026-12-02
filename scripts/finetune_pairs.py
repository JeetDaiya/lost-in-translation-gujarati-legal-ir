"""Training pairs for the embedding fine-tuning (docs/decisions.md, 2026-11-26) and the checks that must pass before any training.

A pair = (question, text of one statute the question cites). Three variants, all on the SAME family train query IDs:
  en   English masked queries + the spacing fix (as strategy R)
  gu   Gujarati machine-translated queries (as strategy B)
  mix  both: every pair once in English and once in Gujarati
Statutes are always the English texts (data/processed/statute_texts.jsonl), no prefix, like the untuned gte runs.
Scope (docs/decisions.md, 2026-11-28): "family" (default) = the 2,384 family train queries, the only ones with Gujarati versions; "all" = all 6,465
train queries, English only (variant en); the Gujarati variants need a translation of the other train queries (queries_train_all_gu.tsv, not made yet).

Checks (the script exits with an error on the first failure): the family train IDs and the Gujarati train IDs are the same set;
no train ID appears in the dev or test ID lists, qrels or query files; no train query text equals a dev or test query text;
every cited statute has a text. Prints counts, the 10 most frequent statutes and a hash of the train-ID list.

Needs only the standard library (no torch), so it runs locally and on Kaggle. Imported by scripts/finetune_embed.py.
Usage: python scripts/finetune_pairs.py [--data-dir data/processed]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_norm import fix_spacing  # noqa: E402

VARIANTS = ("en", "gu", "mix")
SCOPES = ("family", "all")


def read_queries(path):
    with open(path, encoding="utf-8") as f:
        next(f)  # header
        return dict(line.rstrip("\n").split("\t", 1) for line in f)


def read_ids(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]


def read_qrels(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        q, _, s, rel = line.split()
        if int(rel) > 0:
            out.setdefault(q, []).append(s)
    return out


def load(data_dir, scope="family"):
    """Everything the pairs and the checks need, all from `data_dir` (data/processed). scope: "family" or "all" (all train queries)."""
    assert scope in SCOPES, scope
    d = Path(data_dir)
    statutes = {}
    for line in open(d / "statute_texts.jsonl", encoding="utf-8"):
        r = json.loads(line)
        statutes[r["statute_id"]] = r["text"]
    train_en = read_queries(d / "queries_train_masked.tsv")
    gu_all = d / "queries_train_all_gu.tsv"   # only exists after the translation of plan 2
    return {
        "statutes": statutes,
        "family_train": read_ids(d / "family_train_ids.txt") if scope == "family" else list(train_en),   # file order
        "train_en": train_en,
        "train_gu": read_queries(d / ("queries_train_family_gu.tsv" if scope == "family" or not gu_all.exists() else "queries_train_all_gu.tsv")),
        "qrels_train": read_qrels(d / "qrels_train.txt"),
        "other_ids": {  # every id of dev and test, from three kinds of files
            "dev": set(read_ids(d / "family_dev_ids.txt")) | set(read_qrels(d / "qrels_dev.txt")) | set(read_queries(d / "queries_dev_masked.tsv")),
            "test": set(read_ids(d / "family_test_ids.txt")) | set(read_qrels(d / "qrels_test.txt")) | set(read_queries(d / "queries_test_masked.tsv")),
        },
        "other_texts": {  # query texts of dev and test (English masked, Gujarati machine-translated)
            "dev": set(read_queries(d / "queries_dev_masked.tsv").values()) | set(read_queries(d / "queries_dev_gu.tsv").values()),
            "test": set(read_queries(d / "queries_test_masked.tsv").values()) | set(read_queries(d / "queries_test_gu.tsv").values()),
        },
    }


def check(data, scope="family", variant=None):
    """Raise AssertionError on the first failed check; return the SHA-256 of the sorted train-ID list.
    scope "family": the Gujarati train ids must be exactly the family train ids. scope "all": every id needs an English query, and a Gujarati one
    only for the variants that use Gujarati (gu, mix)."""
    ids = data["family_train"]
    assert len(ids) == len(set(ids)), "duplicate ids in the train-ID list"
    if scope == "family":
        assert set(ids) == set(data["train_gu"]), "Gujarati train ids differ from family_train_ids.txt"
    elif variant in ("gu", "mix"):
        assert set(ids) <= set(data["train_gu"]), "scope all with Gujarati needs queries_train_all_gu.tsv (the translation of plan 2) for every train id"
    assert set(ids) <= set(data["train_en"]), "some train ids have no English query"
    assert set(ids) <= set(data["qrels_train"]), "some family train ids have no qrels"
    assert all(i.startswith("train-") for i in ids), "an id does not start with 'train-'"
    for split, other in data["other_ids"].items():
        assert not (set(ids) & other), f"train ids found in the {split} id lists"
    train_texts = {t for i in ids for t in (data["train_en"][i], data["train_gu"].get(i)) if t}
    train_texts |= {fix_spacing(data["train_en"][i]) for i in ids}   # the English text as it is used in training
    for split, texts in data["other_texts"].items():
        assert not (train_texts & texts), f"a train query text equals a {split} query text"
    cited = {s for i in ids for s in data["qrels_train"][i]}
    assert cited <= set(data["statutes"]), f"cited statutes without a text: {sorted(cited - set(data['statutes']))[:5]}"
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def build_pairs(data, variant):
    """[(query_id, language, question, statute_id, statute_text)], in train-ID order, statutes sorted."""
    assert variant in VARIANTS
    langs = {"en": ["en"], "gu": ["gu"], "mix": ["en", "gu"]}[variant]
    pairs = []
    for i in data["family_train"]:
        for lang in langs:
            q = fix_spacing(data["train_en"][i]) if lang == "en" else data["train_gu"][i]
            for s in sorted(set(data["qrels_train"][i])):
                pairs.append((i, lang, q, s, data["statutes"][s]))
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "processed")
    ap.add_argument("--scope", choices=SCOPES, default="family")
    args = ap.parse_args()
    data = load(args.data_dir, args.scope)
    has_gu = args.scope == "family" or set(data["family_train"]) <= set(data["train_gu"])   # scope all: only after the translation of plan 2
    digest = check(data, args.scope, "en" if not has_gu or args.scope == "family" else "mix")
    print(f"all checks passed (scope {args.scope}{', with Gujarati' if has_gu and args.scope == 'all' else ''}). train-ID list: {len(data['family_train'])} ids, sha256 {digest[:16]}...")
    for v in VARIANTS:
        if not has_gu and v != "en":
            print(f"  {v:3s}: not available for scope all (needs queries_train_all_gu.tsv)")
            continue
        p = build_pairs(data, v)
        print(f"  {v:3s}: {len(p):6d} pairs, {len({x[0] for x in p})} queries, {len({x[3] for x in p})} distinct statutes")
    freq = Counter(s for _, _, _, s, _ in build_pairs(data, "en"))
    print("10 most frequent statutes (pairs per version):", ", ".join(f"{s} {n}" for s, n in freq.most_common(10)))
