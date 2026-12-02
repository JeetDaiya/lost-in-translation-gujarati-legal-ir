"""Plan 2 of "more training data" (docs/decisions.md, 2026-11-29): the Gujarati translation of the non-family train questions.

  --ids    write data/processed/nonfamily_train_ids.txt = the train ids that are not in family_train_ids.txt (input of the Colab translation)
  --merge  check the translation (data/processed/queries_train_nonfamily_gu.tsv, made on Colab with scripts/translate.py) and join it with the family
           translation into data/processed/queries_train_all_gu.tsv (file order of queries_train_masked.tsv); also writes a random sample of 20
           translations for the team to read (data/processed/nonfamily_gu_sample.tsv, seed 0)

Checks of --merge (the script stops on the first failure of 1 to 3; 4 to 6 are reported with the family translation as comparison):
  1 exactly the 4,081 ids, none twice, every id a train id   2 no empty text   3 no train text equal to a dev or test query text
  4 share of Latin letters in the Gujarati text (a high share = left untranslated)   5 stuck output (a run of 10 or more dots, or one word 5 times in a row)
  6 length ratio: Gujarati characters per English character
Cleanup while merging (decided 2026-11-29 after reading the samples; docs/decisions.md, plan 2): the translator sometimes loops on "?" until it hits its length limit (runs of exactly 200
question marks, 11 rows of the 6,465, one of them because the English source is itself mostly "?"). Every run of 4 or more "?" in a Gujarati text is collapsed to one "?" in the merged file;
the translation files themselves are not changed, and the rows changed are printed.
Standard library only. Usage: python scripts/train_gu_all.py --ids | --merge [--data-dir data/processed]
"""
import argparse
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUCK = re.compile(r"\.{10,}|(\S{2,}\s+)\1{4,}")
LATIN, GUJARATI = re.compile(r"[A-Za-z]"), re.compile(r"[઀-૿]")
QRUN = re.compile(r"\?{4,}")   # a run of 4 or more question marks


def read_tsv(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines and lines[0].startswith("query_id"):
        lines = lines[1:]
    out = {}
    for line in lines:
        qid, text = line.split("\t", 1)
        assert qid not in out, f"{path}: {qid} twice"
        out[qid] = text
    return out


def latin_share(t):
    a, g = len(LATIN.findall(t)), len(GUJARATI.findall(t))
    return a / (a + g) if a + g else 1.0


def describe(label, gu, en):
    shares = [latin_share(gu[i]) for i in gu]
    ratios = [len(gu[i]) / len(en[i]) for i in gu if en[i]]
    stuck = sum(bool(STUCK.search(gu[i])) for i in gu)
    print(f"  {label}: {len(gu)} texts | Latin-letter share median {statistics.median(shares):.3f}, over 0.5: {sum(s > 0.5 for s in shares)} | "
          f"stuck output: {stuck} | length ratio median {statistics.median(ratios):.2f} (10th to 90th percentile "
          f"{sorted(ratios)[len(ratios) // 10]:.2f} to {sorted(ratios)[9 * len(ratios) // 10]:.2f})")
    return shares, stuck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ids", action="store_true")
    g.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    d = args.data_dir
    en = read_tsv(d / "queries_train_masked.tsv")
    family = (d / "family_train_ids.txt").read_text(encoding="utf-8").split()
    nonfam = [i for i in en if i not in set(family)]
    assert len(en) == 6465 and len(family) == 2384 and len(nonfam) == 4081, (len(en), len(family), len(nonfam))

    if args.ids:
        (d / "nonfamily_train_ids.txt").write_text("\n".join(nonfam) + "\n", encoding="utf-8")
        print(f"{d / 'nonfamily_train_ids.txt'}: written, {len(nonfam)} ids (train ids not in family_train_ids.txt)")
        return

    gu_fam = read_tsv(d / "queries_train_family_gu.tsv")
    gu_non = read_tsv(d / "queries_train_nonfamily_gu.tsv")
    assert set(gu_fam) == set(family), "family Gujarati ids differ from family_train_ids.txt"
    assert set(gu_non) == set(nonfam), f"non-family translation: {len(set(nonfam) - set(gu_non))} ids missing, {len(set(gu_non) - set(nonfam))} unexpected"
    empty = [i for i, t in gu_non.items() if not t.strip()]
    assert not empty, f"empty translations: {empty[:5]}"
    texts = set(gu_non.values()) | set(gu_fam.values())
    for split in ("dev", "test"):
        other = set(read_tsv(d / f"queries_{split}_masked.tsv").values()) | set(read_tsv(d / f"queries_{split}_gu.tsv").values())
        assert not (texts & other), f"a train Gujarati text equals a {split} query text"
    print("checks 1 to 3 passed (4,081 ids, none empty, no text shared with dev or test)")
    print("checks 4 to 6 (reported):")
    describe("family (earlier translation)", gu_fam, en)
    shares, stuck = describe("non-family (new)       ", gu_non, en)
    worst = sorted(gu_non, key=lambda i: -latin_share(gu_non[i]))[:5]
    print("  most Latin-heavy new texts:", ", ".join(f"{i} ({latin_share(gu_non[i]):.2f})" for i in worst))

    merged = {i: (gu_fam.get(i) or gu_non[i]) for i in en}
    assert len(merged) == 6465
    changed = {i: (len(t), len(QRUN.sub("?", t))) for i, t in merged.items() if QRUN.search(t)}
    merged = {i: QRUN.sub("?", t) for i, t in merged.items()}
    print(f"  cleanup: runs of 4 or more '?' collapsed to one in {len(changed)} rows (characters before to after): "
          + ", ".join(f"{i} {a}->{b}" for i, (a, b) in changed.items()))
    with open(d / "queries_train_all_gu.tsv", "w", encoding="utf-8") as f:
        f.write("query_id\ttext\n")
        for i, t in merged.items():
            f.write(f"{i}\t{t}\n")
    sample = random.Random(0).sample(nonfam, 20)
    with open(d / "nonfamily_gu_sample.tsv", "w", encoding="utf-8") as f:
        f.write("query_id\tenglish\tgujarati\tusable (y/n)\n")
        for i in sample:
            f.write(f"{i}\t{en[i]}\t{gu_non[i]}\t\n")
    print(f"{d / 'queries_train_all_gu.tsv'}: written, {len(merged)} queries (2,384 family + 4,081 new)")
    print(f"{d / 'nonfamily_gu_sample.tsv'}: written, 20 random translations for the team to read and mark")


if __name__ == "__main__":
    sys.exit(main())
