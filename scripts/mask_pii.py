"""Mask personal details (emails, phone numbers, names) in query TSV files.

Usage:
  python scripts/mask_pii.py data/processed/queries_test.tsv [more ...] \
      --review-dir ~/it550_masking_review [--no-spacy]

For each X.tsv, writes X_masked.tsv next to it.
Review files contain the ORIGINAL personal details: keep them outside the
repo and delete them after checking.
"""
import argparse
import re
from collections import Counter
from pathlib import Path
EMAIL = re.compile(r"\S+@\w+(?:\.\w+)*")          # also catches "name@gmail"
HANDLE = re.compile(r"(?<![\w@])@[A-Za-z_]\w{2,}")  # @username; "@ Rs 500" is left alone
# Indian mobiles: 9876543210, 98765 43210, +91 9876543210, +919876543210, 09876543210
PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
# Other countries: anything starting with + and a country code
INTL = re.compile(r"(?<!\w)\+\d{1,3}[\s-]?\d[\d\s-]{6,13}\d")
# A number right after "call / contact / phone / mobile / whatsapp"
CONTACT = re.compile(
    r"(?i)\b(call|contact|phone|mobile|mob|whatsapp)\b([^0-9\n]{0,15})(\d[\d\s-]{6,13}\d)")
TITLED = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Smt|Shri|Sri)\b\.?\s+[A-Z][\w.]*(?:\s+[A-Z][\w.]*){0,2}")
NAME_STOP = {
    "not", "in", "on", "also", "mentioned", "written", "shown", "there", "the", "a",
    "an", "being", "been", "registered", "recorded", "included", "removed", "added",
    "present", "as", "and", "still", "only", "listed", "is", "was", "under", "with",
    "of", "to", "for", "my", "his", "her", "their", "from", "at", "by", "nowhere",
}
NAME_STOP |= {
    "i", "iam", "im", "am", "but", "born", "have", "has", "had", "read", "who",
    "which", "that", "he", "she", "we", "they", "it", "this", "so", "aged", "age",
    "son", "daughter", "wife", "husband", "residing", "resident", "living",
    "working", "sir", "madam", "here", "please", "kindly", "hi", "hello", "dear",
    "ji", "or", "if", "when", "where", "because", "since", "till", "until", "now",
    "then", "after", "before", "about", "against", "my", "our", "your",
}
NAME_TOKEN = r"(?:(?:[A-Za-z]\.){1,3}|[A-Za-z]+)"
MYNAME = re.compile(r"\b((?i:my name is)\s+)(" + NAME_TOKEN + r"(?:\s+" + NAME_TOKEN + r"){0,2})")

ID_RE = re.compile(r"^(train|dev|test)-\d+$")

def mask_myname(text, found):
    def repl(m):
        words = m.group(2).split()
        keep = []
        for w in words:
            lw = w.lower().rstrip(".")
            if not (len(w.rstrip(".")) == 1 and w[0].isupper()) and (
                lw in NAME_STOP or (w[:1].islower() and lw.endswith(("ed", "ing", "ly")))):
                break
            keep.append(w)
        if not keep:                   # e.g. "my name is not ..." -> unchanged
            return m.group(0)
        found.append(("NAME", " ".join(keep)))
        rest = " ".join(words[len(keep):])
        return m.group(1) + "[NAME]" + (" " + rest if rest else "")
    return MYNAME.sub(repl, text)
# Words spaCy sometimes wrongly tags as names in legal text. If any word in a
# detected "name" is here, it is left alone. Add to this after reviewing.
NOT_NAMES = {
    "act", "section", "sec", "court", "code", "ipc", "crpc", "hindu", "muslim",
    "christian", "allah", "god", "sir", "madam", "lawyer", "advocate", "judge",
    "police", "high", "supreme", "family", "marriage", "dowry", "india",
}


def regex_mask(text, found):
    for kind, pattern, placeholder in (
        ("EMAIL", EMAIL, "[EMAIL]"),
        ("PHONE", PHONE, "[PHONE]"),
        ("PHONE", INTL, "[PHONE]"),
        ("NAME", HANDLE, "[NAME]"),
        ("NAME", TITLED, "[NAME]"),
    ):
        found.extend((kind, m.group(0)) for m in pattern.finditer(text))
        text = pattern.sub(placeholder, text)

    found.extend(("PHONE", m.group(3)) for m in CONTACT.finditer(text))
    text = CONTACT.sub(lambda m: m.group(1) + m.group(2) + "[PHONE]", text)

    return mask_myname(text, found)


def spacy_mask(texts, found_lists, nlp):
    out = []
    for text, doc, found in zip(texts, nlp.pipe(texts, batch_size=64), found_lists):
        spans = [
            e for e in doc.ents
            if e.label_ == "PERSON"
            and "[" not in e.text and "]" not in e.text
            and not any(w.lower().strip(".,") in NOT_NAMES for w in e.text.split())
        ]
        for e in reversed(spans):  # replace from the end so positions stay valid
            found.append(("NAME_spacy", e.text))
            text = text[:e.start_char] + "[NAME]" + text[e.end_char:]
        out.append(text)
    return out


def process(path, review_dir, nlp):
    lines = path.read_text(encoding="utf-8").splitlines()
    header = None
    if lines and not ID_RE.match(lines[0].split("\t", 1)[0]):
        header, lines = lines[0], lines[1:]

    ids, texts = [], []
    for n, line in enumerate(lines, 1):
        parts = line.split("\t", 1)
        if len(parts) != 2:
            raise SystemExit(f"{path}: line {n} does not have 2 tab-separated columns")
        ids.append(parts[0])
        texts.append(parts[1])

    found_lists = [[] for _ in texts]
    masked = [regex_mask(t, f) for t, f in zip(texts, found_lists)]
    if nlp is not None:
        masked = spacy_mask(masked, found_lists, nlp)

    out_path = path.with_name(path.stem + "_masked.tsv")
    with out_path.open("w", encoding="utf-8", newline="") as f:
        if header is not None:
            f.write(header + "\n")
        for qid, text in zip(ids, masked):
            f.write(f"{qid}\t{text}\n")

    review_path = review_dir / f"{path.stem}_review.tsv"
    counts = Counter()
    with review_path.open("w", encoding="utf-8", newline="") as f:
        for qid, found in zip(ids, found_lists):
            for kind, span in found:
                counts[kind] += 1
                f.write(f"{qid}\t{kind}\t{span}\n")

    changed = sum(1 for a, b in zip(texts, masked) if a != b)
    print(f"{path.name}: {len(texts)} queries, {changed} changed -> {out_path.name}")
    for kind, c in sorted(counts.items()):
        print(f"    {kind:11s} {c}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--review-dir", type=Path, required=True,
                    help="Folder OUTSIDE the repo for review files")
    ap.add_argument("--no-spacy", action="store_true",
                    help="Regex only, skip spaCy name detection")
    args = ap.parse_args()

    review_dir = args.review_dir.expanduser()
    review_dir.mkdir(parents=True, exist_ok=True)

    nlp = None
    if not args.no_spacy:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])

    for path in args.inputs:
        process(path, review_dir, nlp)


if __name__ == "__main__":
    main()