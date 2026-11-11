"""Correct the section number at the start of each Gujarati statute text.

IndicTrans2 sometimes changes the leading number (S261 IPC "306." -> "303 છે.",
S386 Succession Act "213." -> "212."). The number is the statute's identifier, so it is
copied from the English text. Only the digits are replaced (plus a stray " છે" right
after them); a translated letter stays as it is ("498A" -> "498એ", like the queries),
and the rest of the text is never touched. Running it again changes nothing.

Reads  data/processed/statute_texts.jsonl and statute_texts_gu.jsonl.
Writes data/processed/statute_texts_gu.jsonl (in place, same order and format).

Usage: python scripts/fix_statute_numbers.py
"""
import json
import re
from pathlib import Path

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"

EN_LEAD = re.compile(r"\s*(\d+)[A-Za-z]*\.")   # "306." or "498A."
GU_LEAD = re.compile(r"\s*(\d+)(?: છે)?")       # "303 છે" or "498"


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


en = {r["statute_id"]: r["text"] for r in read_jsonl(PROCESSED / "statute_texts.jsonl")}
gu_path = PROCESSED / "statute_texts_gu.jsonl"
gu = read_jsonl(gu_path)

fixed, no_number = [], []
for rec in gu:
    e = EN_LEAD.match(en[rec["statute_id"]])
    if not e:
        continue                                    # English text has no leading number
    g = GU_LEAD.match(rec["text"])
    if not g:
        no_number.append(rec["statute_id"])
        continue
    if g.group(1) != e.group(1):
        old = rec["text"][:g.end()]
        rec["text"] = e.group(1) + rec["text"][g.end():]
        fixed.append(f"{rec['statute_id']}: {old.strip()!r} -> {e.group(1)!r}")

gu_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gu), encoding="utf-8")

print(f"{len(gu)} Gujarati statutes checked, {len(fixed)} leading numbers fixed:")
for f in fixed:
    print("  " + f)
if no_number:
    print(f"No leading number in the Gujarati text (not changed): {', '.join(no_number)}")
print(f"Wrote {gu_path.relative_to(PROCESSED.parent.parent)}")
