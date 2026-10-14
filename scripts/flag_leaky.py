"""Flag test queries that mention one of their own gold section numbers ("leaky" queries).

A keyword method gets a free hit on these, because the answer's number is in the query.
Detected mentions (case-insensitive):
  section    "section/sec/s./u/s" + number or list:  "u/s 498A/406", "sections 420,467"
  act_num    Act abbreviation + number:              "IPC 498A", "CrPC 125", "HMA 13B"
  num_act    number + Act abbreviation:              "125 CrPC", "498a IPC"
  bare       bare number with one letter:            "498A", "13B"
A mention counts only if the number (with its letter) equals a gold section of that query.
The Act is not checked, so "IPC 125" counts for gold CrPC 125.

Reads data/processed/{queries_test.tsv, qrels_test.txt, statutes.tsv}.
Writes data/processed/leaky_test_ids.txt (one query ID per line).

Usage: python scripts/flag_leaky.py   (after build_ids.py)
"""
import re
from collections import Counter, defaultdict
from pathlib import Path

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"

NUM = r"\d+[A-Za-z]?"                                       # 125, 498A
LIST = rf"({NUM}(?:\s*(?:,|/|&|and|or)\s*{NUM})*)"          # 498A/406, 420, 467 and 468
ACTS = (r"i\.?\s?p\.?\s?c|cr\.?\s?p\.?\s?c|c\.?\s?p\.?\s?c|hma|hsa|hama|sma|pwdva"
        r"|d\.?\s?v\.?\s?act|n\.?\s?i\.?\s?act|tpa")
PATTERNS = {
    "section": re.compile(rf"\b(?:sections?|secs?|s\.|u/s)[\s.:\-]*{LIST}\b", re.I),
    "act_num": re.compile(rf"\b(?:{ACTS})\.?[\s\-:]*(?:sec(?:tion)?s?\.?\s*)?{LIST}\b", re.I),
    "num_act": re.compile(rf"\b({NUM})\s*(?:of\s+(?:the\s+)?)?(?:{ACTS})\b", re.I),
    "bare": re.compile(r"\b(\d+[A-Za-z])\b"),
}


def gold_mentions(text, gold):
    """(pattern, number, snippet) for every mention of a gold section number in text."""
    found = []
    for name, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            for number in re.findall(NUM, m.group(1)):
                if number.upper() in gold:
                    snippet = text[max(0, m.start() - 50):m.end() + 30]
                    found.append((name, number, snippet))
    return found


section_of = {}  # statute_id -> section, e.g. S153 -> "13"
with open(PROCESSED / "statutes.tsv", encoding="utf-8") as f:
    next(f)
    for line in f:
        statute_id, _, _, section, _ = line.rstrip("\n").split("\t")
        section_of[statute_id] = section.upper()

gold = defaultdict(set)  # query_id -> gold section numbers
with open(PROCESSED / "qrels_test.txt", encoding="utf-8") as f:
    for line in f:
        query_id, _, statute_id, _ = line.split()
        gold[query_id].add(section_of[statute_id])

with open(PROCESSED / "queries_test.tsv", encoding="utf-8") as f:
    next(f)
    queries = [line.rstrip("\n").split("\t", 1) for line in f]

leaky = {}  # query_id -> mentions
for query_id, text in queries:
    mentions = gold_mentions(text, gold[query_id])
    if mentions:
        leaky[query_id] = mentions

(PROCESSED / "leaky_test_ids.txt").write_text("".join(q + "\n" for q in leaky), encoding="utf-8")
print(f"leaky_test_ids.txt: {len(leaky)} of {len(queries)} test queries "
      f"({100 * len(leaky) / len(queries):.1f}%) mention a gold section number")
by_pattern = Counter(name for mentions in leaky.values() for name in {m[0] for m in mentions})
print("  queries found by each pattern (a query can match several):", dict(by_pattern))

# Examples to check by hand: the first leaky query found by each pattern, then the next one.
examples = []  # (query_id, mention)
for name in PATTERNS:
    examples.append(next((q, m) for q, ms in leaky.items() for m in ms
                         if m[0] == name and q not in {e[0] for e in examples}))
examples.append(next((q, ms[0]) for q, ms in leaky.items() if q not in {e[0] for e in examples}))
print("\nExamples (pattern, number, gold sections, text around the match):")
for query_id, (name, number, snippet) in examples:
    print(f"  {query_id}  [{name}] {number}  gold={sorted(gold[query_id])}\n      ...{snippet}...")
