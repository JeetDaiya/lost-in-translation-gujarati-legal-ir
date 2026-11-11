"""Prepare ILSIC-Lay for TREC-style evaluation.

Writes to data/processed/:
  statutes.tsv, statute_texts.jsonl         statute IDs (S + line number in section_title.txt)
  queries_{split}.tsv, qrels_{split}.txt    query IDs (test-0001, ...) and relevance judgments
  family_{split}_ids.txt                    queries with >=1 family-law label (train, dev, test)
and a sanity-check run runs/overlap_dummy_test.txt, evaluated with ir_measures.

Usage: python scripts/build_ids.py
"""
import json
import os
import re
import sys
from pathlib import Path

import ir_measures
from ir_measures import AP, R, nDCG

from common import DATA, SPLITS, is_family, load_json, load_split, parse_label

EXPECTED_QUERIES = {"train": 6465, "dev": 826, "test": 836}
EXPECTED_STATUTES = 567
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RUNS = ROOT / "runs"


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def one_line(text):
    """Replace tabs and line breaks with spaces so the text fits in one TSV cell."""
    return " ".join(text.replace("\t", " ").splitlines()).strip()


def clean(text):
    """Fix invisible \\x80-\\x9f control characters (Windows-1252 leftovers):
    \\x97 -> em dash, \\x96 -> en dash, any other one is removed."""
    return re.sub(r"[\x80-\x9f]", "", text.replace("\x97", "—").replace("\x96", "–"))


def space_heading(text, section):
    """Add a space after the leading section number: "498A.Husband" -> "498A. Husband".
    Without it, Lucene keeps "498a.husband" as one token. Only the start of the text changes."""
    return re.sub(rf"^(\s*\[?\s*{re.escape(section)}\.)(?=\S)", r"\1 ", text, count=1)


def id_number(statute_id):
    return int(statute_id[1:])


# ---------------------------------------------------------------- 1. Statute IDs
texts = load_json("section-formal-texts.json")

name_to_id = {}  # full_name -> statute_id
titles = {}      # statute_id -> title
with open(os.path.join(DATA, "section_title.txt"), encoding="utf-8") as f:
    title_lines = f.read().splitlines()
for line in title_lines:
    number, rest = line.split(". ", 1)
    # Line is "<full_name> - <title>"; full_name is a key of section-formal-texts.json.
    matches = [k for k in texts if rest == k or rest.startswith(k + " - ")]
    if len(matches) != 1:
        fail(f"line {number} matches {len(matches)} statute names: {line!r}")
    name = matches[0]
    if name in name_to_id:
        # Partnership Act s.42 and Registration Act s.17 appear twice; keep the lower line number.
        print(f"  duplicate: line {number} repeats {name_to_id[name]} ({name}); line {number} gets no ID")
        continue
    statute_id = f"S{number}"
    name_to_id[name] = statute_id
    titles[statute_id] = rest[len(name):].removeprefix(" - ").strip()

if len(name_to_id) != EXPECTED_STATUTES or set(name_to_id) != set(texts):
    fail(f"{len(name_to_id)} statute IDs, expected {EXPECTED_STATUTES} matching section-formal-texts.json keys")

statutes = sorted(name_to_id.items(), key=lambda item: id_number(item[1]))
# Cleaned copies; the full names (dict keys) are left exactly as the labels spell them.
clean_titles = {sid: clean(t) for sid, t in titles.items()}
clean_texts = {name: clean(t) for name, t in texts.items()}
final_texts = {name: space_heading(t, parse_label(name)[0]) for name, t in clean_texts.items()}
with open(PROCESSED / "statutes.tsv", "w", encoding="utf-8") as f:
    f.write("statute_id\tfull_name\tact\tsection\ttitle\n")
    for name, statute_id in statutes:
        section, act = parse_label(name)
        f.write("\t".join([statute_id, name, act, section, one_line(clean_titles[statute_id])]) + "\n")

with open(PROCESSED / "statute_texts.jsonl", "w", encoding="utf-8") as f:
    for name, statute_id in statutes:
        f.write(json.dumps({"statute_id": statute_id, "text": final_texts[name]}, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------- 2-4. Queries, qrels, family subset
queries = {}  # split -> list of (query_id, text, [statute_id, ...])
n_clean_queries = 0
for split in SPLITS:
    records = load_split("Layman", split)
    if len(records) != EXPECTED_QUERIES[split]:
        fail(f"{split}: {len(records)} queries, expected {EXPECTED_QUERIES[split]}")
    unknown = {label for r in records for label in r["answer"] if label not in name_to_id}
    if unknown:
        fail(f"{split}: {len(unknown)} labels have no statute ID, e.g. {sorted(unknown)[:3]}")

    rows, n_dup = [], 0
    for i, r in enumerate(records, start=1):
        ids = sorted({name_to_id[label] for label in r["answer"]}, key=id_number)
        n_dup += len(ids) < len(r["answer"])
        text = clean(r["instruction"])
        n_clean_queries += text != r["instruction"]
        rows.append((f"{split}-{i:04d}", one_line(text), ids, r["answer"]))
    queries[split] = rows

    with open(PROCESSED / f"queries_{split}.tsv", "w", encoding="utf-8") as f:
        f.write("query_id\ttext\n")
        for query_id, text, _, _ in rows:
            f.write(f"{query_id}\t{text}\n")
    with open(PROCESSED / f"qrels_{split}.txt", "w", encoding="utf-8") as f:
        for query_id, _, ids, _ in rows:
            for statute_id in ids:
                f.write(f"{query_id} 0 {statute_id} 1\n")
    n_qrels = sum(len(ids) for _, _, ids, _ in rows)
    print(f"{split:5s}: {len(rows)} queries, {n_qrels} qrels lines ({n_dup} queries had duplicate labels removed)")

family = {}
for split in SPLITS:
    family[split] = [query_id for query_id, _, _, labels in queries[split] if any(is_family(label) for label in labels)]
    (PROCESSED / f"family_{split}_ids.txt").write_text("".join(q + "\n" for q in family[split]), encoding="utf-8")
family_ids = family["test"]

print(f"statutes.tsv: {len(statutes)} statutes; statute_texts.jsonl: {len(statutes)} texts")
print(f"family_{{train,dev,test}}_ids.txt: {len(family['train'])} / {len(family['dev'])} / {len(family_ids)} "
      f"queries (expected 2384 / 278 / 323)")
n_titles = sum(clean_titles[sid] != titles[sid] for sid in titles)
n_texts = sum(clean_texts[name] != texts[name] for name in texts)
print(f"cleaned \\x80-\\x9f characters in: {n_titles} titles, {n_texts} statute texts, {n_clean_queries} queries")
s153 = next(name for name, sid in name_to_id.items() if sid == "S153")
print(f"  S153 title before: {titles['S153']!r}\n  S153 title after:  {clean_titles['S153']!r}")
print(f"  S153 text before:  {texts[s153][:30]!r}\n  S153 text after:   {clean_texts[s153][:30]!r}")
spaced = [(sid, name) for name, sid in statutes if final_texts[name] != clean_texts[name]]
print(f"space added after the leading section number in {len(spaced)} of {len(statutes)} statute texts")
for sid, name in [x for x in spaced if x[0] in {"S153", "S156", "S258", "S315", "S332"}]:
    print(f"  {sid:5s} before: {clean_texts[name][:25]!r}\n        after:  {final_texts[name][:25]!r}")

# ---------------------------------------------------------------- 5. Dummy run + evaluation
# Sanity check only: score = number of distinct words shared by query and statute text.
# This is NOT a baseline; it only proves the qrels and run files load and evaluate.
def words(text):
    return set(re.findall(r"\w+", text.lower()))

statute_words = [(statute_id, words(final_texts[name])) for name, statute_id in statutes]
run_name = "overlap_dummy"
run_path = RUNS / f"{run_name}_test.txt"
RUNS.mkdir(exist_ok=True)
with open(run_path, "w", encoding="utf-8") as f:
    for query_id, text, _, _ in queries["test"]:
        q = words(text)
        scored = sorted(((len(q & sw), sid) for sid, sw in statute_words), key=lambda x: (-x[0], id_number(x[1])))
        for rank, (score, statute_id) in enumerate(scored[:100], start=1):
            f.write(f"{query_id} Q0 {statute_id} {rank} {score} {run_name}\n")
print(f"{run_path.relative_to(ROOT)}: top 100 statutes for {len(queries['test'])} test queries")

measures = [nDCG @ 10, R @ 10, AP]
qrels = list(ir_measures.read_trec_qrels(str(PROCESSED / "qrels_test.txt")))
run = list(ir_measures.read_trec_run(str(run_path)))
family = set(family_ids)
for subset, keep in [("all test", lambda q: True), ("family test", lambda q: q in family)]:
    sub_qrels = [r for r in qrels if keep(r.query_id)]
    sub_run = [r for r in run if keep(r.query_id)]
    scores = ir_measures.calc_aggregate(measures, sub_qrels, sub_run)
    n = len({r.query_id for r in sub_qrels})
    print(f"{run_name} on {subset} ({n} queries): " + "  ".join(f"{m}={scores[m]:.4f}" for m in measures)
          + "   (AP averaged over queries = MAP)")
