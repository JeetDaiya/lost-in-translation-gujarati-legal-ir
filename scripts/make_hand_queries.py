"""Turn the team's hand-written Gujarati queries into the standard query file.

Reads  data/processed/hand_trans_gu.tsv   (header ID, Topic, Word_Count, Query; 40 test queries, hand-translated
                                           from the English text in handtrans_sample.tsv)
Writes data/processed/queries_hand_gu.tsv (header query_id, text: same format as queries_test_gu.tsv)
       data/processed/hand_test_ids.txt   (the 40 query IDs, one per line, sorted)

Checks: exactly 40 rows, one header, no duplicate IDs, every ID is in handtrans_sample.tsv and in the test qrels,
no empty text. Re-running overwrites both outputs with identical files.

Usage: python scripts/make_hand_queries.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "processed"

rows = [l.split("\t") for l in (P / "hand_trans_gu.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
assert rows[0] == ["ID", "Topic", "Word_Count", "Query"], f"unexpected header {rows[0]}"
rows = rows[1:]
assert all(len(r) == 4 for r in rows), "a row does not have 4 tab-separated fields (or a header is repeated)"
ids = [r[0] for r in rows]
assert len(rows) == 40 and len(set(ids)) == 40, f"expected 40 distinct queries, got {len(rows)} rows, {len(set(ids))} IDs"
assert all(r[3].strip() for r in rows), "an empty query"

sample = {l.split("\t")[0] for l in (P / "handtrans_sample.tsv").read_text(encoding="utf-8").splitlines()[1:]}
assert set(ids) == sample, "IDs differ from handtrans_sample.tsv"
qrels = {l.split()[0] for l in (P / "qrels_test.txt").read_text(encoding="utf-8").splitlines()}
assert set(ids) <= qrels, "an ID is not in the test qrels"

ids = sorted(ids)
text = {r[0]: " ".join(r[3].split()) for r in rows}  # one line per query, single spaces
(P / "queries_hand_gu.tsv").write_text(
    "query_id\ttext\n" + "".join(f"{q}\t{text[q]}\n" for q in ids), encoding="utf-8")
(P / "hand_test_ids.txt").write_text("".join(f"{q}\n" for q in ids), encoding="utf-8")
print(f"Wrote data/processed/queries_hand_gu.tsv and hand_test_ids.txt: {len(ids)} queries "
      f"({ids[0]} .. {ids[-1]}), checks passed")
