"""Randomly sample 40 test queries, stratified by family-law topic, for hand translation into Gujarati.

A query belongs to a topic if it cites at least one of the topic's main statutes (gold labels,
not the query text). Topics are sampled in table order with a fixed seed. A query picked for
one topic is removed from the later topics' pools, so no query is picked twice.

Output: data/processed/handtrans_sample.tsv (query_id, topic, words, text), sorted by topic then query ID.
"""
import collections, os, random

SEED = 42
SPLIT = "test"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
P = os.path.join(ROOT, "data", "processed")

HMA, CRPC, IPC = "The Hindu Marriage Act, 1955", "The Code of Criminal Procedure, 1973", "The Indian Penal Code, 1860"
DOWRY, DV = "The Dowry Prohibition Act, 1961", "The Protection of Women from Domestic Violence Act, 2005"
HSA, ISA, GWA = "The Hindu Succession Act, 1956", "The Indian Succession Act, 1925", "The Guardians And Wards Act, 1890"

# (topic, number to pick, statutes as (section, act); section None = every section of that Act)
TOPICS = [
    ("divorce",     8, [("13", HMA), ("13B", HMA), ("12", HMA), ("9", HMA)]),
    ("maintenance", 8, [("125", CRPC), ("24", HMA), ("25", HMA)]),
    ("cruelty",     8, [("498A", IPC), ("3", DOWRY), ("4", DOWRY), ("406", IPC)]),
    ("dv",          6, [(s, DV) for s in ["12", "18", "19", "20", "21", "22"]]),
    ("inheritance", 6, [("6", HSA), ("8", HSA), (None, ISA)]),
    ("bigamy_custody", 4, [("494", IPC), (None, GWA)]),
]

def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        next(f)
        return [l.rstrip("\n").split("\t") for l in f]

# statute ID lookup by (section, act)
statutes = read_tsv(os.path.join(P, "statutes.tsv"))   # statute_id, full_name, act, section, title
def ids_for(specs):
    out = {sid for sid, _, act, sec, _ in statutes
           for s, a in specs if act == a and (s is None or sec == s)}
    assert out, specs
    return out

gold = collections.defaultdict(set)
for l in open(os.path.join(P, f"qrels_{SPLIT}.txt")):
    qid, _, sid, _ = l.split()
    gold[qid].add(sid)
texts = dict(read_tsv(os.path.join(P, f"queries_{SPLIT}.tsv")))
leaky = set(open(os.path.join(P, "leaky_test_ids.txt")).read().split())

rng = random.Random(SEED)
picked, rows = set(), []
print(f"{'topic':15} {'pool':>5} {'pick':>5}")
for topic, k, specs in TOPICS:
    ids = ids_for(specs)
    pool = sorted(q for q in gold if gold[q] & ids and q not in picked)
    chosen = sorted(rng.sample(pool, k))
    picked.update(chosen)
    rows += [(q, topic) for q in chosen]
    print(f"{topic:15} {len(pool):5} {k:5}")

out = os.path.join(P, "handtrans_sample.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("query_id\ttopic\twords\ttext\n")
    for q, topic in rows:
        f.write(f"{q}\t{topic}\t{len(texts[q].split())}\t{texts[q]}\n")

words = [len(texts[q].split()) for q, _ in rows]
print(f"Wrote {out}: {len(rows)} queries, {sum(words)} English words "
      f"(median {sorted(words)[len(words)//2]}, max {max(words)}), {len(picked & leaky)} leaky")
