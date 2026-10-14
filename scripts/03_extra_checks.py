"""Follow-up checks: queries_to_annotate.json, duplicate labels, rare statutes, label-noise examples."""
import json, re
from collections import Counter
from common import *

data = {s: load_split("Layman", s) for s in SPLITS}
lay_all = [r for s in SPLITS for r in data[s]]
qta = load_json("queries_to_annotate.json")
norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()[:200]

print("## queries_to_annotate.json")
print("categories:", Counter(q["query-category"] for q in qta))
print("religion:", Counter(q["query-religion"] for q in qta))
print("responses per query:", Counter(len(q["responses"]) for q in qta))
print("annotated_ids per query (mean):", sum(len(q["annotated_ids"]) for q in qta) / len(qta))
test_by = {norm(r["instruction"]): r for r in data["test"]}
same = sub = 0
for q in qta:
    r = test_by[norm(q["query-text"])]
    fc = set(q["full-citations"]); g = set(r["answer"])
    same += fc == g; sub += fc <= g
print(f"full-citations == Layman-test labels: {same}/54, subset: {sub}/54")
ann = Counter(len(set(q['annotated_ids']) - set(q['citations-id'])) for q in qta)
print("annotated_ids that are NOT in citations-id (candidate extra labels), count dist:", dict(ann))
print("responder fields:", list(qta[0]["responses"][0].keys()))
titled = sum(bool(re.search(r"\b(Mr|Mrs|Adv|Advocate)\.?\s+[A-Z]", q["query-text"])) for q in qta)
print("responder names present (not masked), e.g.:", qta[0]["responses"][0].get("responder"))
# what do citations-id numbers refer to? compare with section_title line numbers
titles = open(os.path.join(DATA, "section_title.txt")).read().splitlines()
q = qta[0]
print("citations-id", q["citations-id"], "->", [titles[int(i)-1] for i in q["citations-id"]], "| full:", q["full-citations"])

print("\n## Duplicate labels inside one query")
d = [r for r in lay_all if len(r["answer"]) != len(set(r["answer"]))]
print(Counter(l for r in d for l, c in Counter(r["answer"]).items() if c > 1).most_common(8))

print("\n## Rarest statutes (Layman)")
c = Counter(l for r in lay_all for l in set(r["answer"]))
print("min count:", min(c.values()), " counts histogram (first):", sorted(Counter(c.values()).items())[:8])
print("never cited:", [l for l in load_json("section-formal-texts.json") if l not in c])

print("\n## Examples of suspicious labels (family-sounding text, only non-family labels)")
kw = re.compile(r"\b(divorce|husband|wife|dowry|maintenance|alimony|custody|in-laws|marriage)\b", re.I)
sus = [r for r in data["test"] if len(kw.findall(r["instruction"])) >= 3 and not any(is_family(l) or is_borderline(l) for l in r["answer"])]
print("test queries with ≥3 family keywords but no family/borderline label:", len(sus))
for r in sus[:6]: print("  -", r["instruction"][:110].replace("\n", " "), "->", r["answer"])
# the opposite: family label but no family keyword
nokw = [r for r in data["test"] if any(is_family(l) for l in r["answer"]) and not kw.search(r["instruction"])]
print("test family-labelled queries with no family keyword:", len(nokw))
for r in nokw[:4]: print("  -", r["instruction"][:110].replace("\n", " "), "->", r["answer"])

print("\n## Court test: why 4.56 labels/query?")
ct = load_split("Court", "test")
print(Counter(min(len(r['answer']), 10) for r in ct).most_common())

print("\n## Suffix-collapse check: are lettered sections (13B, 65B, 41A...) folded into the base number?")
formal = load_json("section-formal-texts.json")
never = [l for l in formal if l not in {x for r in lay_all for x in r["answer"]}]
for l in never:
    sec, act = parse_label(l); base = re.match(r"\d+", sec).group(0)
    base_lab = f"Section {base} of {act}"
    dup = sum(r["answer"].count(base_lab) > 1 for r in lay_all)
    txt = sum(bool(re.search(rf"\b{sec}\b", r["instruction"], re.I)) for r in lay_all if base_lab in r["answer"])
    print(f"  {l}: never a label | base '{base_lab}' in vocab={base_lab in formal}; "
          f"queries with base label twice={dup}; base-labelled queries whose text says '{sec}'={txt}")
