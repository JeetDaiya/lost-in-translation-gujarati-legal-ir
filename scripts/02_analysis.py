"""Steps 2-4: paper comparison numbers, the five questions, and statistics.
Prints a plain-text report and writes results.json next to this script."""
import json, re, statistics as st, os
from collections import Counter, defaultdict
from common import *

R = {}
def pct(a, b): return f"{100*a/b:.1f}%" if b else "n/a"
def wc(t): return len(t.split())

data = {(d, s): load_split(d, s) for d in SPLIT_FILES for s in SPLITS}
sec_meta = load_json("id-section-meta.json")
act_meta = load_json("id-act-meta.json")
formal = load_json("section-formal-texts.json")
qta = load_json("queries_to_annotate.json")

# ---------------- Basic counts ----------------
print("## Split sizes, labels/query, query length (words)")
R["splits"] = {}
for (d, s), rows in data.items():
    nl = [len(r["answer"]) for r in rows]; ql = [wc(r["instruction"]) for r in rows]
    labs = {l for r in rows for l in r["answer"]}
    R["splits"][f"{d}-{s}"] = dict(n=len(rows), distinct_labels=len(labs),
        mean_labels=round(st.mean(nl), 2), mean_words=round(st.mean(ql), 1), median_words=st.median(ql))
    print(f"{d:8s} {s:5s} n={len(rows):6d} distinct_labels={len(labs):4d} "
          f"labels/q={st.mean(nl):.2f} words mean={st.mean(ql):.0f} median={st.median(ql):.0f}")

for d in SPLIT_FILES:
    labs = {l for s in SPLITS for r in data[(d, s)] for l in r["answer"]}
    acts = {parse_label(l)[1] for l in labs}
    print(f"{d}: distinct statutes across all splits = {len(labs)}, acts = {len(acts)}")
    R[f"{d}_distinct_statutes"] = len(labs); R[f"{d}_distinct_acts"] = len(acts)

# ---------------- Relationships between datasets ----------------
print("\n## Relationships")
def texts(d, s): return [r["instruction"] for r in data[(d, s)]]
for s in SPLITS:
    lay = {r["instruction"]: r["answer"] for r in data[("Layman", s)]}
    sub = data[("LMsub", s)]
    inlay = sum(r["instruction"] in lay for r in sub)
    subset_labels = sum(set(r["answer"]) <= set(lay.get(r["instruction"], [])) for r in sub)
    same_labels = sum(set(r["answer"]) == set(lay.get(r["instruction"], [])) for r in sub)
    print(f"LMsub-{s}: {inlay}/{len(sub)} queries also in Layman-{s}; labels are subset of Layman labels: "
          f"{subset_labels}; identical labels: {same_labels}")
    c, y = data[("Court", s)], data[("SynthLM", s)]
    aligned = sum(a["answer"] == b["answer"] for a, b in zip(c, y))
    print(f"Court-{s} vs SynthLM-{s}: same length={len(c)==len(y)}, same labels line-by-line: {aligned}/{len(c)}")
sub_labels = {l for s in SPLITS for r in data[("LMsub", s)] for l in r["answer"]}
court_labels = {l for s in SPLITS for r in data[("Court", s)] for l in r["answer"]}
print(f"LMsub label set size={len(sub_labels)}, Court label set size={len(court_labels)}, "
      f"LMsub ⊆ Court: {sub_labels <= court_labels}, intersection={len(sub_labels & court_labels)}")
R["multi_common"] = len(sub_labels & court_labels)

# leakage / duplicates
print("\n## Duplicates and overlap")
for d in ["Layman", "Court"]:
    for s in SPLITS:
        t = texts(d, s); dup = len(t) - len(set(t))
        print(f"{d}-{s}: exact duplicate queries within split = {dup}")
    tr, dv, te = (set(texts(d, s)) for s in SPLITS)
    print(f"{d}: train∩test={len(tr & te)} train∩dev={len(tr & dv)} dev∩test={len(dv & te)}")
norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
lt = {norm(t) for t in texts("Layman", "train")}
print("Layman test queries whose normalised text is in train:",
      sum(norm(t) in lt for t in texts("Layman", "test")))

# queries_to_annotate
print("\n## queries_to_annotate.json")
print("keys:", sorted(qta[0].keys()))
all_lay = {norm(r["instruction"])[:200]: s for s in SPLITS for r in data[("Layman", s)]}
found = Counter(all_lay.get(norm(q["query-text"])[:200], "not found") for q in qta)
print("matches to Layman splits (first 200 normalised chars):", dict(found))
for k in qta[0]:
    if k not in ("query-text",): print(" ", k, "->", str(qta[0][k])[:120])
R["qta_found"] = dict(found)

# ---------------- Q1 Family law ----------------
print("\n## Q1 family-law queries")
R["family"] = {}
for d in ["Layman", "LMsub"]:
    for s in SPLITS:
        rows = data[(d, s)]
        anyfam = [r for r in rows if any(is_family(l) for l in r["answer"])]
        allfam = [r for r in rows if all(is_family(l) for l in r["answer"])]
        withbord = [r for r in rows if any(is_family(l) or is_borderline(l) for l in r["answer"])]
        only_bord = len(withbord) - len(anyfam)
        # without the IPC/CrPC family sections: only whole family Acts
        act_only = [r for r in rows if any(parse_label(l)[1] in FAMILY_ACTS for l in r["answer"])]
        R["family"][f"{d}-{s}"] = dict(any=len(anyfam), all=len(allfam), family_acts_only=len(act_only),
                                       plus_borderline=len(withbord), n=len(rows))
        print(f"{d}-{s}: ≥1 family label={len(anyfam)} ({pct(len(anyfam),len(rows))}); "
              f"ALL labels family={len(allfam)}; via family Acts only={len(act_only)}; "
              f"+borderline-only={only_bord} -> {len(withbord)}")
for d in ["Court"]:
    for s in SPLITS:
        rows = data[(d, s)]
        n = sum(any(is_family(l) for l in r["answer"]) for r in rows)
        print(f"{d}-{s}: ≥1 family label={n}"); R["family"][f"{d}-{s}"] = dict(any=n, n=len(rows))

# which family statutes appear in test but never in train
fam_train = Counter(l for r in data[("Layman", "train")] for l in r["answer"] if is_family(l))
fam_test = Counter(l for r in data[("Layman", "test")] for l in r["answer"] if is_family(l))
unseen = [l for l in fam_test if l not in fam_train]
print("family statutes in Layman-test never seen in train:", unseen)
fam_vocab = [l for l in formal if is_family(l)]
print("family statutes in vocabulary:", len(fam_vocab))
R["family_vocab"] = len(fam_vocab)
# family queries: labels per query, and how many also carry non-family labels
famq = [r for s in SPLITS for r in data[("Layman", s)] if any(is_family(l) for l in r["answer"])]
mixed = Counter(parse_label(l)[1] for r in famq for l in r["answer"] if not is_family(l))
print("non-family Acts co-cited with family queries:", mixed.most_common(8))
print("mean labels per family query:", round(st.mean(len(r['answer']) for r in famq), 2),
      " mean words:", round(st.mean(wc(r['instruction']) for r in famq)))
# borderline counts in test
bt = Counter(l for r in data[("Layman", "test")] for l in r["answer"] if is_borderline(l))
print("borderline labels in Layman-test:", dict(bt))

# ---------------- Q2 statute text ----------------
print("\n## Q2 statute texts")
tl = [wc(v) for v in formal.values()]
print(f"section-formal-texts: {len(formal)} texts; words min={min(tl)} median={st.median(tl)} "
      f"mean={st.mean(tl):.0f} max={max(tl)}; >1000 words: {sum(x>1000 for x in tl)}")
big = sorted(formal.items(), key=lambda kv: -wc(kv[1]))[:5]
for k, v in big: print("  longest:", k, wc(v))
# check a few texts actually start with the section number
bad = [k for k in formal if not formal[k].lstrip("[ ").startswith(parse_label(k)[0])]
print("texts not starting with their own section number:", len(bad), bad[:10])
R["texts"] = dict(n=len(formal), median=st.median(tl), max=max(tl), not_starting=len(bad))

# ---------------- Q4 old vs new criminal law ----------------
print("\n## Q4 old vs new criminal law")
new_pat = re.compile(r"Bharatiya|BNS|Nagarik Suraksha|Sakshya", re.I)
print("any BNS/BNSS/BSA statutes in vocab:", [k for k in formal if new_pat.search(k)])
R["crim"] = {}
for s in SPLITS:
    rows = data[("Layman", s)]
    ipc = sum(any("Indian Penal Code" in l for l in r["answer"]) for r in rows)
    crpc = sum(any("Criminal Procedure" in l for l in r["answer"]) for r in rows)
    fam = [r for r in rows if any(is_family(l) for l in r["answer"])]
    fipc = sum(any("Indian Penal Code" in l for l in r["answer"]) for r in fam)
    fcrpc = sum(any("Criminal Procedure" in l for l in r["answer"]) for r in fam)
    print(f"Layman-{s}: queries citing IPC={ipc}, CrPC={crpc}; among family queries IPC={fipc}, CrPC={fcrpc}")
    R["crim"][s] = dict(ipc=ipc, crpc=crpc, fam_ipc=fipc, fam_crpc=fcrpc)
# text mentions of new laws by users
for s in SPLITS:
    m = sum(bool(re.search(r"\bBNSS?\b|Bharatiya Nyaya|Nagarik Suraksha", r["instruction"])) for r in data[("Layman", s)])
    print(f"Layman-{s}: queries whose TEXT mentions BNS/BNSS: {m}")

# ---------------- Q5 IDs ----------------
print("\n## Q5 identifiers")
short_by_formal = defaultdict(list)
for k, v in sec_meta.items(): short_by_formal[f"{v[0]} of {v[1]}"].append(k)
print("formal names with >1 short key:", {k: v for k, v in short_by_formal.items() if len(v) > 1})
bad_actid = sum(str(act_meta[v[1]]) != v[3] for v in sec_meta.values())
print(f"4th field of id-section-meta equals act id: {len(sec_meta)-bad_actid}/{len(sec_meta)} (it's actually the line number in section_title.txt)")
const = sorted(k for k in formal if "Constitution" in k)
print("Constitution entries (are Articles, labelled 'Section'):", const)
# acts named in title-case variants
lower = Counter(a.lower() for a in act_meta); print("case-duplicate act names:", [a for a, c in lower.items() if c > 1])
# acts in act_meta with no sections / sections referencing unknown acts
acts_in_sections = {v[1] for v in sec_meta.values()}
print("acts with no sections:", set(act_meta) - acts_in_sections, " unknown acts:", acts_in_sections - set(act_meta))
# repealed / replaced acts
print("notably old versions: Consumer Protection Act 1986 (replaced 2019), Companies Act 1956 (replaced 2013), "
      "Land Acquisition Act 1894 (replaced 2013), Mental Health Act 1987 (replaced 2017)")

# ---------------- Step 4 statistics ----------------
print("\n## Step 4 statistics (Layman = the 8,127 layperson set)")
lay_all = [r for s in SPLITS for r in data[("Layman", s)]]
def area(l): return "Family" if is_family(l) else AREA.get(parse_label(l)[1], "UNMAPPED")
print("unmapped acts:", {parse_label(l)[1] for r in lay_all for l in r["answer"] if area(l) == "UNMAPPED"})
R["area"] = {}
for s in SPLITS + ["all"]:
    rows = lay_all if s == "all" else data[("Layman", s)]
    c = Counter(a for r in rows for a in {area(l) for l in r["answer"]})
    R["area"][s] = dict(c.most_common())
print("queries per area (a query touching 2 areas counts in both):")
for a, n in Counter(R["area"]["all"]).most_common():
    print(f"  {a:26s} all={n:5d} train={R['area']['train'].get(a,0):5d} dev={R['area']['dev'].get(a,0):4d} test={R['area']['test'].get(a,0):4d}")
single = Counter()
for r in lay_all:
    ar = {area(l) for l in r["answer"]}
    single["single-area" if len(ar) == 1 else "multi-area"] += 1
print(" ", dict(single))

act_q = Counter(a for r in lay_all for a in {parse_label(l)[1] for l in r["answer"]})
print("\nqueries per Act (top 25):")
for a, n in act_q.most_common(25): print(f"  {n:5d} {a}")
R["act_counts"] = dict(act_q.most_common())

lab_q = Counter(l for r in lay_all for l in r["answer"])
test_q = Counter(l for r in data[("Layman", "test")] for l in r["answer"])
print("\nTop 30 statutes (all Layman splits):")
R["top30"] = [(l, n, test_q[l]) for l, n in lab_q.most_common(30)]
for l, n in lab_q.most_common(30): print(f"  {n:5d} (test {test_q[l]:3d}) {l}")
print("\nTop 20 family statutes:")
famc = Counter({l: n for l, n in lab_q.items() if is_family(l)})
R["top20fam"] = [(l, n, test_q[l]) for l, n in famc.most_common(20)]
for l, n in famc.most_common(20): print(f"  {n:5d} (test {test_q[l]:3d}) {l}")
print("family statutes cited at least once:", len(famc), "of", len(fam_vocab))

print("\nLabels-per-query distribution (Layman all):")
dist = Counter(len(r["answer"]) for r in lay_all); R["labels_dist"] = dict(sorted(dist.items()))
for k in sorted(dist): print(f"  {k:2d}: {dist[k]}")

ql = sorted(wc(r["instruction"]) for r in lay_all)
q = lambda p: ql[int(p * (len(ql) - 1))]
R["qlen"] = dict(min=ql[0], p10=q(.1), p25=q(.25), median=q(.5), p75=q(.75), p90=q(.9), p99=q(.99), max=ql[-1], mean=round(st.mean(ql), 1))
print("\nQuery length (words):", R["qlen"])
buckets = Counter(min(x // 50, 10) for x in ql)
for b in sorted(buckets): print(f"  {b*50:4d}-{'' if b==10 else b*50+49}: {buckets[b]}")

rare = {l: n for l, n in lab_q.items()}
never = [l for l in formal if l not in lab_q]
print(f"\nStatutes cited by 1 query: {sum(n==1 for n in rare.values())}, by 2: {sum(n==2 for n in rare.values())}, "
      f"by ≤5: {sum(n<=5 for n in rare.values())}, never cited in Layman: {len(never)}")
tr_q = Counter(l for r in data[('Layman','train')] for l in r['answer'])
unseen_test = [l for l in test_q if l not in tr_q]
print(f"Test statutes never seen in train: {len(unseen_test)} (in {sum(any(l in unseen_test for l in r['answer']) for r in data[('Layman','test')])} test queries)")
R["rare"] = dict(one=sum(n==1 for n in rare.values()), two=sum(n==2 for n in rare.values()),
                 le5=sum(n<=5 for n in rare.values()), never=len(never), unseen_test=len(unseen_test))

# ---------------- Data quality ----------------
print("\n## Data quality (Layman)")
empty = sum(not r["instruction"].strip() for r in lay_all)
nolab = sum(len(r["answer"]) == 0 for r in lay_all)
duplab = sum(len(r["answer"]) != len(set(r["answer"])) for r in lay_all)
short = [r["instruction"] for r in lay_all if wc(r["instruction"]) < 8]
print(f"empty={empty} no-labels={nolab} duplicate label within a query={duplab} very short(<8 words)={len(short)}")
for t in short[:5]: print("   short:", t[:100])
indic = re.compile(r"[\u0900-\u097F\u0A80-\u0AFF\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF\u0A00-\u0A7F]")
ind = [r["instruction"] for r in lay_all if indic.search(r["instruction"])]
nonascii = [r["instruction"] for r in lay_all if sum(ord(c) > 127 for c in r["instruction"]) / max(1, len(r["instruction"])) > .1]
print(f"queries containing Indic script: {len(ind)}; >10% non-ASCII chars: {len(nonascii)}")
for t in ind[:3]: print("   indic:", t[:120].replace("\n", " "))
# Hinglish markers (romanised Hindi)
hing = re.compile(r"\b(hai|nahi|kya|mera|meri|kaise|aur|ke liye|karna)\b", re.I)
hq = [r["instruction"] for r in lay_all if len(hing.findall(r["instruction"])) >= 3]
print(f"likely Hinglish (≥3 romanised-Hindi words): {len(hq)}")
for t in hq[:2]: print("   hinglish:", t[:120])
# unmasked PII
email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"); phone = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
title = re.compile(r"\b(?:Mr|Mrs|Ms|Shri|Smt|Dr)\.?\s+[A-Z][a-z]+")
pii = dict(email=sum(bool(email.search(r["instruction"])) for r in lay_all),
           phone=sum(bool(phone.search(r["instruction"])) for r in lay_all),
           titled_name=sum(bool(title.search(r["instruction"])) for r in lay_all))
print("possible unmasked PII (queries):", pii); R["pii"] = pii
ex = [title.search(r["instruction"]).group(0) for r in lay_all if title.search(r["instruction"])][:10]
print("   examples of titled names:", ex)
# explicit section mentions inside queries (label leakage into the query)
secmention = re.compile(r"\b(?:section|sec|u/s|s\.)\s*\d+[A-Z]?\b|\b498\s?a\b|\b138\b", re.I)
sm_ = sum(bool(secmention.search(r["instruction"])) for r in lay_all)
leak = 0
for r in lay_all:
    nums = {parse_label(l)[0].lower() for l in r["answer"]}
    found_ = {m.lower().replace(" ", "") for m in re.findall(r"(?:section|sec|u/s)\s*(\d+\s?[a-z]?)\b", r["instruction"], re.I)}
    if nums & found_: leak += 1
print(f"queries mentioning a section number: {sm_} ({pct(sm_, len(lay_all))}); "
      f"query names one of its own gold section numbers: {leak} ({pct(leak, len(lay_all))})")
R["quality"] = dict(empty=empty, nolab=nolab, duplab=duplab, short=len(short), indic=len(ind),
                    hinglish=len(hq), sec_mention=sm_, gold_leak=leak)
# same text, different labels (inconsistent labelling)
bytext = defaultdict(set)
for r in lay_all: bytext[norm(r["instruction"])].add(tuple(sorted(r["answer"])))
print("identical texts with conflicting labels:", sum(len(v) > 1 for v in bytext.values()))

json.dump(R, open(os.path.join(os.path.dirname(__file__) or ".", "results.json"), "w"), indent=1, default=str)
