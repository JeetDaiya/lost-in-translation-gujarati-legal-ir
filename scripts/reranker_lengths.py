"""How long are the inputs a re-ranker would read? A measurement only: nothing is encoded, scored or changed.

For each re-ranker tokenizer (bge-reranker-v2-m3 = XLM-R; jina-reranker-v3.5 = Qwen) it counts tokens of
  - the queries (test and dev; English masked, Gujarati, Gujarati back-translated to English),
  - the statute texts (English and Gujarati) and the header "<Act>. <title>" in front of them,
and then, for the planned input "query + header + statute cut at CUT tokens", how many (query, statute) pairs are longer than
1024 and 2048 tokens. Writes results/reranker_lengths.md.

  ../venv/bin/python scripts/reranker_lengths.py        (downloads the two tokenizers, a few MB, no model weights)
"""
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
TOKENIZERS = {"bge-reranker-v2-m3 (XLM-R)": "BAAI/bge-reranker-v2-m3", "jina-reranker-v3.5 (Qwen)": "jinaai/jina-reranker-v3.5"}
QUERY_FILES = {
    "test English (masked)": "queries_test_masked.tsv", "test Gujarati": "queries_test_gu.tsv", "test back-translated": "queries_test_gu2en.tsv",
    "dev English (masked)": "queries_dev_masked.tsv", "dev Gujarati": "queries_dev_gu.tsv", "dev back-translated": "queries_dev_gu2en.tsv",
}
CUT = 512  # tokens of statute text kept (planned)
SPECIAL = 4  # separators / special tokens added around a pair (rough)
PCTS = (50, 90, 95, 99)


def read_tsv(name):
    rows = [l.rstrip("\n").split("\t", 1) for l in open(PROC / name, encoding="utf-8")]
    assert rows[0][0] in ("query_id", "statute_id"), rows[0]
    return {a: b for a, b in rows[1:]}


def jsonl(name):
    return {r["statute_id"]: r["text"] for r in map(json.loads, open(PROC / name, encoding="utf-8"))}


def count(tok, texts):
    return np.array([len(x) for x in tok(list(texts), add_special_tokens=False, verbose=False)["input_ids"]])


def describe(a):
    return " | ".join(f"{p}%: {int(np.percentile(a, p))}" for p in PCTS) + f" | max {int(a.max())}"


def main():
    st = [l.rstrip("\n").split("\t") for l in open(PROC / "statutes.tsv", encoding="utf-8")]
    st = [dict(zip(st[0], r)) for r in st[1:]]
    ids = [s["statute_id"] for s in st]
    heads = {"English": [f"{s['full_name']}. {s['title']}" for s in st]}
    gu_prefix = read_tsv("statute_prefix_gu.tsv")
    heads["Gujarati"] = [gu_prefix[i] for i in ids]
    texts = {"English": jsonl("statute_texts.jsonl"), "Gujarati": jsonl("statute_texts_gu.jsonl")}
    queries = {k: list(read_tsv(f).values()) for k, f in QUERY_FILES.items()}
    out = ["# Re-ranker input lengths (tokens)", "",
           f"Planned input: query + header (Act name + title) + statute text cut at {CUT} tokens (+ about {SPECIAL} special tokens).",
           f"{len(ids)} statutes. Query sets: " + ", ".join(f"{k} {len(v)}" for k, v in queries.items()) + ".", ""]
    for tname, repo in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        out += [f"## {tname}", "", "| Queries | tokens (percentiles) | longer than 256 | 512 | 1024 |", "|---|---|---|---|---|"]
        qlen = {}
        for k, qs in queries.items():
            a = qlen[k] = count(tok, qs)
            out.append(f"| {k} | {describe(a)} | {(a > 256).sum()} | {(a > 512).sum()} | {(a > 1024).sum()} |")
        out += ["", "| Statutes | text tokens | text longer than the cut | header tokens |", "|---|---|---|---|"]
        tl, hl = {}, {}
        for lang in ("English", "Gujarati"):
            t = tl[lang] = count(tok, [texts[lang][i] for i in ids])
            h = hl[lang] = count(tok, heads[lang])
            out.append(f"| {lang} | {describe(t)} | {(t > CUT).sum()} of {len(t)} ({(t > CUT).mean():.0%}) | {describe(h)} |")
        out += ["", f"Pairs (every query x every statute), total = query + header + min(text, {CUT}) + {SPECIAL}:", "",
                "| Strategy | query set x statutes | median pair | longer than 1024 | longer than 2048 |", "|---|---|---|---|---|"]
        for strat, qk, lang in (("R", "test English (masked)", "English"), ("A", "test back-translated", "English"),
                                ("B", "test Gujarati", "English"), ("E", "test Gujarati", "Gujarati")):
            stat = hl[lang] + np.minimum(tl[lang], CUT) + SPECIAL
            tot = qlen[qk][:, None] + stat[None, :]
            out.append(f"| {strat} | {qk} x {lang} | {int(np.median(tot))} | {(tot > 1024).mean():.1%} | {(tot > 2048).mean():.2%} |")
        out.append("")
    path = ROOT / "results" / "reranker_lengths.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
