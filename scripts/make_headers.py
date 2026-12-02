"""Statute headers (Act name + section title) in Gujarati, for the prefix study. Two stages, both re-runnable, standard library only.

  python scripts/make_headers.py en
      Writes data/processed/statute_headers_en.jsonl: one record per distinct Act (id A01..A77, text = the Act name) and one per
      statute (id = statute ID, text = its section title with the trailing dash / colon / full stop removed). This is the INPUT of the
      IndicTrans2 run on Colab (scripts/translate.py, English -> Gujarati). Nothing is translated here.

  python scripts/make_headers.py gu
      Reads the translated data/processed/statute_headers_gu.jsonl (same ids, Gujarati text), checks it, and writes
      data/processed/statute_prefix_gu.tsv: statute_id <TAB> "<Act name> ની કલમ <section>. <title>" (the Gujarati counterpart of the English
      prefix "Section 13 of The Hindu Marriage Act, 1955. Divorce."). Also prints the Act names so they can be checked and corrected by hand
      in statute_headers_gu.jsonl, or add it to CORRECTIONS below (the 7 wrong ones are already there).

Template word: કલમ = "section"; "<Act> ની કલમ 13" = "section 13 of <Act>".
"""
import json
import re
import sys
from pathlib import Path

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
# Act names whose machine translation had a wrong meaning, corrected by hand (2026-11-18; the team's wording, suggested with Claude's help).
# id -> (English name, corrected Gujarati). The machine output in statute_headers_gu.jsonl is left as it is; this table is applied on top.
# The section titles were NOT corrected.
CORRECTIONS = {
    "A26": ("The Hindu Adoptions And Maintenance Act, 1956", "હિંદુ દત્તક અને ભરણપોષણ અધિનિયમ, 1956"),   # was "જાળવણી" (upkeep)
    "A28": ("The Hindu Minority And Guardianship Act, 1956", "હિંદુ સગીરતા અને વાલીપણા અધિનિયમ, 1956"),   # was "લઘુમતી" (minority community)
    "A33": ("The Indian Easements Act, 1882", "ભારતીય સુખાધિકાર અધિનિયમ, 1882"),                          # was "સરળતા" (ease)
    "A38": ("The Indian Stamp Act, 1899", "ભારતીય સ્ટેમ્પ અધિનિયમ, 1899"),                               # was "ટપાલ ટિકિટ" (postage stamp)
    "A42": ("Insolvency And Bankruptcy Code, 2016", "દેવાળું અને નાદારી સંહિતા, 2016"),                    # was "નાદારી અને નાદારી"
    "A52": ("The Maintenance And Welfare Of Parents And Senior Citizens Act, 2007",
            "માતા-પિતા અને વરિષ્ઠ નાગરિકોનું ભરણપોષણ અને કલ્યાણ અધિનિયમ, 2007"),                          # was "જાળવણી" (upkeep)
    "A60": ("THE PAYMENT OF GRATUITY ACT, 1972", "ગ્રેચ્યુઇટી ચુકવણી અધિનિયમ, 1972"),                      # was "... નો ચૂકાદો" (verdict), "payment" missing
}
TRAILING = re.compile(r"[\s.:;,\-–—]+$")  # trailing punctuation of the printed title: ". —", ":-", ".—"
GUJARATI = re.compile(r"[઀-૿]")


def read_statutes():
    rows = [l.rstrip("\n").split("\t") for l in open(PROCESSED / "statutes.tsv", encoding="utf-8")]
    assert rows[0] == ["statute_id", "full_name", "act", "section", "title"], rows[0]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def act_ids(statutes):
    """Act name -> A01.. in order of first appearance."""
    acts = list(dict.fromkeys(s["act"] for s in statutes))
    return {a: f"A{i + 1:02d}" for i, a in enumerate(acts)}


def stage_en():
    statutes = read_statutes()
    acts = act_ids(statutes)
    recs = [{"statute_id": i, "text": a} for a, i in acts.items()]
    for s in statutes:
        title = TRAILING.sub("", s["title"]).strip()
        assert title, f"{s['statute_id']}: empty title"
        recs.append({"statute_id": s["statute_id"], "text": title})
    path = PROCESSED / "statute_headers_en.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    print(f"{path.name}: {len(acts)} Act names + {len(statutes)} titles = {len(recs)} records")
    print("examples:", [r["text"] for r in recs[len(acts):len(acts) + 3]])


def stage_gu():
    statutes = read_statutes()
    acts = act_ids(statutes)
    src = PROCESSED / "statute_headers_en.jsonl"
    path = PROCESSED / "statute_headers_gu.jsonl"
    if not path.exists():
        sys.exit(f"ERROR: {path.name} not found (copy the Colab output into data/processed/)")
    en = {r["statute_id"]: r["text"] for r in map(json.loads, open(src, encoding="utf-8"))}
    gu = {r["statute_id"]: r["text"].strip() for r in map(json.loads, open(path, encoding="utf-8")) if r["text"].strip()}
    missing = sorted(set(en) - set(gu))
    assert not missing, f"not translated: {missing[:10]} ({len(missing)})"
    not_gu = [i for i, t in gu.items() if not GUJARATI.search(t)]
    assert not not_gu, f"no Gujarati script in: {not_gu[:10]}"
    stuck = [i for i, t in gu.items() if re.search(r"\.{6,}|(\S{2,}\s+)\1{3,}", t)]
    assert not stuck, f"repeated-output translations: {stuck[:10]}"
    for i, (name_en, fixed) in CORRECTIONS.items():
        assert en[i] == name_en, f"{i}: expected {name_en!r}, the English input has {en[i]!r}"
        gu[i] = fixed
    long_ = [i for i, t in gu.items() if len(t) > 6 * max(len(en[i]), 10)]
    if long_:
        print("WARNING: much longer than the English, please look:", long_[:10])
    out = PROCESSED / "statute_prefix_gu.tsv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("statute_id\tprefix\n")
        for s in statutes:
            f.write(f"{s['statute_id']}\t{gu[acts[s['act']]]} ની કલમ {s['section']}. {gu[s['statute_id']]}\n")
    print(f"{out.name}: {len(statutes)} prefixes written; {len(CORRECTIONS)} of {len(acts)} Act names corrected by hand "
          f"({', '.join(CORRECTIONS)}), titles not corrected\n\nAct names (id, English, Gujarati; * = corrected by hand):")
    for a, i in acts.items():
        print(f"  {i}{'*' if i in CORRECTIONS else ' '} {a}  ->  {gu[i]}")
    print("\nexamples:", *[l.rstrip() for l in open(out, encoding="utf-8").readlines()[1:4]], sep="\n  ")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("en", "gu"):
        sys.exit(__doc__)
    {"en": stage_en, "gu": stage_gu}[sys.argv[1]]()
