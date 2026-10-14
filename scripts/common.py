"""Shared paths, loaders and the family-law definition used by the other scripts."""
import json, lzma, os, re, glob

# Default: this project's read-only raw data folder. Set ILSIC_DIR to use another copy.
DATA = os.environ.get("ILSIC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                "..", "data", "raw", "ILSIC-dataset"))

SPLIT_FILES = {
    "Layman":  "Layman-new-dataset/FT-Layman-{}.jsonl",
    "LMsub":   "Layman-subset-data/FT-LMsub-{}.jsonl",
    "Court":   "court-dataset/FT-Court-{}.jsonl",
    "SynthLM": "synthetic-layman-dataset/FT-SyntheticLM-{}.jsonl",
}
SPLITS = ["train", "dev", "test"]

def load_jsonl(path):
    """Read a .jsonl file; if only the .jsonl.xz original exists, read that instead."""
    p = os.path.join(DATA, path)
    f = open(p, encoding="utf-8") if os.path.exists(p) else lzma.open(p + ".xz", "rt", encoding="utf-8")
    with f:
        return [json.loads(l) for l in f if l.strip()]

def load_split(dataset, split):
    return load_jsonl(SPLIT_FILES[dataset].format(split))

def load_json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)

LABEL_RE = re.compile(r"^Section (\S+) of (.+)$")
def parse_label(lab):
    """'Section 498A of The Indian Penal Code, 1860' -> ('498A', 'The Indian Penal Code, 1860')"""
    m = LABEL_RE.match(lab)
    return (m.group(1), m.group(2)) if m else (None, lab)

# ---------- Family-law definition ----------
# Whole Acts that are family / inheritance law (only those actually present in the data).
FAMILY_ACTS = {
    "The Hindu Marriage Act, 1955",
    "The Hindu Succession Act, 1956",
    "The Hindu Adoptions And Maintenance Act, 1956",
    "The Hindu Minority And Guardianship Act, 1956",
    "The Special Marriage Act, 1954",
    "The Protection of Women from Domestic Violence Act, 2005",
    "The Dowry Prohibition Act, 1961",
    "The Guardians And Wards Act, 1890",
    "The Indian Succession Act, 1925",
    "The Dissolution Of Muslim Marriages Act, 1939",
    "The Family Courts Act, 1984",
    "Indian Divorce Act, 1869",
    "The Foreign Marriage Act, 1969",
    "The Muslim Women (protection of Rights on Marriage) Act, 2019",
}
# Individual family sections inside general Acts.
FAMILY_SECTIONS = {
    ("125", "The Code of Criminal Procedure, 1973"),  # maintenance of wife/children/parents
    ("126", "The Code of Criminal Procedure, 1973"),
    ("127", "The Code of Criminal Procedure, 1973"),
    ("128", "The Code of Criminal Procedure, 1973"),
    ("488", "The Code of Criminal Procedure, 1973"),  # actually old 1898 CrPC maintenance section
    ("498A", "The Indian Penal Code, 1860"),          # cruelty by husband/relatives
    ("304B", "The Indian Penal Code, 1860"),          # dowry death
    ("494", "The Indian Penal Code, 1860"),           # bigamy
    ("495", "The Indian Penal Code, 1860"),
    ("496", "The Indian Penal Code, 1860"),
    ("497", "The Indian Penal Code, 1860"),           # adultery (struck down 2018)
    ("498", "The Indian Penal Code, 1860"),
    ("112", "The Indian Evidence Act, 1872"),         # legitimacy of child born in marriage
}
# Borderline: family-adjacent, reported separately.
BORDERLINE_ACTS = {"The Maintenance And Welfare Of Parents And Senior Citizens Act, 2007"}
BORDERLINE_SECTIONS = {
    ("406", "The Indian Penal Code, 1860"),     # criminal breach of trust; often stridhan, but very generic
    ("122", "The Transfer Of Property Act, 1882"),  # gift (often within family)
    ("126", "The Transfer Of Property Act, 1882"),
    ("493", "The Indian Penal Code, 1860"),     # cohabitation by deceitful belief of marriage
}

def is_family(lab):
    sec, act = parse_label(lab)
    return act in FAMILY_ACTS or (sec, act) in FAMILY_SECTIONS

def is_borderline(lab):
    sec, act = parse_label(lab)
    return act in BORDERLINE_ACTS or (sec, act) in BORDERLINE_SECTIONS

# ---------- Rough Act -> legal area map (OUR mapping; the data has no area labels) ----------
AREA = {}
def _a(area, *acts):
    for x in acts: AREA[x] = area
_a("Family", *FAMILY_ACTS, "The Maintenance And Welfare Of Parents And Senior Citizens Act, 2007")
_a("Criminal", "The Code of Criminal Procedure, 1973", "The Indian Penal Code, 1860",
   "The Immoral Traffic (Prevention) Act, 1956", "The Prevention of Corruption Act, 1988")
_a("Property/Land/Tenancy", "Andhra Pradesh Assigned Lands (Prohibition of Transfers) Act, 1977",
   "Bangalore Mahanagara Palike Building Bye-laws 2003", "The Benami Transactions (Prohibition) Act, 1988",
   "The Delhi Rent Control Act, 1958", "The Indian Easements Act, 1882", "The Registration Act, 1908",
   "Karnataka Land Reforms Act, 1961", "The Land Acquisition Act, 1894",
   "The Maharashtra Co-Operative Societies Act, 1960", "The Maharashtra Municipal Corporations Act, 1949",
   "The Maharashtra Ownership Flats (Regulation of the Promotion of Construction, Sale, Management and Transfer) Act, 1963",
   "The Maharashtra Rent Control Act, 1999", "The Maharashtra Tenancy and Agricultural Lands Act, 1948",
   "The Mumbai Municipal Corporation Act, 1888", "Real Estate (Regulation And Development) Act, 2016",
   "The Right To Fair Compensation And Transparency In Land Acquisition, Rehabilitation and Resettlement Act, 2013",
   "The Transfer Of Property Act, 1882", "The U.P. Zamindari Abolition and Land Reforms Act, 1950")
_a("Civil procedure/Evidence", "The Code of Civil Procedure, 1908", "The General Clauses Act, 1897",
   "The Indian Evidence Act, 1872", "The Limitation Act, 1963", "The Specific Relief Act, 1963")
_a("Business/Banking/Contract", "The Banking Regulation Act, 1949", "The Companies Act, 1956",
   "The Competition Act, 2002", "The Foreign Exchange Management Act, 1999", "The Indian Contract Act, 1872",
   "The Indian Partnership Act, 1932", "Insolvency And Bankruptcy Code, 2016",
   "The Negotiable Instruments Act, 1881", "The Reserve Bank of India Act, 1934",
   "The Securitisation And Reconstruction Of Financial Assets And Enforcement Of Security Interest Act, 2002",
   "The Societies Registration Act, 1860", "Tamil Nadu Societies Registration Act, 1975")
_a("Tax/Stamp", "The Central Goods and Services Tax Act, 2017", "The Customs Act, 1962",
   "The Income Tax Act, 1961", "The Indian Stamp Act, 1899", "The Maharashtra Stamp Act, 1958")
_a("Labour", "The Factories Act, 1948", "The Industrial Disputes Act, 1947", "The Maternity Benefit Act, 1961",
   "THE PAYMENT OF GRATUITY ACT, 1972")
_a("Constitutional/Admin", "Constitution of India", "The Citizenship Act, 1955", "The Passports Act, 1967",
   "Diplomatic and Consular Officers (Oaths and Fees) Act, 1948", "The Registration Of Births And Deaths Act, 1969",
   "The Right of Children to Free and Compulsory Education Act, 2009", "The Right to Information Act, 2005",
   "The Advocates Act, 1961")
_a("Consumer", "The Consumer Protection Act, 1986")
_a("IT/Cyber", "The Information Technology Act, 2000")
_a("Transport", "The Motor Vehicles Act, 1988", "The Railways Act, 1989")
_a("Other", "The Mental Health Act, 1987", "The Prevention Of Cruelty To Animals Act, 1960")
