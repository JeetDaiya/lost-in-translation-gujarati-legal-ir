"""Step 1: list every file with size/format, show schema and example records."""
import os, json
from common import DATA

def short(x, n=160):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[:n] + " …"

for root, _, files in sorted(os.walk(DATA)):
    for fn in sorted(files):
        p = os.path.join(root, fn); rel = os.path.relpath(p, DATA)
        print(f"\n=== {rel}  ({os.path.getsize(p):,} bytes)")
        if fn.endswith(".xz"):
            print("  xz-compressed copy of the .jsonl next to it"); continue
        if fn.endswith(".jsonl"):
            rows = [json.loads(l) for l in open(p)]
            print(f"  JSONL, {len(rows)} records; fields:",
                  {k: type(v).__name__ for k, v in rows[0].items()})
            for r in rows[:2]:
                print("   - instruction:", short(r["instruction"]))
                print("     answer:", r["answer"])
        elif fn.endswith(".json"):
            d = json.load(open(p))
            print(f"  JSON {type(d).__name__} with {len(d)} entries")
            items = list(d.items())[:3] if isinstance(d, dict) else d[:2]
            for it in items:
                print("   -", short(it, 300))
        else:
            lines = open(p).read().splitlines()
            print(f"  text, {len(lines)} lines")
            for l in lines[:3]: print("   -", l)
