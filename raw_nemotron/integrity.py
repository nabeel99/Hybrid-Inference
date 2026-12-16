# /// script
# requires-python = ">=3.10"
# ///
"""Integrity check of raw_nemotron/ against the Clef-flash 16-bit counterparts in raw/ (read-only)."""
import glob, json, math, os, re, sys
G, C = "raw_nemotron", "raw"
TAG = re.compile(r"(?:(banking77|boolq|sst5|clinc150)--)?(.+)__(.+)__k(\d+)__seed(\d+)$")
def rd(p): return [json.loads(l) for l in open(p)]
files = sorted(glob.glob(f"{G}/*.jsonl"))
print("| run | meta | rows | clef rows | ids= | gold= | option sets= | opt order= | NaN/inf | dup ids | len ok | status |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
bad = 0
for p in files:
    b = os.path.basename(p)[:-6]; m = TAG.match(b)
    task, name, lab, k, seed = (m.group(1) or "banking77"), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
    cname = name.replace("nemotron-decision-8b", "clef-flash")
    cp = f"{C}/{b.replace(name, cname, 1).replace('__8-bit__', '__16-bit__')}.jsonl"
    meta = os.path.exists(p[:-6] + ".meta.json")
    if meta:
        mj = json.load(open(p[:-6] + ".meta.json")); assert mj.get("backend") == "nemotron" and mj.get("label") == "8-bit" and mj.get("name") == name, (b, mj.get("backend"), mj.get("label"), mj.get("name"))
    g, c = rd(p), rd(cp)
    gi, ci = [r["id"] for r in g], [r["id"] for r in c]
    cm = {r["id"]: r for r in c}
    ids_eq = set(gi) == set(ci)
    gold_eq = ids_eq and all(r["gold"] == cm[r["id"]]["gold"] for r in g)
    set_eq = ids_eq and all(set(r["options"]) == set(cm[r["id"]]["options"]) for r in g)
    ord_eq = ids_eq and all(r["options"] == cm[r["id"]]["options"] for r in g)
    nonfin = sum(not math.isfinite(x) for r in g for x in r["scores"])
    dup = len(gi) - len(set(gi))
    lens = all(len(r["scores"]) == len(r["options"]) == k and r["seed"] == seed for r in g)
    ok = meta and len(g) == len(c) and ids_eq and gold_eq and set_eq and nonfin == 0 and dup == 0 and lens
    bad += not ok
    print(f"| {b} | {'yes' if meta else 'NO'} | {len(g)} | {len(c)} | {ids_eq} | {gold_eq} | {set_eq} | {ord_eq} | {nonfin} | {dup} | {lens} | {'OK' if ok else 'FAIL'} |")
print(f"\n{len(files)} runs, {bad} failures")
sys.exit(1 if bad or len(files) != 16 else 0)
