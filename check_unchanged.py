# /// script
# requires-python = ">=3.10"
# ///
"""Checks that old results.json values are unchanged under the same keys and old RESULTS.md lines survive or differ only by GLiDE content."""
import json, sys, difflib
old_dir, new_dir = sys.argv[1], sys.argv[2]
old, new = (json.load(open(f"{d}/results.json")) for d in (old_dir, new_dir))
def key_models(j): return {(m["task"], m["name"], m["k"]): m for m in j["models"]}
def key_hyb(j): return {(h["task"], h["name"], h["label"], h["llm"]): h for h in j["hybrid"]}
exc = []; cmp_n = 0
def walk(a, b, path):
    global cmp_n
    if isinstance(a, dict):
        if not isinstance(b, dict): exc.append((path, "type")); return
        for k in a:
            if k not in b: exc.append((path + "/" + str(k), "missing")); continue
            walk(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b): exc.append((path, "list len")); return
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]")
    else:
        cmp_n += 1
        if a != b and not (a != a and b != b): exc.append((path, f"{a!r} != {b!r}"))
for name, kf in (("models", key_models), ("hybrid", key_hyb)):
    o, n = kf(old), kf(new)
    for k in o:
        if k not in n: exc.append((f"{name}{k}", "entry missing")); continue
        walk(o[k], n[k], f"{name}{k}")
    print(f"{name}: old entries {len(o)}, new entries {len(n)}, added {sorted(set(n)-set(o))[:3]}... ({len(set(n)-set(o))})")
print(f"results.json: {cmp_n} old scalar values compared, {len(exc)} exceptions")
for e in exc[:20]: print("  EXC", e)
ol = open(f"{old_dir}/RESULTS.md").read().split("\n"); nl = open(f"{new_dir}/RESULTS.md").read().split("\n")
sm = difflib.SequenceMatcher(None, ol, nl, autojunk=False)
removed = []; added = []
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag in ("delete", "replace"): removed += [(i + 1, ol[i]) for i in range(i1, i2)]
    if tag in ("insert", "replace"): added += [nl[j] for j in range(j1, j2)]
print(f"RESULTS.md: old {len(ol)} lines, new {len(nl)} lines, old lines not found in order: {len(removed)}, added lines: {len(added)}")
for r in removed[:20]: print("  REMOVED", r)
nonglide = [l for l in added if l.strip() and not any(m in l.lower() for m in ("glide", "nemotron", "†"))]
print(f"added lines without GLiDE/Nemotron/† marker (blank lines excluded): {len(nonglide)}")
for l in nonglide[:20]: print("  ", l)
sys.exit(1 if exc or removed else 0)
