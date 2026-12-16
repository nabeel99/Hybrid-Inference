# /// script
# requires-python = ">=3.10"
# ///
"""Compares old (analysis/pre_retime) and new analysis output: only latency-derived values of the three re-timed models may differ.
  env -u PYTHONPATH uv run --python 3.12 check_retime_unchanged.py analysis/pre_retime analysis figures
Checks results.json scalars, RESULTS.md lines and tables_rq1/rq2.tex; tables_rq3/rq4 and fig*.png must be byte-identical. Exit 1 on any violation.
"""
import difflib, glob, json, os, re, sys

old_dir, new_dir = sys.argv[1], sys.argv[2]
fig_new = sys.argv[3] if len(sys.argv) > 3 else "figures"
fig_old = os.path.join(old_dir, "figures")
RETIMED = {("clef-flash", "16-bit"), ("glide-9b", "16-bit"), ("nemotron-decision-8b", "8-bit")}
LATKEYS = {"hybrid_time_s_5", "hybrid_time_s_10", "speedup_5", "speedup_10"}
bad = []
old, new = (json.load(open(f"{d}/results.json")) for d in (old_dir, new_dir))

n_cmp = n_exc = n_arch = 0
exc_paths = []


def walk(a, b, path, allowed):
    global n_cmp, n_exc
    if isinstance(a, dict):
        if not isinstance(b, dict):
            bad.append(f"{path}: type"); return
        for k in a:
            if k not in b:
                bad.append(f"{path}/{k}: missing in new"); continue
            walk(a[k], b[k], f"{path}/{k}", allowed or (k in allowed_keys))
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            bad.append(f"{path}: list length"); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", allowed)
    else:
        n_cmp += 1
        same = a == b or (a != a and b != b)
        if not same:
            if allowed:
                n_exc += 1; exc_paths.append(path)
            else:
                bad.append(f"{path}: {a!r} != {b!r}")


for sect, keyf, retimed in (
        ("models", lambda m: (m["task"], m["name"], m["k"]), None),
        ("hybrid", lambda h: (h["task"], h["name"], h["label"], h["llm"]), None)):
    o = {keyf(x): x for x in old[sect]}; n = {keyf(x): x for x in new[sect]}
    if set(o) != set(n):
        bad.append(f"{sect}: entry sets differ")
    for k, ov in o.items():
        nv = n[k]
        if sect == "models":
            for lab, met in ov["metrics"].items():
                allowed_keys = {"median_latency_ms"} if (k[1], lab) in RETIMED else set()
                walk({kk: vv for kk, vv in met.items()}, nv["metrics"][lab], f"models{k}/{lab}", False)
                # new archived key equals the old value for every label
                if nv["metrics"][lab]["median_latency_ms_archived"] != met["median_latency_ms"]:
                    bad.append(f"models{k}/{lab}: median_latency_ms_archived != old median_latency_ms")
                n_arch += 1
            top_o = {kk: vv for kk, vv in ov.items() if kk != "metrics"}
            allowed_keys = set(); walk(top_o, {kk: nv[kk] for kk in top_o}, f"models{k}", False)
        else:
            allowed_keys = LATKEYS if (k[1], k[2]) in RETIMED else set()
            walk(ov, nv, f"hybrid{k}", False)
            if (k[1], k[2]) in RETIMED:
                for key in LATKEYS:
                    if nv["metrics"][f"{key}_archived"] != ov["metrics"][key]:
                        bad.append(f"hybrid{k}: {key}_archived != old {key}")
                    n_arch += 1
            elif any(kk.endswith("_archived") for kk in nv["metrics"]):
                bad.append(f"hybrid{k}: unexpected *_archived keys on a non-re-timed model")
# the exception paths must be exactly latency-derived ones
for p in exc_paths:
    if not (p.endswith("median_latency_ms/value") or re.search(r"/(hybrid_time_s_(5|10)|speedup_(5|10))/(value|lo|hi)$", p)):
        bad.append(f"unexpected exception path {p}")
print(f"results.json: {n_cmp} old scalar values compared, {n_exc} differ (all latency-derived of the 3 re-timed models), "
      f"{n_arch} *_archived values equal to the old values")
print(f"  of which median_latency_ms: {sum(p.endswith('median_latency_ms/value') for p in exc_paths)}; hybrid time/speed-up value|lo|hi: "
      f"{sum(not p.endswith('median_latency_ms/value') for p in exc_paths)}")
for p in exc_paths:
    if "/models" in p:
        pass

ol = open(f"{old_dir}/RESULTS.md").read().split("\n"); nl = open(f"{new_dir}/RESULTS.md").read().split("\n")
start = next(i for i, l in enumerate(nl) if l.startswith("## Re-timing provenance"))
tail = nl[start:]; nl2 = nl[:start]
sm = difflib.SequenceMatcher(None, ol, nl2, autojunk=False)
ALLOWED_OLD = ("† GLiDE-9B timings", "† Nemotron-8B timings", "The decision model answers when", "Serial offline replay")
rowinfo = {"rq1": 0, "rq2": 0, "replay": 0}
removed_other, added_other = [], []


def cells(l):
    return [c.strip() for c in l.strip().strip("|").split(" | ")]


def check_row(o, n):
    co, cn = cells(o), cells(n)
    if len(co) != len(cn) or len(co) < 3:
        return None
    name = co[1] if len(co) == 9 else co[1]
    label = {9: co[2], 10: co[2], 8: co[2]}.get(len(co))
    idx = {9: {7}, 10: {9}, 8: {5, 7}}.get(len(co))
    mapn = {"Clef-flash 9B": "clef-flash", "GLiDE-9B": "glide-9b", "Nemotron-8B (8-bit)": "nemotron-decision-8b"}
    if idx is None or (mapn.get(name), label) not in RETIMED:
        return None
    for i, (a, b) in enumerate(zip(co, cn)):
        if i in idx:
            continue  # the latency / speed-up / hybrid-time cell may change; every other cell must be identical
        if a != b:
            return None
    return {9: "rq1", 10: "rq2", 8: "replay"}[len(co)]


for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        continue
    olds, news = ol[i1:i2], nl2[j1:j2]
    paired = []
    if tag == "replace" and len(olds) == len(news):
        for o, n in zip(olds, news):
            kind = check_row(o, n)
            if kind:
                rowinfo[kind] += 1
            else:
                paired.append((o, n))
    else:
        paired = list(zip(olds, news)) if len(olds) == len(news) else []
        if not paired:
            removed_other += olds; added_other += news; continue
    for o, n in paired:
        removed_other.append(o); added_other.append(n)
rem_bad = [l for l in removed_other if not l.startswith(ALLOWED_OLD)]
ADD_OK = ("First-stage timings of Clef-flash", "Order-flip runs and the RQ4 timings", "Nemotron-8B is a third-party",
          "The speed-up compares", "The ratio compares", "Latency in this table is the archived", "The decision model answers when",
          "Serial offline replay", "Order flips for GLiDE-9B", "Order flips for Nemotron-8B")
add_bad = [l for l in added_other if l.strip() and not l.startswith(ADD_OK)]
print(f"RESULTS.md: old {len(ol)} lines, new {len(nl)} lines; table rows changed only in the latency/speed cells: "
      f"RQ1 {rowinfo['rq1']}, RQ2 {rowinfo['rq2']}, replay {rowinfo['replay']}")
print(f"  other removed old lines: {len(removed_other)} (allowed note/description lines), unexpected: {len(rem_bad)}")
print(f"  other added lines: {len(added_other)} non-blank, unexpected: {len(add_bad)}; new provenance/drift section: {len(tail)} lines at the end")
for l in rem_bad[:10]:
    bad.append("unexpected removed line: " + l[:120])
for l in add_bad[:10]:
    bad.append("unexpected added line: " + l[:120])
if not any("Time = decision-model time" in l and "re-timed" in l for l in nl2):
    bad.append("RQ2 'Time =' sentence lacks the re-timed wording")

def tex_diff(f, cols):
    a = open(f"{old_dir}/{f}").read().split("\n"); b = open(f"{new_dir}/{f}").read().split("\n")
    if len(a) != len(b):
        bad.append(f"{f}: line count differs"); return 0
    n = 0
    for x, y in zip(a, b):
        if x != y:
            cx, cy = x.split("&"), y.split("&")
            if len(cx) != len(cy) or any(c1 != c2 for i, (c1, c2) in enumerate(zip(cx, cy)) if i != cols):
                bad.append(f"{f}: differs outside column {cols}: {x} -> {y}")
            elif not any(m in x for m in ("Clef-flash", "GLiDE-9B", "Nemotron-8B")):
                bad.append(f"{f}: changed row is not a re-timed model: {x}")
            n += 1
    return n


n1 = tex_diff("tables_rq1.tex", 4); n2 = tex_diff("tables_rq2.tex", 5)
print(f"tables_rq1.tex: {n1} lines changed (latency column only); tables_rq2.tex: {n2} lines changed (speed-up column only)")
for f in ("tables_rq3.tex", "tables_rq4.tex", "tables_rq4_routing.tex"):
    same = open(f"{old_dir}/{f}", "rb").read() == open(f"{new_dir}/{f}", "rb").read()
    print(f"{f}: {'byte-identical' if same else 'DIFFERENT'}")
    if not same:
        bad.append(f"{f} differs")
pngs = sorted(os.path.basename(p) for p in glob.glob(f"{fig_old}/fig*.png"))
for p in pngs:
    same = open(f"{fig_old}/{p}", "rb").read() == open(f"{fig_new}/{p}", "rb").read()
    if not same:
        bad.append(f"{p} differs")
print(f"figures: {len(pngs)} PNGs, byte-identical: {len(pngs) - sum(1 for b in bad if b.endswith('differs') and b.startswith('fig'))}")
print("ACCEPTANCE (a): " + ("PASS" if not bad else f"FAIL ({len(bad)} problems)"))
for b in bad[:30]:
    print("  -", b)
sys.exit(1 if bad else 0)
