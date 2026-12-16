# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Compares re-timed runs with the archived runs they repeat (read-only): by request id, scores bit-identical,
gold/options/seed, row and meta keys, and (for complete runs) row count and id set; also reports median latency.
  uv run --offline --python 3.12 retime_verify.py raw_retime/smoke   # smoke rows vs archive
  uv run --offline --python 3.12 retime_verify.py raw_retime         # full re-time vs archive
Exit status 1 on any mismatch; a trailing __smoke is ignored when looking up the archived file.
"""
import glob, json, math, os, statistics, sys

ARCHIVES = {"clef-flash": "raw", "glide-9b": "raw_glide", "nemotron-decision-8b": "raw_nemotron"}


def model_of(base):
    stem = base.split("--", 1)[-1]
    return stem.split("__")[0]


def main(folder):
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(p for p in glob.glob(os.path.join(folder, "*.jsonl")))
    if not files:
        print(f"no .jsonl files in {folder}"); return 1
    fails, per_model = [], {}
    print(f"{'file':64} {'rows':>9} {'max|dscore|':>12} {'keys':>5} {'lat arch ms':>11} {'lat new ms':>10}")
    for p in files:
        base = os.path.basename(p)[:-6]
        arch_base = base[:-len("__smoke")] if base.endswith("__smoke") else base
        model = model_of(arch_base)
        arch_dir = ARCHIVES.get(model)
        if not arch_dir:
            fails.append(f"{base}: unknown model {model}"); continue
        ap = os.path.join(here, arch_dir, arch_base + ".jsonl")
        if not os.path.exists(ap):
            fails.append(f"{base}: archived file {arch_dir}/{arch_base}.jsonl not found"); continue
        new = [json.loads(l) for l in open(p)]
        old = {r["id"]: r for r in map(json.loads, open(ap))}
        old_rows = list(old.values())
        mx, keyok, lat_old, lat_new, missing = 0.0, True, [], [], 0
        for r in new:
            o = old.get(r["id"])
            if o is None:
                missing += 1; continue
            if list(r.keys()) != list(o.keys()):
                keyok = False
            for f in ("gold", "options", "seed"):
                if r[f] != o[f]:
                    fails.append(f"{base}: id {r['id']} field {f} differs")
            if len(r["scores"]) != len(o["scores"]) or not all(math.isfinite(v) for v in r["scores"]):
                fails.append(f"{base}: id {r['id']} score vector bad"); continue
            d = max(abs(a - b) for a, b in zip(r["scores"], o["scores"]))
            mx = max(mx, d)
            if r["scores"] != o["scores"]:
                fails.append(f"{base}: id {r['id']} scores not bit-identical (max diff {d:.3g})")
            lat_old.append(o["latency_s"]); lat_new.append(r["latency_s"])
        metap = p[:-6] + ".meta.json"
        complete = os.path.exists(metap)
        tag = f"{len(new)}/{len(old_rows)}" if complete else f"{len(new)}/{len(old_rows)}*"
        if missing:
            fails.append(f"{base}: {missing} ids not in the archived run")
        if complete and not base.endswith("__smoke"):
            if len(new) != len(old_rows) or {r['id'] for r in new} != set(old):
                fails.append(f"{base}: complete run but row count/ids differ from archive")
        if complete:
            ma = json.load(open(os.path.join(here, arch_dir, arch_base + ".meta.json")))
            mn = json.load(open(metap))
            if list(ma.keys()) != list(mn.keys()):
                keyok = False; fails.append(f"{base}: meta keys differ: {list(ma.keys())} vs {list(mn.keys())}")
            for f in ("name", "label", "task", "order", "repo", "backend", "seed", "n_options"):
                if ma.get(f) != mn.get(f):
                    fails.append(f"{base}: meta {f}: archived {ma.get(f)!r} vs new {mn.get(f)!r}")
        if not keyok:
            fails.append(f"{base}: row/meta key names or order differ from archive")
        la = statistics.median(lat_old) * 1000 if lat_old else float("nan")
        ln = statistics.median(lat_new) * 1000 if lat_new else float("nan")
        print(f"{base:64} {tag:>9} {mx:12.3g} {'ok' if keyok else 'BAD':>5} {la:11.0f} {ln:10.0f}")
        s = per_model.setdefault(model, [0, 0, 0.0])
        s[0] += 1; s[1] += len(new); s[2] = max(s[2], mx)
    print("(* = run not complete yet, compared on the ids present)")
    print("\nper model: files, rows compared, max abs score diff")
    for m, (nf, nr, mx) in sorted(per_model.items()):
        print(f"  {m:24} {nf:3d} files {nr:6d} rows  max|diff| = {mx:.3g}")
    if fails:
        print(f"\nVERIFY FAIL ({len(fails)} problems):")
        for f in fails[:40]:
            print("  - " + f)
        return 1
    print("\nVERIFY OK: all scores bit-identical, row/meta keys identical")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "raw_retime"))
