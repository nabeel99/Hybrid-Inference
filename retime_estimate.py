# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Estimate the wall time of run_retime.sh from the archived runs (read-only).
Per-run request time = meta wall_s, except Clef BANKING77 whose meta wall_s is ~0 (the run was resumed when its
meta was written): there the sum of the stored per-request latencies is used (it equals wall_s to <0.5 s elsewhere)."""
import json, os
D = {"clef-flash": ("raw", ""), "glide-9b": ("raw_glide", ""), "nemotron-decision-8b": ("raw_nemotron", "")}
LABEL = {"clef-flash": "16-bit", "glide-9b": "16-bit", "nemotron-decision-8b": "8-bit"}
K = {"banking77": 20, "boolq": 2, "sst5": 5, "clinc150": 20}
OVERHEAD_LOAD_S = 30      # uv start + model load + warm-up per run (smoke: 4-5 s warm cache; 30 s allows a cold 16 GB load)
OVERHEAD_GATE_S = 45      # 20 s CPU sample + checks + 2 condition snapshots per run
tot = {m: 0.0 for m in D}; rows = []
for task, seed in [("banking77", 0), ("banking77", 1), ("banking77", 2), ("boolq", 0), ("sst5", 0),
                   ("clinc150", 0), ("clinc150", 1), ("clinc150", 2)]:
    for m, (d, _) in D.items():
        stem = f"{m}__{LABEL[m]}__k{K[task]}__seed{seed}"
        if task != "banking77": stem = f"{task}--{stem}"
        meta = json.load(open(f"{d}/{stem}.meta.json"))
        lat = sum(json.loads(l)["latency_s"] for l in open(f"{d}/{stem}.jsonl"))
        w = meta["wall_s"] if meta["wall_s"] > 1 else lat
        tot[m] += w; rows.append((task, seed, m, meta["n_items"], w))
for r in rows: print(f"{r[0]:9} s{r[1]} {r[2]:22} n={r[3]:5} {r[4]:7.1f} s")
n = len(rows); req = sum(tot.values())
print()
for m, v in tot.items(): print(f"{m:22} {v/60:6.1f} min of requests")
print(f"24 runs request time {req/60:.1f} min ({req/3600:.2f} h)")
print(f"+ load/warm-up {n*OVERHEAD_LOAD_S/60:.0f} min + gate/snapshots {n*OVERHEAD_GATE_S/60:.0f} min "
      f"= {(req + n*(OVERHEAD_LOAD_S+OVERHEAD_GATE_S))/3600:.2f} h expected; "
      f"+ up to ~2 min/run load-average settling = {(req + n*(OVERHEAD_LOAD_S+OVERHEAD_GATE_S+120))/3600:.2f} h worst case")
