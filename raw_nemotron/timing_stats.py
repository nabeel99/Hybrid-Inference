import json, math, statistics as st
def load(p): return [json.loads(l) for l in open(p)]
p = "raw_nemotron/nemotron-decision-8b__8-bit__k20__seed0"
r = load(p + ".jsonl"); m = json.load(open(p + ".meta.json"))
L = sorted(x["latency_s"] for x in r)
print(f"rows={len(r)} wall_s={m['wall_s']:.1f} mean={st.mean(L):.4f} median={st.median(L):.4f} p95={L[int(.95*len(L))]:.4f} max={L[-1]:.3f} peak_gb={m['peak_memory_gb']:.2f}")
