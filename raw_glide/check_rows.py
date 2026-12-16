"""Compare GLiDE smoke rows with archived Clef-flash rows (read-only, stdlib)."""
import json, math
def load(p): return [json.loads(l) for l in open(p)]
for o in ("", "-rev"):
    g = load(f"raw_glide/smoke/glide-9b{o}__16-bit__k20__seed0__smoke.jsonl")
    c = load(f"raw/clef-flash{o}__16-bit__k20__seed0.jsonl")[:20]
    gm = json.load(open(f"raw_glide/smoke/glide-9b{o}__16-bit__k20__seed0__smoke.meta.json"))
    cm = json.load(open(f"raw/clef-flash{o}__16-bit__k20__seed0.meta.json"))
    print(o or "canonical", "rows", len(g))
    print("  row keys equal:", set(g[0]) == set(c[0]), sorted(g[0]), "| meta keys equal:", set(gm) == set(cm))
    print("  ids/gold/options equal:", all((a["id"], a["gold"], a["options"]) == (b["id"], b["gold"], b["options"]) for a, b in zip(g, c)))
    for name, rows in (("glide", g), ("clef", c)):
        z = [sum(math.exp(s) for s in r["scores"]) for r in rows]
        acc = sum(r["options"][max(range(len(r["scores"])), key=r["scores"].__getitem__)] == r["gold"] for r in rows)
        lat = sorted(r["latency_s"] for r in rows)
        print(f"  {name}: finite={all(math.isfinite(s) and s <= 1e-9 for r in rows for s in r['scores'])} "
              f"sum_exp=[{min(z):.8f},{max(z):.8f}] correct={acc}/20 median_latency_s={lat[10]:.3f} max={lat[-1]:.3f}")
