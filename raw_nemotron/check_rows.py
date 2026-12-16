"""Compare Nemotron smoke rows with archived Clef-flash (and GLiDE) rows (read-only, stdlib)."""
import json, math
def load(p): return [json.loads(l) for l in open(p)]
for o in ("", "-rev"):
    n = load(f"raw_nemotron/smoke/nemotron-decision-8b{o}__8-bit__k20__seed0__smoke.jsonl")
    c = load(f"raw/clef-flash{o}__16-bit__k20__seed0.jsonl")[:20]
    g = load(f"raw_glide/smoke/glide-9b{o}__16-bit__k20__seed0__smoke.jsonl")
    nm = json.load(open(f"raw_nemotron/smoke/nemotron-decision-8b{o}__8-bit__k20__seed0__smoke.meta.json"))
    cm = json.load(open(f"raw/clef-flash{o}__16-bit__k20__seed0.meta.json"))
    print(o or "canonical", "rows", len(n))
    print("  row keys equal:", set(n[0]) == set(c[0]), sorted(n[0]), "| meta keys equal:", set(nm) == set(cm), "| meta backend:", nm["backend"], "vs", cm["backend"])
    print("  ids/gold/options equal:", all((a["id"], a["gold"], a["options"]) == (b["id"], b["gold"], b["options"]) for a, b in zip(n, c)))
    for name, rows in (("nemotron", n), ("clef", c), ("glide", g)):
        z = [sum(math.exp(s) for s in r["scores"]) for r in rows]
        acc = sum(r["options"][max(range(len(r["scores"])), key=r["scores"].__getitem__)] == r["gold"] for r in rows)
        lat = sorted(r["latency_s"] for r in rows)
        print(f"  {name}: finite={all(math.isfinite(s) and s <= 1e-9 for r in rows for s in r['scores'])} "
              f"sum_exp=[{min(z):.8f},{max(z):.8f}] min_score={min(min(r['scores']) for r in rows):.2f} correct={acc}/20 median_latency_s={lat[10]:.3f} max={lat[-1]:.3f}")
