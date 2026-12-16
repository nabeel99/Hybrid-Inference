"""Scale archived Clef-flash 16-bit per-task latencies by the Nemotron/Clef BANKING77 ratio."""
import json, datetime as dt
def lat(p): return [json.loads(l)["latency_s"] for l in open(p)]
mean = lambda v: sum(v) / len(v)
g = mean(lat("raw_nemotron/nemotron-decision-8b__8-bit__k20__seed0.jsonl"))
ratio = g / mean(lat("raw/clef-flash__16-bit__k20__seed0.jsonl"))
total = 0
for task, k, seeds in (("banking77", 20, 3), ("boolq", 2, 1), ("sst5", 5, 1), ("clinc150", 20, 3)):
    stem = "" if task == "banking77" else task + "--"
    rows = sum((lat(f"raw/{stem}clef-flash__16-bit__k{k}__seed{s}.jsonl") for s in range(seeds)), [])
    sec = mean(rows) * ratio * len(rows) * 2
    total += sec
    print(f"{task}: rows={2*len(rows)} est_s_per_row={mean(rows)*ratio:.3f} est_h={sec/3600:.2f}")
rest = total - g * 800
print(f"ratio={ratio:.3f} total_h={total/3600:.2f} remaining_h={rest/3600:.2f} ETA={dt.datetime.now()+dt.timedelta(seconds=rest+180):%F %H:%M}")
