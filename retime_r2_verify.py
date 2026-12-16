# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Independent re-computation of the re-timed numbers (does not import analyze.py): median latency, hybrid time and
speed-up at alpha 5%/10%, drift table and caveat notes, checked against results.json and RESULTS.md.
  env -u PYTHONPATH uv run --python 3.12 retime_r2_verify.py [--analysis analysis]
Reads raw_retime/, raw/, raw_glide/, raw_nemotron/ and llm/. Exit status 1 on any mismatch.
"""
import argparse, glob, json, math, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--analysis", default="analysis")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = {"clef-flash": "raw", "glide-9b": "raw_glide", "nemotron-decision-8b": "raw_nemotron"}
MODELS = [("clef-flash", "16-bit", "Clef-flash 9B"), ("glide-9b", "16-bit", "GLiDE-9B"),
          ("nemotron-decision-8b", "8-bit", "Nemotron-8B (8-bit)")]
TASKS = {"banking77": "BANKING77 intents", "boolq": "BoolQ yes/no", "sst5": "SST-5 sentiment", "clinc150": "CLINC150 intents + OOS"}
K = {"banking77": 20, "boolq": 2, "sst5": 5, "clinc150": 20}
SEEDS = {"banking77": (0, 1, 2), "boolq": (0,), "sst5": (0,), "clinc150": (0, 1, 2)}
LLM = "qwen3-30b-a3b"
checks = {"n": 0}
fails = []


def check(ok, msg):
    checks["n"] += 1
    if not ok:
        fails.append(msg)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def stem(task, name, label, seed):
    return f"{'' if task == 'banking77' else task + '--'}{name}__{label}__k{K[task]}__seed{seed}"


def rows_of(path):
    return [json.loads(l) for l in open(path)]


GRID = np.exp(np.linspace(np.log(0.02), np.log(50.0), 900))


def softmax(S, T):
    Z = S / T
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def best_T(S, y):
    best_v, best_t = None, 1.0
    for T in GRID:
        P = softmax(S, T)
        nll = -np.mean(np.log(np.maximum(P[np.arange(len(y)), y], 1e-300)))
        if best_v is None or nll < best_v:
            best_v, best_t = nll, T
    return float(best_t)


def threshold(conf, corr, alpha):
    order = np.argsort(-conf, kind="stable")
    c, e = conf[order], np.cumsum(1 - corr[order])
    thr = float("inf")
    for i in range(len(c)):
        if i + 1 < len(c) and c[i + 1] == c[i]:
            continue                                  # only cut between distinct confidence values
        if (e[i] + 1) / (i + 2) <= alpha:
            thr = float(c[i])
    return thr


def prepare(rows):
    rows = sorted(rows, key=lambda r: r["id"])
    opts = rows[0]["options"]
    ids = [r["id"] for r in rows]
    S = np.array([r["scores"] for r in rows], dtype=float)
    S[~np.isfinite(S)] = -1e4
    y = np.array([opts.index(r["gold"]) for r in rows])
    lat = np.array([r.get("latency_s", np.nan) for r in rows], dtype=float)
    return ids, S, y, lat


def calib_mask(ids, y):
    cal = np.zeros(len(ids), bool)
    for c in sorted(set(y.tolist())):
        members = sorted(np.where(y == c)[0].tolist(), key=lambda i: ids[i])
        for j, i in enumerate(members):
            if j % 2 == 0:
                cal[i] = True
    return cal


def hybrid_point(first_rows, llm_rows):
    """-> {alpha: (hybrid_time_s, speedup)} and llm_time_s, pooled over the given seeds (lists of rows per seed)."""
    tot_llm, th = 0.0, {0.05: 0.0, 0.10: 0.0}
    for rows, L in zip(first_rows, llm_rows):
        ids, S, y, lat = prepare(rows)
        cal = calib_mask(ids, y)
        T = best_T(S[cal], y[cal])
        P = softmax(S, T)
        conf, corr = P.max(axis=1), (P.argmax(axis=1) == y).astype(float)
        test = [i for i in range(len(ids)) if (not cal[i]) and ids[i] in L]
        llat = np.array([L[ids[i]]["latency_s"] for i in test])
        tot_llm += float(llat.sum())
        for a in th:
            thr = threshold(conf[cal], corr[cal], a)
            acc = np.array([conf[i] >= thr for i in test])
            th[a] += float(np.nansum(lat[test])) + float(llat[~acc].sum())
    return {a: (th[a], tot_llm / th[a]) for a in th}, tot_llm


def main():
    out = args.analysis
    res = json.load(open(os.path.join(out, "results.json")))
    md = open(os.path.join(out, "RESULTS.md")).read()
    mdl = md.split("\n")
    llm = {}
    for t in TASKS:
        for s in SEEDS[t]:
            p = os.path.join(HERE, "llm", f"{'' if t == 'banking77' else t + '--'}{LLM}__llm__k{K[t]}__seed{s}.jsonl")
            llm[(t, s)] = {r["id"]: r for r in rows_of(p)}
    jm = {(m["task"], m["name"], m["k"]): m for m in res["models"]}
    jh = {(h["task"], h["name"], h["label"]): h for h in res["hybrid"]}

    def section(prefix):
        i = next(j for j, l in enumerate(mdl) if l.startswith(prefix))
        k = next((j for j in range(i + 1, len(mdl)) if mdl[j].startswith("## ")), len(mdl))
        return mdl[i:k]

    SEC = {9: section("## RQ1"), 10: section("## RQ2"), 8: section("## Supplement: Calls avoided vs elapsed time")}

    def cells(prefix_cells, n):
        return [l for l in SEC[n] if l.startswith("| ") and len(l.split(" | ")) == n and all(c in l for c in prefix_cells)]

    per_run = {}
    for name, label, nice in MODELS:
        for t in TASKS:
            new_rows, old_rows = [], []
            for s in SEEDS[t]:
                nr = rows_of(os.path.join(HERE, "raw_retime", stem(t, name, label, s) + ".jsonl"))
                orr = rows_of(os.path.join(HERE, ARCH[name], stem(t, name, label, s) + ".jsonl"))
                # scores bit-identical, by id
                od = {r["id"]: r for r in orr}
                ok = len(nr) == len(orr) and {r["id"] for r in nr} == set(od) and all(
                    r["scores"] == od[r["id"]]["scores"] and r["gold"] == od[r["id"]]["gold"] and r["options"] == od[r["id"]]["options"]
                    for r in nr)
                check(ok, f"{t} {name} seed {s}: scores/gold/options differ from the archive")
                new_rows.append(nr); old_rows.append(orr)
                per_run[(name, t, s)] = (float(np.median([r["latency_s"] for r in nr])) * 1000,
                                         float(np.nanmedian([r.get("latency_s", np.nan) for r in orr])) * 1000)
            lat_new = np.median(np.array([r["latency_s"] for rs in new_rows for r in rs])) * 1000
            lat_old = np.nanmedian(np.array([r.get("latency_s", np.nan) for rs in old_rows for r in rs])) * 1000
            m = jm[(t, name, K[t])]["metrics"][label]
            check(close(m["median_latency_ms"]["value"], lat_new), f"median_latency_ms {t} {name}: json {m['median_latency_ms']['value']} vs {lat_new}")
            check(close(m["median_latency_ms_archived"]["value"], lat_old), f"median_latency_ms_archived {t} {name}")
            row = [l for l in cells([f"| {TASKS[t]} |", f"| {nice} |", f"| {label} |"], 9)]
            check(len(row) == 1, f"RQ1 row {t} {name}: {len(row)} rows found")
            if row:
                cell = row[0].split(" | ")[7]
                check(cell == f"{lat_new:.0f}", f"RQ1 RESULTS.md latency {t} {name}: {cell!r} vs {lat_new:.0f}")
            Ls = [llm[(t, s)] for s in SEEDS[t]]
            pn, llm_time = hybrid_point(new_rows, Ls)
            po, llm_time2 = hybrid_point(old_rows, Ls)
            h = jh[(t, name, label)]["metrics"]
            check(close(h["llm_time_s"]["value"], llm_time) and close(llm_time, llm_time2), f"llm_time_s {t} {name}")
            for a, ak in ((0.05, 5), (0.10, 10)):
                check(close(h[f"hybrid_time_s_{ak}"]["value"], pn[a][0]), f"hybrid_time_s_{ak} {t} {name}: json {h[f'hybrid_time_s_{ak}']['value']} vs {pn[a][0]}")
                check(close(h[f"speedup_{ak}"]["value"], pn[a][1]), f"speedup_{ak} {t} {name}: json {h[f'speedup_{ak}']['value']} vs {pn[a][1]}")
                check(close(h[f"hybrid_time_s_{ak}_archived"]["value"], po[a][0]), f"hybrid_time_s_{ak}_archived {t} {name}")
                check(close(h[f"speedup_{ak}_archived"]["value"], po[a][1]), f"speedup_{ak}_archived {t} {name}")
                # RESULTS.md: RQ2 speed-up cell and replay hybrid-time / ratio cells
                r2 = cells([f"| {TASKS[t]} |", f"| {nice} |", f"| {label} |", f"| {int(a * 100)}% |"], 10)
                check(len(r2) == 1, f"RQ2 row {t} {name} {ak}%: {len(r2)} rows")
                if r2:
                    c = r2[0].rstrip(" |").split(" | ")[9]
                    check(c == f"{pn[a][1]:.2f}", f"RQ2 speed-up {t} {name} {ak}%: {c!r} vs {pn[a][1]:.2f}")
                rp = cells([f"| {TASKS[t]} |", f"| {nice} |", f"| {label} |", f"| {int(a * 100)}% |"], 8)
                check(len(rp) == 1, f"replay row {t} {name} {ak}%: {len(rp)} rows")
                if rp:
                    c = rp[0].rstrip(" |").split(" | ")
                    check(c[5] == f"{pn[a][0]:.3f}" and c[7] == f"{pn[a][1]:.2f}" and c[6] == f"{llm_time:.3f}",
                          f"replay {t} {name} {ak}%: {c[5:8]} vs {pn[a][0]:.3f}, {llm_time:.3f}, {pn[a][1]:.2f}")
    # Clef 4-bit rows keep archived timings (RQ2 + replay), RQ4 table keeps archived Clef latencies
    for t in TASKS:
        if t != "banking77":
            continue
        rows4 = [rows_of(os.path.join(HERE, "raw", stem(t, "clef-flash", "4-bit", s) + ".jsonl")) for s in SEEDS[t]]
        p4, lt = hybrid_point(rows4, [llm[(t, s)] for s in SEEDS[t]])
        h4 = jh[(t, "clef-flash", "4-bit")]["metrics"]
        for a, ak in ((0.05, 5), (0.10, 10)):
            check(close(h4[f"speedup_{ak}"]["value"], p4[a][1]) and close(h4[f"hybrid_time_s_{ak}"]["value"], p4[a][0]), f"Clef 4-bit {ak}% hybrid not archived")
        for lab in ("16-bit", "8-bit", "4-bit"):
            lat = np.nanmedian(np.array([r.get("latency_s", np.nan) for s in SEEDS[t] for r in rows_of(os.path.join(HERE, "raw", stem(t, "clef-flash", lab, s) + ".jsonl"))])) * 1000
            m = jm[(t, "clef-flash", 20)]["metrics"][lab]
            check(close(m["median_latency_ms_archived"]["value"], lat), f"RQ4 Clef {lab} archived latency")
            if lab != "16-bit":
                check(close(m["median_latency_ms"]["value"], lat), f"Clef {lab} median_latency_ms must stay archived")
            rq4 = [l for l in mdl if l.startswith(f"| {lab} | ") and len(l.split(" | ")) == 10]
            check(any(l.split(" | ")[8] == f"{lat:.0f}" for l in rq4), f"RQ4 RESULTS.md Clef {lab} latency cell {lat:.0f} not found")
    for name, label, nice in MODELS:
        v = [per_run[(name, t, s)][0] for t in TASKS for s in SEEDS[t]]
        r = [per_run[(name, t, s)][0] / per_run[(name, t, s)][1] for t in TASKS for s in SEEDS[t]]
        names = {"clef-flash": "Clef-flash 16-bit", "glide-9b": "GLiDE-9B 16-bit", "nemotron-decision-8b": "Nemotron-8B 8-bit"}
        row = [l for l in mdl if l.startswith(f"| {names[name]} | ") and len(l.split(" | ")) == 9]
        check(len(row) == 1, f"drift row {name}")
        if row:
            c = row[0].split(" | ")
            check(c[1] == f"{min(v):.1f}" and c[2] == f"{max(v):.1f}" and c[3] == f"{max(v) / min(v):.3f}", f"drift min/max/ratio {name}: {c[1:4]}")
            check(c[7] == f"{min(r):.3f}" and c[8].rstrip(" |") == f"{max(r):.3f}", f"drift ratio min/max {name}")
        d = res["retime"]["drift"][name]
        check(len(d) == 8 and close(min(x["median_ms"] for x in d), min(v)) and close(max(x["median_ms"] for x in d), max(v)), f"results.json drift {name}")
    note = "First-stage timings of Clef-flash 16-bit, GLiDE-9B and Nemotron-8B were re-measured in one quiet session"
    check(sum(1 for l in mdl if l.startswith(note)) == 3, f"re-time note should appear 3x (RQ1, RQ2, replay), found {sum(1 for l in mdl if l.startswith(note))}")
    check(all("(2026-12-16, `raw_retime/conditions.log`); fallback-LLM (LLM-only) times are archived from the original session." in l for l in mdl if l.startswith(note)), "note wording/date")
    check("†" not in md, "dagger still present in RESULTS.md")
    for f in glob.glob(os.path.join(out, "tables_*.tex")):
        check("†" not in open(f).read(), f"dagger in {f}")
    check(sum(1 for l in mdl if l.startswith("Nemotron-8B is a third-party 8-bit MLX quantisation, not the vendor's BF16 release.")) >= 2, "NEMO_NOTE missing")
    check(sum(1 for l in mdl if l.startswith("Latency in this table is the archived original-session timing")) == 1, "RQ4 archived-timing note")
    check(any(l.startswith("Order-flip runs and the RQ4 timings below are unchanged archive values") for l in mdl), "RQ1 archive/RQ4 note")
    check(any("Time = decision-model time" in l and "re-timed, LLM times archived" in l for l in mdl), "RQ2 'Time =' wording")
    check(any("Serial offline replay" in l and "re-timed, fallback times archived" in l for l in mdl), "replay description wording")
    prov = [l for l in mdl if l.startswith("**Provenance:**")]
    check(len(prov) == 1 and "24 canonical runs" in prov[0] and "limit 3.0" in prov[0] and "Max Hermes CPU" in prov[0], "provenance line (runs, 3.0 load limit, Hermes CPU)")
    check(any(l.startswith("Excursions:") for l in mdl), "excursion summary missing")
    print(f"{checks['n']} checks, {len(fails)} failures")
    for f in fails[:40]:
        print("  FAIL:", f)
    print("VERIFY OK" if not fails else f"VERIFY FAIL ({len(fails)})")
    return 1 if fails else 0


sys.exit(main())
