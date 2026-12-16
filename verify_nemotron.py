# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Independent check of the Nemotron-8B numbers in RESULTS.md (does not import analyze.py): recomputes accuracy, ECE,
latency, flips, gate coverage/error and hybrid-minus-fallback estimates from raw_nemotron/ and llm/.
Usage: verify_nemotron.py [--raw-retime DIR|none] RESULTS.md [results.json] [raw_nemotron_dir] [llm_dir] [llm_name]
First-stage latency comes from raw_retime/ (default: beside raw_nemotron_dir, as in analyze.py); "none" uses the
archived latencies in raw_nemotron/. Latency-dependent checks: median latency, speed-up, hybrid and LLM-only time.
Counts must match exactly, percentages the printed rounding; against results.json points agree to 1e-9. A missing row is a FAIL."""
import json, math, re, statistics, sys
import numpy as np

import os
argv, RT = [], None
_it = iter(sys.argv[1:])
for _a in _it:
    if _a == "--raw-retime":
        RT = next(_it, None)
        if RT is None: sys.exit("--raw-retime needs a directory or 'none'")
    elif _a.startswith("--raw-retime="): RT = _a.split("=", 1)[1]
    else: argv.append(_a)
md_path = argv[0]
js_path = argv[1] if len(argv) > 1 and argv[1] != "-" else None
G = argv[2] if len(argv) > 2 else "raw_nemotron"
LLMD = argv[3] if len(argv) > 3 else "llm"
LLMN = argv[4] if len(argv) > 4 else "qwen3-30b-a3b"
if RT is None: RT = os.path.join(os.path.dirname(os.path.abspath(G)), "raw_retime")
if RT != "none" and not os.path.isdir(RT): sys.exit(f"{RT} not found (pass --raw-retime none to use the archived timings)")
NAME, DISP, LAB = "nemotron-decision-8b", "Nemotron-8B (8-bit)", "8-bit"
TASKS = [("banking77", 20, "BANKING77 intents", 3), ("boolq", 2, "BoolQ yes/no", 1),
         ("sst5", 5, "SST-5 sentiment", 1), ("clinc150", 20, "CLINC150 intents + OOS", 3)]
fails, checks = [], 0


def chk(label, got, want, ok=None):
    global checks
    checks += 1
    if not ((got == want) if ok is None else ok):
        fails.append(f"{label}: recomputed {got} vs reported {want}")


def path(task, k, seed, rev, d=None):
    pre = "" if task == "banking77" else f"{task}--"
    return f"{d or G}/{pre}{NAME}{'-rev' if rev else ''}__{LAB}__k{k}__seed{seed}.jsonl"


def read(p):
    return sorted((json.loads(l) for l in open(p)), key=lambda r: r["id"])


def latencies(task, k, seed, rows):
    """First-stage latency per row (seconds), in the order of rows: re-timed run if RT is set, else archived."""
    if RT == "none":
        return np.array([r["latency_s"] for r in rows], dtype=float)
    p = path(task, k, seed, False, RT)
    if not os.path.exists(p): sys.exit(f"missing re-timed run {p}")
    d = {r["id"]: r["latency_s"] for r in map(json.loads, open(p))}
    if set(d) != {r["id"] for r in rows}: sys.exit(f"{p}: request ids differ from the archived run")
    return np.array([d[r["id"]] for r in rows], dtype=float)


def softmax(S, T=1.0):
    Z = S / T; Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


def ece15(conf, corr):
    edges = np.linspace(0, 1, 16); e = 0.0
    for b in range(15):
        m = (conf <= edges[1]) if b == 0 else ((conf > edges[b]) & (conf <= edges[b + 1]))
        if m.any(): e += m.sum() / len(conf) * abs(corr[m].mean() - conf[m].mean())
    return e


TG = np.exp(np.linspace(math.log(0.02), math.log(50.0), 900))


def fit_T(S, y):
    best, bt = float("inf"), 1.0
    for T in TG:
        nll = -np.mean(np.log(softmax(S, T)[np.arange(len(y)), y]))
        if nll < best: best, bt = nll, T
    return bt


def threshold(conf, corr, alpha):
    o = np.argsort(-conf, kind="stable"); c = conf[o]; wrong = np.cumsum(1 - corr[o]); thr = float("inf")
    for i in range(len(c)):
        if i + 1 < len(c) and c[i + 1] == c[i]: continue
        if (wrong[i] + 1) / (i + 2) <= alpha: thr = c[i]
    return thr


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


md = open(md_path).read().split("\n")
js = json.load(open(js_path)) if js_path else None


def cells(line): return [c.strip() for c in line.strip().strip("|").split(" | ")]


def first(c): return float(re.match(r"[+-]?[\d.]+", c.replace("†", "")).group())


def find(label, pred, start=0, stop=None):
    """First table row (as cells) satisfying pred within md[start:stop]; FAIL (not crash) if absent."""
    for l in md[start:stop]:
        if l.startswith("|") and pred(l):
            return cells(l)
    global checks
    checks += 1
    fails.append(f"{label}: row not found in {md_path}")
    return None


def section(title):
    i = next((j for j, l in enumerate(md) if l.startswith(title)), None)
    if i is None:
        return None, None
    j = next((j for j in range(i + 1, len(md)) if md[j].startswith("## ")), len(md))
    return i, j


rq1_i, rq1_j = section("## RQ1:")
rq2_i, rq2_j = section("## RQ2:")
set_i, set_j = section("## Supplement: Target misses")
scope_i, scope_j = section("## Supplement: CLINC150 in-scope")
seed_i, seed_j = section("## Supplement: Per-seed")
time_i, time_j = section("## Supplement: Calls avoided vs elapsed time")
pair_i, pair_j = section("## Supplement: Paired")
flip_i, flip_j = section("## Nemotron-8B option-order flips")
for nm, i in (("RQ1", rq1_i), ("targets", set_i), ("scope", scope_i), ("per-seed", seed_i), ("paired", pair_i), ("RQ2", rq2_i), ("time", time_i), ("flips", flip_i)):
    chk(f"section {nm} present", i is not None, True)

llm = {}
for s in range(3):
    try:
        llm[s] = {r["id"]: r for r in map(json.loads, open(f"{LLMD}/clinc150--{LLMN}__llm__k20__seed{s}.jsonl"))}
    except FileNotFoundError:
        pass


def llm_for(task, k, s):
    try:
        pre = "" if task == "banking77" else f"{task}--"
        return {r["id"]: r for r in map(json.loads, open(f"{LLMD}/{pre}{LLMN}__llm__k{k}__seed{s}.jsonl"))}
    except FileNotFoundError:
        return None


for task, k, nice, nseeds in TASKS:
    corr_all, conf_raw, conf_rec, lats = [], [], [], []
    gate = {a: [0, 0, 0] for a in (0.05, 0.10)}                 # accepted, errors, n
    scope = {a: {} for a in (0.05, 0.10)}                       # group -> [n, accepted, errors, hybrid, llm]
    seedtab = {a: {} for a in (0.05, 0.10)}                     # seed -> [n, accepted, errors, hybrid, llm]
    tm = {a: [0.0, 0.0, 0.0, 0, 0] for a in (0.05, 0.10)}       # first-stage s, LLM-only s, deferred LLM s, avoided, n
    flips = tot = 0; fl_seed = {}
    for s in range(nseeds):
        rows = read(path(task, k, s, False))
        opts = rows[0]["options"]
        ids = [r["id"] for r in rows]
        y = np.array([opts.index(r["gold"]) for r in rows]); S = np.array([r["scores"] for r in rows])
        lat = latencies(task, k, s, rows)
        lats += lat.tolist()
        cal = np.zeros(len(rows), bool)
        for c in sorted(set(y.tolist())):
            idx = sorted([i for i in range(len(rows)) if y[i] == c], key=lambda i: ids[i])
            for j in idx[::2]: cal[j] = True
        test = ~cal
        T = fit_T(S[cal], y[cal])
        Pt = softmax(S, T); Pr = softmax(S, 1.0)
        pred = Pr.argmax(1)
        corr = (pred == y).astype(float)
        corr_all.append(corr[test]); conf_raw.append(Pr.max(1)[test]); conf_rec.append(Pt.max(1)[test])
        L = llm_for(task, k, s)
        lc = np.array([float(L[ids[i]]["pred"] == y[i]) if L and ids[i] in L else np.nan for i in range(len(rows))])
        ll = np.array([float(L[ids[i]]["latency_s"]) if L and ids[i] in L else np.nan for i in range(len(rows))])
        for a in gate:
            thr = threshold(Pt.max(1)[cal], corr[cal], a)
            acc = (Pt.max(1) >= thr) & test
            gate[a][0] += int(acc.sum()); gate[a][1] += int((1 - corr[acc]).sum()); gate[a][2] += int(test.sum())
            if L:
                tl = test & ~np.isnan(lc)
                hyb = np.where(acc, corr, lc)
                seedtab[a][s] = [int(tl.sum()), int((acc & tl).sum()), int((1 - corr[acc & tl]).sum()),
                                 int(hyb[tl].sum()), int(lc[tl].sum())]
                t = tm[a]; t[0] += float(lat[tl].sum()); t[1] += float(ll[tl].sum()); t[2] += float(ll[tl & ~acc].sum())
                t[3] += int((acc & tl).sum()); t[4] += int(tl.sum())
                if task == "clinc150":
                    oos = opts.index("oos")
                    for g, m in (("In-scope", y != oos), ("OOS", y == oos)):
                        d = scope[a].setdefault(g, [0, 0, 0, 0, 0]); mm = tl & m
                        d[0] += int(mm.sum()); d[1] += int((acc & mm).sum()); d[2] += int((1 - corr[acc & mm]).sum())
                        d[3] += int(hyb[mm].sum()); d[4] += int(lc[mm].sum())
        rev = {r["id"]: int(np.argmax(r["scores"])) for r in read(path(task, k, s, True))}
        fwd = {r["id"]: int(np.argmax(r["scores"])) for r in rows}
        f = sum(fwd[i] != rev[i] for i in fwd); flips += f; tot += len(fwd); fl_seed[s] = (f, len(fwd))
    corr = np.concatenate(corr_all)
    acc = corr.mean(); er = ece15(np.concatenate(conf_raw), corr); ec = ece15(np.concatenate(conf_rec), corr)
    lat_ms = statistics.median(lats) * 1000

    row = find(f"{task} RQ1", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} |") and len(cells(l)) == 9, rq1_i, rq1_j)
    if row:
        chk(f"{task} accuracy %", f"{acc*100:.1f}", f"{first(row[3]):.1f}")
        chk(f"{task} ECE raw", f"{er:.3f}", f"{first(row[5]):.3f}")
        chk(f"{task} ECE recal", f"{ec:.3f}", f"{first(row[6]):.3f}")
        chk(f"{task} median latency ms", f"{lat_ms:.0f}", f"{first(row[7]):.0f}")
        chk(f"{task} order flips %", f"{flips/tot*100:.1f}", f"{first(row[8]):.1f}")
    if js:
        m = next(m for m in js["models"] if m["task"] == task and m["name"] == NAME)["metrics"][LAB]
        for nm, v in (("accuracy", acc), ("ece_raw", er), ("ece_recal", ec)):
            chk(f"{task} json {nm}", abs(v - m[nm]["value"]) < 1e-9, True)

    for key, (f, n) in list(fl_seed.items()) + [("Pooled", (flips, tot))]:
        c = find(f"{task} flips seed {key}", lambda l, key=key: l.startswith(f"| {nice} | {LAB} | {key} |"), flip_i, flip_j)
        if c:
            chk(f"{task} flips seed {key}", f"{f}/{n}", c[3])
            chk(f"{task} flips seed {key} rate", f"{wilson(f, n)[0]*100:.1f}", f"{first(c[4]):.1f}")

    for a, (accd, errs, n) in gate.items():
        c = find(f"{task} α={a} gate", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} | {int(a*100)}% | "), set_i, set_j)
        if c:
            status = "Empty" if not accd else ("Exceeds" if 100 * errs > a * 100 * accd else "Meets")
            chk(f"{task} α={a} test rows", str(n), c[4])
            chk(f"{task} α={a} accepted", f"{accd}/{n} ({accd/n:.1%})", c[5])
            chk(f"{task} α={a} accepted errors", f"{errs}/{accd} ({errs/accd:.1%})" if accd else "–", c[6])
            chk(f"{task} α={a} status", status, c[7])

    if task == "clinc150":
        for a in (0.05, 0.10):
            for g, (n, accd, errs, hyb, lcor) in scope[a].items():
                c = find(f"clinc {g} α={a}", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} | {int(a*100)}% | {g} |"), scope_i, scope_j)
                if c:
                    chk(f"clinc {g} α={a} n", str(n), c[5])
                    chk(f"clinc {g} α={a} accepted", f"{accd}/{n} ({accd/n:.1%})", c[6])
                    chk(f"clinc {g} α={a} accepted error", f"{errs}/{accd} ({errs/accd:.1%})" if accd else "–", c[7])
                    chk(f"clinc {g} α={a} hybrid correct", f"{hyb:.0f}/{n} ({hyb/n:.1%})", c[8])
                    chk(f"clinc {g} α={a} fallback correct", f"{lcor:.0f}/{n} ({lcor/n:.1%})", c[9])

    for a in (0.05, 0.10):
        if not seedtab[a]:
            continue
        fs, llm_t, defer_t, av, nn = tm[a]
        hyb_t = fs + defer_t
        c = find(f"{task} speed-up α={a} (RQ2)", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} | ") and f"| {int(a*100)}% |" in l and len(cells(l)) == 10, rq2_i, rq2_j)
        if c:
            chk(f"{task} α={a} RQ2 calls avoided %", f"{av/nn*100:.1f}", f"{first(c[6]):.1f}")
            chk(f"{task} α={a} RQ2 speed-up", f"{llm_t/hyb_t:.2f}", c[9].replace("†", ""))
        c = find(f"{task} elapsed time α={a}", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} | {int(a*100)}% | "), time_i, time_j)
        if c:
            chk(f"{task} α={a} calls avoided", f"{av/nn:.1%}", c[4])
            chk(f"{task} α={a} hybrid time s", f"{hyb_t:.3f}", c[5].replace("†", ""))
            chk(f"{task} α={a} LLM-only time s", f"{llm_t:.3f}", c[6].replace("†", ""))
            chk(f"{task} α={a} speed ratio", f"{llm_t/hyb_t:.2f}", c[7].replace("†", ""))
        tn = th = tl_ = 0
        for s, (n, accd, errs, hyb, lcor) in seedtab[a].items():
            tn += n; th += hyb; tl_ += lcor
            c = find(f"{task} per-seed α={a} s{s}", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} | {int(a*100)}% | {s} |"), seed_i, seed_j)
            if c:
                chk(f"{task} seed {s} α={a} test rows", str(n), c[5])
                chk(f"{task} seed {s} α={a} accepted", f"{accd}/{n} ({accd/n:.1%})", c[6])
                chk(f"{task} seed {s} α={a} hybrid", f"{hyb:.0f}/{n} ({hyb/n:.1%})", c[7])
                chk(f"{task} seed {s} α={a} fallback", f"{lcor:.0f}/{n} ({lcor/n:.1%})", c[8])
                chk(f"{task} seed {s} α={a} errors", f"{errs}/{accd} ({errs/accd:.1%})" if accd else "–", c[9])
                chk(f"{task} seed {s} α={a} Δpp", f"{100*(hyb-lcor)/n:+.2f}", c[10])
        c = find(f"{task} paired α={a}", lambda l: l.startswith(f"| {nice} | {DISP} | {LAB} | {int(a*100)}% | ") and len(cells(l)) == 9, pair_i, pair_j)
        if c:
            chk(f"{task} paired α={a} rows", str(tn), c[4])
            chk(f"{task} paired α={a} Δpp point", f"{100*(th-tl_)/tn:+.2f}", c[6])
    print(f"{task}: acc {acc*100:.2f}% ECE raw {er:.4f} recal {ec:.4f} lat {lat_ms:.1f} ms flips {flips}/{tot} "
          f"gate5 {gate[0.05]} gate10 {gate[0.10]}")
print(f"\n{checks} checks, {len(fails)} failures")
for f in fails: print("FAIL", f)
sys.exit(1 if fails else 0)
