# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5"]
# ///
"""Independent check of the GLiDE-9B numbers in RESULTS.md (does not import analyze.py): recomputes accuracy, ECE,
reversal flips and gate coverage/accepted error from raw_glide/*.jsonl.
Usage: verify_glide.py RESULTS.md [results.json] [raw_glide_dir]
Counts must match exactly, percentages the printed rounding; against results.json points agree to 1e-9."""
import json, math, re, sys
import numpy as np

md_path = sys.argv[1]
js_path = sys.argv[2] if len(sys.argv) > 2 else None
G = sys.argv[3] if len(sys.argv) > 3 else "raw_glide"
TASKS = [("banking77", 20, "BANKING77 intents", 3), ("boolq", 2, "BoolQ yes/no", 1),
         ("sst5", 5, "SST-5 sentiment", 1), ("clinc150", 20, "CLINC150 intents + OOS", 3)]
fails, checks = [], 0
def chk(label, got, want, ok=None):
    global checks
    checks += 1
    good = (got == want) if ok is None else ok
    if not good:
        fails.append(f"{label}: recomputed {got} vs reported {want}")

def path(task, k, seed, rev):
    pre = "" if task == "banking77" else f"{task}--"
    return f"{G}/{pre}glide-9b{'-rev' if rev else ''}__16-bit__k{k}__seed{seed}.jsonl"
def read(p):
    rows = sorted((json.loads(l) for l in open(p)), key=lambda r: r["id"])
    return rows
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
def first(c): return float(re.match(r"-?[\d.]+", c.replace("†", "")).group())

# the GLiDE flips table: exactly one such heading, rows only up to the next "## " heading
FLIP_HEAD = "## GLiDE-9B option-order flips (raw_glide/)"
heads = [i for i, l in enumerate(md) if l.strip() == FLIP_HEAD]
if len(heads) != 1:
    sys.exit(f"FAIL: expected exactly one '{FLIP_HEAD}' section in {md_path}, found {len(heads)}")
flip_i = heads[0]
flip_j = next((j for j in range(flip_i + 1, len(md)) if md[j].startswith("## ")), len(md))

for task, k, nice, nseeds in TASKS:
    corr_all, conf_raw, conf_rec = [], [], []
    thr_cov = {a: [0, 0, 0] for a in (0.05, 0.10)}  # accepted, errors, n
    flips = tot = 0; fl_seed = {}
    for s in range(nseeds):
        rows = read(path(task, k, s, False))
        opts = rows[0]["options"]
        ids = [r["id"] for r in rows]
        y = np.array([opts.index(r["gold"]) for r in rows]); S = np.array([r["scores"] for r in rows])
        cal = np.zeros(len(rows), bool)
        for c in sorted(set(y.tolist())):
            idx = sorted([i for i in range(len(rows)) if y[i] == c], key=lambda i: ids[i])
            for j in idx[::2]: cal[j] = True
        test = ~cal
        T = fit_T(S[cal], y[cal])
        Pt = softmax(S, T); Pr = softmax(S, 1.0)
        corr = (Pr.argmax(1) == y).astype(float)  # prediction is T-invariant
        corr_all.append(corr[test]); conf_raw.append(Pr.max(1)[test]); conf_rec.append(Pt.max(1)[test])
        for a in thr_cov:
            thr = threshold(Pt.max(1)[cal], corr[cal], a)
            acc = Pt.max(1)[test] >= thr
            thr_cov[a][0] += int(acc.sum()); thr_cov[a][1] += int((1 - corr[test][acc]).sum()); thr_cov[a][2] += int(test.sum())
        rev = {r["id"]: int(np.argmax(r["scores"])) for r in read(path(task, k, s, True))}
        fwd = {r["id"]: int(np.argmax(r["scores"])) for r in rows}
        f = sum(fwd[i] != rev[i] for i in fwd); flips += f; tot += len(fwd); fl_seed[s] = (f, len(fwd))
    corr = np.concatenate(corr_all)
    acc = corr.mean(); er = ece15(np.concatenate(conf_raw), corr); ec = ece15(np.concatenate(conf_rec), corr)
    row = next(cells(l) for l in md if l.startswith(f"| {nice} | GLiDE-9B | 16-bit |") and len(cells(l)) == 9)
    chk(f"{task} accuracy %", f"{acc*100:.1f}", f"{first(row[3]):.1f}")
    chk(f"{task} ECE raw", f"{er:.3f}", f"{first(row[5]):.3f}")
    chk(f"{task} ECE recal", f"{ec:.3f}", f"{first(row[6]):.3f}")
    chk(f"{task} order flips %", f"{flips/tot*100:.1f}", f"{first(row[8]):.1f}")
    if js:
        m = next(m for m in js["models"] if m["task"] == task and m["name"] == "glide-9b")["metrics"]["16-bit"]
        for nm, v in (("accuracy", acc), ("ece_raw", er), ("ece_recal", ec)):
            chk(f"{task} json {nm}", abs(v - m[nm]["value"]) < 1e-9, True)
    sec = [cells(l) for l in md[flip_i:flip_j] if l.startswith(f"| {nice} |")]
    for c in sec:
        key = c[2]
        f, n = fl_seed[int(key)] if key != "Pooled" else (flips, tot)
        chk(f"{task} flips seed {key}", f"{f}/{n}", c[3])
        chk(f"{task} flips seed {key} rate", f"{wilson(f, n)[0]*100:.1f}", f"{first(c[4]):.1f}")
    chk(f"{task} flips rows found", len(sec), nseeds + 1)
    for a, (accd, errs, n) in thr_cov.items():
        line = next(cells(l) for l in md if l.startswith(f"| {nice} | GLiDE-9B | 16-bit | {int(a*100)}% | ") and re.search(r"(Meets|Exceeds|Empty) \|$", l))
        chk(f"{task} α={a} test rows", str(n), line[4])
        chk(f"{task} α={a} accepted", f"{accd}/{n} ({accd/n:.1%})", line[5])
        want_err = f"{errs}/{accd} ({errs/accd:.1%})" if accd else "–"
        chk(f"{task} α={a} accepted errors", want_err, line[6])
    print(f"{task}: acc {acc*100:.2f}% ECE raw {er:.4f} recal {ec:.4f} flips {flips}/{tot} gate5 {thr_cov[0.05]} gate10 {thr_cov[0.10]}")
print(f"\n{checks} checks, {len(fails)} failures")
for f in fails: print("FAIL", f)
sys.exit(1 if fails else 0)
