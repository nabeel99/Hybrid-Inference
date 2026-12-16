# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "matplotlib==3.11.2"]
# ///
"""Builds results.json, RESULTS.md, LaTeX tables and figures from the raw*/ and llm/ runs.
Calibration half of each task/seed fits temperature and thresholds; the test half is reported, bootstrapped over request ids.
Run: uv run analyze.py --llm_name qwen3-30b-a3b [--raw-retime DIR|none]
"""
import argparse, glob, json, math, os, re
from collections import defaultdict
import numpy as np

LABELS = ["16-bit", "full", "8-bit", "4-bit"]
COL = {"16-bit": "#0072B2", "full": "#0072B2", "8-bit": "#E69F00", "4-bit": "#D55E00"}      # Okabe-Ito
LS = {"16-bit": "-", "full": "-", "8-bit": "--", "4-bit": ":"}
MCOL = {"clef-flash": "#0072B2", "qwen3-4b": "#D55E00", "laya": "#009E73", "deberta-v3-base": "#CC79A7",
        "qwen3-4b-rot4": "#E69F00", "qwen3-4b-loraall": "#56B4E9", "glide-9b": "#000000", "nemotron-decision-8b": "#882255"}
MLS = {"clef-flash": "-", "qwen3-4b": "--", "laya": ":", "deberta-v3-base": "-.", "qwen3-4b-rot4": (0, (3, 1, 1, 1)),
       "qwen3-4b-loraall": (0, (5, 2)), "glide-9b": (0, (3, 1, 1, 1, 1, 1)),
       "nemotron-decision-8b": (0, (6, 2, 1, 2))}
NICE = {"qwen3-4b": "Qwen3-4B (training-free)", "qwen3-4b-rot4": "Qwen3-4B + option rotation",
        "clef-flash": "Clef-flash 9B", "glide-9b": "GLiDE-9B", "nemotron-decision-8b": "Nemotron-8B (8-bit)", "laya": "Laya 421M", "deberta-v3-base": "DeBERTa-v3 (fine-tuned)",
        "qwen3-4b-lora10": "Qwen3-4B LoRA, 10/intent", "qwen3-4b-lora50": "Qwen3-4B LoRA, 50/intent",
        "qwen3-4b-loraall": "Qwen3-4B LoRA, all", "qwen3-4b-lora50syn": "Qwen3-4B LoRA, 50 synthetic/intent"}
TASKS = {"banking77": "BANKING77 intents", "boolq": "BoolQ yes/no", "sst5": "SST-5 sentiment",
         "clinc150": "CLINC150 intents + OOS"}
ALPHAS = [0.05, 0.10]
GLIDE = "glide-9b"
NEMO = "nemotron-decision-8b"
NEMO_NOTE = "Nemotron-8B is a third-party 8-bit MLX quantisation, not the vendor's BF16 release."
# (model, label) of the decision models whose latency comes from raw_retime/
RETIMED = {("clef-flash", "16-bit"), (GLIDE, "16-bit"), (NEMO, "8-bit")}
LAT_T = {}          # run key -> {request id: re-timed latency_s}; filled by load_retime()
RETIME_INFO = {}    # provenance / drift / excursions, filled by main()
HERMES_SPIKE = 25.0  # % CPU at/above which a Hermes total counts as an excursion
LOAD_EXCURSION = 3.0  # 1-min load average at/above which a sample counts as an excursion
BASE_THERM = ("Note: No thermal warning level has been recorded | Note: No performance warning level has been recorded | "
              "Note: No CPU power status has been recorded")


def retime_note():
    d = RETIME_INFO.get("date_text")
    if not d:
        return ("Timings are archived from the original sessions (GLiDE-9B and Nemotron-8B with other apps resident), "
                "not a controlled comparison.")
    return ("First-stage timings of Clef-flash 16-bit, GLiDE-9B and Nemotron-8B were re-measured in one quiet session "
            f"({d}, `raw_retime/conditions.log`); fallback-LLM (LLM-only) times are archived from the original session.")


def is_glide(n):
    return n == GLIDE or n == GLIDE + "-rev"


def is_nemo(n):
    return n == NEMO or n == NEMO + "-rev"


def tm(n):
    return ""
REVIEW_DRAWS = 4000
REVIEW_SEED = 20261208
TGRID = np.exp(np.linspace(math.log(0.02), math.log(50.0), 900))
TAG = re.compile(r"(?:(banking77|boolq|sst5|clinc150)--)?(.+)__(.+)__k(\d+)__seed(\d+)$")


def nice(n):
    return NICE.get(n, n)


def load(raw_dir):
    runs = {}
    for p in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        base = os.path.basename(p)[:-6]
        if base.endswith("__smoke"):
            continue
        m = TAG.match(base)
        if not m:
            continue
        task = m.group(1) or "banking77"
        key = (task, m.group(2), m.group(3), int(m.group(4)), int(m.group(5)))
        rows = [json.loads(l) for l in open(p)]
        if not rows:
            continue
        mp = os.path.join(raw_dir, base + ".meta.json")
        runs[key] = {"rows": rows, "meta": json.load(open(mp)) if os.path.exists(mp) else {}}
    return runs


def arrays(rows):
    rows = sorted(rows, key=lambda r: r["id"])
    opts = rows[0]["options"]
    ids = np.array([r["id"] for r in rows])
    S = np.array([r["scores"] for r in rows], dtype=np.float64)
    S = np.where(np.isfinite(S), S, -1e4)
    y = np.array([opts.index(r["gold"]) for r in rows])
    lat = np.array([r.get("latency_s", np.nan) for r in rows])
    return ids, S, y, lat, opts


def lat_used(key, ids, lat):
    if key not in LAT_T:
        return lat
    d = LAT_T[key]
    return np.array([d[i] for i in ids], dtype=float)


def _fail(msg):
    raise SystemExit("raw_retime: " + msg)


def load_retime(rt_dir, runs):
    """Fill LAT_T from raw_retime/; abort unless scores are bit-identical to the archived runs."""
    rt = load(rt_dir)
    expect = {k for k in runs if (k[1], k[2]) in RETIMED}
    # the canonical runs of the three models that the re-time repeated (not the -rev runs, not Clef 8/4-bit)
    expect = {k for k in expect if (k[0], k[3]) != ("banking77", 77)}
    if len(rt) != 24:
        _fail(f"expected 24 runs, found {len(rt)} in {rt_dir}")
    if set(rt) != expect:
        _fail(f"run keys differ from the archived canonical runs: only retime {sorted(set(rt) - expect)}, "
              f"only archive {sorted(expect - set(rt))}")
    for key, r in sorted(rt.items()):
        tag = "/".join(map(str, key))
        if not r["meta"]:
            _fail(f"{tag}: no .meta.json (incomplete run)")
        a = runs[key]
        old = {x["id"]: x for x in a["rows"]}
        if len(r["rows"]) != len(a["rows"]) or {x["id"] for x in r["rows"]} != set(old) or len(old) != len(a["rows"]):
            _fail(f"{tag}: row count / request-id set differs from the archive")
        for x in r["rows"]:
            o = old[x["id"]]
            if list(x.keys()) != list(o.keys()):
                _fail(f"{tag} id {x['id']}: row keys differ {list(x.keys())} vs {list(o.keys())}")
            for f in ("scores", "gold", "options", "seed"):
                if x[f] != o[f]:
                    _fail(f"{tag} id {x['id']}: field {f!r} differs from the archive (scores must be bit-identical)")
            if not np.isfinite(x.get("latency_s", np.nan)):
                _fail(f"{tag} id {x['id']}: latency_s missing or not finite")
        if list(r["meta"].keys()) != list(a["meta"].keys()):
            _fail(f"{tag}: meta keys differ {list(r['meta'].keys())} vs {list(a['meta'].keys())}")
        for f in ("name", "label", "task", "order", "repo", "backend", "seed", "n_options"):
            if r["meta"].get(f) != a["meta"].get(f):
                _fail(f"{tag}: meta {f}: archived {a['meta'].get(f)!r} vs re-timed {r['meta'].get(f)!r}")
    for key, r in rt.items():
        LAT_T[key] = {x["id"]: float(x["latency_s"]) for x in r["rows"]}
    return rt


RUN_LINE = re.compile(r"^== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (finished )?(\S+__k\d+__seed\d+)\s*$")
GATE_LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] GATE check #(\d+) before (\S+): (NOT QUIET|QUIET)")
SNAP_LINE = re.compile(r"^---- (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+(BEFORE|AFTER) (\S+)")
LOAD3 = re.compile(r"load averages:? ([\d.]+),? ([\d.]+),? ([\d.]+)")


def _session_lines(path, start_pat):
    """Lines from the last match of start_pat (skips earlier aborted sessions)."""
    lines = open(path, errors="replace").read().split("\n")
    idx = [i for i, l in enumerate(lines) if re.match(start_pat, l)]
    if not idx:
        _fail(f"{path}: no session start line")
    return lines[idx[-1]:], lines[:idx[-1]]


def retime_conditions(rt_dir, rt):
    cond, earlier = _session_lines(os.path.join(rt_dir, "conditions.log"), r"^== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d env")
    runlog, _ = _session_lines(os.path.join(rt_dir, "run.log"), r"^== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d run_retime\.sh start")
    for name, lines in (("conditions.log", cond), ("run.log", runlog)):
        for l in lines:
            if re.search(r"BYPASS|RESUMED|ABORT|VERIFY FAIL", l, re.I):
                _fail(f"{name} (final session): forbidden line: {l.strip()[:120]}")
    if not any("VERIFY OK" in l for l in runlog) or not any("ALL RETIME RUNS DONE" in l for l in runlog):
        _fail("run.log (final session) lacks VERIFY OK / ALL RETIME RUNS DONE")
    n_earlier = sum(1 for l in earlier if "ABORT" in l)
    win = {}
    for l in runlog:
        m = RUN_LINE.match(l)
        if m:
            win.setdefault(m[3], {})["end" if m[2] else "start"] = m[1]
    stems = {f"{(t + '--') if t != 'banking77' else ''}{n}__{l}__k{k}__seed{s}": (t, n, l, k, s) for (t, n, l, k, s) in rt}
    if set(win) != set(stems) or any(set(v) != {"start", "end"} for v in win.values()):
        _fail("run.log (final session): run start/finished lines do not match the 24 runs")
    # sampler loads (line-start entries only: the 'top:' part of this log is garbled by a logging quoting bug)
    sampler = {}
    sp = os.path.join(rt_dir, "load_sampler.log")
    if os.path.exists(sp):
        started = False
        for l in open(sp, errors="replace"):
            if l.startswith("=== restart") and "limit 3.0" in l:
                started = True
            m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \{ ([\d.]+) ([\d.]+) ([\d.]+) \}", l)
            if started and m:
                sampler[m[1]] = tuple(float(x) for x in m.groups()[1:])
    gates, snaps = defaultdict(list), defaultdict(list)
    cur, last_gate = None, None
    for i, l in enumerate(cond):
        g = GATE_LINE.match(l)
        if g:
            last_gate = dict(t=g[1], n=int(g[2]), quiet=g[4] == "QUIET", load=None, hermes=None, offenders=[])
            gates[g[3]].append(last_gate); cur = ("gate", last_gate); continue
        sn = SNAP_LINE.match(l)
        if sn:
            cur = ("snap", dict(t=sn[1], when=sn[2], load=None, free=None, therm=None, power=None))
            snaps[sn[3]].append(cur[1]); continue
        if cur is None:
            continue
        kind, d = cur
        if kind == "gate":
            m = LOAD3.search(l)
            if m and "load averages" in l and d["load"] is None:
                d["load"] = tuple(float(x) for x in m.groups())
            m = re.search(r"Hermes \(allowed, not blocking\): ([\d.]+)% CPU total", l)
            if m:
                d["hermes"] = float(m[1])
            if "OFFENDER:" in l:
                d["offenders"].append(l.split("OFFENDER:", 1)[1].strip())
        else:
            m = LOAD3.search(l)
            if l.startswith("uptime:") and m:
                d["load"] = tuple(float(x) for x in m.groups())
            elif l.startswith("memory free %:"):
                d["free"] = float(l.split(":")[1])
            elif l.startswith("pmset"):
                d["therm"] = l.split(":", 1)[1].strip()
            elif l.startswith("power:"):
                d["power"] = l.split(":", 1)[1].strip()
    runs_info = {}
    for stem, key in stems.items():
        w = win[stem]
        pts = [(t, v[0]) for t, v in sampler.items() if w["start"] <= t <= w["end"]]
        pts += [(x["t"], x["load"][0]) for x in snaps[stem] if x["load"]]
        loads_hi = sorted({(t, v) for t, v in pts if v >= LOAD_EXCURSION})
        gate_hi = [g for g in gates[stem] if g["load"] and g["load"][0] >= LOAD_EXCURSION]
        therm = [x for x in snaps[stem] if x["therm"] is not None and x["therm"] != BASE_THERM]
        power = [x for x in snaps[stem] if x["power"] is not None and "AC Power" not in x["power"]]
        herm = [g["hermes"] for g in gates[stem] if g["hermes"] is not None]
        runs_info[stem] = dict(key=list(key), stem=stem, start=w["start"], end=w["end"], max_load=max([v for _, v in pts], default=None), load_excursions=[[t, v] for t, v in loads_hi],
                              gate_checks=len(gates[stem]), gate_not_quiet=sum(1 for g in gates[stem] if not g["quiet"]),
                              gate_offenders=sorted({o for g in gates[stem] if not g["quiet"] for o in g["offenders"]}),
                              pre_gate_load_ge_limit=[g["load"][0] for g in gate_hi],
                              thermal_excursions=len(therm), non_ac=len(power),
                              min_free_pct=min([x["free"] for x in snaps[stem] if x["free"] is not None], default=None),
                              hermes_cpu_max=max(herm, default=None),
                              hermes_spike=bool(herm and max(herm) >= HERMES_SPIKE))
    all_loads = [x["load"][0] for v in snaps.values() for x in v if x["load"]] + [g["load"][0] for v in gates.values() for g in v if g["load"]]
    all_herm = [g["hermes"] for v in gates.values() for g in v if g["hermes"] is not None]
    dates = sorted(r["meta"]["date"] for r in rt.values())
    info = dict(runs=len(rt), date_first=dates[0], date_last=dates[-1],
                date_text=dates[0][:10] if dates[0][:10] == dates[-1][:10] else f"{dates[0][:10]} to {dates[-1][:10]}",
                load_limit=LOAD_EXCURSION, max_load_conditions_log=max(all_loads), max_load_sampler=max((v[0] for v in sampler.values()), default=None),
                n_sampler=len(sampler), max_hermes_cpu=max(all_herm), n_gate_records=sum(len(v) for v in gates.values()),
                n_gate_not_quiet=sum(1 for v in gates.values() for g in v if not g["quiet"]),
                earlier_aborted_attempt_abort_lines=n_earlier, per_run=runs_info)
    return info


def retime_drift(rt, runs):
    out = {}
    for key, r in rt.items():
        t, n, l, k, s = key
        new = np.array([x["latency_s"] for x in r["rows"]]) * 1000
        old = np.array([x.get("latency_s", np.nan) for x in runs[key]["rows"]]) * 1000
        out.setdefault(n, []).append(dict(key=list(key), date=r["meta"]["date"], median_ms=float(np.median(new)),
                                          archived_median_ms=float(np.nanmedian(old))))
    for n in out:
        out[n].sort(key=lambda d: (d["date"], tuple(d["key"])))
    return out


def split_mask(ids, y):
    cal = np.zeros(len(ids), bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = idx[np.argsort(ids[idx])]
        cal[idx[::2]] = True
    return cal


def softmax(S, T=1.0):
    Z = S / T
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def fit_T(S, y):
    best, bT = np.inf, 1.0
    for T in TGRID:
        P = softmax(S, T)
        nll = -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-300, None)))
        if nll < best:
            best, bT = nll, T
    return float(bT)


def conf_correct(S, y, T):
    P = softmax(S, T)
    pred = P.argmax(1)
    return P.max(1), (pred == y).astype(float), pred


def ece(conf, corr, bins=15):
    e, n = 0.0, len(conf)
    edges = np.linspace(0, 1, bins + 1)
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf <= edges[1])
        if m.any():
            e += m.sum() / n * abs(corr[m].mean() - conf[m].mean())
    return e


def macro_f1(y, pred, k):
    f = []
    for c in range(k):
        tp = np.sum((y == c) & (pred == c)); fp = np.sum((y != c) & (pred == c)); fn = np.sum((y == c) & (pred != c))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f))


def aurc(conf, corr):
    o = np.argsort(-conf, kind="stable")
    return float(np.mean(np.cumsum(1 - corr[o]) / np.arange(1, len(o) + 1)))


def rc_curve(conf, corr, grid):
    o = np.argsort(-conf, kind="stable")
    cum = np.cumsum(1 - corr[o]); n = len(conf)
    return np.array([cum[max(1, int(math.ceil(c * n))) - 1] / max(1, int(math.ceil(c * n))) for c in grid])


def choose_threshold(conf, corr, alpha):
    o = np.argsort(-conf, kind="stable")
    cs, err = conf[o], np.cumsum(1 - corr[o])
    best = np.inf
    for i in range(len(cs)):
        if i + 1 < len(cs) and cs[i + 1] == cs[i]:
            continue
        if (err[i] + 1) / (i + 2) <= alpha:
            best = cs[i]
    return float(best)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def ci(vals, point):
    a = np.array(vals, float); a = a[np.isfinite(a)]
    lo, hi = (np.percentile(a, [2.5, 97.5]) if len(a) else (np.nan, np.nan))
    return {"value": float(point), "lo": float(lo), "hi": float(hi)}


def analyse_model(task, name, k, runs, B, rng, routing_review=None):
    seeds = sorted({s for (t, n, l, kk, s) in runs if t == task and n == name and kk == k})
    labels = [l for l in LABELS if all((task, name, l, k, s) in runs for s in seeds)]
    if not labels:
        return None
    refl = labels[0]
    per, ref = {}, {}
    for s in seeds:
        ids, S0, y, _, opts = arrays(runs[(task, name, refl, k, s)]["rows"])
        cal = split_mask(ids, y)
        T0 = fit_T(S0[cal], y[cal])
        c0, k0, _ = conf_correct(S0[cal], y[cal], T0)
        P0 = softmax(S0, 1.0)
        top2 = np.sort(np.log(np.clip(P0, 1e-300, None)), 1)[:, -2:]
        ref[s] = dict(ids=ids, y=y, cal=cal, T0=T0, thr0={a: choose_threshold(c0, k0, a) for a in ALPHAS},
                      pred0=P0.argmax(1), margin0=top2[:, 1] - top2[:, 0], k=len(opts))
    for l in labels:
        per[l] = {}
        for s in seeds:
            ids, S, y, lat, _ = arrays(runs[(task, name, l, k, s)]["rows"])
            r = ref[s]
            if not np.array_equal(ids, r["ids"]):
                raise SystemExit(f"{task} {name} {l} seed {s}: request ids differ from {refl}; re-run with the same settings.")
            cal, test = r["cal"], ~r["cal"]
            Tp = fit_T(S[cal], y[cal])
            craw, kraw, pred = conf_correct(S, y, 1.0)
            cA, _, _ = conf_correct(S, y, r["T0"])
            cB, _, _ = conf_correct(S, y, Tp)
            per[l][s] = dict(test=test, y=y[test], pred=pred[test], corr=kraw[test], craw=craw[test], cA=cA[test],
                             cB=cB[test], Tp=Tp, thrC={a: choose_threshold(cB[cal], kraw[cal], a) for a in ALPHAS},
                             thr0=r["thr0"], flip=(pred != r["pred0"]), margin0=r["margin0"], lat=lat,
                             lat_t=lat_used((task, name, l, k, s), ids, lat), k=r["k"])

    def stats(sample):
        out = {}
        for l in labels:
            P = [(per[l][s], sample[s]) for s in seeds]
            cat = lambda key: np.concatenate([d[key][ix] for d, ix in P])
            corr, craw, cA, cB = cat("corr"), cat("craw"), cat("cA"), cat("cB")
            flips = np.concatenate([d["flip"][d["test"]][ix] for d, ix in P])
            o = {"accuracy": corr.mean(), "ece_raw": ece(craw, corr), "ece_recal": ece(cB, corr),
                 "mean_conf_raw": craw.mean(), "aurc": aurc(cB, corr), "flip_vs_ref": flips.mean()}
            for a in ALPHAS:
                for sc, ck, tk in (("A", "cA", "thr0"), ("B", "cB", "thr0"), ("C", "cB", "thrC")):
                    acc = np.concatenate([d[ck][ix] >= d[tk][a] for d, ix in P])
                    o[f"cov_{sc}_{int(a*100)}"] = acc.mean()
                    o[f"risk_{sc}_{int(a*100)}"] = (1 - corr[acc]).mean() if acc.any() else float("nan")
            out[l] = o
        return out

    full = {s: np.arange(len(per[refl][s]["y"])) for s in seeds}
    point = stats(full)
    if routing_review is not None and len(labels) > 1:
        for l in labels:
            for alpha in ALPHAS:
                for scenario, ck, tk in (("A", "cA", "thr0"), ("B", "cB", "thr0"), ("C", "cB", "thrC")):
                    accepted = errors = 0
                    for d in per[l].values():
                        mask = d[ck] >= d[tk][alpha]
                        accepted += int(mask.sum())
                        errors += int((1 - d["corr"][mask]).sum())
                    routing_review.append((name, l, int(alpha * 100), scenario, sum(map(len, full.values())), accepted, errors))
    boots = defaultdict(lambda: defaultdict(list))
    for _ in range(B):
        st = stats({s: rng.integers(0, len(full[s]), len(full[s])) for s in seeds})
        for l in st:
            for key, v in st[l].items():
                boots[l][key].append(v)
    res = {}
    for l in labels:
        res[l] = {key: ci(boots[l][key], v) for key, v in point[l].items()}
        res[l]["macro_f1"] = {"value": float(np.mean([macro_f1(per[l][s]["y"], per[l][s]["pred"], per[l][s]["k"]) for s in seeds]))}
        res[l]["T_fitted"] = {"value": float(np.mean([per[l][s]["Tp"] for s in seeds]))}
        lat = np.concatenate([per[l][s]["lat"] for s in seeds])
        lat_t = np.concatenate([per[l][s]["lat_t"] for s in seeds])
        res[l]["median_latency_ms"] = {"value": float(np.nanmedian(lat_t) * 1000)}      # RQ1: re-timed where available
        res[l]["median_latency_ms_archived"] = {"value": float(np.nanmedian(lat) * 1000)}  # RQ4: original session
        mems = [runs[(task, name, l, k, s)]["meta"].get("peak_memory_gb") for s in seeds]
        mems = [m for m in mems if m]
        res[l]["peak_memory_gb"] = {"value": float(max(mems)) if mems else None}
        res[l]["per_seed_accuracy"] = [float(per[l][s]["corr"].mean()) for s in seeds]
        res[l]["n_test"] = int(sum(len(full[s]) for s in seeds))

    flipbins = {}
    m0 = np.concatenate([ref[s]["margin0"] for s in seeds])
    edges = np.quantile(m0, [0, .2, .4, .6, .8, 1.0])
    for l in labels[1:]:
        f = np.concatenate([per[l][s]["flip"] for s in seeds])
        rows = []
        for b in range(5):
            m = (m0 >= edges[b]) & ((m0 <= edges[b + 1]) if b == 4 else (m0 < edges[b + 1]))
            p, lo, hi = wilson(int(f[m].sum()), int(m.sum()))
            rows.append({"bin": b + 1, "n": int(m.sum()), "flip": p, "lo": lo, "hi": hi})
        flipbins[l] = rows

    grid = np.linspace(0.02, 1.0, 50)
    curves = {}
    for l in labels:
        cB = np.concatenate([per[l][s]["cB"] for s in seeds]); corr = np.concatenate([per[l][s]["corr"] for s in seeds])
        bs = np.array([rc_curve(cB[ix], corr[ix], grid) for ix in (rng.integers(0, len(cB), len(cB)) for _ in range(min(B, 300)))])
        curves[l] = {"grid": grid.tolist(), "risk": rc_curve(cB, corr, grid).tolist(),
                     "lo": np.percentile(bs, 2.5, 0).tolist(), "hi": np.percentile(bs, 97.5, 0).tolist()}
    return {"task": task, "name": name, "k": k, "seeds": seeds, "labels": labels, "ref_label": refl,
            "metrics": res, "flip_by_margin": flipbins, "rc": curves}


def order_flips(task, name, label, k, runs):
    seeds = sorted({s for (t, n, l, kk, s) in runs if t == task and n == name and l == label and kk == k})
    tot = n = 0
    for s in seeds:
        rev = (task, name + "-rev", label, k, s)
        if rev not in runs:
            return None
        a = {r["id"]: int(np.argmax(r["scores"])) for r in runs[(task, name, label, k, s)]["rows"]}
        b = {r["id"]: int(np.argmax(r["scores"])) for r in runs[rev]["rows"]}
        common = set(a) & set(b)
        tot += sum(a[i] != b[i] for i in common); n += len(common)
    p, lo, hi = wilson(tot, n)
    return {"value": p, "lo": lo, "hi": hi, "n": n}


def load_llm(llm_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(llm_dir, "*.jsonl"))):
        base = os.path.basename(p)[:-6]
        if base.endswith("__smoke"):
            continue
        m = TAG.match(base)
        if not m:
            continue
        task = m.group(1) or "banking77"
        out[(task, m.group(2), int(m.group(4)), int(m.group(5)))] = {r["id"]: r for r in map(json.loads, open(p))}
    return out


def weighted_thresholds(conf, corr, weights):
    order = np.argsort(-conf, kind="stable")
    cs = conf[order]
    ends = np.flatnonzero(np.r_[cs[1:] != cs[:-1], True])
    ordered = weights[:, order]
    accepted = np.cumsum(ordered, axis=1)[:, ends]
    errors = np.cumsum(ordered * (corr[order] == 0), axis=1)[:, ends]
    present = np.diff(accepted, prepend=0, axis=1) > 0
    risk = (errors + 1) / (accepted + 1)
    return np.column_stack([np.min(np.where(present & (risk <= a), cs[ends], np.inf), axis=1) for a in ALPHAS])


def clustered_hybrid_cis(parts):
    """Resample request IDs across seeds; keep all rows of each sampled ID."""
    def clusters(key):
        ids = [p[key] for p in parts]
        unique, inverse = np.unique(np.concatenate(ids), return_inverse=True)
        by_seed = np.split(inverse, np.cumsum([len(i) for i in ids])[:-1])
        return unique, inverse, by_seed

    test_ids, test_inverse, test_by_seed = clusters("ids")
    cal_ids, _, cal_by_seed = clusters("cal_ids")
    if np.intersect1d(test_ids, cal_ids).size:
        raise ValueError("Request IDs must not overlap pooled calibration and test splits")
    net = [p["corr"] - p["lcorr"] for p in parts]
    fixed = np.column_stack([
        np.bincount(test_inverse, weights=np.concatenate([d * (p["conf"] >= p["thr"][a]) for d, p in zip(net, parts)]))
        for a in ALPHAS
    ])
    cluster_sizes = np.bincount(test_inverse)
    rng_test = np.random.default_rng(REVIEW_SEED)
    rng_cal = np.random.default_rng(REVIEW_SEED + 1)
    test_probs = np.full(len(test_ids), 1 / len(test_ids))
    cal_probs = np.full(len(cal_ids), 1 / len(cal_ids))
    fixed_draws, refit_draws = [], []
    for start in range(0, REVIEW_DRAWS, 128):
        n = min(128, REVIEW_DRAWS - start)
        test_weights = rng_test.multinomial(len(test_ids), test_probs, size=n)
        cal_weights = rng_cal.multinomial(len(cal_ids), cal_probs, size=n)
        denom = (test_weights @ cluster_sizes)[:, None]
        fixed_draws.append((test_weights @ fixed) / denom)
        numerator = np.zeros((n, len(ALPHAS)))
        for p, d, test_ix, cal_ix in zip(parts, net, test_by_seed, cal_by_seed):
            thresholds = weighted_thresholds(p["cal_conf"], p["cal_corr"], cal_weights[:, cal_ix])
            weighted_net = test_weights[:, test_ix] * d
            for j in range(len(ALPHAS)):
                numerator[:, j] += (weighted_net * (p["conf"] >= thresholds[:, j, None])).sum(axis=1)
        refit_draws.append(numerator / denom)
    fixed_intervals = np.percentile(np.concatenate(fixed_draws), [2.5, 97.5], axis=0).T
    refit_intervals = np.percentile(np.concatenate(refit_draws), [2.5, 97.5], axis=0).T
    return len(test_ids), fixed_intervals, refit_intervals


def hybrid_review_points(parts):
    def counts(p, accept, mask):
        used = accept & mask
        hyb = np.where(accept, p["corr"], p["lcorr"])
        return dict(n=int(mask.sum()), accepted=int(used.sum()), errors=int((1 - p["corr"][used]).sum()),
                    hybrid=int(hyb[mask].sum()), llm=int(p["lcorr"][mask].sum()))

    n_ids, fixed, refit = clustered_hybrid_cis(parts)
    points = []
    for j, alpha in enumerate(ALPHAS):
        row = dict(alpha=int(100 * alpha), n_ids=n_ids, fixed=fixed[j], refit=refit[j], seeds={}, scope={})
        for p in parts:
            accept = p["conf"] >= p["thr"][alpha]
            row["seeds"][p["seed"]] = counts(p, accept, np.ones(len(accept), dtype=bool))
            if p["oos"] is not None:
                hybrid_oos = np.where(accept, p["dm_oos"], p["llm_oos"])
                for label, mask in (("In-scope", ~p["oos"]), ("OOS", p["oos"])):
                    c = counts(p, accept, mask)
                    c.update(hybrid_oos=int(hybrid_oos[mask].sum()), llm_oos=int(p["llm_oos"][mask].sum()))
                    pooled = row["scope"].setdefault(label, dict.fromkeys(c, 0))
                    for key, value in c.items():
                        pooled[key] += value
        row["pooled"] = {key: sum(s[key] for s in row["seeds"].values()) for key in next(iter(row["seeds"].values()))}
        points.append(row)
    return points


def hybrid(task, name, label, k, runs, llm, llm_name, B, rng, review=None):
    seeds = sorted({s for (t, n, l, kk, s) in runs if t == task and n == name and l == label and kk == k})
    seeds = [s for s in seeds if (task, llm_name, k, s) in llm]
    if not seeds:
        return None
    parts = []
    for s in seeds:
        ids, S, y, lat, opts = arrays(runs[(task, name, label, k, s)]["rows"])
        lat_t = lat_used((task, name, label, k, s), ids, lat)
        cal = split_mask(ids, y)
        T = fit_T(S[cal], y[cal])
        conf, corr, pred = conf_correct(S, y, T)
        thr = {a: choose_threshold(conf[cal], corr[cal], a) for a in ALPHAS}
        L = llm[(task, llm_name, k, s)]
        test = np.where(~cal & np.array([i in L for i in ids]))[0]
        lc = np.array([float(L[ids[i]]["pred"] == y[i]) for i in test])
        ll = np.array([L[ids[i]]["latency_s"] for i in test])
        part = dict(conf=conf[test], corr=corr[test], lat=lat_t[test], lat_a=lat[test], lcorr=lc, llat=ll, thr=thr)
        if review is not None:
            part.update(seed=s, ids=ids[test], cal_ids=ids[cal], cal_conf=conf[cal], cal_corr=corr[cal], oos=None)
            if task == "clinc150" and "oos" in opts:
                oos = opts.index("oos")
                part.update(oos=y[test] == oos, dm_oos=pred[test] == oos,
                            llm_oos=np.array([L[ids[i]]["pred"] == oos for i in test], dtype=bool))
        part["seed"] = s
        parts.append(part)

    retimed = any((task, name, label, k, p["seed"]) in LAT_T for p in parts)

    def summarise(ix_by_part):
        cat = lambda key: np.concatenate([p[key][ix] for p, ix in zip(parts, ix_by_part)])
        conf, corr, lat, lcorr, llat = cat("conf"), cat("corr"), cat("lat"), cat("lcorr"), cat("llat")
        lat_a = cat("lat_a")
        o = {"llm_acc": lcorr.mean(), "dm_acc": corr.mean(), "llm_time_s": llat.sum()}
        for a in ALPHAS:
            acc = np.concatenate([p["conf"][ix] >= p["thr"][a] for p, ix in zip(parts, ix_by_part)])
            hyb = np.where(acc, corr, lcorr)
            t_h = np.nansum(lat) + llat[~acc].sum()
            o[f"avoided_{int(a*100)}"] = acc.mean()
            o[f"hybrid_acc_{int(a*100)}"] = hyb.mean()
            o[f"dm_risk_{int(a*100)}"] = (1 - corr[acc]).mean() if acc.any() else float("nan")
            o[f"hybrid_time_s_{int(a*100)}"] = t_h
            o[f"speedup_{int(a*100)}"] = llat.sum() / t_h if t_h > 0 else float("nan")
            if retimed:  # same resample, archived first-stage timings
                t_a = np.nansum(lat_a) + llat[~acc].sum()
                o[f"hybrid_time_s_{int(a*100)}_archived"] = t_a
                o[f"speedup_{int(a*100)}_archived"] = llat.sum() / t_a if t_a > 0 else float("nan")
        return o

    full = [np.arange(len(p["conf"])) for p in parts]
    point = summarise(full)
    boots = defaultdict(list)
    for _ in range(B):
        st = summarise([rng.integers(0, len(ix), len(ix)) for ix in full])
        for key, v in st.items():
            boots[key].append(v)
    res = {key: ci(boots[key], v) for key, v in point.items()}
    conf = np.concatenate([p["conf"] for p in parts]); corr = np.concatenate([p["corr"] for p in parts])
    lcorr = np.concatenate([p["lcorr"] for p in parts])
    o = np.argsort(-conf, kind="stable"); n = len(conf)
    grid = np.linspace(0, 1, 51); acc_curve = []
    for c in grid:
        m = int(round(c * n)); acc = np.zeros(n, bool); acc[o[:m]] = True
        acc_curve.append(float(np.where(acc, corr, lcorr).mean()))
    result = {"task": task, "name": name, "label": label, "llm": llm_name, "seeds": seeds, "n_test": int(n),
              "metrics": res, "curve": {"avoided": grid.tolist(), "accuracy": acc_curve}}
    if review is not None:
        review.append({**result, "points": hybrid_review_points(parts)})
    return result


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    return plt


def save(fig, outdir, stem):
    fig.savefig(os.path.join(outdir, stem + ".pdf")); fig.savefig(os.path.join(outdir, stem + ".png"), dpi=200)


def fig_rq4(M, outdir, plt):
    n = len(M)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 2.8), squeeze=False)
    for ax, m in zip(axs[0], M):
        for l in m["labels"]:
            c = m["rc"][l]
            ax.plot(c["grid"], c["risk"], color=COL[l], ls=LS[l], lw=1.6, label=l)
            ax.fill_between(c["grid"], c["lo"], c["hi"], color=COL[l], alpha=0.15, lw=0)
        for a in ALPHAS:
            ax.axhline(a, color="#777777", lw=0.7, ls=(0, (2, 2)))
            ax.text(0.99, a, f" {int(a*100)}%", va="bottom", ha="right", fontsize=7.5, color="#555555")
        ax.set_title(nice(m["name"]), fontsize=9); ax.set_xlabel("Coverage (share answered)")
        ax.set_xlim(0, 1); ax.set_ylim(0, None)
    axs[0][0].set_ylabel("Error rate on answered requests"); axs[0][-1].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, outdir, "fig1_risk_coverage"); plt.close(fig)

    import matplotlib.patches as mp
    fig, axs = plt.subplots(1, n, figsize=(3.4 * n, 2.6), squeeze=False, sharey=True)
    for ax, m in zip(axs[0], M):
        x = np.arange(len(m["labels"])); w = 0.38
        for j, (key, hatch, alpha) in enumerate((("ece_raw", "", 1.0), ("ece_recal", "///", 0.45))):
            d = [m["metrics"][l][key] for l in m["labels"]]
            ax.bar(x + (j - 0.5) * w, [v["value"] for v in d], w,
                   yerr=[[max(0.0, v["value"] - v["lo"]) for v in d], [max(0.0, v["hi"] - v["value"]) for v in d]], capsize=2,
                   color=[COL[l] for l in m["labels"]], alpha=alpha, hatch=hatch, edgecolor="#333333", lw=0.5)
        ax.set_xticks(x); ax.set_xticklabels(m["labels"]); ax.set_ylim(0, None); ax.set_title(nice(m["name"]), fontsize=9)
    axs[0][0].set_ylabel("Expected calibration error")
    fig.legend(handles=[mp.Patch(facecolor="#999999", edgecolor="#333333", label="raw / as shipped"),
                        mp.Patch(facecolor="#dddddd", edgecolor="#333333", hatch="///", label="recalibrated")],
               loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    save(fig, outdir, "fig2_calibration"); plt.close(fig)

    Mq = [m for m in M if m["flip_by_margin"]]
    if Mq:
        fig, axs = plt.subplots(1, len(Mq), figsize=(3.4 * len(Mq), 2.6), squeeze=False, sharey=True)
        for ax, m in zip(axs[0], Mq):
            ls = list(m["flip_by_margin"]); w = 0.8 / len(ls); x = np.arange(5)
            for j, l in enumerate(ls):
                rows = m["flip_by_margin"][l]
                ax.bar(x + (j - (len(ls) - 1) / 2) * w, [r["flip"] * 100 for r in rows], w,
                       yerr=[[max(0.0, (r["flip"] - r["lo"]) * 100) for r in rows], [max(0.0, (r["hi"] - r["flip"]) * 100) for r in rows]],
                       capsize=2, color=COL[l], label=l, edgecolor="#333333", lw=0.5, hatch="" if l == "8-bit" else "...")
            ax.set_xticks(x); ax.set_xticklabels(["1\nleast", "2", "3", "4", "5\nmost"])
            ax.set_xlabel("16-bit confidence margin (quintile)"); ax.set_ylim(0, None); ax.set_title(nice(m["name"]), fontsize=9)
        axs[0][0].set_ylabel("Answers changed vs 16-bit (%)"); axs[0][-1].legend(frameon=False, fontsize=8)
        save(fig, outdir, "fig3_flips_by_margin"); plt.close(fig)


def fig_rq2(H, outdir, plt):
    tasks = [t for t in TASKS if any(h["task"] == t for h in H)]
    if not tasks:
        return
    rows = 2
    cols = math.ceil(len(tasks) / rows)
    fig, axs = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.95 * rows), squeeze=False,
                            gridspec_kw={"hspace": 0.34, "wspace": 0.24})
    for ax, t in zip(axs.flat, tasks):
        hs = [h for h in H if h["task"] == t]
        top = 0.0
        for h in hs:
            col = MCOL.get(h["name"], "#000000")
            c = h["curve"]
            ax.plot(np.array(c["avoided"]) * 100, np.array(c["accuracy"]) * 100, color=col,
                    ls=MLS.get(h["name"], "-"), lw=1.7, label=nice(h["name"]))
            top = max(top, max(c["accuracy"]) * 100)
            m = h["metrics"]
            x, y = m["avoided_10"]["value"] * 100, m["hybrid_acc_10"]["value"] * 100

            def whisk(d, v):  # [ [below], [above] ] from a stored {"value","lo","hi"} interval
                if not (np.isfinite(d.get("lo", np.nan)) and np.isfinite(d.get("hi", np.nan))):
                    return None
                return [[max(0.0, v - d["lo"] * 100)], [max(0.0, d["hi"] * 100 - v)]]

            xe, ye = whisk(m["avoided_10"], x), whisk(m["hybrid_acc_10"], y)
            if ye is not None:
                top = max(top, m["hybrid_acc_10"]["hi"] * 100)
            ax.errorbar([x], [y], xerr=xe, yerr=ye, fmt="o", ms=5, color=col, ecolor=col, mfc=col, mec=col,
                        mew=1.0, elinewidth=1.0, capsize=2.6, capthick=1.0, ls="none", zorder=5, clip_on=False)
        la = hs[0]["metrics"]["llm_acc"]["value"] * 100
        top = min(100.0, max(40.0, float(math.ceil(top / 10.0) * 10)))
        ax.axhline(la, color="#444444", lw=0.9, ls=(0, (2, 2)))
        ax.text(3, la - 2.5, "LLM only", va="top", ha="left", fontsize=8.5, color="#444444")
        ax.set_title(TASKS[t], fontsize=10.5)
        ax.set_xlim(0, 100); ax.set_ylim(0, top)  # zero-based: no truncated accuracy axis
        ax.set_yticks(np.arange(0, top + 1, 20)); ax.tick_params(axis="both", labelsize=9)
        if ax is axs[-1][0] or ax is axs[-1][-1]:
            ax.set_xlabel("LLM calls avoided (%)", fontsize=9.5)
        if ax is axs[0][0] or ax is axs[-1][0]:
            ax.set_ylabel("Hybrid accuracy (%)", fontsize=9.5)
    if len(tasks) < rows * cols:
        for ax in axs.flat[len(tasks):]:
            ax.axis("off")
    handles = {}
    for ax in axs.flat:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lb, hd)
    # lower-centre anchor: a second legend row (5 models) grows upwards instead of covering the panel titles
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=min(3, len(handles)),
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.93))
    save(fig, outdir, "fig4_hybrid_tradeoff"); plt.close(fig)


RQ3_ORDER = ["qwen3-4b", "qwen3-4b-rot4", "qwen3-4b-lora10", "qwen3-4b-lora50", "qwen3-4b-loraall", "qwen3-4b-lora50syn"]


def fig_rq3(R, refs, outdir, plt):
    fig, (ax_t, ax_b) = plt.subplots(2, 1, sharex=True, figsize=(4.6, 3.2), squeeze=False,
                                     gridspec_kw={"height_ratios": [4, 1], "hspace": 0.2})
    ax_t, ax_b = ax_t[0], ax_b[0]
    ax_t.set_ylim(70, 100); ax_b.set_ylim(0, 20)  # no data between 20 and 70; the gap is marked
    ax_t.set_yticks([70, 80, 90, 100]); ax_b.set_yticks([0, 10, 20]); ax_t.tick_params(bottom=False, labelbottom=False)
    ax_t.set_xlim(-0.3, 3.3)
    xs = {"qwen3-4b": 0, "qwen3-4b-rot4": 0, "qwen3-4b-lora10": 1, "qwen3-4b-lora50": 2, "qwen3-4b-loraall": 3, "qwen3-4b-lora50syn": 2}

    def pt(n):
        d = R[n]["metrics"][R[n]["ref_label"]]["accuracy"]
        return d["value"] * 100, (d["value"] - d["lo"]) * 100, (d["hi"] - d["value"]) * 100

    def draw(ax, labelled):
        line = [n for n in ["qwen3-4b", "qwen3-4b-lora10", "qwen3-4b-lora50", "qwen3-4b-loraall"] if n in R]
        if line:
            v = [pt(n) for n in line]
            ax.errorbar([xs[n] for n in line], [x[0] for x in v], yerr=[[x[1] for x in v], [x[2] for x in v]],
                        color="#D55E00", marker="o", ms=4, capsize=2, lw=1.4,
                        label="Qwen3-4B: training-free, then LoRA (real data)" if labelled else None)
        for n, mk, lab, colr in (("qwen3-4b-rot4", "s", "Training-free + option rotation", "#E69F00"),
                                 ("qwen3-4b-lora50syn", "^", "LoRA, 50 synthetic/intent", "#009E73")):
            if n in R:
                x0, l0, h0 = pt(n)
                ax.errorbar([xs[n] + 0.08], [x0], yerr=[[l0], [h0]], color=colr, marker=mk, ms=5, capsize=2,
                            ls="none", label=lab if labelled else None)
        lo, hi = ax.get_ylim()
        top_ref = max((r["metrics"][r["ref_label"]]["accuracy"]["value"] * 100 for r in refs.values()), default=0)
        prev = None  # display only: stack labels of near-equal ceilings at least 1.7 points apart (lines stay put)
        for n in sorted(refs, key=lambda n: -refs[n]["metrics"][refs[n]["ref_label"]]["accuracy"]["value"]):
            a = refs[n]["metrics"][refs[n]["ref_label"]]["accuracy"]["value"] * 100
            ax.axhline(a, color=MCOL.get(n, "#444444"), ls=MLS.get(n, "--"), lw=1)
            if lo <= a <= hi:
                if a == top_ref:
                    ax.text(3.32, a, nice(n), va="bottom", fontsize=7, color=MCOL.get(n, "#444444"))
                else:
                    ty = a if prev is None else min(a, prev - 1.7)
                    ax.text(3.32, ty, nice(n), va="top", fontsize=7, color=MCOL.get(n, "#444444"))
                    prev = ty

    draw(ax_t, True); draw(ax_b, False)
    ax_t.spines["bottom"].set_visible(False)
    d = 0.013  # slash break marks on both cut ends of the two segments
    for ax, yedge in ((ax_t, 0.0), (ax_b, 1.0)):
        for xedge in (0.0,):  # only the left side has a y-axis
            for off in (-0.011, 0.003):
                ax.plot((xedge - d + off, xedge + d + off), (yedge - d, yedge + d), transform=ax.transAxes,
                        color="#333333", lw=0.9, clip_on=False)
    ax_b.set_xticks([0, 1, 2, 3]); ax_b.set_xticklabels(["0\n(training-free)", "10", "50", "all\n(~130)"])
    ax_b.set_xlabel("Training examples per intent"); ax_t.set_ylabel("Accuracy (%)")
    ax_t.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, outdir, "fig5_build_decision_model"); plt.close(fig)


def pct(v, nd=1):
    if v is None or v.get("value") is None or not np.isfinite(v["value"]):
        return "–"
    s = f"{v['value']*100:.{nd}f}"
    if "lo" in v and np.isfinite(v.get("lo", np.nan)):
        s += f" [{v['lo']*100:.{nd}f}, {v['hi']*100:.{nd}f}]"
    return s


def num(v, nd=3):
    if v is None or v.get("value") is None:
        return "–"
    s = f"{v['value']:.{nd}f}"
    if "lo" in v and np.isfinite(v.get("lo", np.nan)):
        s += f" [{v['lo']:.{nd}f}, {v['hi']:.{nd}f}]"
    return s


def bold_best(vals, hi=True):
    ok = [i for i, v in enumerate(vals) if v is not None and np.isfinite(v)]
    if len(ok) < 2:
        return None
    return max(ok, key=lambda i: vals[i]) if hi else min(ok, key=lambda i: vals[i])


def bf(s, on):
    return r"\textbf{" + s + "}" if on else s



def review_stats_sections(hybrid_review, routing_review):
    def ratio(k, n):
        return f"{k}/{n} ({k / n:.1%})" if n else "–"

    def status(errors, accepted, alpha):
        if not accepted:
            return "Empty"
        return "Exceeds" if 100 * errors > alpha * accepted else "Meets"

    def interval(bounds):
        return f"[{100 * bounds[0]:+.2f}, {100 * bounds[1]:+.2f}]"

    def table(title, description, columns):
        return ["", title, "", *description, "", row(*columns), row(*(["---"] * len(columns)))]

    def row(*cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    if not hybrid_review and not routing_review:
        return []
    settings = [(h, p) for h in hybrid_review for p in h["points"]]
    keys = ("Task", "Decision model", "Prec.", "Target α")
    risks, glide_risks, nemo_risks, targets, by_scope, by_seed, contrasts, times = [], [], [], [], [], [], [], []
    for h, p in settings:
        alpha, c, metrics = p["alpha"], p["pooled"], h["metrics"]
        pre = (TASKS[h["task"]], nice(h["name"]), h["label"], f"{alpha}%")
        n, accepted, errors = (c[k] for k in ("n", "accepted", "errors"))
        result = status(errors, accepted, alpha)
        (glide_risks if h["name"] == GLIDE else nemo_risks if h["name"] == NEMO else risks).append((alpha, result))
        targets.append(row(*pre, n, ratio(accepted, n), ratio(errors, accepted), result))
        for label, group in p["scope"].items():
            n_group = group["n"]
            by_scope.append(row(*pre, label, n_group, ratio(group["accepted"], n_group),
                                ratio(group["errors"], group["accepted"]), ratio(group["hybrid"], n_group),
                                ratio(group["llm"], n_group), ratio(group["hybrid_oos"], n_group),
                                ratio(group["llm_oos"], n_group)))
        for seed, counts in p["seeds"].items():
            ns = counts["n"]
            by_seed.append(row(*pre, seed, ns, ratio(counts["accepted"], ns),
                               ratio(counts["hybrid"], ns), ratio(counts["llm"], ns),
                               ratio(counts["errors"], counts["accepted"]),
                               f"{100 * (counts['hybrid'] - counts['llm']) / ns:+.2f}" if ns else "–"))
        contrasts.append(row(*pre, n, p["n_ids"], f"{100 * (c['hybrid'] - c['llm']) / n:+.2f}",
                             interval(p["fixed"]), interval(p["refit"])))
        times.append(row(*pre, f"{metrics[f'avoided_{alpha}']['value']:.1%}",
                         f"{metrics[f'hybrid_time_s_{alpha}']['value']:.3f}{tm(h['name'])}", f"{metrics['llm_time_s']['value']:.3f}",
                         f"{metrics[f'speedup_{alpha}']['value']:.2f}{tm(h['name'])}"))

    def tally(results):
        empty = results.count("Empty")
        return f"{results.count('Exceeds')} of {len(results) - empty} non-empty settings exceeded target; {empty} accepted nothing"

    md = ["", "## Supplement: Target misses on test", "",
          "An accepted error is a wrong decision-model answer among accepted test rows. The cutoff targets empirical "
          "calibration risk; it is not an error guarantee. Status compares exact counts before formatting; risk is "
          "undefined if nothing was accepted. Settings below pool test rows over the available seeds."]
    if targets:
        md += ["", "**RQ2 overall:** " + tally([s for _, s in risks]) + ".", ""]
        md += [f"- {alpha}%: {tally([s for a, s in risks if a == alpha])}." for alpha in sorted({a for a, _ in risks})]
        if glide_risks:
            md += ["", "**RQ2 GLiDE-9B only (not included in the tallies above):** " + tally([s for _, s in glide_risks]) + "."]
            md += [f"- {alpha}%: {tally([s for a, s in glide_risks if a == alpha])}." for alpha in sorted({a for a, _ in glide_risks})]
        if nemo_risks:
            md += ["", "**RQ2 Nemotron only (not included in the tallies above):** " + tally([s for _, s in nemo_risks]) + "."]
            md += [f"- {alpha}%: {tally([s for a, s in nemo_risks if a == alpha])}." for alpha in sorted({a for a, _ in nemo_risks})]
        md += table("### RQ2 settings", [], (*keys, "Test rows", "Accepted / test", "Errors / accepted", "Status")) + targets
    if routing_review:
        rows = [(name, label, alpha, sc, n, accepted, errors, status(errors, accepted, alpha))
                for name, label, alpha, sc, n, accepted, errors in routing_review]
        md += table("### RQ4 precision routing (separate from RQ2)", [
            "A reuses the reference temperature and threshold; B refits the temperature only; C refits both. "
            "The RQ4 tally counts each scenario cell separately, including reference/overlapping RQ2 policies.",
            "", "**RQ4 overall:** " + tally([r[-1] for r in rows]) + "."],
            ("Decision model", "Prec.", "Target α", "Scenario", "Test rows", "Accepted / test", "Errors / accepted", "Status"))
        md += [row(nice(name), l, f"{a}%", sc, n, ratio(acc, n), ratio(err, acc), st)
               for name, l, a, sc, n, acc, err, st in rows]

    if by_scope:
        md += table("## Supplement: CLINC150 in-scope vs out-of-scope", [
            "Groups are defined by gold `oos` vs the included in-scope intents; omitted intents are not tested as OOS. "
            "Coverage and accuracy use all test rows in each group; accepted error uses only accepted rows. "
            "Predicting `oos` measures recall on OOS rows and the false-OOS rate on in-scope rows."],
            (*keys, "Gold group", "Test rows", "Coverage", "Accepted error", "Hybrid accuracy", "Fallback accuracy",
             "Hybrid predicts OOS", "Fallback predicts OOS")) + by_scope
    if by_seed:
        md += table("## Supplement: Per-seed hybrid vs fallback-only", [
            "The two systems are scored on the same test rows; Δ = hybrid minus fallback accuracy in percentage points. "
            "For BANKING77 and CLINC150 the seeds select different intent subsets, not independent runs of the same benchmark."],
            (*keys, "Seed", "Test rows", "Accepted / test", "Hybrid correct / test", "Fallback correct / test",
             "Errors / accepted", "Δ (pp)")) + by_seed
        md += table("## Supplement: Paired hybrid-minus-fallback accuracy", [
            f"Exploratory 95% percentile intervals ({REVIEW_DRAWS:,} draws; test RNG seed {REVIEW_SEED}, "
            f"calibration RNG seed {REVIEW_SEED + 1}). Sample unique test request IDs with replacement across seeds, "
            "retaining all paired hybrid/fallback rows for each sampled ID. The estimand weights rows, not IDs equally: "
            "each replicate divides its net extra correct answers by its resampled row count.", "",
            "Fixed: keep each seed's fitted temperature and cutoff unchanged. Refit: independently resample pooled "
            "calibration IDs, retaining their seed occurrences, and re-select each seed's cutoff in each draw; "
            "temperature remains fixed. Both are conditional on the observed intent subsets, models, and scored fallback; "
            "neither adjusts for multiple comparisons or establishes equivalence."],
            (*keys, "Test rows", "Unique test IDs", "Δ (pp)", "Fixed 95% CI (pp)", "Refit-cutoff 95% CI (pp)")) + contrasts
        md += table("## Supplement: Calls avoided vs elapsed time (offline replay)", [
            "Serial offline replay of separately timed test predictions, not measured live cascade latency. "
            "Hybrid time sums first-stage time on all test rows plus fallback time on deferred rows "
            "(first-stage times of Clef-flash 16-bit, GLiDE-9B and Nemotron-8B re-timed, fallback times archived). "
            "LLM-only time sums fallback time on all rows; the ratio is LLM-only / hybrid, so below one means slower. "
            "Replay excludes model loading, switching, and routing overhead; even an always-defer setting pays the "
            "first-stage cost here."],
            (*keys, "Fallback calls avoided", "Hybrid time (s)", "LLM-only time (s)", "Speed ratio (×)")) + times
        if any((h["name"], h["label"]) in RETIMED for h in hybrid_review):
            md += ["", retime_note(), "The ratio compares a re-timed first stage with LLM-only times from the original session."]
        if any(h["name"] == NEMO for h in hybrid_review):
            md += ["", NEMO_NOTE]
    return md + [""]


def retime_section(R):
    I = RETIME_INFO
    if not I:
        return []
    per = I["per_run"]
    md = ["", "## Re-timing provenance and drift check (stage R2)", "",
          f"**Provenance:** first-stage timings of Clef-flash 16-bit, GLiDE-9B and Nemotron-8B 8-bit come from {I['runs']} canonical runs "
          f"in `raw_retime/` (meta dates {I['date_first']} to {I['date_last']}); scores, gold, options, seed and row/meta keys were "
          f"asserted bit-identical to the archived runs (by request id) before any timing was used. Quiet-machine gate: 1-min load "
          f"average limit {I['load_limit']:.1f} (raised from 2.0 with owner approval before this run), no Chrome/Telegram/`claude` CLI, "
          f"nothing on :8000, no non-Hermes process above 25% CPU; Hermes desktop app allowed but recorded. Max 1-min load average in "
          f"`conditions.log` snapshots and gate records: {I['max_load_conditions_log']:.2f}; in the per-minute sampler log "
          f"({I['n_sampler']} readings during the session): {I['max_load_sampler']:.2f}. Max Hermes CPU in a gate record: "
          f"{I['max_hermes_cpu']:.1f}%. Gate records: {I['n_gate_records']}, of which {I['n_gate_not_quiet']} not quiet (the gate then waited "
          "and re-checked). An earlier attempt (00:34-01:04 the same night) aborted at the gate before writing any run; it is not part of these runs.",
          "", "Drift is reported, not adjusted: archived values are used only where stated in the notes under the RQ1, RQ2, RQ4 and replay tables.", ""]
    names = {"clef-flash": "Clef-flash 16-bit", GLIDE: "GLiDE-9B 16-bit", NEMO: "Nemotron-8B 8-bit"}
    md += ["### Drift across the 8 runs per model (median per-request latency, ms, runs in time order)", "",
           "The 8 runs cover four tasks (and three seeds for BANKING77 and CLINC150), so their medians differ by request mix as "
           "well as by time; the re-timed / archived ratio of the same request ids is the content-neutral view.", "",
           "| Model | Min | Max | Max / min | First run | Last run | All 8 runs in time order | Re-timed / archived: min | max |",
           "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        d = I["drift"][n]; v = [x["median_ms"] for x in d]; rt_ = [x["median_ms"] / x["archived_median_ms"] for x in d]
        md.append(f"| {names[n]} | {min(v):.1f} | {max(v):.1f} | {max(v) / min(v):.3f} | {v[0]:.1f} | {v[-1]:.1f} | " +
                  ", ".join(f"{x:.1f}" for x in v) + f" | {min(rt_):.3f} | {max(rt_):.3f} |")
    md += ["", "### Per run: re-timed vs archived median latency (ms) and machine conditions during the run", "",
           "| Model | Task | Seed | Start - end (CET) | Re-timed median | Archived median | Ratio | Max 1-min load | Readings >= "
           f"{I['load_limit']:.1f} | Gate not quiet before | Hermes CPU at gate (%) | Thermal / non-AC |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_exc = 0
    for n in names:
        for x in I["drift"][n]:
            t, _, _, k, sd = x["key"]
            q = per[next(st for st, v in per.items() if v["key"] == x["key"])]
            exc = [e for e in q["load_excursions"]]
            n_exc += bool(exc or q["gate_not_quiet"] or q["thermal_excursions"] or q["non_ac"] or q["hermes_spike"])
            hm = "-" if q["hermes_cpu_max"] is None else f"{q['hermes_cpu_max']:.1f}" + (" (spike)" if q["hermes_spike"] else "")
            md.append(f"| {names[n]} | {TASKS[t]} | {sd} | {q['start'][11:16]} - {q['end'][11:16]} | {x['median_ms']:.1f} | "
                      f"{x['archived_median_ms']:.1f} | {x['median_ms'] / x['archived_median_ms']:.3f} | "
                      f"{q['max_load']:.2f} | {len(exc)} | {q['gate_not_quiet']} | {hm} | {q['thermal_excursions']} / {q['non_ac']} |")
    md += ["", f"Excursions: {n_exc} of {I['runs']} runs had at least one of: a load reading >= {I['load_limit']:.1f} inside the run window, a "
           "gate record that was not quiet before the run, a thermal warning, battery power, or a Hermes total >= "
           f"{HERMES_SPIKE:.0f}% CPU at the gate. All {I['runs']} runs are used; none was dropped or adjusted. By kind: "
           f"{sum(1 for q in per.values() if q['load_excursions'])} runs with a load reading >= {I['load_limit']:.1f} in the run window "
           f"or its before/after snapshots; {sum(1 for q in per.values() if q['gate_not_quiet'])} runs preceded by a not-quiet gate check; "
           f"{sum(1 for q in per.values() if q['hermes_spike'])} runs with a Hermes spike at the gate (measured over 20 s before the run, not during it); "
           f"{sum(1 for q in per.values() if q['thermal_excursions'] or q['non_ac'])} with a thermal or power flag.", ""]
    ex = [(per[st], st) for st in per if per[st]["load_excursions"] or per[st]["gate_not_quiet"] or per[st]["hermes_spike"]]
    ex.sort(key=lambda z: z[0]["start"])
    if ex:
        md += ["Excursion detail (time: 1-min load average; gate offenders before the run):", ""]
        for q, st in ex:
            parts = []
            if q["load_excursions"]:
                parts.append("load " + ", ".join(f"{t[11:19]}: {v:.2f}" for t, v in q["load_excursions"]))
            if q["gate_not_quiet"]:
                parts.append(f"gate not quiet {q['gate_not_quiet']}x before the run ({'; '.join(q['gate_offenders'])})")
            if q["hermes_spike"]:
                parts.append(f"Hermes {q['hermes_cpu_max']:.1f}% CPU at the gate")
            md.append(f"- `{st}` ({q['start'][11:19]} - {q['end'][11:19]}): " + " | ".join(parts))
        md.append("")
    md += ["### Re-timed vs archived median latency per task (pooled over seeds)", "",
           "| Model | Task | Archived (ms) | Re-timed (ms) | Re-timed / archived |", "|---|---|---|---|---|"]
    for n, lab in (("clef-flash", "16-bit"), (GLIDE, "16-bit"), (NEMO, "8-bit")):
        for t in TASKS:
            r = next((r for (tt, nn, kk), r in R.items() if tt == t and nn == n and not (t == "banking77" and kk != 20)), None)
            if r is None:
                continue
            m = r["metrics"][lab]
            a_, b_ = m["median_latency_ms_archived"]["value"], m["median_latency_ms"]["value"]
            md.append(f"| {names[n]} | {TASKS[t]} | {a_:.0f} | {b_:.0f} | {b_ / a_:.3f} |")
    return md + [""]



def corrected_order_section(runs, order_dir):
    method = "reverse-original-lexical-clef-choice-v1"
    # only the four standard tasks; no smoke or full-label runs
    options_per_task = {"banking77": 20, "boolq": 2, "sst5": 5, "clinc150": 20}
    expected = {}
    for task, k in options_per_task.items():
        widths = ("16-bit", "8-bit", "4-bit") if task == "banking77" else ("16-bit",)
        seeds = range(3) if task in ("banking77", "clinc150") else range(1)
        for label in widths:
            for seed in seeds:
                prefix = "" if task == "banking77" else f"{task}--"
                expected[f"{prefix}clef-flash-rev__{label}__k{k}__seed{seed}.jsonl"] = (task, label, k, seed)
    actual = {os.path.basename(p) for p in glob.glob(os.path.join(order_dir, "*.jsonl"))}
    if actual != expected.keys():
        raise SystemExit(f"{order_dir}: corrected run manifest mismatch; "
                         f"missing {sorted(expected.keys() - actual)}, unexpected {sorted(actual - expected.keys())}")

    totals = defaultdict(lambda: [0, 0])
    by_seed = []
    for filename, (task, label, k, seed) in expected.items():
        path = os.path.join(order_dir, filename)
        reference = filename.replace("clef-flash-rev__", "clef-flash__", 1)
        forward = runs.get((task, "clef-flash", label, k, seed), {}).get("rows", [])
        if not forward:
            raise SystemExit(f"{path}: missing archived forward run {reference}")
        sidecar = path.removesuffix(".jsonl") + ".meta.json"
        if not os.path.isfile(sidecar):
            raise SystemExit(f"{path}: missing completion sidecar")
        with open(sidecar) as f:
            meta = json.load(f)
        if (meta.get("method"), meta.get("n_items"), meta.get("forward_reference")) != (method, len(forward), reference):
            raise SystemExit(f"{path}: completion sidecar disagrees with the archived forward run")
        with open(path) as f:
            reverse = [json.loads(line) for line in f]
        a, b = [{r["id"]: r for r in side} for side in (forward, reverse)]
        if len(a) != len(forward) or len(b) != len(reverse) or a.keys() != b.keys():
            raise SystemExit(f"{path}: duplicate or mismatched request IDs")
        flipped = 0
        for id_, canonical in a.items():
            rev = b[id_]
            if (rev.get("orderfix_method") != method or canonical["seed"] != seed or
                    any(canonical[f] != rev[f] for f in ("gold", "options", "seed"))):
                raise SystemExit(f"{path}: mismatched pair {id_}")
            scores = [np.asarray(r["scores"]) for r in (canonical, rev)]
            if len(canonical["options"]) != k or any(s.shape != (k,) or not np.isfinite(s).all() for s in scores):
                raise SystemExit(f"{path}: invalid score vector for {id_}")
            flipped += int(np.argmax(scores[0]) != np.argmax(scores[1]))
        by_seed.append((task, label, seed, flipped, len(a)))
        totals[(task, label)][0] += flipped
        totals[(task, label)][1] += len(a)

    def row(task, label, seed, flips, n):
        p, lo, hi = wilson(flips, n)
        return (f"| {TASKS[task]} | {label} | {seed} | {flips}/{n} | {p:.3%} | "
                f"{pct({'value': p, 'lo': lo, 'hi': hi})} |")

    summary = ["The 8-bit and 4-bit BANKING77 runs are first reversal measurements, not replacements."]
    if all(flips * 100 < n for (task, _), (flips, n) in totals.items() if task == "banking77"):
        summary.append("Pooled BANKING77 reversal rates are below 1% at all three bit-widths.")
    return ["", "## Corrected Clef-flash option-order flips (raw_orderfix/)", "",
            "These rates supersede Clef-flash's archived 0.0% option-order flips in RQ1 and RQ3. "
            "The library sorted option keys before encoding, so the archived reversal did not change the model input. "
            "The corrected runs reverse the archived encoded order and preserve the semantic labels. "
            "The archived Laya and Qwen reversals remain valid. " + " ".join(summary), "",
            "A flip is a different top-scoring semantic label for the same request ID in a full-run matched pair "
            "with the archived canonical scores. Pooled rates weight request rows across seeds. The Wilson intervals "
            "use the archived convention and do not account for repeated IDs across seeds.", "",
            "| Task | Precision | Seed | Flips / paired | Rate (3 d.p.) | Order flips % [95% Wilson CI] |",
            "|---|---|---|---|---|---|",
            *[row(*run) for run in by_seed],
            *[row(task, label, "Pooled", flips, n) for (task, label), (flips, n) in totals.items()], ""]


def glide_order_section(runs):
    """Per-seed and pooled flips (first-max argmax of forward vs reversed scores)."""
    rows, tot = [], defaultdict(lambda: [0, 0])
    for (t, n, l, k, s) in sorted(runs):
        if n != GLIDE or (t, n + "-rev", l, k, s) not in runs:
            continue
        a = {r["id"]: int(np.argmax(r["scores"])) for r in runs[(t, n, l, k, s)]["rows"]}
        b = {r["id"]: int(np.argmax(r["scores"])) for r in runs[(t, n + "-rev", l, k, s)]["rows"]}
        common = set(a) & set(b)
        f = sum(a[i] != b[i] for i in common)
        rows.append((t, l, s, f, len(common)))
        tot[(t, l)][0] += f; tot[(t, l)][1] += len(common)
    if not rows:
        return []
    def row(t, l, s, f, n):
        p, lo, hi = wilson(f, n)
        return f"| {TASKS[t]} | {l} | {s} | {f}/{n} | {pct({'value': p, 'lo': lo, 'hi': hi})} |"
    return ["", "## GLiDE-9B option-order flips (raw_glide/)", "",
            "A flip is a different top-scoring option for the same request ID between GLiDE-9B's canonical run and its own "
            "reversed run. GLiDE-9B's encoder renders the options in the order given (NOTES_glide.md), so the reversal "
            "changes the model input and no order correction is needed. Pooled rates weight request rows across seeds; "
            "Wilson intervals do not account for repeated IDs across seeds.", "",
            "| Task | Precision | Seed | Flips / paired | Order flips % [95% Wilson CI] |", "|---|---|---|---|---|",
            *[row(*r) for r in rows], *[row(t, l, "Pooled", f, n) for (t, l), (f, n) in tot.items()], ""]


def nemo_order_section(runs):
    rows, tot = [], defaultdict(lambda: [0, 0])
    for (t, n, l, k, s) in sorted(runs):
        if n != NEMO or (t, n + "-rev", l, k, s) not in runs:
            continue
        a = {r["id"]: int(np.argmax(r["scores"])) for r in runs[(t, n, l, k, s)]["rows"]}
        b = {r["id"]: int(np.argmax(r["scores"])) for r in runs[(t, n + "-rev", l, k, s)]["rows"]}
        common = set(a) & set(b)
        f = sum(a[i] != b[i] for i in common)
        rows.append((t, l, s, f, len(common)))
        tot[(t, l)][0] += f; tot[(t, l)][1] += len(common)
    if not rows:
        return []
    def row(t, l, s, f, n):
        p, lo, hi = wilson(f, n)
        return f"| {TASKS[t]} | {l} | {s} | {f}/{n} | {pct({'value': p, 'lo': lo, 'hi': hi})} |"
    return ["", "## Nemotron-8B option-order flips (raw_nemotron/)", "",
            "A flip is a different top-scoring option for the same request ID between Nemotron-8B's canonical run and its own "
            "reversed run. Nemotron-8B's runner lists the options in the order given (NOTES_nemotron.md), so the reversal "
            "changes the model input and no order correction is needed. Pooled rates weight request rows across seeds; "
            "Wilson intervals do not account for repeated IDs across seeds.", "",
            "| Task | Precision | Seed | Flips / paired | Order flips % [95% Wilson CI] |", "|---|---|---|---|---|",
            *[row(*r) for r in rows], *[row(t, l, "Pooled", f, n) for (t, l), (f, n) in tot.items()], ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw"); ap.add_argument("--llm", default="llm")
    ap.add_argument("--raw-orderfix", help="completed corrected Clef reversal directory (defaults to raw_orderfix beside --raw, if present)")
    ap.add_argument("--raw-glide", help="GLiDE-9B runs (defaults to raw_glide beside --raw, if present)")
    ap.add_argument("--raw-nemotron", help="Nemotron-8B runs (defaults to raw_nemotron beside --raw, if present)")
    ap.add_argument("--raw-retime", help="quiet-session re-timed runs of Clef-flash 16-bit, GLiDE-9B, Nemotron-8B (defaults to "
                    "raw_retime beside --raw; 'none' = use archived timings only)")
    ap.add_argument("--out", default="analysis"); ap.add_argument("--figs", default="figures")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--llm_name", default=None, help="fallback LLM name (default: the first found)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rng_glide = np.random.default_rng(1)  # separate stream: GLiDE must not shift the older models' bootstraps
    rng_nemo = np.random.default_rng(2)  # likewise for Nemotron
    pick = lambda n: rng_glide if is_glide(n) else (rng_nemo if is_nemo(n) else rng)
    runs = load(a.raw)
    if not runs:
        raise SystemExit(f"No runs in {a.raw}/")
    glide_dir = a.raw_glide if a.raw_glide is not None else os.path.join(os.path.dirname(os.path.abspath(a.raw)), "raw_glide")
    if os.path.isdir(glide_dir):  # top-level *.jsonl only: smoke/ is not data
        glide_runs = load(glide_dir)
        if set(glide_runs) & set(runs):
            raise SystemExit("raw_glide/ run keys collide with raw/")
        runs.update(glide_runs)
    nemo_dir = a.raw_nemotron if a.raw_nemotron is not None else os.path.join(os.path.dirname(os.path.abspath(a.raw)), "raw_nemotron")
    if os.path.isdir(nemo_dir):  # top-level *.jsonl only: smoke/ is not data
        nemo_runs = load(nemo_dir)
        if set(nemo_runs) & set(runs):
            raise SystemExit("raw_nemotron/ run keys collide with raw/ or raw_glide/")
        runs.update(nemo_runs)
    rt_dir = a.raw_retime if a.raw_retime is not None else os.path.join(os.path.dirname(os.path.abspath(a.raw)), "raw_retime")
    rt_runs = {}
    if a.raw_retime != "none":
        if not os.path.isdir(rt_dir):
            raise SystemExit(f"{rt_dir} not found (pass --raw-retime none to use the archived timings only)")
        rt_runs = load_retime(rt_dir, runs)  # asserts bit-identical scores, then fills LAT_T (latency only)
        RETIME_INFO.update(retime_conditions(rt_dir, rt_runs))
        RETIME_INFO["drift"] = retime_drift(rt_runs, runs)
    sibling = os.path.join(os.path.dirname(os.path.abspath(a.raw)), "raw_orderfix")
    order_dir = a.raw_orderfix if a.raw_orderfix is not None else (sibling if os.path.isdir(sibling) else None)
    corrected_order = corrected_order_section(runs, order_dir) if order_dir is not None else []
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.figs, exist_ok=True)
    plt = setup_mpl()
    combos = sorted({(t, n, k) for (t, n, l, k, s) in runs})
    print("runs found:", sorted({(t, n, l, k) for (t, n, l, k, s) in runs}))
    R, routing_review = {}, []
    for t, n, k in combos:
        print(f"analysing {t} {n} k={k}", flush=True)
        r = analyse_model(t, n, k, runs, a.boot, pick(n), routing_review if t == "banking77" and k == 20 else None)
        if r:
            R[(t, n, k)] = r
    MD = ["# Results (auto-generated by analyze.py)", "",
          "Test halves pooled over seeds; [95% bootstrap CI] unless noted. ECE = expected calibration error; "
          "AURC = area under the risk–coverage curve.", ""]
    TEX = {}

    MD += ["## RQ1: decision models across task types (reference precision)", ""]
    rows1 = []
    for t in TASKS:
        for (tt, n, k), r in R.items():
            if tt != t or n.endswith("-rev") or n.endswith("-rot4") or "-lora" in n or (t == "banking77" and k != 20):
                continue
            l = r["ref_label"]
            rows1.append((t, n, l, r["metrics"][l], order_flips(t, n, l, k, runs)))
    MD += ["| Task | Model | Precision | Accuracy % | Macro-F1 % | ECE raw | ECE recal. | Median latency ms | Order flips % |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t, n, l, d, of in rows1:
        MD.append(f"| {TASKS[t]} | {nice(n)} | {l} | {pct(d['accuracy'])} | {d['macro_f1']['value']*100:.1f} | "
                  f"{num(d['ece_raw'])} | {num(d['ece_recal'])} | {d['median_latency_ms']['value']:.0f}{tm(n)} | {pct(of)} |")
    if any((n, l) in RETIMED for _, n, l, *_ in rows1):
        cl = [d for _, n, l, d, _ in rows1 if (n, l) == ("clef-flash", "16-bit")]
        MD += ["", retime_note(), "Order-flip runs and the RQ4 timings below are unchanged archive values; RQ4 compares "
               "16/8/4-bit within one original session, so its Clef-flash 16-bit latency (archived, " +
               "/".join(f"{d['median_latency_ms_archived']['value']:.0f}" for d in cl) +
               " ms on the four tasks in the order above) differs from the re-timed value in this table by design."]
    if any(n == GLIDE for _, n, *_ in rows1):
        MD += ["",
               "Order flips for GLiDE-9B come from its own reversed runs (raw_glide/); its encoder keeps option order "
               "(NOTES_glide.md). The Clef-flash value in this table is the archived no-op reversal; its corrected "
               "rates are in the section 'Corrected Clef-flash option-order flips' below."]
    if any(n == NEMO for _, n, *_ in rows1):
        MD += ["", NEMO_NOTE,
               "Order flips for Nemotron-8B come from its own reversed runs (raw_nemotron/); its runner keeps option order "
               "(NOTES_nemotron.md)."]
    T = [r"\begin{table}[t]", r"\centering",
         r"\caption{Decision models, a training-free LLM readout and a fine-tuned classifier across four task types "
         r"(test halves; best per task in bold). ECE: expected calibration error. Order flips: answers that change "
         r"when the option order is reversed.}", r"\label{tab:rq1}", r"\small", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Task & Model & Acc.\ (\%) & ECE & Latency (ms) & Order flips (\%) \\", r"\midrule"]
    for t in TASKS:
        rr = [x for x in rows1 if x[0] == t]
        if not rr:
            continue
        ba = bold_best([x[3]["accuracy"]["value"] for x in rr]); be = bold_best([x[3]["ece_raw"]["value"] for x in rr], False)
        bl = bold_best([x[3]["median_latency_ms"]["value"] for x in rr], False)
        bo = bold_best([x[4]["value"] if x[4] else None for x in rr], False)
        for i, (_, n, l, d, of) in enumerate(rr):
            acc_s = bf(f"{d['accuracy']['value']*100:.1f}", ba == i)
            ece_s = bf(f"{d['ece_raw']['value']:.3f}", be == i)
            lat_s = bf(f"{d['median_latency_ms']['value']:.0f}", bl == i)
            of_s = bf(f"{of['value']*100:.1f}", bo == i) if of else "--"
            T.append(f"{TASKS[t] if i == 0 else ''} & {nice(n)} & {acc_s} & {ece_s} & {lat_s} & {of_s} \\\\")
        T.append(r"\midrule")
    if T[-1] == r"\midrule":
        T[-1] = r"\bottomrule"
    T += [r"\end{tabular}}", r"\end{table}"]
    TEX["rq1"] = T

    llm = load_llm(a.llm) if os.path.isdir(a.llm) else {}
    H, hybrid_review = [], []
    if llm:
        names = sorted({n for (t, n, k, s) in llm})
        llm_name = a.llm_name or names[0]
        if len(names) > 1 and not a.llm_name:
            print(f"several LLMs found {names}; using {llm_name} (choose with --llm_name)")
        for (t, n, k), r in R.items():
            if n.endswith("-rev") or (t == "banking77" and k != 20):
                continue
            for l in r["labels"]:
                if l in ("16-bit", "full", "4-bit") or (n == NEMO and l == "8-bit"):  # Nemotron's single label is 8-bit
                    h = hybrid(t, n, l, k, runs, llm, llm_name, max(200, a.boot // 4), pick(n), hybrid_review)
                    if h:
                        H.append(h)
        MD += ["", f"## RQ2: hybrid pipeline (fallback LLM: {llm_name})", "",
               "The decision model answers when its recalibrated confidence passes the threshold chosen on the calibration half; "
               "otherwise the LLM's generated answer is used. Time = decision-model time for all requests + LLM time for deferred ones "
               "(first-stage times of Clef-flash 16-bit, GLiDE-9B and Nemotron-8B re-timed, LLM times archived).", "",
               "| Task | Decision model | Prec. | LLM-only acc % | DM-only acc % | α | LLM calls avoided % | Hybrid acc % | DM error on answered % | Speed-up × |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for h in H:
            d = h["metrics"]
            for al in ALPHAS:
                s = int(al * 100)
                MD.append(f"| {TASKS[h['task']]} | {nice(h['name'])} | {h['label']} | {pct(d['llm_acc'])} | {pct(d['dm_acc'])} | {s}% | "
                          f"{pct(d[f'avoided_{s}'])} | {pct(d[f'hybrid_acc_{s}'])} | {pct(d[f'dm_risk_{s}'])} | {d[f'speedup_{s}']['value']:.2f}{tm(h['name'])} |")
        if any((h["name"], h["label"]) in RETIMED for h in H):
            MD += ["", retime_note(), "The speed-up compares a re-timed first stage with LLM-only times from the original session."]
        if any(h["name"] == NEMO for h in H):
            MD += ["", NEMO_NOTE]
        T = [r"\begin{table}[t]", r"\centering",
             r"\caption{Hybrid pipeline at a target decision-model error of 10\%: share of requests the decision model answers "
             r"itself (LLM calls avoided), accuracy of the hybrid compared with the LLM alone, and speed-up in total time.}",
             r"\label{tab:rq2}", r"\small", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Task & Decision model & Calls avoided (\%) & Hybrid acc.\ (\%) & LLM-only acc.\ (\%) & Speed-up \\", r"\midrule"]
        for h in [h for h in H if h["label"] in ("16-bit", "full") or h["name"] == NEMO]:
            d = h["metrics"]
            T.append(f"{TASKS[h['task']]} & {nice(h['name'])} & {d['avoided_10']['value']*100:.1f} & "
                     f"{d['hybrid_acc_10']['value']*100:.1f} & {d['llm_acc']['value']*100:.1f} & {d['speedup_10']['value']:.2f}$\\times$ \\\\")
        T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        TEX["rq2"] = T
        fig_rq2([h for h in H if (h["label"] in ("16-bit", "full") or h["name"] == NEMO) and "-lora" not in h["name"] and not h["name"].endswith("-rot4")],
                a.figs, plt)
    else:
        MD += ["", "## RQ2: hybrid pipeline", "", f"No LLM runs found in {a.llm}/ (run run_llm.py).", ""]

    R3 = {n: R[("banking77", n, 20)] for n in RQ3_ORDER if ("banking77", n, 20) in R}
    refs = {n: R[("banking77", n, 20)] for n in ("clef-flash", GLIDE, NEMO, "deberta-v3-base") if ("banking77", n, 20) in R}
    if len(R3) > 1:
        MD += ["", "## RQ3: building a decision model from Qwen3-4B (BANKING77, 20 intents)", "",
               "| Variant | Accuracy % | Macro-F1 % | ECE raw | ECE recal. | AURC | Order flips % |", "|---|---|---|---|---|---|---|"]
        T = [r"\begin{table}[t]", r"\centering", r"\caption{Turning Qwen3-4B into a decision model (BANKING77, 20 intents).}",
             r"\label{tab:rq3}", r"\small", r"\begin{tabular}{lrrr}", r"\toprule", r"Variant & Acc.\ (\%) & ECE & AURC \\", r"\midrule"]
        for n in list(R3) + list(refs):
            r = R3.get(n) or refs[n]; d = r["metrics"][r["ref_label"]]
            of = order_flips("banking77", n, r["ref_label"], 20, runs)
            MD.append(f"| {nice(n)} | {pct(d['accuracy'])} | {d['macro_f1']['value']*100:.1f} | {num(d['ece_raw'])} | "
                      f"{num(d['ece_recal'])} | {num(d['aurc'])} | {pct(of)} |")
            T.append(f"{nice(n)} & {d['accuracy']['value']*100:.1f} & {d['ece_raw']['value']:.3f} & {d['aurc']['value']:.3f} \\\\")
        T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        TEX["rq3"] = T
        fig_rq3(R3, refs, a.figs, plt)

    M4 = [r for (t, n, k), r in R.items() if t == "banking77" and k == 20 and len(r["labels"]) > 1]
    order = {"qwen3-4b": 0, "clef-flash": 1}
    M4.sort(key=lambda m: order.get(m["name"], 9))
    if M4:
        MD += ["", "## RQ4: precision (BANKING77, 20 intents)", ""]
        T = [r"\begin{table}[t]", r"\centering",
             r"\caption{Effect of precision (BANKING77, 20 intents, test halves). AURC: area under the risk--coverage curve "
             r"after recalibration. Flips: answers that differ from the 16-bit model.}", r"\label{tab:rq4}", r"\small",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Model & Prec. & Acc.\ (\%) & ECE raw & ECE recal. & AURC & Flips (\%) & Mem.\ (GB) \\", r"\midrule"]
        R4 = [r"\begin{table}[t]", r"\centering",
              r"\caption{Routing after quantisation, target error $\alpha = 10\%$: coverage / realised error on the test half (\%). "
              r"A: 16-bit temperature and threshold reused; B: temperature refitted; C: temperature and threshold refitted.}",
              r"\label{tab:rq4routing}", r"\small", r"\begin{tabular}{llrrrrrr}", r"\toprule",
              # coverage and error in separate right-aligned columns
              r" & & \multicolumn{2}{c}{A: reuse} & \multicolumn{2}{c}{B: recalibrate} & \multicolumn{2}{c}{C: re-threshold} \\",
              r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
              r"Model & Prec. & Cov. & Err. & Cov. & Err. & Cov. & Err. \\", r"\midrule"]
        for m in M4:
            MD += [f"### {nice(m['name'])}", "",
                   "| Precision | Accuracy % | ECE raw | ECE recal. | Mean conf. raw % | AURC | Flips vs 16-bit % | Fitted T | Latency ms | Memory GB |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for i, l in enumerate(m["labels"]):
                d = m["metrics"][l]; mem = d["peak_memory_gb"]["value"]
                MD.append(f"| {l} | {pct(d['accuracy'])} | {num(d['ece_raw'])} | {num(d['ece_recal'])} | {pct(d['mean_conf_raw'])} | "
                          f"{num(d['aurc'])} | {pct(d['flip_vs_ref'])} | {d['T_fitted']['value']:.2f} | "
                          f"{d['median_latency_ms_archived']['value']:.0f} | {'–' if mem is None else f'{mem:.1f}'} |")
                flip_s = "--" if i == 0 else f"{d['flip_vs_ref']['value']*100:.1f}"
                mem_s = "--" if mem is None else f"{mem:.1f}"
                T.append(f"{nice(m['name']) if i == 0 else ''} & {l} & {d['accuracy']['value']*100:.1f} & {d['ece_raw']['value']:.3f} & "
                         f"{d['ece_recal']['value']:.3f} & {d['aurc']['value']:.3f} & {flip_s} & {mem_s} \\\\")
                cells = []
                for sc in "ABC":
                    c, rk = d[f"cov_{sc}_10"]["value"], d[f"risk_{sc}_10"]["value"]
                    cells.append(f"{c*100:.1f}")
                    cells.append("--" if not np.isfinite(rk) else f"{rk*100:.1f}")
                R4.append(f"{nice(m['name']) if i == 0 else ''} & {l} & " + " & ".join(cells) + r" \\")
            if m["name"] == "clef-flash" and LAT_T:
                MD += ["", "Latency in this table is the archived original-session timing: RQ4 compares 16/8/4-bit within one "
                       "session, so the Clef-flash 16-bit value here differs from the re-timed value in the RQ1 table by design."]
            MD += ["", "Routing: coverage % / realised error % (test half)", "", "| Precision | α | A reuse | B recalibrate | C re-threshold |",
                   "|---|---|---|---|---|"]
            for l in m["labels"]:
                d = m["metrics"][l]
                for al in ALPHAS:
                    s = int(al * 100)
                    cells = []
                    for sc in "ABC":
                        rk = d[f"risk_{sc}_{s}"]["value"]
                        cells.append(f"{d[f'cov_{sc}_{s}']['value']*100:.1f} / " + ("–" if not np.isfinite(rk) else f"{rk*100:.1f}"))
                    MD.append(f"| {l} | {s}% | " + " | ".join(cells) + " |")
            if m["flip_by_margin"]:
                MD += ["", "Flips vs 16-bit by 16-bit margin quintile (1 = least confident), % [Wilson 95% CI]:"]
                for l, rows in m["flip_by_margin"].items():
                    MD.append(f"- {l}: " + "; ".join(f"Q{r['bin']} {r['flip']*100:.1f} [{r['lo']*100:.1f}, {r['hi']*100:.1f}]" for r in rows))
            MD.append("")
            T.append(r"\midrule"); R4.append(r"\midrule")
        T[-1] = r"\bottomrule"; R4[-1] = r"\bottomrule"
        T += [r"\end{tabular}}", r"\end{table}"]; R4 += [r"\end{tabular}", r"\end{table}"]
        TEX["rq4"] = T; TEX["rq4_routing"] = R4
        fig_rq4(M4, a.figs, plt)

    # all 77 intents
    for (t, n, k), r in R.items():
        if t == "banking77" and k != 20:
            MD += [f"## Extra: {nice(n)} on all {k} intents", ""]
            for l in r["labels"]:
                d = r["metrics"][l]
                MD.append(f"- {l}: accuracy {pct(d['accuracy'])}, ECE raw {num(d['ece_raw'])}, ECE recal. {num(d['ece_recal'])}")
            MD.append("")

    # kept out of `runs`, the JSON, tables and figures
    MD.extend(review_stats_sections(hybrid_review, routing_review))
    MD.extend(corrected_order)
    MD.extend(glide_order_section(runs))
    MD.extend(nemo_order_section(runs))
    MD.extend(retime_section(R))

    json.dump({"models": list(R.values()), "hybrid": H, **({"retime": RETIME_INFO} if RETIME_INFO else {})}, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=str)
    open(os.path.join(a.out, "RESULTS.md"), "w").write("\n".join(MD))
    for key, T in TEX.items():
        open(os.path.join(a.out, f"tables_{key}.tex"), "w").write("% Auto-generated by analyze.py; needs \\usepackage{booktabs}\n" + "\n".join(T) + "\n")
    print(f"wrote {a.out}/RESULTS.md, results.json, tables_*.tex and {a.figs}/")


if __name__ == "__main__":
    main()
