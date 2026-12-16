# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-lm==0.32.2", "mlx-decision==1.4.0", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Decision-model runner: one model, precision and task, several seeds; resumes if interrupted.
Writes raw/<tag>.jsonl and raw/<tag>.meta.json (tag = [task--]name[-rev|-rot4]__label__k<options>__seed<n>).
Backends: qwen, mlxd, nemotron, fake. Order modes: canonical (default), reversed (-rev), rotate4 (-rot4).
"""
import argparse, gc, json, math, os, random, sys, time
import data as D
import hub

INSTR = None


class QwenReadout:
    def __init__(self, repo, adapter=None):
        from mlx_lm import load
        import mlx.core as mx
        self.mx = mx
        self.model, self.tok = load(repo, adapter_path=adapter) if adapter else load(repo)
        self.letter_ids = []
        for L in D.LETTERS:
            ids = set()
            for v in (L, " " + L):
                t = self.tok.encode(v, add_special_tokens=False)
                if len(t) == 1:
                    ids.add(t[0])
            self.letter_ids.append(sorted(ids))

    def scores(self, task, text, options):
        mx = self.mx
        msgs = D.messages(task, text, options)
        try:
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True)
        if isinstance(ids, str):
            ids = self.tok.encode(ids, add_special_tokens=False)
        ids = list(ids) + self.tok.encode("Answer:", add_special_tokens=False)
        logits = self.model(mx.array(ids)[None])[0, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        s = mx.stack([mx.logsumexp(logp[mx.array(self.letter_ids[i])]) for i in range(len(options))])
        mx.eval(s)
        return [float(v) for v in s.tolist()]


class MlxDecision:
    def __init__(self, repo):
        import mlx_decision
        self.model = mlx_decision.load(repo)

    def scores(self, task, text, options):
        from mlx_decision import Choice
        q = Choice(instructions=D.PROMPTS[task]["instruction"], criteria={o: D.pretty(o) for o in options})
        res = self.model.decide(text, {"answer": q})
        probs = extract_probs(res, res.answers["answer"], options)
        return [math.log(max(p, 1e-12)) for p in probs]


def extract_probs(result, ans, options):
    for attr in ("probabilities", "probs", "distribution", "option_probabilities", "scores"):
        v = getattr(ans, attr, None)
        if v is None:
            continue
        if isinstance(v, dict):
            return [float(v.get(o, v.get(D.pretty(o), 0.0))) for o in options]
        if isinstance(v, (list, tuple)) and len(v) == len(options):
            if v and isinstance(v[0], (list, tuple)):
                d = {str(a): float(b) for a, b in v}
                return [d.get(o, d.get(D.pretty(o), 0.0)) for o in options]
            return [float(x) for x in v]
    wire = result.to_wire() if hasattr(result, "to_wire") else None
    if isinstance(wire, str):
        wire = json.loads(wire)
    found = _search(wire, options)
    if found:
        return found
    raise RuntimeError("Could not find per-option probabilities. Answer attributes: "
                       f"{[a for a in dir(ans) if not a.startswith('_')]}; wire: {json.dumps(wire)[:1500]}")


def _search(obj, options):
    names = set(options) | {D.pretty(o) for o in options}
    if isinstance(obj, dict):
        hit = set(obj) & names
        if len(hit) >= max(2, len(options) // 2) and all(isinstance(obj[k], (int, float)) for k in hit):
            return [float(obj.get(o, obj.get(D.pretty(o), 0.0))) for o in options]
        for v in obj.values():
            r = _search(v, options)
            if r:
                return r
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj):
            d = {}
            for x in obj:
                nm = x.get("option") or x.get("name") or x.get("label") or x.get("choice")
                p = x.get("probability", x.get("p", x.get("prob")))
                if nm is not None and isinstance(p, (int, float)):
                    d[str(nm)] = float(p)
            if len(d) >= max(2, len(options) // 2):
                return [d.get(o, d.get(D.pretty(o), 0.0)) for o in options]
        for v in obj:
            r = _search(v, options)
            if r:
                return r
    return None


class Fake:
    """Synthetic scores; lower precision is noisier."""
    SKILL = {"qwen3-4b": 1.3, "clef-flash": 2.6, "laya": 0.6, "deberta-v3-base": 2.8}
    SHARP = {"qwen3-4b": 6.0, "clef-flash": 1.6, "laya": 1.2}

    def __init__(self, name, label, adapter=None):
        base = name.split("-lora")[0]
        self.noise = {"16-bit": 0.0, "full": 0.0, "8-bit": 0.15, "4-bit": 0.6}.get(label, 0.0)
        self.skill = self.SKILL.get(base, 1.5) + (1.2 if "-lora" in name else 0.0)
        self.sharp = self.SHARP.get(base, 2.0)

    def scores(self, task, text, options, gold=None):
        base = random.Random(text)
        q = random.Random(text + str(self.noise) + options[0])
        s = [base.gauss(0, 1) for _ in options]
        if gold in options:
            s[options.index(gold)] += self.skill + base.gauss(0, 1)
        s[0] += 0.4                                      # position bias toward option A
        return [self.sharp * (v + self.noise * q.gauss(0, 1)) for v in s]


def ordered_scores(m, task, text, options, order, gold=None):
    call = (lambda opts: m.scores(task, text, opts, gold)) if isinstance(m, Fake) else (lambda opts: m.scores(task, text, opts))
    if order == "canonical":
        return call(options)
    if order == "reversed":
        rev = options[::-1]
        s = call(rev)
        return [s[rev.index(o)] for o in options]
    k = len(options)
    probs = [0.0] * k
    shifts = sorted({(r * k) // 4 for r in range(4)})
    for sh in shifts:
        opts = options[sh:] + options[:sh]
        s = call(opts)
        mx_ = max(s); e = [math.exp(v - mx_) for v in s]; z = sum(e)
        for j, o in enumerate(opts):
            probs[options.index(o)] += e[j] / z / len(shifts)
    return [math.log(max(p, 1e-12)) for p in probs]


def peak_mem_gb(reset=False):
    try:
        import mlx.core as mx
    except ImportError:
        return None
    g = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
    r = getattr(mx, "reset_peak_memory", None) or getattr(getattr(mx, "metal", None), "reset_peak_memory", None)
    if reset:
        if r: r()
        return None
    return g() / 1e9 if g else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["qwen", "mlxd", "fake", "nemotron"])
    ap.add_argument("--repo", default="")
    ap.add_argument("--revision", default=None, type=lambda v: v or None, help="commit hash of --repo to load (default: whatever the cache or Hub gives)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (qwen backend)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", required=True, help="16-bit, 8-bit, 4-bit (or 'full' for full-precision baselines)")
    ap.add_argument("--task", default="banking77", choices=["banking77", "boolq", "sst5", "clinc150"])
    ap.add_argument("--order", default="canonical", choices=["canonical", "reversed", "rotate4"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                     help="default: 0 1 2 for banking77/clinc150 (intent subsets vary by seed), 0 otherwise")
    ap.add_argument("--intents", type=int, default=20)
    ap.add_argument("--n_items", type=int, default=600, help="items for boolq / sst5")
    ap.add_argument("--n", type=int, default=0, help="first n requests only (smoke test)")
    ap.add_argument("--out", default="raw")
    a = ap.parse_args()
    seeds = a.seeds if a.seeds is not None else ([0, 1, 2] if a.task in ("banking77", "clinc150") else [0])
    name = a.name + {"canonical": "", "reversed": "-rev", "rotate4": "-rot4"}[a.order]
    os.makedirs(a.out, exist_ok=True)

    path = hub.resolve(a.repo, a.revision)
    if a.backend == "qwen":
        m = QwenReadout(path, a.adapter)
    elif a.backend == "mlxd":
        m = MlxDecision(path)
    elif a.backend == "nemotron":
        from nemotron_backend import NemotronDecision      # lazy: only this opt-in backend needs it
        m = NemotronDecision(path)
    else:
        m = Fake(a.name, a.label)
    peak_mem_gb(reset=True)

    for seed in seeds:
        options, items = D.get_task(a.task, seed, a.intents, a.n_items)
        if a.backend == "qwen" and len(options) > 26:
            sys.exit("The letter readout supports at most 26 options.")
        if a.n:
            items = items[:a.n]
        tag = D.run_tag(a.task, name, a.label, len(options), seed, smoke=bool(a.n))
        path = os.path.join(a.out, tag + ".jsonl")
        done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
        t_start = time.time()
        if a.backend != "fake" and not done:
            ordered_scores(m, a.task, items[0]["text"], options, a.order)      # warm-up
        with open(path, "a") as f:
            for i, it in enumerate(items):
                if it["id"] in done:
                    continue
                t0 = time.perf_counter()
                s = ordered_scores(m, a.task, it["text"], options, a.order, it["gold"])
                dt = time.perf_counter() - t0
                f.write(json.dumps({"id": it["id"], "seed": seed, "gold": it["gold"], "options": options,
                                    "scores": s, "latency_s": dt}) + "\n")
                if (i + 1) % 100 == 0:
                    print(f"  {tag}: {i+1}/{len(items)}", flush=True)
        json.dump({"name": name, "label": a.label, "task": a.task, "order": a.order, "repo": a.repo,
                   "adapter": a.adapter, "backend": a.backend, "seed": seed, "n_options": len(options),
                   "n_items": len(items), "peak_memory_gb": peak_mem_gb(), "wall_s": time.time() - t_start,
                   "date": time.strftime("%Y-%m-%d %H:%M"), "python": sys.version.split()[0]},
                  open(os.path.join(a.out, tag + ".meta.json"), "w"), indent=1)
        print(f"done {tag}: {len(items)} requests")
    gc.collect()


if __name__ == "__main__":
    main()
