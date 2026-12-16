# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-lm==0.32.2", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Second-stage LLM: answers every request of a task once; analyze.py simulates routing on these answers.
Writes llm/<tag>.jsonl (id, seed, gold, pred, output, latency_s, n_tokens); resumes if interrupted.
  uv run run_llm.py --repo mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --name qwen3-30b-a3b
  uv run run_llm.py --backend fake --name fake-llm   # testing
"""
import argparse, json, os, random, re, sys, time
import data as D
import hub


OOS_PHRASES = ("out of scope", "out-of-scope", "none of the provided options", "none of the options",
               "doesn't match any", "does not match any", "no option matches", "no matching intent")


def parse(text, options):
    t = text.strip()
    m = re.search(r"\b([A-Z])\b", t.replace("Answer:", " "))
    if m and D.LETTERS.index(m.group(1)) < len(options):
        return D.LETTERS.index(m.group(1))
    low = t.lower()
    hits = [i for i, o in enumerate(options) if D.pretty(o).lower() in low]
    if len(hits) == 1:
        return hits[0]
    if "oos" in options and any(p in low for p in OOS_PHRASES):
        return options.index("oos")
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mlx", choices=["mlx", "fake"])
    ap.add_argument("--repo", default="")
    ap.add_argument("--revision", default=None, type=lambda v: v or None, help="commit hash of --repo to load (default: whatever the cache or Hub gives)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--task", default="banking77", choices=["banking77", "boolq", "sst5", "clinc150"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--intents", type=int, default=20)
    ap.add_argument("--n_items", type=int, default=600)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=8)
    ap.add_argument("--out", default="llm")
    a = ap.parse_args()
    seeds = a.seeds if a.seeds is not None else ([0, 1, 2] if a.task in ("banking77", "clinc150") else [0])
    os.makedirs(a.out, exist_ok=True)

    if a.backend == "mlx":
        from mlx_lm import load, generate
        model, tok = load(hub.resolve(a.repo, a.revision))
    for seed in seeds:
        options, items = D.get_task(a.task, seed, a.intents, a.n_items)
        if a.n:
            items = items[:a.n]
        tag = D.run_tag(a.task, a.name, "llm", len(options), seed, smoke=bool(a.n))
        path = os.path.join(a.out, tag + ".jsonl")
        done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
        with open(path, "a") as f:
            for i, it in enumerate(items):
                if it["id"] in done:
                    continue
                t0 = time.perf_counter()
                if a.backend == "fake":
                    rng = random.Random(it["text"] + "llm")
                    pred = options.index(it["gold"]) if rng.random() < 0.85 else rng.randrange(len(options))
                    out, ntok = D.LETTERS[pred], 2
                    time.sleep(0)
                    dt = 0.6 + rng.random() * 0.4
                else:
                    msgs = D.messages(a.task, it["text"], options)
                    try:
                        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                    except TypeError:
                        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                    out = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens, verbose=False)
                    dt = time.perf_counter() - t0
                    ntok = len(tok.encode(out, add_special_tokens=False))
                    pred = parse(out, options)
                f.write(json.dumps({"id": it["id"], "seed": seed, "gold": it["gold"], "options": options,
                                    "pred": pred, "output": out, "latency_s": dt, "n_tokens": ntok}) + "\n")
                if (i + 1) % 100 == 0:
                    print(f"  {tag}: {i+1}/{len(items)}", flush=True)
        rows = [json.loads(l) for l in open(path)]
        bad = sum(r["pred"] < 0 for r in rows)
        print(f"done {tag}: {len(rows)} requests, {bad} unparseable answers")
        if bad > 0.02 * len(rows):
            print("  ! more than 2% unparseable: inspect the 'output' field and adjust the prompt or parse()")


if __name__ == "__main__":
    main()
