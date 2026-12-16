# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-lm==0.32.2", "mlx==0.32.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Synthetic training requests from the local LLM: up to 50 unique messages per intent of each seed's 20-intent subset.
Writes synthetic/seed<n>.jsonl ({text, gold}); uses only intent names, never test data.
  uv run gen_synthetic.py --repo mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --seeds 0
"""
import argparse, json, os, re
import data as D
import hub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", default=None, type=lambda v: v or None, help="commit hash of --repo to load")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--per_intent", type=int, default=50)
    a = ap.parse_args()
    from mlx_lm import load, generate
    model, tok = load(hub.resolve(a.repo, a.revision))
    os.makedirs("synthetic", exist_ok=True)
    for seed in a.seeds:
        options = D.banking_intents(seed)
        out = []
        for o in options:
            seen = set()
            for round_ in range(3):
                msgs = [{"role": "user", "content":
                         f"Write 30 different short messages that a bank customer might send to a banking app's support "
                         f"chat, all expressing this intent: \"{D.pretty(o)}\". Vary the wording, length and tone; "
                         f"include some typos and informal ones. One message per line, no numbering, no quotes."}]
                try:
                    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                except TypeError:
                    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                text = generate(model, tok, prompt=prompt, max_tokens=1500, verbose=False)
                for line in text.splitlines():
                    line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"')
                    if 3 <= len(line.split()) <= 40 and line.lower() not in seen:
                        seen.add(line.lower()); out.append({"text": line, "gold": o})
                if len(seen) >= a.per_intent:
                    break
            print(f"seed {seed} {o}: {len(seen)}", flush=True)
        with open(f"synthetic/seed{seed}.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
