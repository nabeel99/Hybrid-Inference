# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-lm==0.32.2", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""LoRA-trains Qwen3-4B into a decision model (mlx-lm trainer) on chat data matching the readout prompt.
  uv run train_lora.py --sizes 10 50 all
  uv run train_lora.py --sizes 50 --synthetic synthetic/seed0.jsonl --seeds 0
Adapters go to adapters/<tag>/, data to lora_data/<tag>/; evaluate with run.py --backend qwen --adapter <folder>.
"""
import argparse, json, math, os, random, subprocess, sys
import data as D
import hub


def build(task_seed, size, synthetic, out_dir, sample_seed=0):
    """Validation (5 real requests per intent) is set aside first, so it never overlaps training."""
    options, pool = D.banking_train(task_seed, per_intent=None, sample_seed=99)
    val, rest, vc = [], [], {o: 0 for o in options}
    for r in pool:
        if vc[r["gold"]] < 5:
            val.append(r); vc[r["gold"]] += 1
        else:
            rest.append(r)
    rng = random.Random(1000 + sample_seed)
    if synthetic:
        src = [s for s in map(json.loads, open(synthetic)) if s["gold"] in options]
    else:
        src = list(rest)
    rng.shuffle(src)
    per = None if size == "all" else int(size)
    cnt, train = {o: 0 for o in options}, []
    for r in src:
        if per is None or cnt[r["gold"]] < per:
            train.append(r); cnt[r["gold"]] += 1
    os.makedirs(out_dir, exist_ok=True)
    for fname, rows in (("train.jsonl", train), ("valid.jsonl", val)):
        with open(os.path.join(out_dir, fname), "w") as f:
            for r in rows:
                msgs = D.messages("banking77", r["text"], options)
                msgs.append({"role": "assistant", "content": f"Answer: {D.LETTERS[options.index(r['gold'])]}"})
                f.write(json.dumps({"messages": msgs}) + "\n")
    return len(train), len(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-bf16")
    ap.add_argument("--revision", default=None, type=lambda v: v or None, help="commit hash of --model to train from")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sizes", nargs="+", default=["10", "50", "all"])
    ap.add_argument("--synthetic", default=None, help="jsonl of {text, gold}; trains on synthetic data instead")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--dry", action="store_true", help="only build the data")
    a = ap.parse_args()
    for seed in a.seeds:
        for size in a.sizes:
            tag = f"qwen3-4b-lora{size}{'syn' if a.synthetic else ''}__seed{seed}"
            ddir, adir = os.path.join("lora_data", tag), os.path.join("adapters", tag)
            n_tr, n_va = build(seed, size, a.synthetic, ddir)
            iters = max(50, math.ceil(a.epochs * n_tr / a.batch))
            print(f"{tag}: {n_tr} train / {n_va} valid examples, {iters} iterations", flush=True)
            if a.dry or os.path.exists(os.path.join(adir, "adapters.safetensors")):
                continue
            args = ["--model", hub.resolve(a.model, a.revision), "--train", "--data", ddir, "--adapter-path", adir,
                    "--iters", str(iters), "--batch-size", str(a.batch), "--learning-rate", str(a.lr),
                    "--num-layers", str(a.layers), "--mask-prompt", "--steps-per-eval", str(max(50, iters // 5)),
                    "--seed", str(seed)]
            for cmd in ([sys.executable, "-m", "mlx_lm", "lora"], [sys.executable, "-m", "mlx_lm.lora"]):
                r = subprocess.run(cmd + args)
                if r.returncode == 0:
                    break
            else:
                sys.exit(f"LoRA training failed for {tag}; run `python -m mlx_lm lora --help` and adjust the flags")
            json.dump({"tag": tag, "model": a.model, "n_train": n_tr, "iters": iters, "batch": a.batch, "lr": a.lr,
                       "layers": a.layers, "epochs": a.epochs, "synthetic": a.synthetic},
                      open(os.path.join(adir, "train_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
