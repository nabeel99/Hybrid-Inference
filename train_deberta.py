# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "sentencepiece==0.2.3", "protobuf==7.36.2", "numpy==2.5.5"]
# ///
"""Baseline: DeBERTa-v3-base fine-tuned on the BANKING77 training requests of each 20-intent subset (MPS GPU).
Writes raw/deberta-v3-base__full__k20__seed<n>.jsonl in run.py's format.
  uv run train_deberta.py                      # seeds 0 1 2
  uv run train_deberta.py --epochs 1 --n 50    # quick check
"""
import argparse, json, math, os, random, time
import numpy as np
import data as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--revision", default=None, type=lambda v: v or None, help="commit hash of --model to load")
    ap.add_argument("--name", default="deberta-v3-base")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--n", type=int, default=0, help="first n test requests only (smoke test)")
    ap.add_argument("--out", default="raw")
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", dev)
    os.makedirs(a.out, exist_ok=True)

    for seed in a.seeds:
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        options, train = D.banking_train(seed)
        _, test = D.banking_test(seed)
        if a.n:
            test = test[:a.n]
        lab = {o: i for i, o in enumerate(options)}
        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
        model = AutoModelForSequenceClassification.from_pretrained(a.model, revision=a.revision, num_labels=len(options), torch_dtype=torch.float32).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * math.ceil(len(train) / a.batch)
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        t0 = time.time()
        model.train()
        for ep in range(a.epochs):
            random.shuffle(train)
            tot = 0.0
            for b in range(0, len(train), a.batch):
                batch = train[b:b + a.batch]
                enc = tok([x["text"] for x in batch], padding=True, truncation=True, max_length=a.max_len, return_tensors="pt").to(dev)
                y = torch.tensor([lab[x["gold"]] for x in batch], device=dev)
                loss = model(**enc, labels=y).loss
                loss.backward(); opt.step(); sch.step(); opt.zero_grad()
                tot += loss.item() * len(batch)
            print(f"  seed {seed} epoch {ep+1}: loss {tot/len(train):.3f}", flush=True)
        train_s = time.time() - t0

        model.eval()
        tag = D.run_tag("banking77", a.name, "full", len(options), seed, smoke=bool(a.n))
        with open(os.path.join(a.out, tag + ".jsonl"), "w") as f, torch.no_grad():
            for it in test:
                t1 = time.perf_counter()
                enc = tok([it["text"]], truncation=True, max_length=a.max_len, return_tensors="pt").to(dev)
                logp = torch.log_softmax(model(**enc).logits.float(), -1)[0].cpu().tolist()
                dt = time.perf_counter() - t1
                f.write(json.dumps({"id": it["id"], "seed": seed, "gold": it["gold"], "options": options,
                                    "scores": logp, "latency_s": dt}) + "\n")
        json.dump({"name": a.name, "label": "full", "task": "banking77", "repo": a.model, "seed": seed,
                   "n_train": len(train), "epochs": a.epochs, "lr": a.lr, "train_s": train_s,
                   "peak_memory_gb": None, "device": dev, "date": time.strftime("%Y-%m-%d %H:%M")},
                  open(os.path.join(a.out, tag + ".meta.json"), "w"), indent=1)
        print(f"done {tag}: trained on {len(train)}, scored {len(test)}")
        del model
        if dev == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
