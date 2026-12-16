"""Shared data loading and prompts: banking77, boolq, sst5 and clinc150, every request with a stable id.
Files are cached next to this file and checked against fixed sha256 sums; run `python data.py` to fetch and check all.
Request ids hash the row number and text, so a changed file would silently change ids and splits.
"""
import csv, hashlib, io, json, os, random, string, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LETTERS = list(string.ascii_uppercase)

POLYAI = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data"
URLS = {
    "banking77_test.csv": f"{POLYAI}/test.csv",
    "banking77_train.csv": f"{POLYAI}/train.csv",
    "sst5_test.jsonl": "https://huggingface.co/datasets/SetFit/sst5/resolve/e51bdcd8cd3a30da231967c1a249ba59361279a3/test.jsonl",
}
HF_REVISIONS = {   # dataset commits; boolq and clinc150 are built from these with the `datasets` package
    "google/boolq": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
    "SetFit/sst5": "e51bdcd8cd3a30da231967c1a249ba59361279a3",
    "clinc/clinc_oos": "155b9c710419136e17307b80d0a13e68cd46b4ec",
}
SHA256 = {
    "banking77_test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "banking77_train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "boolq_dev.jsonl": "e91f4d4edb2f9b9a340ce3f43a34438e7bdf682757996f4cffd920964a829c38",
    "sst5_test.jsonl": "1384216112a34f3d70b6fa210762f3399bb080410c0456ac6e54a5cb413f04b2",
    "clinc150_plus.jsonl": "92e9ff335acd3a7f305d9f94e94c281bf96ae55faf559c5455b3c8f1eab61455",
}
SST5_LABELS = ["very negative", "negative", "neutral", "positive", "very positive"]
_checked = set()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(fname, path=None):
    """Stops with a clear message unless the file matches its expected sha256."""
    path = path or os.path.join(HERE, fname)
    if path in _checked:
        return path
    got = sha256_file(path)
    if got != SHA256[fname]:
        raise SystemExit(f"{fname}: sha256 mismatch.\n  expected {SHA256[fname]}\n  found    {got}\n"
                         f"Request ids are a hash of the row number and text, so a changed file changes ids and splits. "
                         f"Restore the original file (delete {path} to download it again).")
    _checked.add(path)
    return path


def fetch(fname):
    path = os.path.join(HERE, fname)
    if not os.path.exists(path):
        tmp = path + ".part"
        try:
            if fname not in URLS:
                raise RuntimeError("no direct download for this file")
            open(tmp, "wb").write(urllib.request.urlopen(URLS[fname], timeout=60).read())
        except Exception as e:
            if not _hf_fallback(fname, tmp):
                raise SystemExit(f"Could not download {fname} ({e}). Put it at {path} by hand.")
        try:
            check(fname, tmp)
        except SystemExit:
            os.remove(tmp)
            raise
        os.replace(tmp, path)
    return check(fname, path)


def _hf_fallback(fname, path):
    try:
        from datasets import load_dataset
    except ImportError:
        return False
    if fname == "boolq_dev.jsonl":
        ds = load_dataset("google/boolq", split="validation", revision=HF_REVISIONS["google/boolq"])
        with open(path, "w") as f:
            for r in ds:
                f.write(json.dumps({"question": r["question"], "passage": r["passage"], "answer": bool(r["answer"])}) + "\n")
        return True
    if fname == "sst5_test.jsonl":
        ds = load_dataset("SetFit/sst5", split="test", revision=HF_REVISIONS["SetFit/sst5"])
        with open(path, "w") as f:
            for r in ds:
                f.write(json.dumps({"text": r["text"], "label": int(r["label"])}) + "\n")
        return True
    return False


def _id(i, text):
    return hashlib.sha1(f"{i}|{text}".encode()).hexdigest()[:12]


def pretty(o):
    return o.replace("_", " ")


def banking_rows(split="test"):
    return list(csv.DictReader(open(fetch(f"banking77_{split}.csv"))))


def banking_intents(seed, n_intents=20):
    intents = sorted({r["category"] for r in banking_rows("test")})
    if n_intents >= len(intents):
        return intents
    return sorted(random.Random(seed).sample(intents, n_intents))


def banking_test(seed, n_intents=20):
    chosen = banking_intents(seed, n_intents)
    items = [{"id": _id(i, r["text"]), "text": r["text"], "gold": r["category"]}
             for i, r in enumerate(banking_rows("test")) if r["category"] in chosen]
    items.sort(key=lambda x: x["id"])
    return chosen, items


def banking_train(seed, n_intents=20, per_intent=None, sample_seed=0):
    chosen = banking_intents(seed, n_intents)
    rows = [r for r in banking_rows("train") if r["category"] in chosen]
    rng = random.Random(1000 + sample_seed)
    rng.shuffle(rows)
    out, count = [], {c: 0 for c in chosen}
    for r in rows:
        if per_intent is None or count[r["category"]] < per_intent:
            out.append({"text": r["text"], "gold": r["category"]}); count[r["category"]] += 1
    return chosen, out


def boolq(seed=0, n=600):
    rows = [json.loads(l) for l in open(fetch("boolq_dev.jsonl"))]
    idx = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    items = []
    for i in idx:
        r = rows[i]
        text = f"{r['passage']}\n\nQuestion: {r['question'].strip().rstrip('?')}?"
        items.append({"id": _id(i, text), "text": text, "gold": "yes" if r["answer"] else "no"})
    items.sort(key=lambda x: x["id"])
    return ["yes", "no"], items


def sst5(seed=0, n=600):
    rows = [json.loads(l) for l in open(fetch("sst5_test.jsonl"))]
    idx = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    items = [{"id": _id(i, rows[i]["text"]), "text": rows[i]["text"], "gold": SST5_LABELS[int(rows[i]["label"])]}
             for i in idx]
    items.sort(key=lambda x: x["id"])
    return list(SST5_LABELS), items


def _clinc_cache():
    """Caches clinc/clinc_oos (config plus) as a flat jsonl; needs `datasets` (no direct-URL mirror)."""
    path = os.path.join(HERE, "clinc150_plus.jsonl")
    if not os.path.exists(path):
        try:
            from datasets import load_dataset
        except ImportError:
            raise SystemExit("clinc150 needs the `datasets` package: rerun with "
                              "`uv run --python 3.12 --with datasets==5.2.0 <script> ...`")
        ds = load_dataset("clinc/clinc_oos", "plus", revision=HF_REVISIONS["clinc/clinc_oos"])
        names = ds["train"].features["intent"].names
        tmp = path + ".part"
        with open(tmp, "w") as f:
            for split in ("train", "validation", "test"):
                for r in ds[split]:
                    f.write(json.dumps({"split": split, "text": r["text"], "intent": names[r["intent"]]}) + "\n")
        try:
            check("clinc150_plus.jsonl", tmp)
        except SystemExit:
            os.remove(tmp)
            raise
        os.replace(tmp, path)
    return check("clinc150_plus.jsonl", path)


def clinc_rows(split):
    return [r for r in map(json.loads, open(_clinc_cache())) if r["split"] == split]


def clinc_intents(seed, n_real=19):
    """n_real real intents plus the fixed 'oos' option (20 options by default)."""
    pool = sorted({r["intent"] for r in clinc_rows("train") if r["intent"] != "oos"})
    chosen = random.Random(seed).sample(pool, min(n_real, len(pool)))
    return sorted(chosen + ["oos"])


def clinc_test(seed, n_real=19):
    chosen = clinc_intents(seed, n_real)
    items = [{"id": _id(i, r["text"]), "text": r["text"], "gold": r["intent"]}
              for i, r in enumerate(clinc_rows("test")) if r["intent"] in chosen]
    items.sort(key=lambda x: x["id"])
    return chosen, items


def clinc_train(seed, n_real=19, per_intent=None, sample_seed=0):
    chosen = clinc_intents(seed, n_real)
    rows = [r for r in clinc_rows("train") if r["intent"] in chosen]
    rng = random.Random(1000 + sample_seed)
    rng.shuffle(rows)
    out, count = [], {c: 0 for c in chosen}
    for r in rows:
        if per_intent is None or count[r["intent"]] < per_intent:
            out.append({"text": r["text"], "gold": r["intent"]}); count[r["intent"]] += 1
    return chosen, out


def get_task(task, seed, n_intents=20, n=600):
    if task == "banking77":
        return banking_test(seed, n_intents)
    if task == "boolq":
        return boolq(seed, n)
    if task == "sst5":
        return sst5(seed, n)
    if task == "clinc150":
        return clinc_test(seed, n_intents - 1)
    raise SystemExit(f"unknown task {task}")


PROMPTS = {
    "banking77": dict(
        system="You classify customer banking requests. Reply with the letter of the single best intent.",
        user="Request: {text}\n\nIntents:\n{lines}\n\nWhich intent is this? Answer with one letter.",
        instruction="Which banking intent does this customer request express?"),
    "boolq": dict(
        system="You answer yes/no questions about a passage. Reply with the letter of the correct answer.",
        user="Passage: {text}\n\nOptions:\n{lines}\n\nWhat is the answer to the question? Answer with one letter.",
        instruction="Based on the passage, what is the answer to the question?"),
    "sst5": dict(
        system="You rate the sentiment of movie-review sentences. Reply with the letter of the best option.",
        user="Sentence: {text}\n\nOptions:\n{lines}\n\nWhich sentiment does the sentence express? Answer with one letter.",
        instruction="What sentiment does this movie-review sentence express?"),
    "clinc150": dict(
        system="You classify requests made to a voice assistant. If the request does not match any listed "
               "intent, reply with the out-of-scope option. Reply with the letter of the single best option.",
        user="Request: {text}\n\nOptions:\n{lines}\n\nWhich option best matches this request? Answer with one letter.",
        instruction="Which intent does this voice-assistant request express, or is it out of scope?"),
}


def messages(task, text, options):
    p = PROMPTS[task]
    lines = "\n".join(f"{LETTERS[i]}. {pretty(o)}" for i, o in enumerate(options))
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"].format(text=text, lines=lines)}]


def run_tag(task, name, label, k, seed, smoke=False):
    """File stem; banking77 keeps the bare model name, other tasks are prefixed."""
    stem = name if task == "banking77" else f"{task}--{name}"
    return f"{stem}__{label}__k{k}__seed{seed}" + ("__smoke" if smoke else "")


if __name__ == "__main__":
    for name in SHA256:
        print("ok", name, os.path.basename(fetch(name) if name != "clinc150_plus.jsonl" else _clinc_cache()))
