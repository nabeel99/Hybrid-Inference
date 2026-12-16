# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-decision==1.4.0", "mlx-lm==0.32.2", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Opt-in, Clef-only corrected reversals. Canonical runs still use run.py unchanged."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import data as D
import hub
import run

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "raw_orderfix"
METHOD = "reverse-original-lexical-clef-choice-v1"
# archived canonical combinations from run_all.sh; SST-5 first, q4/q8 have canonical BANKING77 only
GROUPS = (
    ("sst5", "16-bit", 5, (0,), 4),
    ("boolq", "16-bit", 2, (0,), 3),
    ("banking77", "16-bit", 20, (0, 1, 2), 4),
    ("clinc150", "16-bit", 20, (0, 1, 2), 3),
    ("banking77", "8-bit", 20, (0, 1, 2), 3),
    ("banking77", "4-bit", 20, (0, 1, 2), 3),
)


@contextmanager
def choice_insertion_order():
    """Bypass only the Clef encoder's Choice sort, only within a serial call."""
    from mlx_decision import Choice
    from mlx_decision.models.clef import encode

    original = encode.question_options

    def in_order(question):
        if isinstance(question, Choice):
            return [(str(key), value) for key, value in question.criteria.items()]
        return original(question)

    with patch.object(encode, "question_options", in_order):
        yield


def corrected_scores(model, task, text, options):
    """Reverse the archived *encoded* order and return scores in archive order."""
    from mlx_decision import Choice

    if model.model.backend.family != "clef":
        raise ValueError("Clef only")
    question = Choice(instructions=D.PROMPTS[task]["instruction"],
                      criteria={o: D.pretty(o) for o in sorted(options, reverse=True)})
    with choice_insertion_order():
        result = model.model.decide(text, {"answer": question})
    probs = result.answers["answer"].probabilities
    if set(probs) != set(options) or not all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values()):
        raise RuntimeError("Invalid Clef probability vector")
    # the keys, not positions, align scores
    return [math.log(max(probs[o], 1e-12)) for o in options]


@dataclass(frozen=True)
class Case:
    task: str
    label: str
    seed: int
    repo: str
    options: list
    items: list
    archive: list
    tag: str
    sample_size: int
    archived_s: float


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def cases():
    seen = set()
    for task, label, k, seeds, sample_size in GROUPS:
        group = []
        for seed in seeds:
            stem = D.run_tag(task, "clef-flash", label, k, seed)
            forward = RAW / (stem + ".jsonl")
            seen.add(forward)
            archive = read_jsonl(forward)
            meta = json.loads(forward.with_suffix(".meta.json").read_text())
            options, items = D.get_task(task, seed)
            if (meta["backend"], meta["name"], meta["task"], meta["label"], meta["seed"],
                meta["order"], meta["n_options"], meta["n_items"]) != (
                    "mlxd", "clef-flash", task, label, seed, "canonical", k, len(items)):
                raise RuntimeError(f"Archive metadata mismatch: {forward}")
            if len(options) != k or len({it["id"] for it in items}) != len(items):
                raise RuntimeError(f"Invalid dataset catalog for {stem}")
            for row, item in zip(archive, items, strict=True):
                if (row["id"], row["gold"], row["options"], row["seed"]) != (
                    item["id"], item["gold"], options, seed
                ) or len(row["scores"]) != k:
                    raise RuntimeError(f"Archive data mismatch: {forward}")
            tag = D.run_tag(task, "clef-flash-rev", label, k, seed)
            old_meta = RAW / (tag + ".meta.json")
            archived_s = (json.loads(old_meta.read_text())["wall_s"] if old_meta.exists()
                          else sum(row["latency_s"] for row in archive))
            group.append(Case(task, label, seed, meta["repo"], options, items, archive,
                              tag, sample_size, archived_s))
        yield group
    discovered = {p for p in RAW.glob("*clef-flash__*.jsonl") if "__smoke" not in p.name}
    if seen != discovered:
        raise RuntimeError(f"Archived Clef scope changed: {sorted(seen ^ discovered)}")


def choose_probe_rows(case):
    return [i * (len(case.items) - 1) // (case.sample_size - 1) for i in range(case.sample_size)]


def max_delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def prediction(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def verify_clef(group, model):
    case = group[0]
    backend = model.model.backend
    captured = []
    encode = backend.encode

    def observe(*args, **kwargs):
        encoded = encode(*args, **kwargs)
        captured.append(encoded)
        return encoded

    def semantics(encoded):
        q = encoded.questions[0]
        return {key: encoded.input_ids[start:end]
                for key, (start, end) in zip(q.option_ids, q.option_spans, strict=True)}

    first = case.items[0]
    run.ordered_scores(model, case.task, first["text"], case.options, "canonical")
    n = exact = changed = old_noop = flips = 0
    biggest = forward_biggest = 0.0
    seconds = []
    with patch.object(backend, "encode", observe):
        for index in choose_probe_rows(case):
            item, archived = case.items[index], case.archive[index]
            text = item["text"]
            # Time reversal before the other arms can warm the same state.
            t0 = time.perf_counter()
            reverse = corrected_scores(model, case.task, text, case.options)
            seconds.append(time.perf_counter() - t0)
            forward = run.ordered_scores(model, case.task, text, case.options, "canonical")
            legacy_reverse = run.ordered_scores(model, case.task, text, case.options, "reversed")
            r, f, old = captured
            captured.clear()
            ids_f, ids_r = f.questions[0].option_ids, r.questions[0].option_ids
            assert f == old and forward == legacy_reverse, case.tag
            assert ids_f == tuple(sorted(case.options)) and ids_r == ids_f[::-1], case.tag
            assert f.input_ids != r.input_ids and semantics(f) == semantics(r), case.tag
            assert f.input_ids[:f.prefix_length] == r.input_ids[:r.prefix_length], case.tag
            if n == 0:
                j, (x, y) = next((j, xy) for j, xy in enumerate(zip(f.input_ids, r.input_ids)) if xy[0] != xy[1])
                print(f"  example id={item['id']} encoded endpoints {ids_f[0]!r}..{ids_f[-1]!r} -> "
                      f"{ids_r[0]!r}..{ids_r[-1]!r}; token[{j}] {x}->{y}, length "
                      f"{len(f.input_ids)}/{len(r.input_ids)}", flush=True)
            n += 1
            exact += forward == archived["scores"]
            forward_biggest = max(forward_biggest, max_delta(forward, archived["scores"]))
            old_noop += forward == legacy_reverse
            changed += reverse != forward
            biggest = max(biggest, max_delta(reverse, forward))
            flips += prediction(forward) != prediction(reverse)
    mean = statistics.mean(seconds)
    print(f"{case.task} {case.label}: n={n} archive_exact={exact} archive_max_abs={forward_biggest:.9g} "
          f"legacy_noop={old_noop} true_token_reversals={n} vector_changes={changed} "
          f"max_abs_log_score_change={biggest:.9g} top1_flips={flips} "
          f"mean_reverse_s={mean:.4f} median_reverse_s={statistics.median(seconds):.4f}", flush=True)
    if exact != n:
        raise RuntimeError(f"Sample did not exactly reproduce archived forward scores: {case.tag}")
    return changed, mean


def verify_laya(revision=None):
    from mlx_decision.models.marker import model as marker

    repo = "convaiinnovations/laya"
    model = run.MlxDecision(hub.resolve(repo, revision))
    if model.model.backend.family != "laya":
        raise RuntimeError("Unexpected backend for Laya")
    actual = marker.encode_request
    captured = []

    def observe(*args, **kwargs):
        encoded = actual(*args, **kwargs)
        captured.append(encoded[0])
        return encoded

    groups = ("sst5", "boolq", "banking77", "clinc150")
    with patch.object(marker, "encode_request", observe):
        for task in groups:
            options, items = D.get_task(task, 0)
            stem = D.run_tag(task, "laya", "16-bit", len(options), 0)
            rev_stem = D.run_tag(task, "laya-rev", "16-bit", len(options), 0)
            f_archive = read_jsonl(RAW / (stem + ".jsonl"))
            r_archive = read_jsonl(RAW / (rev_stem + ".jsonl"))
            fexact = rexact = changed = flips = 0
            for j in range(5):
                i = j * (len(items) - 1) // 4
                text = items[i]["text"]
                a = run.ordered_scores(model, task, text, options, "canonical")
                b = run.ordered_scores(model, task, text, options, "reversed")
                f, r = captured
                captured.clear()
                assert f.option_ids == options and r.option_ids == options[::-1]
                assert f.input_ids != r.input_ids
                if j == 0:
                    print(f"  example id={items[i]['id']} encoded endpoints {f.option_ids[0]!r}..{f.option_ids[-1]!r} -> "
                          f"{r.option_ids[0]!r}..{r.option_ids[-1]!r}; token length {len(f.input_ids)}/{len(r.input_ids)}",
                          flush=True)
                assert f_archive[i]["id"] == r_archive[i]["id"] == items[i]["id"]
                fexact += a == f_archive[i]["scores"]
                rexact += b == r_archive[i]["scores"]
                changed += a != b
                flips += prediction(a) != prediction(b)
            print(f"Laya {task}: n=5 token_reversals=5 archive_forward_exact={fexact} "
                  f"archive_reversed_exact={rexact} vector_changes={changed} top1_flips={flips}", flush=True)
            if (fexact, rexact) != (5, 5):
                raise RuntimeError(f"Laya archive replay mismatch: {task}")


def verify(groups, revision=None, laya_revision=None):
    model = repo = None
    changed = 0
    estimated_s = 0.0
    for group in groups:
        if group[0].repo != repo:
            del model
            gc.collect()
            repo = group[0].repo
            model = run.MlxDecision(hub.resolve(repo, revision))
        n, mean = verify_clef(group, model)
        changed += n
        estimated_s += mean * sum(len(c.items) for c in group)
    del model
    gc.collect()
    print(f"Clef sample-weighted rerun estimate: {estimated_s:.0f}s plus loading; "
          f"historical estimate: {sum(c.archived_s for g in groups for c in g):.0f}s", flush=True)
    verify_laya(laya_revision)
    return 0 if changed else 2


def write_case(case, model):
    path = OUT / (case.tag + ".jsonl")
    meta = path.with_suffix(".meta.json")
    expected = {"name": "clef-flash-rev", "task": case.task, "label": case.label,
                "seed": case.seed, "repo": case.repo, "backend": "mlxd", "order": "reversed",
                "n_items": len(case.items), "n_options": len(case.options), "method": METHOD,
                "mlx_decision": version("mlx-decision"), "mlx": version("mlx")}
    prior = read_jsonl(path) if path.exists() else []
    if len(prior) > len(case.items):
        raise RuntimeError(f"Too many rows: {path}")
    for row, item in zip(prior, case.items):
        if (row["id"], row["gold"], row["options"], row["seed"], row.get("orderfix_method")) != (
            item["id"], item["gold"], case.options, case.seed, METHOD
        ) or len(row["scores"]) != len(case.options):
            raise RuntimeError(f"Cannot resume mismatched output: {path}")
    if meta.exists():
        saved = json.loads(meta.read_text())
        if len(prior) != len(case.items) or any(saved.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Completion metadata mismatch: {meta}")
        print(f"skip verified complete {case.tag}: {len(prior)} rows", flush=True)
        return
    print(f"start {case.tag}: {len(prior)}/{len(case.items)} rows", flush=True)
    first = case.items[0]
    t0 = time.perf_counter()
    if len(prior) < len(case.items):
        corrected_scores(model, case.task, first["text"], case.options)
    with path.open("a", buffering=1) as stream:
        for i, item in enumerate(case.items[len(prior):], len(prior) + 1):
            start = time.perf_counter()
            scores = corrected_scores(model, case.task, item["text"], case.options)
            row = {"id": item["id"], "seed": case.seed, "gold": item["gold"],
                   "options": case.options, "scores": scores, "latency_s": time.perf_counter() - start,
                   "orderfix_method": METHOD}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if i == len(prior) + 1 or i % 100 == 0:
                print(f"  {case.tag}: {i}/{len(case.items)}", flush=True)
    new_meta = expected | {"wall_s_this_process": time.perf_counter() - t0,
                           "forward_reference": D.run_tag(case.task, "clef-flash", case.label,
                                                          len(case.options), case.seed) + ".jsonl"}
    temp = meta.with_suffix(".tmp")
    temp.write_text(json.dumps(new_meta, indent=2) + "\n")
    temp.replace(meta)
    print(f"done {case.tag}: {len(case.items)} rows", flush=True)


def rerun(groups, revision=None):
    if OUT.resolve() != OUT:
        raise RuntimeError("Refusing a symlinked output directory")
    OUT.mkdir(exist_ok=True)
    model = repo = None
    for group in groups:
        for case in group:
            if case.repo != repo:
                del model
                gc.collect()
                repo = case.repo
                print(f"loading {repo}", flush=True)
                model = run.MlxDecision(hub.resolve(repo, revision))
            for ext in (".jsonl", ".meta.json", ".meta.tmp"):
                if (OUT / (case.tag + ext)).is_symlink():
                    raise RuntimeError("Refusing a symlinked output file")
            write_case(case, model)
    print("Corrected Clef reversals complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="weight-backed archived-score and encoding checks; no raw writes")
    mode.add_argument("--plan", action="store_true", help="check archived data and list planned runs without loading models")
    p.add_argument("--revision", default=None, type=lambda v: v or None, help="commit hash of the Clef repo to load")
    p.add_argument("--laya-revision", default=None, type=lambda v: v or None, help="commit hash of the Laya repo to load (--verify)")
    args = p.parse_args()
    groups = list(cases())
    print(f"manifest: {sum(len(g) for g in groups)} runs, "
          f"{sum(len(c.items) for g in groups for c in g)} rows; mlx-decision={version('mlx-decision')}", flush=True)
    if args.plan:
        for group in groups:
            print(f"{group[0].task} {group[0].label} {group[0].repo}: "
                  f"seeds {[c.seed for c in group]}, rows {sum(len(c.items) for c in group)}, "
                  f"archive timing {sum(c.archived_s for c in group):.1f}s")
        return 0
    if args.verify:
        return verify(groups, args.revision, args.laya_revision)
    rerun(groups, args.revision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
