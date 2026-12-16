# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Count corrected Clef top-1 order flips against archived canonical scores."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

OUT = Path(__file__).resolve().parent
RAW = OUT.parent / "raw"
METHOD = "reverse-original-lexical-clef-choice-v1"
TAG = re.compile(r"(?:(boolq|sst5|clinc150)--)?clef-flash-rev__(16-bit|8-bit|4-bit)__k(\d+)__seed(\d+)\.jsonl")


def read_rows(path, live=False):
    rows = {}
    with path.open() as stream:
        for line in stream:
            if live and not line.endswith("\n"):
                break  # an in-progress trailing write is not a completed row
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"duplicate ID in {path}: {row['id']}")
            rows[row["id"]] = row
    return rows


def argmax(scores):
    if not scores or not all(math.isfinite(s) for s in scores):
        raise ValueError("Expected a nonempty finite score vector")
    return max(range(len(scores)), key=scores.__getitem__)  # NumPy's first tie wins


def count(forward, reverse, complete):
    if not reverse.keys() <= forward.keys() or (complete and forward.keys() != reverse.keys()):
        raise ValueError("Mismatched paired request IDs")
    flips = 0
    for key, b in reverse.items():
        a = forward[key]
        for field in ("gold", "options", "seed"):
            if a[field] != b[field]:
                raise ValueError(f"Mismatched {field} for {key}")
        if b.get("orderfix_method") != METHOD or not (len(a["scores"]) == len(b["scores"]) == len(a["options"])):
            raise ValueError(f"Invalid corrected row {key}")
        flips += argmax(a["scores"]) != argmax(b["scores"])
    return flips, len(reverse)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true", help="include live, incomplete files as provisional")
    args = p.parse_args()
    totals = defaultdict(lambda: [0, 0, 0])
    print("task,bits,k,seed,flips,paired,planned,flip_pct,status,corrected,forward")
    for path in sorted(OUT.glob("*.jsonl")):
        m = TAG.fullmatch(path.name)
        if m is None:
            raise ValueError(f"Unexpected corrected filename: {path.name}")
        task, label, k, seed = m.groups()
        meta = path.with_suffix(".meta.json")
        complete = meta.is_file()
        if not complete and not args.partial:
            continue
        original = RAW / path.name.replace("clef-flash-rev__", "clef-flash__", 1)
        f, r = read_rows(original), read_rows(path, live=not complete)
        if not r:
            continue
        if complete:
            sidecar = json.loads(meta.read_text())
            if (sidecar["method"], sidecar["n_items"], sidecar["forward_reference"]) != (METHOD, len(f), original.name):
                raise ValueError(f"Bad completion sidecar: {meta}")
        flips, paired = count(f, r, complete)
        print(f"{task or 'banking77'},{label},{k},{seed},{flips},{paired},{len(f)},{100 * flips / paired:.6f},"
              f"{'complete' if complete else 'partial'},raw_orderfix/{path.name},raw/{original.name}")
        t = totals[(task or "banking77", label, k)]
        t[0] += flips
        t[1] += paired
        t[2] += int(complete)
    if not totals:
        print("No paired corrected rows available yet.")
    for (task, label, k), (flips, n, complete) in sorted(totals.items()):
        expected_seeds = 3 if task in ("banking77", "clinc150") else 1
        status = "all seeds complete" if complete == expected_seeds else f"provisional; {complete}/{expected_seeds} seeds complete"
        print(f"{task} {label} k={k}: {flips}/{n} = {100 * flips / n:.6f}% ({status})")


if __name__ == "__main__":
    main()
