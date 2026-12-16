# Decision models in front of a local LLM

This study asks whether a small decision model (one forward pass, one probability per option) can answer the easy requests
in front of a larger local LLM, and what that saves on a laptop. It compares decision models (Clef-flash, Laya, GLiDE-9B,
Nemotron-Decision-8B, Qwen3-4B read without training or with LoRA) with a fine-tuned DeBERTa-v3 classifier on BANKING77
intents, BoolQ, SST-5 and CLINC150 with an out-of-scope option, and measures accuracy, calibration, option-order
robustness, 16/8/4-bit quantisation and the share of LLM calls a confidence threshold avoids. The fallback LLM is
Qwen3-30B-A3B (4-bit).

## Hardware used

Apple M4 Max (16 cores), 128 GB RAM, macOS 27.0.1, uv 0.13.5, CPython 3.12.15.
Scores should reproduce exactly on any Apple-silicon Mac with enough memory: 20-request smoke runs of every model with the
pinned versions matched the archived rows bit for bit. Latencies, speed-ups and peak memory depend on the machine and on what else is running;
they only reproduce on similar hardware.

## Prerequisites

- An Apple-silicon Mac with macOS and about 150 GB free disk. The archived runs peaked at 20.5 GB of GPU memory (Clef-flash 16-bit on BoolQ); the study machine has 128 GB.
- [uv](https://docs.astral.sh/uv/). Everything else (Python 3.12.15, packages) is installed by uv from `requirements-lock/`.
- Network access for the first run: about 80 GB of model files from Hugging Face, plus the data files.

## Run it

```
bash reproduce.sh --dry-run        # print every command, run nothing
bash reproduce.sh                  # tiers 1, 2 and 4, corrected reversals, GLiDE, Nemotron, re-timing, analysis, checks
bash reproduce.sh --with-tier3     # also tier 3 (synthetic LoRA data; optional, not used in the paper)
bash reproduce.sh --skip-retime    # leave out the quiet-machine re-timing
```

`reproduce.sh` checks the machine, fetches and checks the data files, downloads the models at the pinned commits, builds
the 8-bit and 4-bit Clef-flash copies, then runs the study in the order it was done:

| Step | Command | Output |
|---|---|---|
| 1 | `bash run_all.sh tier1` RQ1/RQ4 readouts, Clef-flash, Laya, DeBERTa, fallback LLM | `raw/`, `llm/` |
| 2 | `bash run_all.sh tier2` reversed order, BoolQ, SST-5, rotation, LoRA | `raw/`, `llm/`, `adapters/`, `lora_data/` |
| 3 | `bash run_all.sh tier4` CLINC150 + out-of-scope | `raw/`, `llm/` |
| 4 | `orderfix.py` corrected Clef-flash reversals | `raw_orderfix/` |
| 5 | `bash run_glide.sh`, `bash run_nemotron.sh` | `raw_glide/`, `raw_nemotron/` |
| 6 | `bash run_retime.sh` quiet-machine re-timing (quit other apps first) | `raw_retime/` |
| 7 | `analyze.py --llm_name qwen3-30b-a3b` | `analysis/`, `figures/` |
| 8 | verifiers and tests | printed |

Finished runs are skipped, so an interrupted run can be started again with the same command. `run_all.sh`, `run_glide.sh`,
`run_nemotron.sh` and `run_retime.sh` also work on their own; they read the pinned versions from `models.env`.

## Expected run time

Sums over the archived runs on the machine above (`meta.json` `wall_s`, `train_s` and the per-request `latency_s`).
Model loading, downloads and the Clef-flash conversion (about 25 minutes, mostly download) come on top.

| Stage | Runs | Time |
|---|---|---|
| Tier 1 (3 Qwen precisions, Clef-flash x3, Laya, fallback LLM) | 24 | 2.0 h of requests, DeBERTa training 0.1 h |
| Tier 2 (reversals, BoolQ, SST-5, rotation, LoRA) | 33 | 1.6 h of requests, LoRA training about 2.2 h |
| Tier 4 (CLINC150) | 18 | 2.2 h |
| Corrected Clef-flash reversals | 14 | 2.9 h |
| GLiDE-9B | 16 | 2.0 h |
| Nemotron-8B | 16 | 3.4 h |
| Re-timing | 24 | 3.7 h of requests, about 4 h wall clock with the quiet-machine checks |

That is roughly 20 hours in total. Tier 1's `wall_s` sums to only 0.1 h because the Clef-flash runs were resumed and
record about zero, so the request time is shown instead.

## Where the results are

Every number in the paper is in `analysis/RESULTS.md` (also `analysis/results.json`, `analysis/tables_*.tex`, `figures/`).

## Check the result

- Step 8 of `reproduce.sh` runs the independent checks and tests below.
- Rerunning `analyze.py` on the archived runs gives byte-identical `RESULTS.md`, `results.json`, tables and PNG figures.
- `data.py` stops if a data file does not match its sha256.
- `convert_clef.sh` compares the rebuilt Clef-flash copies with the sums in `MODELS.txt`.
- `verify_glide.py`, `verify_nemotron.py`, `retime_r2_verify.py` and `retime_verify.py` recompute numbers independently of `analyze.py`
  and exit with status 1 on any mismatch.

## Pinned versions

`models.env` holds the Hugging Face commit hashes; `requirements-lock/<script>.txt` holds every package version
for each script (`uv run --with-requirements`); `data.py` holds the data sums and sources; `MODELS.txt` says where each value
comes from and whether the archive proves it was the one used.

## Files

Main pipeline: `reproduce.sh`, `run_all.sh`, `run_glide.sh`, `run_nemotron.sh`, `run_retime.sh`, `run.py`, `run_llm.py`,
`nemotron_backend.py`, `data.py`, `hub.py`, `train_deberta.py`, `train_lora.py`, `gen_synthetic.py` (tier 3), `orderfix.py`,
`convert_clef.sh`, `retime_gate.py` (quiet-machine check for `run_retime.sh`), `analyze.py`, `models.env`, `MODELS.txt`,
`requirements-lock/`.

Verification: `verify_glide.py`, `verify_nemotron.py`, `retime_r2_verify.py`, `retime_verify.py`, `raw_glide/integrity.py`,
`raw_nemotron/integrity.py`, `raw_orderfix/count_flips.py`.

Tests: `test_orderfix.py`, `test_nemotron_order.py`.

One-off checks used during the work: `glide_ordercheck.py`, `nemotron_ordercheck.py`, `retime_estimate.py`, `retime_changes.py`,
`check_unchanged.py` and `check_retime_unchanged.py` (compare against earlier result folders, not included), and the
`estimate.py`, `timing_stats.py` and `check_rows.py` files in `raw_glide/` and `raw_nemotron/`.
