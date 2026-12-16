#!/usr/bin/env bash
# Runs the whole study from scratch, in the order it was done. Needs an Apple-silicon Mac and several hours.
#   bash reproduce.sh --dry-run        # print every command, run nothing
#   bash reproduce.sh                  # full run (tiers 1, 2, 4; tier 3 is optional)
#   bash reproduce.sh --with-tier3     # also tier 3 (synthetic LoRA data, Clef-flash on 77 intents)
#   bash reproduce.sh --skip-retime    # leave out the quiet-machine re-timing (about 4.5 h, needs an idle Mac)
# The sub-scripts print their commands too when DRY_RUN=1 is set (done by --dry-run).
# Finished runs are skipped, so an interrupted run can be started again with the same command.
set -euo pipefail
cd "$(dirname "$0")"
source ./models.env

DRY=0; TIER3=0; RETIME=1
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --with-tier3) TIER3=1 ;;
    --skip-retime) RETIME=0 ;;
    *) echo "usage: bash reproduce.sh [--dry-run] [--with-tier3] [--skip-retime]"; exit 64 ;;
  esac
done
export DRY_RUN=$DRY
unset PYTHONPATH
LLM_NAME=${LLM_NAME:-qwen3-30b-a3b}
LOCKRUN="uv run --python $PY_VERSION --with-requirements requirements-lock/run.txt"

step() { echo; echo "######## $*"; }
fail() { if [[ $DRY == 1 ]]; then echo "(dry run, would stop) $*"; else echo "STOP: $*"; exit 1; fi; }

step "0. checks"
[[ $(uname -s) == Darwin ]] || fail "needs macOS"
[[ $(uname -m) == arm64 ]] || fail "needs Apple silicon (arm64)"
command -v uv >/dev/null || fail "uv not found (https://docs.astral.sh/uv/)"
if command -v uv >/dev/null; then
  have=$(uv --version | awk '{print $2}')
  [[ $have == "$UV_VERSION" ]] || echo "note: uv $have found, the study used uv $UV_VERSION"
fi
free_gb=$(df -k . | awk 'NR==2 {printf "%d", $4/1024/1024}')
echo "free disk: ${free_gb} GB (about 150 GB needed for models, conversions and adapters)"
[[ $free_gb -ge 150 ]] || fail "less than 150 GB free"
echo "chip: $(sysctl -n machdep.cpu.brand_string), RAM: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion)"
[[ $DRY == 1 ]] || { caffeinate -i -w $$ & }

step "1. data files (downloaded if missing, always checked against fixed sha256 sums)"
datafetch

step "2. model weights at the pinned commits (into the Hugging Face cache)"
for pair in \
  "mlx-community/Qwen3-4B-Instruct-2507-bf16 $REV_QWEN_16" "mlx-community/Qwen3-4B-Instruct-2507-8bit $REV_QWEN_8" \
  "mlx-community/Qwen3-4B-Instruct-2507-4bit $REV_QWEN_4" "Cloudflare/clef-flash $REV_CLEF" \
  "convaiinnovations/laya $REV_LAYA" "fastino/GLiDE-9B $REV_GLIDE" \
  "MrKingLollipop/NVIDIA-Nemotron-3.5-Decision-8B-MLX-8bit $REV_NEMOTRON" \
  "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit $REV_LLM"; do
  dry $LOCKRUN python hub.py $pair
done
# (microsoft/deberta-v3-base is fetched by train_deberta.py itself, at the pinned commit)

step "3. Clef-flash 8-bit and 4-bit copies"
if [[ $DRY == 1 ]]; then echo "+ bash convert_clef.sh      (only if clef-flash-q8 / clef-flash-q4 are missing)"
elif [[ -d clef-flash-q8 && -d clef-flash-q4 ]]; then echo "present"; else bash convert_clef.sh; fi

step "4. main runs"
bash run_all.sh tier1
bash run_all.sh tier2
[[ $TIER3 == 0 ]] || bash run_all.sh tier3
bash run_all.sh tier4

step "5. corrected Clef-flash reversals (raw_orderfix/)"
dry env HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run --python "$PY_VERSION" --with-requirements requirements-lock/test_orderfix.txt test_orderfix.py
OF="orderfix.py --revision $REV_CLEF --laya-revision $REV_LAYA"
dry env HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run --python "$PY_VERSION" --with-requirements requirements-lock/orderfix.txt $OF --plan
dry env HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run --python "$PY_VERSION" --with-requirements requirements-lock/orderfix.txt $OF --verify
dry env HF_HUB_OFFLINE=1 UV_OFFLINE=1 caffeinate -i uv run --python "$PY_VERSION" --with-requirements requirements-lock/orderfix.txt $OF

step "6. GLiDE-9B (raw_glide/)"
dry env HF_HUB_OFFLINE=1 uv run --python "$PY_VERSION" --with-requirements requirements-lock/glide_ordercheck.txt glide_ordercheck.py
bash run_glide.sh

step "7. Nemotron-8B (raw_nemotron/)"
dry env HF_HUB_OFFLINE=1 uv run --python "$PY_VERSION" --with-requirements requirements-lock/nemotron_ordercheck.txt nemotron_ordercheck.py
bash run_nemotron.sh

if [[ $RETIME == 1 ]]; then
  step "8. quiet-machine re-timing (raw_retime/): quit other apps first"
  bash run_retime.sh
  RT_ARG=""
else
  RT_ARG="--raw-retime none"
fi

step "9. analysis (analysis/, figures/)"
uvl analyze.py --llm_name "$LLM_NAME" $RT_ARG

step "10. independent checks and tests"
uvl verify_glide.py analysis/RESULTS.md analysis/results.json
uvl verify_nemotron.py analysis/RESULTS.md analysis/results.json
if [[ $RETIME == 1 ]]; then
  uvl retime_r2_verify.py
  dry uv run --python "$PY_VERSION" retime_verify.py raw_retime
fi
dry uv run --python "$PY_VERSION" raw_glide/integrity.py
dry uv run --python "$PY_VERSION" raw_nemotron/integrity.py
dry uv run --python "$PY_VERSION" raw_orderfix/count_flips.py
uvl test_orderfix.py
uvl test_nemotron_order.py
step "done: every number in the paper is in analysis/RESULTS.md"
