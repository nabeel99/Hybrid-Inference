#!/usr/bin/env bash
# Re-times the canonical-order runs of Clef-flash 16-bit, GLiDE-9B 16-bit and Nemotron-3.5-Decision-8B 8-bit in one
# quiet session; same run.py invocations as the archived runs, writes only to raw_retime/ (only latency_s / wall_s should change).
#   bash run_retime.sh                         # full run: 24 runs, interleaved by task/seed
#   bash run_retime.sh --check-only            # evaluate the quiet-machine gate once and exit (writes nothing)
#   bash run_retime.sh --smoke --force-noisy   # n=20 BANKING77 seed 0 per model -> raw_retime/smoke/, then verify
# --force-noisy bypasses the gate (not for the real run). Finished runs are skipped, partial runs resume (logged as RESUMED).
# Progress: tail -f raw_retime/run.log   (done when the last line is "ALL RETIME RUNS DONE")
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")"
source ./models.env

SMOKE=0; FORCE=0; CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --smoke) SMOKE=1 ;;
    --force-noisy) FORCE=1 ;;
    --check-only) CHECK_ONLY=1 ;;
    *) echo "usage: bash run_retime.sh [--check-only] [--smoke] [--force-noisy]"; exit 64 ;;
  esac
done

export HF_HUB_OFFLINE=1 UV_OFFLINE=1
unset PYTHONPATH
UV="uv run --offline --python $PY_VERSION"

if [[ $CHECK_ONLY == 1 ]]; then
  $UV retime_gate.py check --sample-s 20 && { echo "RESULT: machine is quiet"; exit 0; } \
    || { echo "RESULT: machine is NOT quiet (see OFFENDER lines)"; exit 1; }
fi

model_cfg() {   # sets NAME LABEL BACKEND REPO REV for clef|glide|nemo
  case $1 in
    clef)  NAME=clef-flash;            LABEL=16-bit; BACKEND=mlxd;     REPO=Cloudflare/clef-flash; REV=$REV_CLEF ;;
    glide) NAME=glide-9b;              LABEL=16-bit; BACKEND=mlxd;     REPO=fastino/GLiDE-9B; REV=$REV_GLIDE ;;
    nemo)  NAME=nemotron-decision-8b;  LABEL=8-bit;  BACKEND=nemotron; REPO=MrKingLollipop/NVIDIA-Nemotron-3.5-Decision-8B-MLX-8bit; REV=$REV_NEMOTRON ;;
  esac
}
task_k() { case $1 in banking77|clinc150) echo 20 ;; boolq) echo 2 ;; sst5) echo 5 ;; esac; }

if [[ ${DRY_RUN:-0} == 1 ]]; then      # print the full run list; nothing is written
  for ts in banking77:0 banking77:1 banking77:2 boolq:0 sst5:0 clinc150:0 clinc150:1 clinc150:2; do
    for m in clef glide nemo; do
      model_cfg "$m"
      uvl run.py --task "${ts%%:*}" --backend "$BACKEND" --name "$NAME" --label "$LABEL" \
        --repo "$REPO" --revision "$REV" --order canonical --seeds "${ts##*:}" --out raw_retime
    done
  done
  exit 0
fi

BASE=raw_retime
mkdir -p "$BASE"
[[ ! -L "$BASE" ]] || { echo "refusing symlinked $BASE"; exit 1; }
mkdir "$BASE/.lock" 2>/dev/null || { echo "another run_retime.sh holds $BASE/.lock (rmdir it if that run is dead)"; exit 1; }
trap 'rmdir "$BASE/.lock" 2>/dev/null || true' EXIT

if [[ $SMOKE == 1 ]]; then OUT=$BASE/smoke; TASKS="banking77:0"; EXTRA="--n 20"; else OUT=$BASE; TASKS="banking77:0 banking77:1 banking77:2 boolq:0 sst5:0 clinc150:0 clinc150:1 clinc150:2"; EXTRA=""; fi
mkdir -p "$OUT"
COND=$OUT/conditions.log
set +o noclobber                      # (process substitution targets /dev/fd/N, which noclobber refuses)
exec > >(tee -a "$OUT/run.log") 2>&1
set -o noclobber

# keep the Mac awake (no idle sleep) for as long as this script lives
caffeinate -i -w $$ &

notify() { osascript -e "display notification \"$1\" with title \"hybrid-study re-time\"" >/dev/null 2>&1 || true; }
die() { echo "== $(date '+%F %T') ABORT: $1"; notify "ABORTED: $1"; sleep 1; exit 1; }
snap() { $UV retime_gate.py snapshot "$1" 2>&1 | tee -a "$COND" >/dev/null; }

run_one() {   # model task seed
  local m=$1 task=$2 seed=$3 k stem
  model_cfg "$m"; k=$(task_k "$task")
  stem="${NAME}__${LABEL}__k${k}__seed${seed}"
  [[ $task == banking77 ]] || stem="${task}--${stem}"
  [[ $SMOKE == 1 ]] && stem="${stem}__smoke"
  if [[ -f $OUT/$stem.meta.json ]]; then echo "skip complete $stem"; return 0; fi
  local resumed=""
  [[ -f $OUT/$stem.jsonl ]] && resumed="RESUMED partial run ($(wc -l < "$OUT/$stem.jsonl") rows already present; first new rows are not warmed up)"
  if [[ $FORCE == 1 ]]; then
    echo "== $(date '+%F %T') gate BYPASSED (--force-noisy) before $stem" | tee -a "$COND"
  else
    $UV retime_gate.py check --wait --max-wait-s 1800 --retry-s 60 --sample-s 20 --tag "before $stem" 2>&1 | tee -a "$COND" \
      || die "machine not quiet for 30 min before $stem (see $COND)"
  fi
  snap "BEFORE $stem ${resumed}"
  echo "== $(date '+%F %T') $stem ${resumed}"
  local t0=$(date +%s)
  uvl run.py --task "$task" --backend "$BACKEND" --name "$NAME" --label "$LABEL" \
    --repo "$REPO" --revision "$REV" --order canonical --seeds "$seed" $EXTRA --out "$OUT" || die "run.py failed for $stem"
  local t1=$(date +%s) mw
  mw=$(grep -o '"wall_s": [0-9.e+-]*' "$OUT/$stem.meta.json" | cut -d' ' -f2)
  snap "AFTER $stem"
  echo "RUN $stem: process wall (incl. uv start + model load) $((t1 - t0)) s; run.py wall_s (requests only) $mw" | tee -a "$COND"
  echo "== $(date '+%F %T') finished $stem"
}

echo "== $(date '+%F %T') run_retime.sh start: smoke=$SMOKE force_noisy=$FORCE out=$OUT"
{
  echo "== $(date '+%F %T') env"; sw_vers | tr '\n' ' '; echo; sysctl -n machdep.cpu.brand_string hw.memsize | tr '\n' ' '; echo
  for r in Cloudflare/clef-flash fastino/GLiDE-9B MrKingLollipop/NVIDIA-Nemotron-3.5-Decision-8B-MLX-8bit; do
    f="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${r//\//--}/refs/main"
    echo "$r revision: $( [[ -f $f ]] && cat "$f" || echo '(refs/main not found)')"
  done
  $UV --with-requirements requirements-lock/run.txt python -c \
    "import importlib.metadata as m; print({p: m.version(p) for p in ('mlx','mlx-lm','mlx-decision','numpy','transformers','tokenizers')})" 2>&1 || true
} >> "$COND" 2>&1

for ts in $TASKS; do
  for m in clef glide nemo; do run_one "$m" "${ts%%:*}" "${ts##*:}"; done
done

echo "== $(date '+%F %T') verifying $OUT against the archived runs (scores must be identical)"
$UV retime_verify.py "$OUT" 2>&1 | tee -a "$COND" || echo "!! VERIFY reported differences: see above (timings may still be usable; scores differ from archive)"

if [[ $SMOKE == 1 ]]; then echo "== $(date '+%F %T') SMOKE DONE"; sleep 1; exit 0; fi
echo "== $(date '+%F %T') ALL RETIME RUNS DONE"
notify "All re-time runs finished (24 runs)."
sleep 1
