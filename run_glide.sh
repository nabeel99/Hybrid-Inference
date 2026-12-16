#!/usr/bin/env bash
# GLiDE-9B 16-bit with the same runs, seeds and defaults as Clef-flash 16-bit in run_all.sh; writes only to raw_glide/.
# Complete runs are skipped, partial runs resume.
#   nohup caffeinate -i bash run_glide.sh >> raw_glide/run.log 2>&1 &
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")"
source ./models.env
OUT=raw_glide
REPO=fastino/GLiDE-9B
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
unset PYTHONPATH

if [[ ${DRY_RUN:-0} != 1 ]]; then      # a dry run only prints the commands
  # never write into the archived result folders
  mkdir -p "$OUT"
  [[ ! -L "$OUT" ]] || { echo "refusing symlinked $OUT"; exit 1; }
  mkdir "$OUT/.lock" 2>/dev/null || { echo "another run_glide.sh holds $OUT/.lock"; exit 1; }
  trap 'rmdir "$OUT/.lock"' EXIT
fi

run() {   # task order n_options seed
  local task=$1 order=$2 k=$3 seed=$4 name=glide-9b stem
  [[ $order == reversed ]] && name=glide-9b-rev
  stem="${name}__16-bit__k${k}__seed${seed}"
  [[ $task == banking77 ]] || stem="${task}--${stem}"
  if [[ ${DRY_RUN:-0} != 1 && -f $OUT/$stem.meta.json ]]; then echo "skip complete $stem"; return 0; fi
  echo "== $(date '+%F %T') $stem"
  uvl run.py --task "$task" --backend mlxd --name glide-9b --label 16-bit \
    --repo "$REPO" --revision "$REV_GLIDE" --order "$order" --seeds "$seed" --out "$OUT"
}

# banking77
for O in canonical reversed; do for S in 0 1 2; do run banking77 $O 20 $S; done; done
# BoolQ, SST-5
for O in canonical reversed; do run boolq $O 2 0; done
for O in canonical reversed; do run sst5 $O 5 0; done
# CLINC150 + out-of-scope
for O in canonical reversed; do for S in 0 1 2; do run clinc150 $O 20 $S; done; done
echo "== $(date '+%F %T') ALL GLIDE RUNS DONE"
