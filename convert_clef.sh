#!/usr/bin/env bash
# Builds ./clef-flash-q8 and ./clef-flash-q4 from the pinned Clef-flash commit and checks the weight files against
# the sums in MODELS.txt (mlx_decision.json is skipped: its "source" field holds the input path).
set -euo pipefail
cd "$(dirname "$0")"
source ./models.env
LOCKRUN=(uv run --python "$PY_VERSION" --with-requirements requirements-lock/run.txt)
SNAP=$("${LOCKRUN[@]}" python hub.py Cloudflare/clef-flash "$REV_CLEF" 2>/dev/null | tail -1)
convert() {   # folder extra-args...
  local out=$1; shift
  [[ -d $out ]] && { echo "$out exists, skipping"; return 0; }
  "${LOCKRUN[@]}" mlx-decision convert -m "$SNAP" -q "$@" -o "./$out"
}
convert clef-flash-q8
convert clef-flash-q4 --bits 4
grep -E '^[0-9a-f]{64}  clef-flash-q' MODELS.txt | grep -v mlx_decision.json | shasum -a 256 -c - >/dev/null \
  && echo "clef-flash-q8/q4 match MODELS.txt" || { echo "converted weights differ from MODELS.txt"; exit 1; }
