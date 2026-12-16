#!/usr/bin/env bash
# Zip every tracked file plus local-only files that are not pushed (signed declaration).
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-$HOME/Desktop/hybrid-study_code.zip}"
extra=()
[ -f UNIBAS_Declaration.pdf ] && extra+=(UNIBAS_Declaration.pdf)
rm -f "$out"
git ls-files -z | xargs -0 env COPYFILE_DISABLE=1 zip -X -q "$out" "${extra[@]}"
echo "$out: $(unzip -l "$out" | tail -1 | awk '{print $2}') files"
