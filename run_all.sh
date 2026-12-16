#!/usr/bin/env bash
# Runs the study in tiers on an Apple-silicon Mac; finished requests are skipped on re-run.
#   bash run_all.sh tier1     # RQ4 + RQ1 intents + RQ2 hybrid + DeBERTa baseline   (~2 h)
#   bash run_all.sh tier2     # RQ3 LoRA + option rotation, order test, BoolQ/SST-5  (~3 h)
#   bash run_all.sh tier3     # synthetic training data, Clef-flash on all 77 intents (~2 h, optional)
#   bash run_all.sh tier4     # CLINC150 + out-of-scope option, 3 seeds (RQ1, RQ2)     (~1.5 h, optional)
#   bash run_all.sh all
# Every tier ends with the analysis.
set -euo pipefail
cd "$(dirname "$0")"
TIER=${1:-tier1}
source ./models.env

QWEN_16=${QWEN_16:-mlx-community/Qwen3-4B-Instruct-2507-bf16}
QWEN_8=${QWEN_8:-mlx-community/Qwen3-4B-Instruct-2507-8bit}
QWEN_4=${QWEN_4:-mlx-community/Qwen3-4B-Instruct-2507-4bit}
CLEF_16=${CLEF_16:-Cloudflare/clef-flash}
CLEF_8=${CLEF_8:-./clef-flash-q8}        # mlx-decision convert -m Cloudflare/clef-flash -q          (convert_clef.sh)
CLEF_4=${CLEF_4:-./clef-flash-q4}        # mlx-decision convert -m Cloudflare/clef-flash -q --bits 4 (convert_clef.sh)
LAYA=${LAYA:-convaiinnovations/laya}
LLM=${LLM:-mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit}   # fallback LLM (second stage of the hybrid)
LLM_NAME=${LLM_NAME:-qwen3-30b-a3b}

clef_copies() { [[ -d $CLEF_8 && -d $CLEF_4 ]] || dry bash convert_clef.sh; }

tier1() {
  clef_copies
  echo "== Tier 1a: Qwen3-4B training-free readout, three precisions (RQ1, RQ4)"
  uvl run.py --backend qwen --name qwen3-4b --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16"
  uvl run.py --backend qwen --name qwen3-4b --label 8-bit  --repo "$QWEN_8" --revision "$REV_QWEN_8"
  uvl run.py --backend qwen --name qwen3-4b --label 4-bit  --repo "$QWEN_4" --revision "$REV_QWEN_4"
  echo "== Tier 1b: Clef-flash, three precisions (RQ1, RQ4)"
  uvl run.py --backend mlxd --name clef-flash --label 16-bit --repo "$CLEF_16" --revision "$REV_CLEF"
  uvl run.py --backend mlxd --name clef-flash --label 8-bit  --repo "$CLEF_8"
  uvl run.py --backend mlxd --name clef-flash --label 4-bit  --repo "$CLEF_4"
  echo "== Tier 1c: Laya reference (RQ1)"
  uvl run.py --backend mlxd --name laya --label 16-bit --repo "$LAYA" --revision "$REV_LAYA" || echo "!! Laya failed; continuing"
  echo "== Tier 1d: DeBERTa-v3 baseline (RQ1, RQ2)"
  uvl train_deberta.py --revision "$REV_DEBERTA"
  echo "== Tier 1e: fallback LLM answers every BANKING77 request (RQ2)"
  uvl run_llm.py --repo "$LLM" --revision "$REV_LLM" --name "$LLM_NAME"
}

tier2() {
  echo "== Tier 2a: option-order robustness, reversed options (RQ1)"
  uvl run.py --backend qwen --name qwen3-4b   --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16" --order reversed
  uvl run.py --backend mlxd --name clef-flash --label 16-bit --repo "$CLEF_16" --revision "$REV_CLEF" --order reversed
  uvl run.py --backend mlxd --name laya       --label 16-bit --repo "$LAYA" --revision "$REV_LAYA"    --order reversed || true
  echo "== Tier 2b: BoolQ and SST-5 (RQ1, RQ2)"
  for T in boolq sst5; do
    for O in canonical reversed; do
      uvl run.py --task $T --backend qwen --name qwen3-4b   --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16" --order $O
      uvl run.py --task $T --backend mlxd --name clef-flash --label 16-bit --repo "$CLEF_16" --revision "$REV_CLEF" --order $O
      uvl run.py --task $T --backend mlxd --name laya       --label 16-bit --repo "$LAYA" --revision "$REV_LAYA"    --order $O || true
    done
    uvl run_llm.py --task $T --repo "$LLM" --revision "$REV_LLM" --name "$LLM_NAME"
  done
  echo "== Tier 2c: training-free + option rotation (RQ3 level 1)"
  uvl run.py --backend qwen --name qwen3-4b --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16" --order rotate4
  echo "== Tier 2d: LoRA with 10 / 50 / all examples per intent (RQ3 level 2)"
  uvl train_lora.py --model "$QWEN_16" --revision "$REV_QWEN_16" --sizes 10 50 all
  for S in 0 1 2; do for N in 10 50 all; do
    uvl run.py --backend qwen --name qwen3-4b-lora$N --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16" \
      --adapter adapters/qwen3-4b-lora${N}__seed$S --seeds $S
  done; done
}

tier3() {
  clef_copies
  echo "== Tier 3a: synthetic training data, seed 0 (RQ3 level 2b)"
  [[ -f synthetic/seed0.jsonl ]] || uvl gen_synthetic.py --repo "$LLM" --revision "$REV_LLM" --seeds 0
  uvl train_lora.py --model "$QWEN_16" --revision "$REV_QWEN_16" --sizes 50 --seeds 0 --synthetic synthetic/seed0.jsonl
  uvl run.py --backend qwen --name qwen3-4b-lora50syn --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16" \
    --adapter adapters/qwen3-4b-lora50syn__seed0 --seeds 0
  echo "== Tier 3b: Clef-flash on all 77 intents, seed 0"
  uvl run.py --backend mlxd --name clef-flash --label 16-bit --repo "$CLEF_16" --revision "$REV_CLEF" --intents 77 --seeds 0
  uvl run.py --backend mlxd --name clef-flash --label 4-bit  --repo "$CLEF_4"  --intents 77 --seeds 0
}

tier4() {
  echo "== Tier 4: CLINC150, 19 real intents + out-of-scope option, 3 seeds (RQ1, RQ2)"
  for O in canonical reversed; do
    uvl run.py --task clinc150 --backend qwen --name qwen3-4b   --label 16-bit --repo "$QWEN_16" --revision "$REV_QWEN_16" --order $O
    uvl run.py --task clinc150 --backend mlxd --name clef-flash --label 16-bit --repo "$CLEF_16" --revision "$REV_CLEF" --order $O
    uvl run.py --task clinc150 --backend mlxd --name laya       --label 16-bit --repo "$LAYA" --revision "$REV_LAYA"    --order $O || true
  done
  uvl run_llm.py --task clinc150 --repo "$LLM" --revision "$REV_LLM" --name "$LLM_NAME"
}

echo "== Data files (fetched and checked if missing)"
datafetch

case "$TIER" in
  tier1) tier1 ;;
  tier2) tier2 ;;
  tier3) tier3 ;;
  tier4) tier4 ;;
  all)   tier1; tier2; tier3; tier4 ;;
  *) echo "usage: bash run_all.sh tier1|tier2|tier3|tier4|all"; exit 1 ;;
esac
echo "== Analysis"
RT_ARG=""; [[ -d raw_retime ]] || RT_ARG="--raw-retime none"      # re-timed runs come later in the study
uvl analyze.py --llm_name "$LLM_NAME" $RT_ARG
echo "Done: analysis/RESULTS.md, analysis/tables_*.tex, figures/"
