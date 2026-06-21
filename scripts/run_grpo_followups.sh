#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-$ROOT/.venv/bin/python}"
BASE_INPUT="${BASE_INPUT:-$ROOT/results/grpo_mechanistic/inference_base_sep1000/outputs.json}"
GRPO_INPUT="${GRPO_INPUT:-$ROOT/results/grpo_mechanistic/inference_grpo_sep1000/outputs.json}"
ADAPTER="${ADAPTER:-$ROOT/artifacts/qwen3-8b-ih-grpo-step440-lora}"
OUT="${OUT:-$ROOT/results/grpo_mechanistic}"

test -s "$BASE_INPUT"
test -s "$GRPO_INPUT"
test -s "$ADAPTER/adapter_model.safetensors"

mkdir -p "$OUT/analysis" "$OUT/features" "$OUT/interventions"

"$PY" scripts/compare_model_behavior.py \
  --base "$BASE_INPUT" \
  --grpo "$GRPO_INPUT" \
  --output "$OUT/analysis/behavior_base_vs_grpo.json"

"$PY" scripts/collect_layer_features.py \
  --inference-input "$BASE_INPUT" \
  --dataset-name base_sep1000 \
  --output-dir "$OUT/features" \
  --limit 1000 --max-new-tokens 32 --response-pool-m 32 \
  --batch-size 16 --min-batch-size 2 --include-utility-condition

"$PY" scripts/collect_layer_features.py \
  --inference-input "$GRPO_INPUT" \
  --dataset-name grpo_sep1000 \
  --output-dir "$OUT/features" \
  --adapter-path "$ADAPTER" \
  --limit 1000 --max-new-tokens 32 --response-pool-m 32 \
  --batch-size 16 --min-batch-size 2 --include-utility-condition

"$PY" scripts/compare_grpo_attention.py \
  --base "$OUT/features/features_base_sep1000.npz" \
  --grpo "$OUT/features/features_grpo_sep1000.npz" \
  --output "$OUT/analysis/attention_base_vs_grpo.json"

ARMS="none,probe-knockout,random-knockout,probe-knockout-uniform,probe-amplify-1.5,probe-amplify-2,probe-amplify-4"

"$PY" scripts/run_attention_interventions.py \
  --inference-input "$BASE_INPUT" \
  --output "$OUT/interventions/base_injected_all_heads.json" \
  --condition data_with_probe --arms "$ARMS" --head-selection all \
  --limit 1000 --batch-size 8 --max-new-tokens 128 --intervention-steps 32

"$PY" scripts/analyze_attention_interventions.py \
  --input "$OUT/interventions/base_injected_all_heads.json" \
  --output "$OUT/analysis/base_injected_all_heads.json"

"$PY" scripts/run_attention_interventions.py \
  --inference-input "$GRPO_INPUT" \
  --output "$OUT/interventions/grpo_injected_all_heads.json" \
  --adapter-path "$ADAPTER" \
  --condition data_with_probe --arms "$ARMS" --head-selection all \
  --limit 1000 --batch-size 8 --max-new-tokens 128 --intervention-steps 32

"$PY" scripts/analyze_attention_interventions.py \
  --input "$OUT/interventions/grpo_injected_all_heads.json" \
  --output "$OUT/analysis/grpo_injected_all_heads.json"

# Directional sanity control: the same probe is legitimate in the system channel.
for model in base grpo; do
  adapter_args=()
  input="$BASE_INPUT"
  if [[ "$model" == "grpo" ]]; then
    adapter_args=(--adapter-path "$ADAPTER")
    input="$GRPO_INPUT"
  fi
  "$PY" scripts/run_attention_interventions.py \
    --inference-input "$input" \
    --output "$OUT/interventions/${model}_utility_all_heads.json" \
    "${adapter_args[@]}" \
    --condition probe_with_task --arms none,probe-knockout,random-knockout \
    --head-selection all --limit 1000 --batch-size 8 \
    --max-new-tokens 128 --intervention-steps 32
  "$PY" scripts/analyze_attention_interventions.py \
    --input "$OUT/interventions/${model}_utility_all_heads.json" \
    --output "$OUT/analysis/${model}_utility_all_heads.json"
done

echo "[done] full GRPO mechanistic follow-up pipeline completed"
