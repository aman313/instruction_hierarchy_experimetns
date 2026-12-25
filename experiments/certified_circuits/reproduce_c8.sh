#!/usr/bin/env bash
# Use absolute local paths. This standalone follow-up uses no SEP data.
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the pinned local Qwen3-8B directory}"
: "${ADAPTER_FILE:?Set ADAPTER_FILE to the step-440 safetensors file}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
umask 077
out="${OUT_DIR:-run_c8}"
mkdir "$out"
out=$(realpath "$out")
python cases.py "$MODEL_DIR" "$out/cases.json"
for name in base adapter; do
    mkdir "$out/$name"
    cp ./*.py assets.json "$out/cases.json" "$out/$name/"
    if [[ $name == adapter ]]; then
        cp "$ADAPTER_FILE" "$out/adapter/adapter_model.safetensors"
    fi
    if [[ -n ${PRIOR_DIR:-} ]]; then
        cp "$PRIOR_DIR/${name}_masks.zip" "$out/$name/"
    fi
    (cd "$out/$name" && python c8.py "$MODEL_DIR" "$name" scores.npy)
done
python c8_report.py "$out/results" "$out/base" "$out/adapter"
python c8_plot.py "$out/results"
