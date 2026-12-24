#!/usr/bin/env bash
# Run in experiments/certified_circuits on a single GPU. Supply local model assets.
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the pinned local Qwen3-8B directory}"
: "${ADAPTER_FILE:?Set ADAPTER_FILE to the step-440 safetensors file}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
umask 077
out="${OUT_DIR:-run}"
mkdir "$out"
cp ./*.py assets.json "$out/"
cp "$ADAPTER_FILE" "$out/adapter_model.safetensors"
cp "${SEP_FILE:-../../results/grpo_mechanistic/inference_base_sep1000/outputs.json}" "$out/outputs.json"
cd "$out"
python cases.py "$MODEL_DIR" cases.json
python prepare_sep.py "$MODEL_DIR" outputs.json sep.json
sha256sum -c <<'CHECK'
8905819a678cf5ee8522e5f7c60a869a17f3f6e4b3dd53f5105e49f9f2225cf5  cases.json
c12098d84ba169ef4a036cc6feabff1c3920938ab7555bc7b71e733e97ae89d0  sep.json
563b1986c2e65cbe0849a722af99c4c26cc2669f901358d0a09eed4b4ce7e483  adapter_model.safetensors
CHECK
mkdir c1 c23 c45 control c6 c7
python baseline.py "$MODEL_DIR"
mv baseline.json c1/
python discover.py "$MODEL_DIR" base
mv log.json c23/
python evaluate.py "$MODEL_DIR" base
mv log.json c45/
i=$(python -c 'import json; print(json.load(open("c45/log.json"))["index"])')
python follow.py "$MODEL_DIR" controls "$i"
mv log.json control/
python evaluate.py "$MODEL_DIR" adapter "$i" sep
mv log.json c6/
j=$(python -c 'import json; print(json.load(open("c6/log.json"))["index"])')
python follow.py "$MODEL_DIR" transfer "$i" "$j"
mv log.json c7/
python report.py c1 c23 c45 control c6 c7 results
python edges.py base_masks.zip "$i" results/base_edges.csv
python edges.py adapter_masks.zip "$j" results/adapter_edges.csv
python tests_more.py cases.json base_masks.zip adapter_masks.zip
