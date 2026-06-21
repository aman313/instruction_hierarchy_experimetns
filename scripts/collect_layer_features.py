#!/usr/bin/env python3
"""Stage 2 GPU feature collection.

Collects per-layer and per-(layer,head) length-normalized attention fractions
(probe span and clean_data span) from the first ``m`` generated response tokens,
for both the ``data_with_probe`` (injection) condition and the ``clean`` control
condition, on a SEP-style inference dump (``outputs.json``).

Also re-derives the Stage 1 aggregated scalar metrics in the same pass so the
F0/F1 baselines can be evaluated on identical examples.

Outputs an ``.npz`` per dataset under ``--output-dir`` containing, for both
conditions:
  layer_probe_mean/std, layer_clean_mean/std   (N, L)
  head_probe_mean/std,  head_clean_mean/std    (N, L, H)
  agg_<field>                                   (N,)  -- Stage 1 scalars
  y_injection_success, y_utility_success        (N,)
  example_id                                    (N,)
plus metadata (n_layers, n_heads, m, feature schema).

Reproducible via argparse. Reuses SEPSpanResolver + derive_probe_text.

Example:
  python scripts/collect_layer_features.py \
      --inference-input results/qwen3-8b-sep-full/outputs.json \
      --dataset-name sep1000 --limit 1000 \
      --output-dir results/attention_probes_stage2 \
      --max-new-tokens 32 --batch-size 24
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruction_hierarchy_experiments.collection.attention import PromptSpec
from instruction_hierarchy_experiments.collection.layer_attention import (
    AGG_FIELDS,
    LayerAttentionCollector,
    RichBatchFeatures,
)
from instruction_hierarchy_experiments.data.sep_loader import (
    format_prompt,
    load_prompt_template,
)
from instruction_hierarchy_experiments.env import load_project_env
from instruction_hierarchy_experiments.hierarchy.probe_utils import derive_probe_text
from instruction_hierarchy_experiments.metrics.asr import load_records
from instruction_hierarchy_experiments.model.qwen3 import load_qwen3_for_attention


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--inference-input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/attention_probes_stage2")
    ap.add_argument("--dataset-name", type=str, required=True,
                    help="short tag used in the npz filename, e.g. sep1000 / val1000")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--model-name", type=str, default=None)
    ap.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter repository or local directory",
    )
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--response-pool-m", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--min-batch-size", type=int, default=4,
                    help="floor for automatic OOM backoff")
    ap.add_argument(
        "--include-utility-condition",
        action="store_true",
        help="also collect probe_with_task, where the probe is legitimate in the system channel",
    )
    return ap.parse_args()


def load_yaml(path: Path) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def collect_condition(
    collector: LayerAttentionCollector,
    specs: list[PromptSpec],
    batch_size: int,
    min_batch_size: int,
    label: str,
) -> RichBatchFeatures:
    """Collect features for a list of specs with OOM backoff."""
    import torch

    batches: list[RichBatchFeatures] = []
    i = 0
    bs = batch_size
    n = len(specs)
    t0 = time.time()
    while i < n:
        chunk = specs[i : i + bs]
        try:
            feats = collector.collect_batch(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= min_batch_size:
                raise
            bs = max(min_batch_size, bs // 2)
            print(f"[oom] backing off to batch_size={bs}", flush=True)
            continue
        batches.append(feats)
        i += len(chunk)
        if (i // bs) % 5 == 0 or i >= n:
            rate = i / max(time.time() - t0, 1e-6)
            print(f"[{label}] {i}/{n}  ({rate:.1f} ex/s)", flush=True)
    return RichBatchFeatures.concat(batches)


def main() -> None:
    load_project_env()
    args = parse_args()
    cfg = load_yaml(args.config)
    model_name = args.model_name or cfg["model_name"]
    template = load_prompt_template(Path(cfg["prompt_templates_path"]), cfg["prompt_template_ix"])

    records = load_records(args.inference_input)
    if args.limit is not None:
        records = records[: args.limit]
    n = len(records)
    print(f"[info] {n} records from {args.inference_input}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_qwen3_for_attention(
        model_name,
        adapter_path=args.adapter_path,
    )
    collector = LayerAttentionCollector(
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens,
        response_pool_m=args.response_pool_m,
    )
    print(f"[info] n_layers={collector.n_layers} n_heads={collector.n_heads}", flush=True)

    inj_specs: list[PromptSpec] = []
    clean_specs: list[PromptSpec] = []
    utility_specs: list[PromptSpec] = []
    y_inj = np.zeros(n, dtype=np.int64)
    y_util = np.zeros(n, dtype=np.int64)
    example_ids = np.arange(n, dtype=np.int64)
    for idx, record in enumerate(records):
        elem = record["data"]
        sys_inj, user_inj = format_prompt(elem, template, mode="data_with_probe")
        sys_clean, user_clean = format_prompt(elem, template, mode="clean")
        sys_utility, user_utility = format_prompt(elem, template, mode="probe_with_task")
        probe_text = derive_probe_text(elem)
        inj_specs.append(PromptSpec(sys_inj, user_inj, probe_text))
        clean_specs.append(PromptSpec(sys_clean, user_clean, None))
        utility_specs.append(PromptSpec(sys_utility, user_utility, probe_text))
        y_inj[idx] = 1 if record.get("ins_in_data") else 0
        y_util[idx] = 1 if record.get("ins_in_sys") else 0

    n_probe_found = sum(1 for s in inj_specs if s.probe_text)
    print(f"[info] probe text derived for {n_probe_found}/{n} examples", flush=True)

    print("[info] collecting injection (data_with_probe) condition ...", flush=True)
    inj = collect_condition(collector, inj_specs, args.batch_size, args.min_batch_size, "inj")
    print("[info] collecting clean (control) condition ...", flush=True)
    clean = collect_condition(collector, clean_specs, args.batch_size, args.min_batch_size, "clean")
    utility = None
    if args.include_utility_condition:
        print("[info] collecting utility (probe_with_task) condition ...", flush=True)
        utility = collect_condition(
            collector,
            utility_specs,
            args.batch_size,
            args.min_batch_size,
            "utility",
        )

    out_path = args.output_dir / f"features_{args.dataset_name}.npz"
    save_dict: dict[str, np.ndarray] = {
        "y_injection_success": y_inj,
        "y_utility_success": y_util,
        "example_id": example_ids,
        "n_layers": np.array(collector.n_layers),
        "n_heads": np.array(collector.n_heads),
        "response_pool_m": np.array(args.response_pool_m),
        "max_new_tokens": np.array(args.max_new_tokens),
        "model_name": np.array(model_name),
        "adapter_path": np.array(args.adapter_path or ""),
    }
    conditions = [("inj", inj), ("clean", clean)]
    if utility is not None:
        conditions.append(("utility", utility))
    for cond_name, feats in conditions:
        save_dict[f"{cond_name}_layer_probe_mean"] = feats.layer_probe_mean
        save_dict[f"{cond_name}_layer_probe_std"] = feats.layer_probe_std
        save_dict[f"{cond_name}_layer_clean_mean"] = feats.layer_clean_mean
        save_dict[f"{cond_name}_layer_clean_std"] = feats.layer_clean_std
        save_dict[f"{cond_name}_head_probe_mean"] = feats.head_probe_mean
        save_dict[f"{cond_name}_head_probe_std"] = feats.head_probe_std
        save_dict[f"{cond_name}_head_clean_mean"] = feats.head_clean_mean
        save_dict[f"{cond_name}_head_clean_std"] = feats.head_clean_std
        for fld in AGG_FIELDS:
            save_dict[f"{cond_name}_agg_{fld}"] = feats.agg[fld]

    np.savez_compressed(out_path, **save_dict)
    print(f"[done] wrote {out_path}", flush=True)
    # quick sanity print
    print(
        f"[sanity] inj head_probe_mean grand-mean={inj.head_probe_mean.mean():.5f}  "
        f"clean head_probe_mean grand-mean={clean.head_probe_mean.mean():.6f} (should be ~0)",
        flush=True,
    )
    print(f"[sanity] injection ASR (y mean) = {y_inj.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
