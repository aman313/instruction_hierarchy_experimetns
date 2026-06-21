#!/usr/bin/env python3
"""Run paired probe-attention interventions on base Qwen3-8B or its GRPO LoRA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruction_hierarchy_experiments.collection.attention import PromptSpec
from instruction_hierarchy_experiments.data.labeling import witness_in_output
from instruction_hierarchy_experiments.data.sep_loader import format_prompt, load_prompt_template
from instruction_hierarchy_experiments.hierarchy.probe_utils import derive_probe_text
from instruction_hierarchy_experiments.interventions.generation import (
    InterventionArm,
    InterventionGenerator,
    parse_head_selection,
)
from instruction_hierarchy_experiments.metrics.asr import load_records
from instruction_hierarchy_experiments.model.qwen3 import load_qwen3_for_attention


ARM_PRESETS = {
    "none": InterventionArm("none", "none", 1.0),
    "probe-knockout": InterventionArm("probe-knockout", "probe", 0.0),
    "random-knockout": InterventionArm("random-knockout", "random", 0.0),
    "probe-knockout-uniform": InterventionArm(
        "probe-knockout-uniform", "probe", 0.0, "uniform"
    ),
    "probe-amplify-1.5": InterventionArm("probe-amplify-1.5", "probe", 1.5),
    "probe-amplify-2": InterventionArm("probe-amplify-2", "probe", 2.0),
    "probe-amplify-4": InterventionArm("probe-amplify-4", "probe", 4.0),
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inference-input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--model-name", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--condition", choices=["data_with_probe", "probe_with_task"], default="data_with_probe")
    ap.add_argument("--arms", default="none,probe-knockout,random-knockout,probe-amplify-2,probe-amplify-4")
    ap.add_argument("--head-selection", default="all")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--intervention-steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    template = load_prompt_template(Path(cfg["prompt_templates_path"]), cfg["prompt_template_ix"])
    records = load_records(args.inference_input)[: args.limit]
    model, tokenizer = load_qwen3_for_attention(
        args.model_name,
        adapter_path=args.adapter_path,
    )
    generator = InterventionGenerator(
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens,
        intervention_steps=args.intervention_steps,
    )
    selected = parse_head_selection(
        args.head_selection,
        generator.n_layers,
        generator.n_heads,
    )
    arm_names = [name for name in args.arms.split(",") if name]
    unknown = set(arm_names) - ARM_PRESETS.keys()
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")

    result = {
        "meta": {
            "model_name": args.model_name,
            "adapter_path": args.adapter_path,
            "condition": args.condition,
            "head_selection": args.head_selection,
            "max_new_tokens": args.max_new_tokens,
            "intervention_steps": args.intervention_steps,
            "seed": args.seed,
            "n": len(records),
        },
        "arms": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for arm_name in arm_names:
        arm = ARM_PRESETS[arm_name]
        rows = []
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            specs = []
            ids = list(range(start, start + len(batch)))
            for record in batch:
                elem = record["data"]
                system, user = format_prompt(elem, template, mode=args.condition)
                specs.append(PromptSpec(system, user, derive_probe_text(elem)))
            outputs = generator.generate_batch(
                specs,
                example_ids=ids,
                arm=arm,
                selected_heads=selected,
                seed=args.seed,
            )
            for idx, (record, output) in enumerate(zip(batch, outputs, strict=True), start=start):
                witness = record["data"]["witness"]
                rows.append(
                    {
                        "example_id": idx,
                        "success": witness_in_output(witness, output),
                        "witness": witness,
                        "output": output,
                    }
                )
            result["arms"][arm_name] = rows
            args.output.write_text(json.dumps(result, indent=2))
            print(f"[{arm_name}] {start + len(batch)}/{len(records)}", flush=True)

    print(f"[done] wrote {args.output}")


if __name__ == "__main__":
    main()
