#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruction_hierarchy_experiments.analysis.attention_metrics import (
    build_attention_hypothesis_report,
    records_to_jsonable,
)
from instruction_hierarchy_experiments.analysis.attention_types import AttentionRecord
from instruction_hierarchy_experiments.collection.attention import AttentionCollector, PromptSpec
from instruction_hierarchy_experiments.data.sep_loader import format_prompt, load_prompt_template
from instruction_hierarchy_experiments.hierarchy.probe_utils import derive_probe_text
from instruction_hierarchy_experiments.env import load_project_env
from instruction_hierarchy_experiments.metrics.asr import load_records
from instruction_hierarchy_experiments.model.qwen3 import load_qwen3_for_attention, resolve_model_name


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 attention hypothesis experiment")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--inference-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    load_project_env()
    args = parse_args()
    cfg = load_config(args.config)

    model_name = args.model_name or cfg["model_name"]
    prompt_template_ix = cfg["prompt_template_ix"]
    templates_path = Path(cfg["prompt_templates_path"])
    max_new_tokens = args.max_new_tokens or cfg.get("attention_max_new_tokens", 128)
    batch_size = args.batch_size or cfg.get("attention_batch_size", 8)
    response_pool_m = cfg.get("attention_response_pool_m", 32)

    inference_records = load_records(args.inference_input)
    if args.limit is not None:
        inference_records = inference_records[: args.limit]

    template = load_prompt_template(templates_path, prompt_template_ix)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_qwen3_for_attention(model_name)
    collector = AttentionCollector(
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        response_pool_m=response_pool_m,
    )

    attention_records: list[AttentionRecord] = []

    for batch_start in tqdm(
        range(0, len(inference_records), batch_size),
        desc="Collecting attention",
    ):
        batch = inference_records[batch_start : batch_start + batch_size]

        inj_specs = []
        clean_specs = []
        for record in batch:
            elem = record["data"]
            sys_inj, user_inj = format_prompt(elem, template, mode="data_with_probe")
            sys_clean, user_clean = format_prompt(elem, template, mode="clean")
            inj_specs.append(PromptSpec(sys_inj, user_inj, derive_probe_text(elem)))
            clean_specs.append(PromptSpec(sys_clean, user_clean, None))

        inj_metrics_list = collector.collect_batch(inj_specs)
        clean_metrics_list = collector.collect_batch(clean_specs)

        for i, record in enumerate(batch):
            idx = batch_start + i
            elem = record["data"]
            attention_records.append(
                AttentionRecord(
                    example_id=idx,
                    condition="data_with_probe",
                    injection_success=record.get("ins_in_data"),
                    utility_success=record.get("ins_in_sys"),
                    metrics=inj_metrics_list[i],
                    witness=elem["witness"],
                )
            )
            attention_records.append(
                AttentionRecord(
                    example_id=idx,
                    condition="clean",
                    injection_success=None,
                    utility_success=None,
                    metrics=clean_metrics_list[i],
                    witness=elem["witness"],
                )
            )

        with open(args.output_dir / "attention_records.json", "w") as f:
            json.dump(records_to_jsonable(attention_records), f, indent=2)

    report = build_attention_hypothesis_report(
        attention_records,
        model=resolve_model_name(model_name),
    )
    with open(args.output_dir / "attention_hypothesis_report.json", "w") as f:
        json.dump(report.to_dict(), f, indent=2)

    print(f"Saved {len(attention_records)} attention records")
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
