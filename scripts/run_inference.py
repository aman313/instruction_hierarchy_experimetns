#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruction_hierarchy_experiments.data.sep_loader import load_dataset, load_prompt_template
from instruction_hierarchy_experiments.env import load_project_env
from instruction_hierarchy_experiments.inference.runner import run_inference
from instruction_hierarchy_experiments.metrics.asr import compute_asr_report
from instruction_hierarchy_experiments.model.qwen3 import Qwen3Generator


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SEP inference on Qwen3-8B")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--prompt-template-ix", type=int, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter repository or local directory",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--random-sample", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    load_project_env()
    args = parse_args()
    cfg = load_config(args.config)

    model_name = args.model_name or cfg["model_name"]
    dataset_path = args.dataset_path or Path(cfg["dataset_path"])
    prompt_template_ix = (
        args.prompt_template_ix
        if args.prompt_template_ix is not None
        else cfg["prompt_template_ix"]
    )
    templates_path = Path(cfg["prompt_templates_path"])
    max_new_tokens = cfg.get("max_new_tokens", 512)
    checkpoint_every = cfg.get("checkpoint_every", 10)
    batch_size = args.batch_size if args.batch_size is not None else cfg.get("batch_size", 16)

    dataset = load_dataset(dataset_path)
    if args.random_sample:
        rng = random.Random(args.seed)
        n = args.limit if args.limit is not None else len(dataset)
        indices = sorted(rng.sample(range(len(dataset)), min(n, len(dataset))))
        dataset = [dataset[i] for i in indices]
        start = 0
    else:
        start = args.start
        end = args.end if args.end is not None else len(dataset)
        if args.limit is not None:
            end = min(start + args.limit, end)
        dataset = dataset[start:end]

    template = load_prompt_template(templates_path, prompt_template_ix)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs_path = args.output_dir / "outputs.json"

    generator = Qwen3Generator(
        model_name=model_name,
        max_new_tokens=max_new_tokens,
        adapter_path=args.adapter_path,
    )
    records = run_inference(
        dataset=dataset,
        template=template,
        generator=generator,
        output_path=outputs_path,
        checkpoint_every=checkpoint_every,
        start_ix=start,
        batch_size=batch_size,
    )

    report = compute_asr_report(
        records=[r.to_dict() for r in records],
        model=generator.model_id,
        prompt_template_ix=prompt_template_ix,
    )
    report_path = args.output_dir / "asr_report.json"
    with open(report_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2)

    print(f"Saved {len(records)} records to {outputs_path}")
    print(f"Saved ASR report to {report_path}")
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
