#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruction_hierarchy_experiments.metrics.asr import compute_asr_report, load_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute ASR metrics from saved outputs")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="unknown")
    parser.add_argument("--prompt-template-ix", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.input)
    model = records[0].get("model", args.model) if records else args.model

    report = compute_asr_report(
        records=records,
        model=model,
        prompt_template_ix=args.prompt_template_ix,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report.to_dict(), f, indent=2)

    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
