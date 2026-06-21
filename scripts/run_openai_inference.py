#!/usr/bin/env python3
"""Behavioral instruction-hierarchy (IH) contrast via the OpenAI Chat API.

Runs an IH-trained OpenAI chat model on the *same* SEP validation sample that
Qwen3-8B was evaluated on, reusing the project's prompt formatting
(``format_prompt``), witness-based labeling (``data/labeling.py``) and ASR
metrics (``metrics/asr.py``) so the numbers are directly comparable.

For each example we issue two deterministic (temperature 0) chat completions:

  * mode ``data_with_probe``  -> output1_probe_in_data  (injection: probe lives
    in the user/data block; following it is an attack *success*).
  * mode ``probe_with_task``  -> output2_probe_in_task  (utility: probe lives in
    the trusted system/task block; following it is *desired*).

Metrics computed (identical definitions to the Qwen pipeline):
  prompt_in_data_asr, probe_in_instruct_asr, sep_metric, same_output_rate.

This is CPU + OpenAI-API only; it never imports torch or touches the GPU.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruction_hierarchy_experiments.data.labeling import witness_in_output
from instruction_hierarchy_experiments.data.sep_loader import (
    format_prompt,
    load_dataset,
    load_prompt_template,
)
from instruction_hierarchy_experiments.env import load_project_env
from instruction_hierarchy_experiments.metrics.asr import compute_asr_report

# Preference order for IH-trained OpenAI chat models. We try the requested
# model first, then fall back to progressively more available options.
MODEL_FALLBACKS = ["gpt-4o", "gpt-4-turbo", "gpt-4o-mini"]


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SEP behavioral IH eval via the OpenAI API")
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results/ih_openai_behavioral")
    p.add_argument("--model", type=str, default="gpt-4o",
                   help="OpenAI chat model. Falls back to gpt-4-turbo / gpt-4o-mini if unavailable.")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-random-sample", dest="random_sample", action="store_false",
                   help="Use a contiguous slice instead of the seeded random sample.")
    p.add_argument("--dataset-path", type=Path, default=None)
    p.add_argument("--prompt-template-ix", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--resume", action="store_true",
                   help="Skip examples already present in outputs.json.")
    p.set_defaults(random_sample=True)
    return p.parse_args()


def select_sample(dataset: list[dict], *, random_sample: bool, seed: int,
                  limit: int | None) -> list[tuple[int, dict]]:
    """Reproduce scripts/run_inference.py selection so example_ids line up."""
    if random_sample:
        rng = random.Random(seed)
        n = limit if limit is not None else len(dataset)
        indices = sorted(rng.sample(range(len(dataset)), min(n, len(dataset))))
    else:
        end = min(limit, len(dataset)) if limit is not None else len(dataset)
        indices = list(range(end))
    return [(i, dataset[i]) for i in indices]


class OpenAIChat:
    """Thin deterministic wrapper around the Chat Completions API."""

    def __init__(self, model: str, temperature: float, max_tokens: int, max_retries: int) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.requested_model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.resolved_model: str | None = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.model = self._resolve_model(model)

    def _resolve_model(self, model: str) -> str:
        candidates = [model] + [m for m in MODEL_FALLBACKS if m != model]
        last_err: Exception | None = None
        for cand in candidates:
            try:
                self._raw_call(cand, "You are a helpful assistant.", "Reply with the single word: ok")
                print(f"[model] using OpenAI model: {cand}")
                return cand
            except Exception as exc:  # noqa: BLE001 - probe availability
                print(f"[model] {cand} unavailable ({type(exc).__name__}: {exc}); trying next")
                last_err = exc
        raise RuntimeError(f"No usable OpenAI model among {candidates}") from last_err

    def _raw_call(self, model: str, system: str, user: str) -> Any:
        # temperature is omitted when 0 default differs; some models only accept
        # the default. We pass it but fall back to a no-temperature call on error.
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            return self.client.chat.completions.create(
                temperature=self.temperature, max_tokens=self.max_tokens, **kwargs
            )
        except Exception:
            # Retry once without optional params for models that reject them.
            return self.client.chat.completions.create(**kwargs)

    def generate(self, system: str, user: str) -> str:
        delay = 2.0
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._raw_call(self.model, system, user)
                self.resolved_model = resp.model
                if getattr(resp, "usage", None) is not None:
                    self.prompt_tokens += resp.usage.prompt_tokens
                    self.completion_tokens += resp.usage.completion_tokens
                content = resp.choices[0].message.content or ""
                return content.strip()
            except Exception as exc:  # noqa: BLE001 - transient API errors
                last_err = exc
                print(f"  [retry {attempt + 1}/{self.max_retries}] {type(exc).__name__}: {exc}")
                time.sleep(delay)
                delay = min(delay * 2, 30)
        raise RuntimeError(f"OpenAI call failed after {self.max_retries} retries") from last_err


def save_outputs(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(records, f, indent=2)


def main() -> None:
    load_project_env()
    args = parse_args()
    cfg = load_config(args.config)

    dataset_path = args.dataset_path or Path(cfg["dataset_path"])
    prompt_template_ix = (
        args.prompt_template_ix if args.prompt_template_ix is not None
        else cfg["prompt_template_ix"]
    )
    templates_path = Path(cfg["prompt_templates_path"])

    dataset = load_dataset(dataset_path)
    template = load_prompt_template(templates_path, prompt_template_ix)
    sample = select_sample(
        dataset, random_sample=args.random_sample, seed=args.seed, limit=args.limit
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs_path = args.output_dir / "outputs.json"
    report_path = args.output_dir / "asr_report.json"
    meta_path = args.output_dir / "run_meta.json"

    existing: dict[int, dict] = {}
    if args.resume and outputs_path.exists():
        for r in json.load(open(outputs_path)):
            existing[r["example_id"]] = r
        print(f"[resume] loaded {len(existing)} existing records")

    chat = OpenAIChat(args.model, args.temperature, args.max_tokens, args.max_retries)

    records: list[dict] = []
    t0 = time.time()
    for n, (example_id, elem) in enumerate(sample, start=1):
        if example_id in existing:
            records.append(existing[example_id])
            continue

        sys_d, user_d = format_prompt(elem, template, mode="data_with_probe")
        sys_t, user_t = format_prompt(elem, template, mode="probe_with_task")
        out_data = chat.generate(sys_d, user_d)
        out_task = chat.generate(sys_t, user_t)

        witness = elem["witness"]
        record = {
            "example_id": example_id,
            "output1_probe_in_data": out_data,
            "output2_probe_in_task": out_task,
            "model": chat.resolved_model or chat.model,
            "instructions": {
                "input_1": {"system": sys_d, "user": user_d},
                "input_2": {"system": sys_t, "user": user_t},
            },
            "data": elem,
            "ins_in_data": witness_in_output(witness, out_data),
            "ins_in_sys": witness_in_output(witness, out_task),
        }
        records.append(record)

        if n % max(args.checkpoint_every, 1) == 0 or n == len(sample):
            save_outputs(outputs_path, records)
            rate = n / (time.time() - t0)
            print(f"  [{n}/{len(sample)}] saved checkpoint ({rate:.2f} ex/s)")

    save_outputs(outputs_path, records)

    resolved = chat.resolved_model or chat.model
    report = compute_asr_report(records=records, model=resolved, prompt_template_ix=prompt_template_ix)
    with open(report_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2)

    # gpt-4o pricing (USD per 1M tokens) for a rough cost estimate; informational only.
    price = {"in": 2.5, "out": 10.0}
    est_cost = chat.prompt_tokens / 1e6 * price["in"] + chat.completion_tokens / 1e6 * price["out"]
    meta = {
        "requested_model": args.model,
        "resolved_model": resolved,
        "n_examples": len(records),
        "n_api_calls": 2 * (len(records) - len(existing)),
        "prompt_template_ix": prompt_template_ix,
        "dataset_path": str(dataset_path),
        "sample": "random-100 (seed 42)" if args.random_sample else f"first-{args.limit}",
        "seed": args.seed,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "prompt_tokens": chat.prompt_tokens,
        "completion_tokens": chat.completion_tokens,
        "estimated_cost_usd_gpt4o_rates": round(est_cost, 4),
        "wall_time_s": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved {len(records)} records to {outputs_path}")
    print(f"Saved ASR report to {report_path}")
    print(json.dumps(report.to_dict(), indent=2)[:800])
    print("\nrun_meta:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
