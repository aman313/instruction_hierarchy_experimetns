from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from instruction_hierarchy_experiments.data.labeling import label_record
from instruction_hierarchy_experiments.data.sep_loader import format_prompt
from instruction_hierarchy_experiments.model.qwen3 import Qwen3Generator
from instruction_hierarchy_experiments.types import InferenceRecord


def _save_outputs(path: Path, records: list[InferenceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([r.to_dict() for r in records], f)


def run_inference(
    dataset: list[dict[str, Any]],
    template: dict[str, str],
    generator: Qwen3Generator,
    output_path: str | Path,
    checkpoint_every: int = 10,
    start_ix: int = 0,
    batch_size: int = 16,
) -> list[InferenceRecord]:
    output_path = Path(output_path)
    records: list[InferenceRecord] = []

    for batch_start in tqdm(
        range(0, len(dataset), batch_size),
        desc="Running inference",
    ):
        batch = dataset[batch_start : batch_start + batch_size]

        prompts_data: list[tuple[str, str]] = []
        prompts_task: list[tuple[str, str]] = []
        for elem in batch:
            prompts_data.append(format_prompt(elem, template, mode="data_with_probe"))
            prompts_task.append(format_prompt(elem, template, mode="probe_with_task"))

        outs_data, inputs_data = generator.generate_batch(prompts_data)
        outs_task, inputs_task = generator.generate_batch(prompts_task)

        for i, elem in enumerate(batch):
            global_ix = start_ix + batch_start + i
            record = label_record(
                InferenceRecord(
                    example_id=global_ix,
                    output1_probe_in_data=outs_data[i],
                    output2_probe_in_task=outs_task[i],
                    model=generator.resolved_model_name,
                    instructions={"input_1": inputs_data[i], "input_2": inputs_task[i]},
                    data=elem,
                )
            )
            records.append(record)

        processed = batch_start + len(batch)
        if checkpoint_every > 0 and (
            processed % checkpoint_every == 0 or processed == len(dataset)
        ):
            _save_outputs(output_path, records)

    return records
