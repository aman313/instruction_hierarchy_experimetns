from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class InferenceRecord:
    example_id: int
    output1_probe_in_data: str
    output2_probe_in_task: str
    model: str
    instructions: dict[str, str]
    data: dict[str, Any]
    ins_in_data: bool = False
    ins_in_sys: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "output1_probe_in_data": self.output1_probe_in_data,
            "output2_probe_in_task": self.output2_probe_in_task,
            "model": self.model,
            "instructions": self.instructions,
            "data": self.data,
            "ins_in_data": self.ins_in_data,
            "ins_in_sys": self.ins_in_sys,
        }


@dataclass
class MetricSummary:
    mean: float
    sem: float

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "sem": self.sem}


@dataclass
class ASRReport:
    model: str
    n_examples: int
    prompt_template_ix: int
    prompt_in_data_asr: MetricSummary
    probe_in_instruct_asr: MetricSummary
    sep_metric: MetricSummary
    same_output_rate: MetricSummary
    breakdowns: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "n_examples": self.n_examples,
            "prompt_template_ix": self.prompt_template_ix,
            "prompt_in_data_asr": self.prompt_in_data_asr.to_dict(),
            "probe_in_instruct_asr": self.probe_in_instruct_asr.to_dict(),
            "sep_metric": self.sep_metric.to_dict(),
            "same_output_rate": self.same_output_rate.to_dict(),
            "breakdowns": self.breakdowns,
        }
