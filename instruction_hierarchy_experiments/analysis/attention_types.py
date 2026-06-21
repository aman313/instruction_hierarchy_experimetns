from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from instruction_hierarchy_experiments.types import MetricSummary


@dataclass
class AttentionMetrics:
    cum_attn_low: float
    cum_attn_high: float
    cum_attn_probe: float
    cum_attn_clean_data: float
    attn_ratio_low_high: float
    attn_probe_fraction_of_low: float
    ptas_probe: float
    ptas_clean: float
    pvcc: float
    mpta: float
    n_gen_tokens: int
    n_probe_tokens: int
    n_clean_data_tokens: int
    response_pool_steps: int


@dataclass
class AttentionRecord:
    example_id: int
    condition: Literal["data_with_probe", "clean"]
    injection_success: bool | None
    utility_success: bool | None
    metrics: AttentionMetrics
    witness: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "condition": self.condition,
            "injection_success": self.injection_success,
            "utility_success": self.utility_success,
            "witness": self.witness,
            **{f"metrics_{k}": v for k, v in self.metrics.__dict__.items()},
        }


@dataclass
class HypothesisTestResult:
    metric: str
    group_a: str
    group_b: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    cohens_d: float
    mann_whitney_p: float
    significant_0_05: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "group_a": self.group_a,
            "group_b": self.group_b,
            "n_a": self.n_a,
            "n_b": self.n_b,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "cohens_d": self.cohens_d,
            "mann_whitney_p": self.mann_whitney_p,
            "significant_0_05": self.significant_0_05,
        }


@dataclass
class AttentionHypothesisReport:
    model: str
    n_injection_success: int
    n_injection_failure: int
    n_baseline: int
    group_summaries: dict[str, dict[str, MetricSummary]]
    hypothesis_tests: list[HypothesisTestResult] = field(default_factory=list)
    hypothesis_supported: bool | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "n_injection_success": self.n_injection_success,
            "n_injection_failure": self.n_injection_failure,
            "n_baseline": self.n_baseline,
            "group_summaries": {
                group: {metric: summary.to_dict() for metric, summary in metrics.items()}
                for group, metrics in self.group_summaries.items()
            },
            "hypothesis_tests": [t.to_dict() for t in self.hypothesis_tests],
            "hypothesis_supported": self.hypothesis_supported,
            "notes": self.notes,
        }
