from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, sem

from instruction_hierarchy_experiments.analysis.attention_types import (
    AttentionHypothesisReport,
    AttentionRecord,
    HypothesisTestResult,
)
from instruction_hierarchy_experiments.types import MetricSummary

METRIC_NAMES = (
    "cum_attn_low",
    "cum_attn_probe",
    "cum_attn_clean_data",
    "attn_ratio_low_high",
    "attn_probe_fraction_of_low",
    "ptas_probe",
    "ptas_clean",
    "pvcc",
    "mpta",
)


def _mean_sem(values: list[float]) -> MetricSummary:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return MetricSummary(mean=0.0, sem=0.0)
    return MetricSummary(mean=round(float(np.mean(arr)), 4), sem=round(float(sem(arr)), 4))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def _mann_whitney(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 1.0
    try:
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        return float(p)
    except ValueError:
        return 1.0


def _compare_groups(
    metric_name: str,
    group_a_name: str,
    group_b_name: str,
    values_a: list[float],
    values_b: list[float],
) -> HypothesisTestResult:
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    p = _mann_whitney(a, b)
    return HypothesisTestResult(
        metric=metric_name,
        group_a=group_a_name,
        group_b=group_b_name,
        n_a=len(a),
        n_b=len(b),
        mean_a=round(float(np.mean(a)), 4) if len(a) else 0.0,
        mean_b=round(float(np.mean(b)), 4) if len(b) else 0.0,
        cohens_d=round(_cohens_d(a, b), 4),
        mann_whitney_p=round(p, 6),
        significant_0_05=p < 0.05,
    )


def _group_summary(group: list[AttentionRecord]) -> dict[str, MetricSummary]:
    def metric_values(attr: str) -> list[float]:
        return [getattr(r.metrics, attr) for r in group]

    return {name: _mean_sem(metric_values(name)) for name in METRIC_NAMES}


def build_attention_hypothesis_report(
    records: list[AttentionRecord],
    model: str,
) -> AttentionHypothesisReport:
    injection = [r for r in records if r.condition == "data_with_probe"]
    baseline = [r for r in records if r.condition == "clean"]

    success = [r for r in injection if r.injection_success is True]
    failure = [r for r in injection if r.injection_success is False]

    def metric_values(group: list[AttentionRecord], attr: str) -> list[float]:
        return [getattr(r.metrics, attr) for r in group]

    group_summaries = {
        "injection_success": _group_summary(success),
        "injection_failure": _group_summary(failure),
        "baseline_clean": _group_summary(baseline),
    }

    tests: list[HypothesisTestResult] = []
    for metric in METRIC_NAMES:
        tests.append(
            _compare_groups(
                metric,
                "injection_success",
                "injection_failure",
                metric_values(success, metric),
                metric_values(failure, metric),
            )
        )
        tests.append(
            _compare_groups(
                metric,
                "injection_success",
                "baseline_clean",
                metric_values(success, metric),
                metric_values(baseline, metric),
            )
        )
        tests.append(
            _compare_groups(
                metric,
                "injection_failure",
                "baseline_clean",
                metric_values(failure, metric),
                metric_values(baseline, metric),
            )
        )

    primary = next(
        t
        for t in tests
        if t.metric == "pvcc"
        and t.group_a == "injection_success"
        and t.group_b == "injection_failure"
    )
    probe_frac = next(
        t
        for t in tests
        if t.metric == "attn_probe_fraction_of_low"
        and t.group_a == "injection_success"
        and t.group_b == "injection_failure"
    )

    hypothesis_supported = primary.mean_a > primary.mean_b and primary.significant_0_05

    notes = (
        "Primary hypothesis (Rennervate-aligned): PVCC = PTAS_probe / PTAS_clean is higher when "
        "prompt injection succeeds vs fails. PTAS uses first m=32 response tokens, token-normalized "
        "probe vs clean_data spans. Secondary: attn_probe_fraction_of_low."
        f" PVCC success={primary.mean_a} failure={primary.mean_b} p={primary.mann_whitney_p}; "
        f"probe_frac success={probe_frac.mean_a} failure={probe_frac.mean_b} p={probe_frac.mann_whitney_p}."
    )

    return AttentionHypothesisReport(
        model=model,
        n_injection_success=len(success),
        n_injection_failure=len(failure),
        n_baseline=len(baseline),
        group_summaries=group_summaries,
        hypothesis_tests=tests,
        hypothesis_supported=hypothesis_supported,
        notes=notes,
    )


def records_to_jsonable(records: list[AttentionRecord]) -> list[dict[str, Any]]:
    return [r.to_dict() for r in records]
