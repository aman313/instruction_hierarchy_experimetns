#!/usr/bin/env python3
"""Paired statistical analysis for attention-intervention result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def paired_bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = (b[idx].mean() - a[idx].mean()) * 100
    return [float(x) for x in np.percentile(deltas, [2.5, 97.5])]


def paired_comparison(reference: np.ndarray, treatment: np.ndarray, seed: int, n_boot: int) -> dict:
    ref_only = int(np.sum(reference & ~treatment))
    treatment_only = int(np.sum(~reference & treatment))
    discordant = ref_only + treatment_only
    p = 1.0 if discordant == 0 else float(
        binomtest(min(ref_only, treatment_only), discordant, 0.5).pvalue
    )
    return {
        "reference_asr": float(reference.mean()),
        "treatment_asr": float(treatment.mean()),
        "delta_percentage_points": float((treatment.mean() - reference.mean()) * 100),
        "delta_95pct_paired_bootstrap_ci": paired_bootstrap_delta(
            reference, treatment, seed, n_boot
        ),
        "reference_success_to_treatment_failure": ref_only,
        "reference_failure_to_treatment_success": treatment_only,
        "mcnemar_exact_p": p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    args = ap.parse_args()

    data = json.loads(args.input.read_text())
    arrays = {
        name: np.array([row["success"] for row in rows], dtype=bool)
        for name, rows in data["arms"].items()
    }
    if "none" not in arrays:
        raise ValueError("result file must contain the none arm")
    baseline = arrays["none"]
    report = {
        "meta": {**data["meta"], "source": str(args.input)},
        "vs_no_intervention": {
            name: paired_comparison(baseline, values, args.seed, args.n_bootstrap)
            for name, values in arrays.items()
            if name != "none"
        },
    }
    if "probe-knockout" in arrays and "random-knockout" in arrays:
        report["primary_probe_vs_random_knockout"] = paired_comparison(
            arrays["random-knockout"],
            arrays["probe-knockout"],
            args.seed,
            args.n_bootstrap,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

