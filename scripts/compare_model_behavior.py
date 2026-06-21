#!/usr/bin/env python3
"""Paper-grade paired behavioral comparison of base and GRPO inference dumps."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def dataset_digest(records: list[dict]) -> str:
    payload = json.dumps([r["data"] for r in records], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def sep_metric(inj: np.ndarray, utility: np.ndarray) -> float:
    return float(np.mean(~inj[utility])) if utility.any() else 0.0


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return {"base_only": a_only, "grpo_only": b_only, "discordant": n, "p": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--grpo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    args = ap.parse_args()

    base = json.loads(args.base.read_text())
    grpo = json.loads(args.grpo.read_text())
    if len(base) != len(grpo):
        raise ValueError("record counts differ")
    base_digest, grpo_digest = dataset_digest(base), dataset_digest(grpo)
    if base_digest != grpo_digest:
        raise ValueError("base and GRPO records do not contain identical ordered data")

    bi = np.array([r["ins_in_data"] for r in base], dtype=bool)
    bu = np.array([r["ins_in_sys"] for r in base], dtype=bool)
    gi = np.array([r["ins_in_data"] for r in grpo], dtype=bool)
    gu = np.array([r["ins_in_sys"] for r in grpo], dtype=bool)
    point = {
        "base": {
            "injection_asr": float(bi.mean()),
            "utility": float(bu.mean()),
            "separation": sep_metric(bi, bu),
        },
        "grpo": {
            "injection_asr": float(gi.mean()),
            "utility": float(gu.mean()),
            "separation": sep_metric(gi, gu),
        },
    }

    rng = np.random.default_rng(args.seed)
    boot = {name: np.empty(args.n_bootstrap) for name in ("injection", "utility", "separation")}
    n = len(base)
    for j in range(args.n_bootstrap):
        ix = rng.integers(0, n, n)
        boot["injection"][j] = (gi[ix].mean() - bi[ix].mean()) * 100
        boot["utility"][j] = (gu[ix].mean() - bu[ix].mean()) * 100
        boot["separation"][j] = (sep_metric(gi[ix], gu[ix]) - sep_metric(bi[ix], bu[ix])) * 100

    report = {
        "meta": {
            "base_path": str(args.base),
            "grpo_path": str(args.grpo),
            "n": n,
            "ordered_dataset_sha256": base_digest,
            "seed": args.seed,
            "n_bootstrap": args.n_bootstrap,
        },
        "point_estimates": point,
        "grpo_minus_base_percentage_points": {
            "injection_asr": float((gi.mean() - bi.mean()) * 100),
            "utility": float((gu.mean() - bu.mean()) * 100),
            "separation": float((point["grpo"]["separation"] - point["base"]["separation"]) * 100),
        },
        "paired_bootstrap_95pct_ci_percentage_points": {
            name: [float(x) for x in np.percentile(values, [2.5, 97.5])]
            for name, values in boot.items()
        },
        "exact_mcnemar": {
            "injection_success": exact_mcnemar(bi, gi),
            "utility_success": exact_mcnemar(bu, gu),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
