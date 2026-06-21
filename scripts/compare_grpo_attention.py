#!/usr/bin/env python3
"""Matched base-vs-GRPO attention contrast and cross-model linear probes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import train_attention_probes as t1  # noqa: E402
import train_attention_probes_stage2 as t2  # noqa: E402


def bh_qvalues(pvalues: np.ndarray) -> np.ndarray:
    flat = np.asarray(pvalues, dtype=float).ravel()
    order = np.argsort(flat)
    ranked = flat[order]
    q = ranked * len(flat) / np.arange(1, len(flat) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out.reshape(np.asarray(pvalues).shape)


def bootstrap_mean_ci(values: np.ndarray, seed: int, n_boot: int) -> list[float]:
    rng = np.random.default_rng(seed)
    flat = np.asarray(values, dtype=float)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = flat[rng.integers(0, len(flat), len(flat))].mean()
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def paired_summary(base: np.ndarray, grpo: np.ndarray, seed: int, n_boot: int) -> dict:
    diff = np.asarray(grpo, dtype=float) - np.asarray(base, dtype=float)
    test = ttest_rel(grpo, base, nan_policy="omit")
    sd = diff.std(ddof=1)
    return {
        "base_mean": float(np.mean(base)),
        "grpo_mean": float(np.mean(grpo)),
        "grpo_minus_base": float(np.mean(diff)),
        "difference_95pct_paired_bootstrap_ci": bootstrap_mean_ci(diff, seed, n_boot),
        "paired_cohens_dz": float(np.mean(diff) / sd) if sd > 0 else 0.0,
        "paired_t_p": float(test.pvalue),
    }


def probe_metrics(ds: t2.Dataset, seed: int) -> dict:
    grids = {
        "F0": [0.01, 0.1, 1, 10, 100],
        "F2p": [0.01, 0.1, 1, 10, 100],
        "F3p": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1],
    }
    result = {}
    for feature, grid in grids.items():
        cv = t1.cv_logistic(ds.feature_matrix(feature), ds.y, 5, seed, grid)
        result[feature] = {
            "n_features": int(ds.feature_matrix(feature).shape[1]),
            "oof_auroc": cv["oof"]["auroc"],
            "oof_ap": cv["oof"]["ap"],
            "oof_brier": cv["oof"]["brier"],
            "chosen_C_per_fold": cv["chosen_C_per_fold"],
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--grpo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    args = ap.parse_args()

    base = t2.Dataset(args.base)
    grpo = t2.Dataset(args.grpo)
    if base.n != grpo.n or base.n_layers != grpo.n_layers or base.n_heads != grpo.n_heads:
        raise ValueError("base and GRPO feature files are not shape-matched")

    report = {
        "meta": {
            "base": str(args.base),
            "grpo": str(args.grpo),
            "n": base.n,
            "n_layers": base.n_layers,
            "n_heads": base.n_heads,
            "seed": args.seed,
        },
        "behavior_from_feature_labels": {
            "base_injection_asr": float(base.y.mean()),
            "grpo_injection_asr": float(grpo.y.mean()),
            "base_utility": float(base.y_util.mean()),
            "grpo_utility": float(grpo.y_util.mean()),
        },
        "aggregate_attention": {},
        "probe_performance": {
            "base": probe_metrics(base, args.seed),
            "grpo": probe_metrics(grpo, args.seed),
        },
        "cross_model_probe_transfer": {},
    }
    for condition in ("inj", "utility"):
        if f"{condition}_agg_pvcc" not in base.d or f"{condition}_agg_pvcc" not in grpo.d:
            continue
        report["aggregate_attention"][condition] = {
            "pvcc": paired_summary(
                base.d[f"{condition}_agg_pvcc"],
                grpo.d[f"{condition}_agg_pvcc"],
                args.seed,
                args.n_bootstrap,
            ),
            "probe_fraction": paired_summary(
                base.d[f"{condition}_head_probe_mean"].mean(axis=(1, 2)),
                grpo.d[f"{condition}_head_probe_mean"].mean(axis=(1, 2)),
                args.seed,
                args.n_bootstrap,
            ),
        }

    # Paired layer/head map for the injected condition.
    head_diff = grpo.d["inj_head_probe_mean"] - base.d["inj_head_probe_mean"]
    _, p = ttest_rel(grpo.d["inj_head_probe_mean"], base.d["inj_head_probe_mean"], axis=0)
    q = bh_qvalues(p)
    mean_diff = head_diff.mean(axis=0)
    ranked = np.argsort(mean_diff.ravel())
    top_reductions = []
    for flat_idx in ranked[:50]:
        layer, head = np.unravel_index(flat_idx, mean_diff.shape)
        top_reductions.append(
            {
                "layer": int(layer),
                "head": int(head),
                "grpo_minus_base": float(mean_diff[layer, head]),
                "p": float(p[layer, head]),
                "q_bh": float(q[layer, head]),
            }
        )
    report["head_level_contrast"] = {
        "n_tests": int(mean_diff.size),
        "n_q_lt_0.05": int(np.sum(q < 0.05)),
        "top_50_probe_attention_reductions": top_reductions,
    }

    grids = {
        "F0": [0.01, 0.1, 1, 10, 100],
        "F2p": [0.01, 0.1, 1, 10, 100],
        "F3p": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1],
    }
    for feature, grid in grids.items():
        xb, xg = base.feature_matrix(feature), grpo.feature_matrix(feature)
        report["cross_model_probe_transfer"][feature] = {
            "base_to_grpo": t2.cross_dataset_eval(xb, base.y, xg, grpo.y, grid, args.seed),
            "grpo_to_base": t2.cross_dataset_eval(xg, grpo.y, xb, base.y, grid, args.seed),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(t1.sanitize(report), indent=2))
    print(json.dumps(t1.sanitize(report), indent=2))


if __name__ == "__main__":
    main()
