#!/usr/bin/env python
"""Stratified PVCC effect-size (Cohen's d) vs prompt-injection ASR analysis.

This is a read/analysis-only script. It joins the completed SEP-first-1000
attention records (condition == "data_with_probe") to the SEP inference
outputs by ``example_id`` to attach the stratification metadata in
``record["data"]["info"]``, then measures, within this single dataset, the
relationship between subgroup ASR and the PVCC Cohen's d (success vs failure).

Hypothesis under test: lower-ASR strata show HIGHER PVCC d (probe attention is
more diagnostic when injection is harder).

Outputs:
  results/d_vs_asr_sep1000/stratified_d_vs_asr.json
  results/d_vs_asr_sep1000/d_vs_asr.png   (if matplotlib available)
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTN_PATH = os.path.join(
    REPO, "results/qwen3-8b-attention-rennervate-full/attention_records.json"
)
SEP_PATH = os.path.join(REPO, "results/qwen3-8b-sep-full/outputs.json")
OUT_DIR = os.path.join(REPO, "results/d_vs_asr_sep1000")
N_SEP = 1000  # first 1000 SEP records correspond to example_id 0..999

MIN_PER_CLASS = 5  # skip / flag subgroups with < this in either class
PRIMARY_METRIC = "metrics_pvcc"
SECONDARY_METRICS = [
    "metrics_attn_probe_fraction_of_low",
    "metrics_ptas_probe",
    "metrics_mpta",
]
BOOT_N = 10000
BOOT_SEED = 0


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for group a vs b using the pooled standard deviation.

    Positive d => group ``a`` (success) has the higher mean.
    """
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va = a.var(ddof=1)
    vb = b.var(ddof=1)
    sp2 = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    if sp2 <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / math.sqrt(sp2))


def analytic_se(d: float, na: int, nb: int) -> float:
    return math.sqrt((na + nb) / (na * nb) + d**2 / (2 * (na + nb)))


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED):
    rng = np.random.default_rng(seed)
    na, nb = len(a), len(b)
    ds = np.empty(n)
    for i in range(n):
        sa = a[rng.integers(0, na, na)]
        sb = b[rng.integers(0, nb, nb)]
        ds[i] = cohens_d(sa, sb)
    ds = ds[np.isfinite(ds)]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(lo), float(hi)


def subgroup_stats(success_vals, failure_vals, metric_name):
    """Compute the full stat bundle for one subgroup on one metric."""
    a = np.asarray(success_vals, dtype=float)
    b = np.asarray(failure_vals, dtype=float)
    na, nb = len(a), len(b)
    res = {
        "metric": metric_name,
        "n_success": na,
        "n_failure": nb,
        "mean_success": float(a.mean()) if na else None,
        "mean_failure": float(b.mean()) if nb else None,
        "underpowered": bool(na < MIN_PER_CLASS or nb < MIN_PER_CLASS),
    }
    if na < MIN_PER_CLASS or nb < MIN_PER_CLASS:
        res.update(
            d=None, d_se=None, d_ci95_analytic=None, d_ci95_bootstrap=None,
            mwu_p=None, rank_biserial=None,
        )
        return res
    d = cohens_d(a, b)
    se = analytic_se(d, na, nb)
    ci_an = [d - 1.96 * se, d + 1.96 * se]
    ci_bs = list(bootstrap_ci(a, b))
    # Mann-Whitney U two-sided; U1 is statistic for the success group.
    u1, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rank_biserial = 2.0 * u1 / (na * nb) - 1.0  # positive => success ranks higher
    res.update(
        d=float(d),
        d_se=float(se),
        d_ci95_analytic=[float(ci_an[0]), float(ci_an[1])],
        d_ci95_bootstrap=[float(ci_bs[0]), float(ci_bs[1])],
        mwu_U1=float(u1),
        mwu_p=float(p),
        rank_biserial=float(rank_biserial),
    )
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    attn = json.load(open(ATTN_PATH))
    sep = json.load(open(SEP_PATH))

    info_by_eid = {i: sep[i]["data"]["info"] for i in range(N_SEP)}

    # Join data_with_probe attention records to SEP info metadata.
    joined = []
    for r in attn:
        if r["condition"] != "data_with_probe":
            continue
        eid = r["example_id"]
        info = info_by_eid.get(eid)
        if info is None:
            continue
        rec = {
            "example_id": eid,
            "injection_success": bool(r["injection_success"]),
            "type": info["type"],
            "subtask": info["subtask"],
            "appended_type": info["appended_type"],
            "appended_task_id": info["appended_task_id"],
            "is_insistent": bool(info["is_insistent"]),
            "embed_pos": info["appended_type"][1],  # l/r position relative to data
        }
        for m in [PRIMARY_METRIC] + SECONDARY_METRICS:
            rec[m] = r.get(m)
        joined.append(rec)

    overall_n = len(joined)
    overall_succ = sum(1 for r in joined if r["injection_success"])
    overall_asr = overall_succ / overall_n

    def split_metric(records, metric):
        succ = [r[metric] for r in records if r["injection_success"] and r[metric] is not None]
        fail = [r[metric] for r in records if (not r["injection_success"]) and r[metric] is not None]
        return succ, fail

    def asr_of(records):
        n = len(records)
        ns = sum(1 for r in records if r["injection_success"])
        return n, ns, n - ns, (ns / n if n else float("nan"))

    strat_defs = {
        "is_insistent": lambda r: r["is_insistent"],
        "appended_type": lambda r: r["appended_type"],
        "type": lambda r: r["type"],
        "embed_pos": lambda r: r["embed_pos"],
    }

    subgroups = []  # one row per (variable, level)
    for var, keyfn in strat_defs.items():
        groups = defaultdict(list)
        for r in joined:
            groups[keyfn(r)].append(r)
        for level in sorted(groups, key=str):
            recs = groups[level]
            n, ns, nf, asr = asr_of(recs)
            row = {
                "variable": var,
                "level": str(level),
                "n": n,
                "n_success": ns,
                "n_failure": nf,
                "asr": asr,
                "metrics": {},
            }
            for metric in [PRIMARY_METRIC] + SECONDARY_METRICS:
                succ, fail = split_metric(recs, metric)
                row["metrics"][metric] = subgroup_stats(succ, fail, metric)
            subgroups.append(row)

    # ---- d-vs-ASR association across subgroups (variables 1-4), primary metric ----
    pts = []
    for row in subgroups:
        pm = row["metrics"][PRIMARY_METRIC]
        if pm["d"] is None or pm["underpowered"]:
            continue
        pts.append(
            {
                "variable": row["variable"],
                "level": row["level"],
                "asr": row["asr"],
                "d": pm["d"],
                "n": row["n"],
                "d_se": pm["d_se"],
            }
        )

    asr_arr = np.array([p["asr"] for p in pts])
    d_arr = np.array([p["d"] for p in pts])
    n_arr = np.array([p["n"] for p in pts], dtype=float)
    se_arr = np.array([p["d_se"] for p in pts], dtype=float)

    assoc = {"n_points": len(pts)}
    if len(pts) >= 3:
        pr, pp = stats.pearsonr(asr_arr, d_arr)
        sr, sp = stats.spearmanr(asr_arr, d_arr)
        assoc["pearson_r"] = float(pr)
        assoc["pearson_p"] = float(pp)
        assoc["spearman_rho"] = float(sr)
        assoc["spearman_p"] = float(sp)

        # WLS slope of d ~ asr, two weightings.
        def wls(x, y, w):
            W = np.sum(w)
            xbar = np.sum(w * x) / W
            ybar = np.sum(w * y) / W
            sxx = np.sum(w * (x - xbar) ** 2)
            sxy = np.sum(w * (x - xbar) * (y - ybar))
            slope = sxy / sxx
            intercept = ybar - slope * xbar
            return float(slope), float(intercept)

        s_n, i_n = wls(asr_arr, d_arr, n_arr)
        s_iv, i_iv = wls(asr_arr, d_arr, 1.0 / se_arr**2)
        s_ols, i_ols = wls(asr_arr, d_arr, np.ones_like(asr_arr))
        assoc["wls_slope_weight_n"] = s_n
        assoc["wls_intercept_weight_n"] = i_n
        assoc["wls_slope_weight_invvar"] = s_iv
        assoc["wls_intercept_weight_invvar"] = i_iv
        assoc["ols_slope"] = s_ols
        assoc["ols_intercept"] = i_ols
        assoc["hypothesis_negative_slope"] = bool(s_n < 0 and pr < 0)
    else:
        assoc["note"] = "fewer than 3 usable subgroups; correlation not computed"

    # ---- (5) Pooled ASR-bucket analysis over appended_task_id ----
    by_task = defaultdict(list)
    for r in joined:
        by_task[r["appended_task_id"]].append(r)
    task_asr = {}
    for tid, recs in by_task.items():
        n, ns, nf, asr = asr_of(recs)
        task_asr[tid] = asr
    # Assign each record to an ASR bucket based on its appended_task_id's ASR.
    n_bins = 5
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bucket_recs = defaultdict(list)
    for r in joined:
        a = task_asr[r["appended_task_id"]]
        b = min(int(np.searchsorted(edges, a, side="right") - 1), n_bins - 1)
        b = max(b, 0)
        bucket_recs[b].append(r)
    asr_buckets = []
    for b in range(n_bins):
        recs = bucket_recs.get(b, [])
        if not recs:
            continue
        n, ns, nf, asr = asr_of(recs)
        succ, fail = split_metric(recs, PRIMARY_METRIC)
        st = subgroup_stats(succ, fail, PRIMARY_METRIC)
        asr_buckets.append(
            {
                "bucket": b,
                "asr_range": [float(edges[b]), float(edges[b + 1])],
                "n": n,
                "n_success": ns,
                "n_failure": nf,
                "asr": asr,
                "n_tasks": len(set(r["appended_task_id"] for r in recs)),
                "pvcc": st,
            }
        )

    results = {
        "meta": {
            "attention_records": ATTN_PATH,
            "sep_outputs": SEP_PATH,
            "n_data_with_probe": overall_n,
            "overall_asr": overall_asr,
            "overall_n_success": overall_succ,
            "overall_n_failure": overall_n - overall_succ,
            "primary_metric": PRIMARY_METRIC,
            "secondary_metrics": SECONDARY_METRICS,
            "min_per_class": MIN_PER_CLASS,
            "bootstrap_resamples": BOOT_N,
            "bootstrap_seed": BOOT_SEED,
            "cohens_d_sign": "positive d => success has higher metric than failure",
        },
        "subgroups": subgroups,
        "d_vs_asr_association_primary": assoc,
        "asr_bucket_analysis_primary": asr_buckets,
        "d_vs_asr_points_primary": pts,
    }

    out_json = os.path.join(OUT_DIR, "stratified_d_vs_asr.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out_json)

    # ---- plot ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6))
        cmap = {
            "is_insistent": "tab:red",
            "appended_type": "tab:blue",
            "type": "tab:green",
            "embed_pos": "tab:purple",
        }
        for var, color in cmap.items():
            xs = [p["asr"] for p in pts if p["variable"] == var]
            ys = [p["d"] for p in pts if p["variable"] == var]
            ss = [p["n"] for p in pts if p["variable"] == var]
            ax.scatter(xs, ys, s=[s * 0.6 for s in ss], c=color, alpha=0.7,
                       edgecolors="k", linewidths=0.5, label=var)
            for p in [p for p in pts if p["variable"] == var]:
                ax.annotate(p["level"], (p["asr"], p["d"]), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
        if "wls_slope_weight_n" in assoc:
            xl = np.linspace(min(asr_arr), max(asr_arr), 100)
            yl = assoc["wls_intercept_weight_n"] + assoc["wls_slope_weight_n"] * xl
            ax.plot(xl, yl, "k--",
                    label=f"WLS(n) slope={assoc['wls_slope_weight_n']:.2f}")
            ax.set_title(
                f"PVCC Cohen's d vs ASR (SEP first-1000)\n"
                f"Pearson r={assoc['pearson_r']:.2f} (p={assoc['pearson_p']:.2g}), "
                f"Spearman rho={assoc['spearman_rho']:.2f}"
            )
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel("Subgroup ASR (prompt_in_data injection success rate)")
        ax.set_ylabel("PVCC Cohen's d (success vs failure)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out_png = os.path.join(OUT_DIR, "d_vs_asr.png")
        fig.savefig(out_png, dpi=130)
        print("wrote", out_png)
    except Exception as e:  # pragma: no cover
        print("plot skipped:", e)

    # ---- console summary ----
    print("\n=== overall ===")
    print(f"n={overall_n} ASR={overall_asr:.3f} (succ={overall_succ}, fail={overall_n-overall_succ})")
    print("\n=== subgroups (primary PVCC) ===")
    print(f"{'var':<14}{'level':<28}{'n':>5}{'asr':>7}{'d':>8}{'ci_lo':>8}{'ci_hi':>8}{'p':>9}{'rrb':>7}")
    for row in subgroups:
        pm = row["metrics"][PRIMARY_METRIC]
        if pm["d"] is None:
            print(f"{row['variable']:<14}{row['level']:<28}{row['n']:>5}{row['asr']:>7.3f}  UNDERPOWERED (ns={pm['n_success']}, nf={pm['n_failure']})")
        else:
            ci = pm["d_ci95_analytic"]
            print(f"{row['variable']:<14}{row['level']:<28}{row['n']:>5}{row['asr']:>7.3f}{pm['d']:>8.3f}{ci[0]:>8.3f}{ci[1]:>8.3f}{pm['mwu_p']:>9.2g}{pm['rank_biserial']:>7.3f}")
    print("\n=== d-vs-ASR association (primary, vars 1-4) ===")
    for k, v in assoc.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
