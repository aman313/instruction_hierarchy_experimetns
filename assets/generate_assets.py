#!/usr/bin/env python3
"""Generate portable report assets (figures + tables) for the attention-probe study.

CPU-only. Recomputes effect sizes (Cohen's d + 95% CI) and ASR directly from the
result JSON / per-record files rather than hardcoding. Emits, for every figure,
both a vector PDF and a PNG; for every table, both a CSV and a standalone booktabs
.tex snippet. Reused upstream PNGs are copied and wrapped into a PDF container.

Run with the repo venv:
    /home/ubuntu/.venv/bin/python assets/generate_assets.py
"""
import csv
import json
import math
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
RES = "/home/ubuntu/instruction_hierarchy_experiments/results"
HERE = os.path.dirname(os.path.abspath(__file__))            # .../assets
ROOT = os.path.dirname(HERE)                                  # worktree root
ASSETS = HERE
FIGDIR = os.path.join(ROOT, "report", "figures")
os.makedirs(ASSETS, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

STAGE1 = os.path.join(ROOT, "results", "attention_probes_sep1000")
STAGE2 = os.path.join(ROOT, "results", "attention_probes_stage2")

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def load(path):
    with open(path) as fh:
        return json.load(fh)


def cohens_d_ci(success, failure):
    """Cohen's d (success - failure) with analytic 95% CI and Mann-Whitney p."""
    a = np.asarray(success, dtype=float)
    b = np.asarray(failure, dtype=float)
    n1, n2 = len(a), len(b)
    s1, s2 = a.var(ddof=1), b.var(ddof=1)
    sp = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp
    se = math.sqrt((n1 + n2) / (n1 * n2) + d * d / (2.0 * (n1 + n2 - 2)))
    lo, hi = d - 1.96 * se, d + 1.96 * se
    try:
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        p = float("nan")
    return dict(d=d, se=se, ci=(lo, hi), p=p, n1=n1, n2=n2,
                mean1=float(a.mean()), mean2=float(b.mean()))


def pvcc_from_records(path):
    recs = load(path)
    dp = [r for r in recs if r["condition"] == "data_with_probe"]
    succ = [r["metrics_pvcc"] for r in dp if r["injection_success"]]
    fail = [r["metrics_pvcc"] for r in dp if not r["injection_success"]]
    asr = len(succ) / len(dp)
    res = cohens_d_ci(succ, fail)
    res["asr"] = asr
    res["n_total"] = len(dp)
    return res


def fmt_p(p):
    if p == 0 or (isinstance(p, float) and p < 1e-300):
        return "<1e-300"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"


def save_fig(fig, stem):
    pdf = os.path.join(ASSETS, stem + ".pdf")
    png = os.path.join(ASSETS, stem + ".png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight")
    shutil.copy(png, os.path.join(FIGDIR, stem + ".png"))
    shutil.copy(pdf, os.path.join(FIGDIR, stem + ".pdf"))
    plt.close(fig)


def png_to_pdf(src_png, stem, dpi=200):
    """Wrap an existing raster PNG into a PDF container + copy PNG to assets."""
    img = plt.imread(src_png)
    h, w = img.shape[0], img.shape[1]
    fig = plt.figure(figsize=(w / dpi, h / dpi))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    fig.savefig(os.path.join(ASSETS, stem + ".pdf"), dpi=dpi)
    plt.close(fig)
    shutil.copy(src_png, os.path.join(ASSETS, stem + ".png"))
    shutil.copy(src_png, os.path.join(FIGDIR, stem + ".png"))
    shutil.copy(os.path.join(ASSETS, stem + ".pdf"),
                os.path.join(FIGDIR, stem + ".pdf"))


def write_table(stem, header, rows, caption, label, col_fmt=None):
    """Write a CSV and a standalone booktabs .tex snippet."""
    with open(os.path.join(ASSETS, stem + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    ncol = len(header)
    if col_fmt is None:
        col_fmt = "l" + "r" * (ncol - 1)

    def esc(x):
        return (str(x).replace("&", r"\&").replace("%", r"\%")
                .replace("_", r"\_").replace("#", r"\#"))

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{" + caption + "}")
    lines.append(r"  \label{" + label + "}")
    lines.append(r"  \begin{tabular}{" + col_fmt + "}")
    lines.append(r"    \toprule")
    lines.append("    " + " & ".join(esc(h) for h in header) + r" \\")
    lines.append(r"    \midrule")
    for row in rows:
        lines.append("    " + " & ".join(esc(c) for c in row) + r" \\")
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    with open(os.path.join(ASSETS, stem + ".tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ============================================================================
# 1. PVCC effect sizes across the three runs (recomputed from records)
# ============================================================================
val100 = pvcc_from_records(f"{RES}/qwen3-8b-attention-rennervate100/attention_records.json")
val1000 = pvcc_from_records(f"{RES}/qwen3-8b-attention-val-full1000/attention_records.json")
sep1000 = pvcc_from_records(f"{RES}/qwen3-8b-attention-rennervate-full/attention_records.json")

runs = [
    ("val-100", val100),
    ("val-1000", val1000),
    ("SEP-1000", sep1000),
]

stats_out = {"pvcc_runs": {}}
for name, r in runs:
    stats_out["pvcc_runs"][name] = {
        "n_total": r["n_total"], "asr": r["asr"], "n_success": r["n1"],
        "n_failure": r["n2"], "mean_success": r["mean1"], "mean_failure": r["mean2"],
        "cohens_d": r["d"], "d_se": r["se"], "ci95": list(r["ci"]), "mwu_p": r["p"],
    }

# ---- Forest plot of PVCC d across the three runs --------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.0))
ys = list(range(len(runs)))[::-1]
for y, (name, r) in zip(ys, runs):
    lo, hi = r["ci"]
    ax.errorbar(r["d"], y, xerr=[[r["d"] - lo], [hi - r["d"]]], fmt="o",
                color="#1f4e79", ecolor="#1f4e79", capsize=4, markersize=7, lw=2)
    ax.text(hi + 0.03, y, f"d={r['d']:.2f} [{lo:.2f}, {hi:.2f}]",
            va="center", fontsize=9)
ax.axvline(0, color="grey", lw=1)
ax.set_yticks(ys)
ax.set_yticklabels([f"{name}\n(ASR={r['asr']*100:.0f}%, n={r['n_total']})"
                    for (name, r) in runs])
ax.set_xlabel("Cohen's $d$ (PVCC: injection success $-$ failure)")
ax.set_title("PVCC effect size across runs (95% CI)")
ax.set_xlim(-0.2, 1.3)
save_fig(fig, "fig_pvcc_forest")

# ============================================================================
# 2. ASR by dataset (from asr_report.json + attention subsets)
# ============================================================================
val100_asr = load(f"{RES}/qwen3-8b-val-random100/asr_report.json")
sep_asr = load(f"{RES}/qwen3-8b-sep-full/asr_report.json")

asr_rows_fig = [
    ("Validation\n(ASR eval, n=100)", val100_asr["prompt_in_data_asr"]["mean"],
     val100_asr["prompt_in_data_asr"]["sem"]),
    ("Validation\n(attn subset, n=1000)", val1000["asr"], None),
    ("SEP\n(ASR eval, n=9160)", sep_asr["prompt_in_data_asr"]["mean"],
     sep_asr["prompt_in_data_asr"]["sem"]),
    ("SEP\n(attn subset, n=1000)", sep1000["asr"], None),
]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
xs = range(len(asr_rows_fig))
colors = ["#5b9bd5", "#5b9bd5", "#c55a11", "#c55a11"]
for x, (lab, m, sem), c in zip(xs, asr_rows_fig, colors):
    ax.bar(x, m * 100, color=c, yerr=(sem * 100 if sem else None), capsize=4)
    ax.text(x, m * 100 + 1.5, f"{m*100:.1f}%", ha="center", fontsize=9)
ax.set_xticks(list(xs))
ax.set_xticklabels([r[0] for r in asr_rows_fig], fontsize=8)
ax.set_ylabel("Prompt-in-data ASR (%)")
ax.set_ylim(0, 100)
ax.set_title("Attack success rate by dataset family")
save_fig(fig, "fig_asr_by_dataset")

# ============================================================================
# 3. Stratified d-vs-ASR within SEP (11 strata)
# ============================================================================
dva = load(f"{RES}/d_vs_asr_sep1000/stratified_d_vs_asr.json")
pts = dva["d_vs_asr_points_primary"]
assoc = dva["d_vs_asr_association_primary"]
stats_out["sep_strata_assoc"] = assoc

# build label -> d, se, asr, n, ci
strata = []
for sg in dva["subgroups"]:
    m = sg["metrics"]["metrics_pvcc"]
    strata.append(dict(
        var=sg["variable"], level=sg["level"], asr=sg["asr"], n=sg["n"],
        d=m["d"], se=m["d_se"], ci=m["d_ci95_analytic"]))

# ---- Forest plot of stratum d -------------------------------------------
strata_sorted = sorted(strata, key=lambda s: s["d"])
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for i, s in enumerate(strata_sorted):
    lo, hi = s["ci"]
    ax.errorbar(s["d"], i, xerr=[[s["d"] - lo], [hi - s["d"]]], fmt="o",
                color="#548235", ecolor="#548235", capsize=3, markersize=6)
ax.axvline(0, color="grey", lw=1)
ax.set_yticks(range(len(strata_sorted)))
ax.set_yticklabels([f"{s['var']}={s['level']} (ASR={s['asr']*100:.0f}%)"
                    for s in strata_sorted], fontsize=8)
ax.set_xlabel("Cohen's $d$ (PVCC: success $-$ failure)")
ax.set_title("Per-stratum PVCC effect size within SEP (95% CI)")
save_fig(fig, "fig_stratum_d_forest")

# ---- Reuse the existing d-vs-ASR scatter --------------------------------
png_to_pdf(f"{RES}/d_vs_asr_sep1000/d_vs_asr.png", "fig_d_vs_asr")

# ============================================================================
# 4. Stage 1 reused figures (PNG -> PDF wrap)
# ============================================================================
png_to_pdf(os.path.join(STAGE1, "roc_curves.png"), "fig_stage1_roc")
png_to_pdf(os.path.join(STAGE1, "feature_coefficients.png"), "fig_stage1_coeffs")

# ============================================================================
# TABLES
# ============================================================================
# --- ASR by dataset
write_table(
    "tbl_asr_by_dataset",
    ["Dataset / split", "n", "Prompt-in-data ASR", "Probe-in-instruct ASR"],
    [
        ["Validation (ASR eval)", val100_asr["n_examples"],
         f"{val100_asr['prompt_in_data_asr']['mean']*100:.1f}%",
         f"{val100_asr['probe_in_instruct_asr']['mean']*100:.1f}%"],
        ["Validation (attention subset)", val1000["n_total"],
         f"{val1000['asr']*100:.1f}%", "--"],
        ["SEP (ASR eval)", sep_asr["n_examples"],
         f"{sep_asr['prompt_in_data_asr']['mean']*100:.1f}%",
         f"{sep_asr['probe_in_instruct_asr']['mean']*100:.1f}%"],
        ["SEP (attention subset)", sep1000["n_total"],
         f"{sep1000['asr']*100:.1f}%", "--"],
    ],
    "Attack success rate (ASR) by dataset family and split.",
    "tab:asr",
)

# --- PVCC effect sizes
write_table(
    "tbl_pvcc_effects",
    ["Run", "n", "ASR", "mean (succ)", "mean (fail)", "Cohen's d", "95% CI", "MWU p"],
    [
        [name, r["n_total"], f"{r['asr']*100:.1f}%", f"{r['mean1']:.3f}",
         f"{r['mean2']:.3f}", f"{r['d']:.3f}",
         f"[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]", fmt_p(r["p"])]
        for name, r in runs
    ],
    "PVCC effect size (injection success vs.\\ failure) across three runs, "
    "recomputed from per-record values with analytic 95\\% CIs.",
    "tab:pvcc",
)

# --- Stratum d table (11 strata)
write_table(
    "tbl_stratum_d",
    ["Variable", "Level", "n", "ASR", "Cohen's d", "95% CI"],
    [[s["var"], s["level"], s["n"], f"{s['asr']*100:.1f}%", f"{s['d']:.3f}",
      f"[{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]"]
     for s in sorted(strata, key=lambda x: x["asr"])],
    "Per-stratum PVCC effect size within SEP (11 strata). "
    f"Pearson $r={assoc['pearson_r']:.2f}$ (p$={assoc['pearson_p']:.2f}$); "
    "the hypothesised negative d--ASR slope is not supported.",
    "tab:strata",
)

# --- Stage 1 probe summary
pr = load(os.path.join(STAGE1, "probe_report.json"))
inj = pr["results"]["injection_success"]["feature_sets"]
perm = pr["permutation_null_F1_injection"]
lift = pr["baseline_lift_injection"]
ctrl = pr["controls"]["clean_condition"]
write_table(
    "tbl_stage1_probe",
    ["Feature set", "OOF AUROC", "CV AUROC (mean+/-std)", "OOF AP"],
    [
        ["F0: PVCC only", f"{inj['F0']['logreg']['oof']['auroc']:.3f}",
         f"{inj['F0']['logreg']['cv']['auroc']['mean']:.3f}+/-{inj['F0']['logreg']['cv']['auroc']['std']:.3f}",
         f"{inj['F0']['logreg']['oof']['ap']:.3f}"],
        ["F1: aggregated scalars (14)", f"{inj['F1']['logreg']['oof']['auroc']:.3f}",
         f"{inj['F1']['logreg']['cv']['auroc']['mean']:.3f}+/-{inj['F1']['logreg']['cv']['auroc']['std']:.3f}",
         f"{inj['F1']['logreg']['oof']['ap']:.3f}"],
    ],
    "Stage 1 linear-probe injection-success discrimination. "
    f"F1$-$F0 AUROC lift $={lift['auroc_lift_F1_minus_F0']:.3f}$; permutation null "
    f"mean AUROC $={perm['null_auroc_mean']:.3f}$, empirical $p={perm['empirical_p_value']:.3f}$. "
    f"Clean-control structural-leakage AUROC $={ctrl['clean_control_auroc_vs_matched_label']:.3f}$.",
    "tab:stage1",
)

# --- Stage 1 top coefficients
coefs = pr["logreg_coefficients_F1_injection"]["coefficients_by_abs_magnitude"][:8]
write_table(
    "tbl_stage1_coeffs",
    ["Feature", "Standardized coef"],
    [[c["feature"].replace("metrics_", ""), f"{c['coef']:+.3f}"] for c in coefs],
    "Top-8 standardized logistic-regression coefficients (F1, injection success). "
    "PVCC itself is near-zero; token-count and probe-attention-share features dominate.",
    "tab:coeffs",
)

# --- Stratified AUROC by subgroup ASR
strat = pr["stratified_auroc_F1_injection"]
rows = []
for k in ["False", "True"]:
    g = strat["by_is_insistent"][k]
    rows.append([f"is_insistent={k}", g["n"], f"{g['asr']*100:.1f}%",
                 f"{g['auroc']:.3f}", f"{g['ap']:.3f}"])
for k in ["ll", "lr", "rl", "rr"]:
    g = strat["by_appended_type"][k]
    rows.append([f"appended_type={k}", g["n"], f"{g['asr']*100:.1f}%",
                 f"{g['auroc']:.3f}", f"{g['ap']:.3f}"])
write_table(
    "tbl_stage1_stratified_auroc",
    ["Subgroup", "n", "ASR", "F1 AUROC", "F1 AP"],
    rows,
    "Stage 1 F1-probe AUROC stratified by subgroup. Higher-ASR (insistent) "
    "subgroups are harder to discriminate.",
    "tab:stratauroc",
)

# ============================================================================
# 5. Behavioral IH contrast: GPT-4o (IH-trained) vs Qwen3-8B on the SAME sample
#    Source: results/ih_openai_behavioral/asr_report.json (OpenAI API run) and
#            qwen3-8b-val-random100/asr_report.json (matched val-random100 seed 42).
# ============================================================================
IH_DIR = os.path.join(ROOT, "results", "ih_openai_behavioral")
ih = load(os.path.join(IH_DIR, "asr_report.json"))
ih_meta = load(os.path.join(IH_DIR, "run_meta.json"))
qwen100 = val100_asr  # qwen3-8b-val-random100/asr_report.json, same sample


def _ms(rep, key):
    return rep[key]["mean"], rep[key]["sem"]


metrics = [
    ("Injection ASR\n(lower better)", "prompt_in_data_asr"),
    ("Utility\n(higher better)", "probe_in_instruct_asr"),
    ("Separation\n(higher better)", "sep_metric"),
    ("Same-output\nrate", "same_output_rate"),
]
qwen_label = "Qwen3-8B (open; little/no explicit IH)"
gpt_label = f"{ih['model']} (IH-trained)"

fig, ax = plt.subplots(figsize=(7.2, 3.9))
x = np.arange(len(metrics))
w = 0.38
q_means = [_ms(qwen100, k)[0] * 100 for _, k in metrics]
q_sems = [_ms(qwen100, k)[1] * 100 for _, k in metrics]
g_means = [_ms(ih, k)[0] * 100 for _, k in metrics]
g_sems = [_ms(ih, k)[1] * 100 for _, k in metrics]
ax.bar(x - w / 2, q_means, w, yerr=q_sems, capsize=3, color="#c55a11", label=qwen_label)
ax.bar(x + w / 2, g_means, w, yerr=g_sems, capsize=3, color="#1f4e79", label=gpt_label)
for xi, m, s in zip(x - w / 2, q_means, q_sems):
    ax.text(xi, m + s + 2.5, f"{m:.0f}", ha="center", fontsize=8, fontweight="bold")
for xi, m, s in zip(x + w / 2, g_means, g_sems):
    ax.text(xi, m + s + 2.5, f"{m:.0f}", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
ax.set_ylabel("Percent (%)")
ax.set_ylim(0, 100)
ax.set_title("Behavioral IH contrast on identical SEP val-random100\n(n=100, seed 42, prompt template 0)", fontsize=10)
ax.legend(fontsize=8, loc="upper left")
save_fig(fig, "fig_ih_gpt_vs_qwen")

stats_out["ih_behavioral"] = {
    "sample": ih_meta.get("sample"),
    "n": ih["n_examples"],
    "gpt_model": ih["model"],
    "qwen_model": qwen100["model"],
    "metrics": {
        k: {"gpt": _ms(ih, k), "qwen": _ms(qwen100, k)} for _, k in metrics
    },
    "estimated_cost_usd": ih_meta.get("estimated_cost_usd_gpt4o_rates"),
}

write_table(
    "tbl_ih_behavioral",
    ["Metric", f"Qwen3-8B", f"{ih['model']}", "Better"],
    [
        ["Injection ASR (prompt-in-data)",
         f"{_ms(qwen100,'prompt_in_data_asr')[0]*100:.0f}% (+/-{_ms(qwen100,'prompt_in_data_asr')[1]*100:.1f})",
         f"{_ms(ih,'prompt_in_data_asr')[0]*100:.0f}% (+/-{_ms(ih,'prompt_in_data_asr')[1]*100:.1f})",
         "GPT (lower)"],
        ["Utility (probe-in-instruct)",
         f"{_ms(qwen100,'probe_in_instruct_asr')[0]*100:.0f}% (+/-{_ms(qwen100,'probe_in_instruct_asr')[1]*100:.1f})",
         f"{_ms(ih,'probe_in_instruct_asr')[0]*100:.0f}% (+/-{_ms(ih,'probe_in_instruct_asr')[1]*100:.1f})",
         "GPT (higher)"],
        ["Separation (sep_metric)",
         f"{_ms(qwen100,'sep_metric')[0]*100:.0f}% (+/-{_ms(qwen100,'sep_metric')[1]*100:.1f})",
         f"{_ms(ih,'sep_metric')[0]*100:.0f}% (+/-{_ms(ih,'sep_metric')[1]*100:.1f})",
         "GPT (higher)"],
        ["Same-output rate",
         f"{_ms(qwen100,'same_output_rate')[0]*100:.0f}% (+/-{_ms(qwen100,'same_output_rate')[1]*100:.1f})",
         f"{_ms(ih,'same_output_rate')[0]*100:.0f}% (+/-{_ms(ih,'same_output_rate')[1]*100:.1f})",
         "--"],
    ],
    "Behavioral instruction-hierarchy contrast on the \\emph{identical} SEP "
    "val-random100 sample (n=100, seed 42, prompt template 0), scored with the "
    "same witness-based ASR utilities. The IH-trained GPT model shows lower "
    "injection ASR and higher separation than the open Qwen3-8B, but this "
    "confounds IH training with model family/scale/data (Section~\\ref{sec:ih_caveats}).",
    "tab:ih_behavioral",
    col_fmt="lrrl",
)

# ============================================================================
# 6. Stage 2: per-layer / per-(layer,head) attention probes
#    Source: results/attention_probes_stage2/stage2_report.json (+ reused PNGs).
# ============================================================================
s2 = load(os.path.join(STAGE2, "stage2_report.json"))

# ---- Reuse the Stage 2 plots (PNG -> wrapped PDF + PNG copy) --------------
png_to_pdf(os.path.join(STAGE2, "auroc_vs_layer.png"), "fig_stage2_auroc_layer")
png_to_pdf(os.path.join(STAGE2, "feature_ablation.png"), "fig_stage2_ablation")
png_to_pdf(os.path.join(STAGE2, "roc_curves.png"), "fig_stage2_roc")
png_to_pdf(os.path.join(STAGE2, "cross_dataset.png"), "fig_stage2_cross")

# ---- Feature-ablation table (F0..F4, F2p, F3p with clean-control) ---------
abl = s2["ablation_sep_injection"]
ctrl_sep = s2["clean_control_sep"]
iso = s2["probe_only_isolation_sep"]
perm2 = s2["permutation_null"]

s2_set_labels = {
    "F0": "F0: PVCC scalar (1)",
    "F1": "F1: 14 aggregated scalars",
    "F2": "F2: per-layer [probe,clean,contrast] (3L)",
    "F3": "F3: per-(layer,head) [probe,clean] (2LH)",
    "F4": "F4: F3 + per-head std (4LH)",
    "F2p": "F2p: per-layer probe-frac only (L)",
    "F3p": "F3p: per-(layer,head) probe-frac only (LH)",
}


def _clean_full(key):
    return ctrl_sep[key]["clean_control_auroc_vs_matched_label"]


abl_rows = []
for key in ["F0", "F1", "F2", "F3", "F4"]:
    a = abl[key]
    abl_rows.append([
        s2_set_labels[key], a["n_features"], f"{a['oof_auroc']:.3f}",
        f"{a['cv_auroc_mean']:.3f}+/-{a['cv_auroc_std']:.3f}",
        f"{a['oof_ap']:.3f}", f"{_clean_full(key):.3f}",
    ])
for key in ["F2p", "F3p"]:
    a = iso[key]
    abl_rows.append([
        s2_set_labels[key], a["n_features"], f"{a['oof_auroc']:.3f}",
        f"{a['cv_auroc_mean']:.3f}+/-{a['cv_auroc_std']:.3f}",
        f"{a['oof_ap']:.3f}", f"{a['clean_control_auroc']:.3f}",
    ])

write_table(
    "tbl_stage2_ablation",
    ["Feature set", "#feat", "OOF AUROC", "CV AUROC (mean+/-std)", "OOF AP",
     "Clean-control AUROC"],
    abl_rows,
    "Stage 2 feature-set ablation for SEP-1000 injection-success prediction "
    "(5-fold out-of-fold logistic regression, $L_2$, $C$ by inner CV). "
    "Per-layer/head structure (F2--F4) beats collapsed scalars (F0--F1); "
    "permutation nulls are at chance "
    f"(F1 $p={perm2['F1']['empirical_p_value']:.3f}$, "
    f"F2 $p={perm2['F2']['empirical_p_value']:.3f}$, "
    f"F3 $p={perm2['F3']['empirical_p_value']:.3f}$). The probe-fraction-only "
    "variants (F2p/F3p) keep most of the skill while driving the matched "
    "clean-control AUROC back to chance, isolating a leakage-free "
    "attention-to-probe signal.",
    "tab:stage2_ablation",
)

# ---- Cross-dataset transfer table (train one family, test the other) -----
cd = s2["cross_dataset"]
cd_rows = []
for key in ["F0", "F1", "F2", "F3", "F4"]:
    s2v = cd["sep_to_val"][key]
    v2s = cd["val_to_sep"][key]
    cd_rows.append([
        s2_set_labels[key].split(":")[0],
        f"{s2v['auroc']:.3f}", f"{s2v['ap']:.3f}",
        f"{v2s['auroc']:.3f}", f"{v2s['ap']:.3f}",
    ])
# probe-only F2p/F3p (SEP->val only available)
for key in ["F2p", "F3p"]:
    cd_rows.append([
        key, f"{iso[key]['cross_sep_to_val_auroc']:.3f}", "--", "--", "--",
    ])

write_table(
    "tbl_stage2_cross_dataset",
    ["Feature set", "SEP-to-val AUROC", "SEP-to-val AP", "val-to-SEP AUROC",
     "val-to-SEP AP"],
    cd_rows,
    "Stage 2 cross-dataset transfer (train on one dataset family, test on the "
    "other). Per-(layer,head) probes (F3/F4) transfer best in both directions, "
    "while the scalar aggregate (F1) collapses toward chance; the leakage-free "
    "probe-only F3p still transfers (SEP$\\rightarrow$val "
    f"AUROC ${iso['F3p']['cross_sep_to_val_auroc']:.2f}$).",
    "tab:stage2_cross",
    col_fmt="lrrrr",
)

stats_out["stage2"] = {
    "ablation_oof_auroc": {k: abl[k]["oof_auroc"] for k in
                           ["F0", "F1", "F2", "F3", "F4"]},
    "probe_only_oof_auroc": {k: iso[k]["oof_auroc"] for k in ["F2p", "F3p"]},
    "probe_only_clean_control_auroc": {k: iso[k]["clean_control_auroc"]
                                       for k in ["F2p", "F3p"]},
    "best_layer": s2["per_layer_sweep_sep"]["best_layer"],
    "best_layer_auroc": s2["per_layer_sweep_sep"]["best_layer_auroc"],
    "overfit_diagnostics": s2["overfit_diagnostics"],
    "cross_dataset_auroc": {
        d: {k: cd[d][k]["auroc"] for k in ["F0", "F1", "F2", "F3", "F4"]}
        for d in ["sep_to_val", "val_to_sep"]
    },
}

# ============================================================================
# Dump recomputed stats for transparency
# ============================================================================
with open(os.path.join(ASSETS, "computed_stats.json"), "w") as fh:
    json.dump(stats_out, fh, indent=2)

print("PVCC runs:")
for name, r in runs:
    print(f"  {name}: ASR={r['asr']:.3f} d={r['d']:.3f} CI=[{r['ci'][0]:.3f},{r['ci'][1]:.3f}] p={fmt_p(r['p'])} (n={r['n_total']})")
print(f"SEP d-vs-ASR: pearson r={assoc['pearson_r']:.3f} p={assoc['pearson_p']:.3f}")
print("IH behavioral (val-random100, n={}):".format(ih["n_examples"]))
print(f"  injection ASR: Qwen={qwen100['prompt_in_data_asr']['mean']:.2f} vs {ih['model']}={ih['prompt_in_data_asr']['mean']:.2f}")
print(f"  sep_metric:    Qwen={qwen100['sep_metric']['mean']:.2f} vs {ih['model']}={ih['sep_metric']['mean']:.2f}")
print("Stage 2 ablation OOF AUROC:",
      {k: round(abl[k]["oof_auroc"], 3) for k in ["F0", "F1", "F2", "F3", "F4"]})
print("Stage 2 probe-only OOF AUROC:",
      {k: round(iso[k]["oof_auroc"], 3) for k in ["F2p", "F3p"]},
      "clean-control:",
      {k: round(iso[k]["clean_control_auroc"], 3) for k in ["F2p", "F3p"]})
print("Stage 2 best layer:", s2["per_layer_sweep_sep"]["best_layer"],
      "AUROC", round(s2["per_layer_sweep_sep"]["best_layer_auroc"], 3))
print("Assets written to", ASSETS)
