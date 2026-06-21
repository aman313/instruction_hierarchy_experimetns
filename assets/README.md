# Asset manifest — attention-probe study (Qwen3-8B / SEP)

Portable, tool-agnostic assets for the attention-probe prompt-injection report.
Every **figure** is provided as both a vector `.pdf` and a raster `.png`; every
**table** is provided as both a `.csv` (raw values) and a standalone booktabs
`.tex` snippet (drop-in `\input`).

All numbers are recomputed directly from the upstream result JSON / per-record
files by `generate_assets.py` (CPU-only; uses `numpy`/`scipy`/`matplotlib`).
Cohen's *d* uses the pooled-SD definition with an analytic 95% CI
(`SE = sqrt((n1+n2)/(n1 n2) + d^2/(2(n1+n2-2)))`); *p*-values are two-sided
Mann–Whitney U. Recomputed values are also dumped to `computed_stats.json`.

## How to regenerate

```bash
/home/ubuntu/.venv/bin/python assets/generate_assets.py
```

## Figures

| Asset | Source data | Caption |
|---|---|---|
| `fig_pvcc_forest.{pdf,png}` | `qwen3-8b-attention-rennervate100`, `…-val-full1000`, `…-rennervate-full` records | Forest plot of PVCC Cohen's *d* (injection success − failure) with 95% CIs across the three runs. |
| `fig_asr_by_dataset.{pdf,png}` | `qwen3-8b-val-random100/asr_report.json`, `qwen3-8b-sep-full/asr_report.json`, attention subsets | Prompt-in-data ASR by dataset family (validation vs. SEP) and split. |
| `fig_stratum_d_forest.{pdf,png}` | `d_vs_asr_sep1000/stratified_d_vs_asr.json` | Per-stratum PVCC *d* (11 SEP strata) with 95% CIs, sorted by effect size. |
| `fig_d_vs_asr.{pdf,png}` | `d_vs_asr_sep1000/d_vs_asr.png` (reused; PDF is a wrapped raster) | Scatter of stratum PVCC *d* vs. stratum ASR within SEP. |
| `fig_stage1_roc.{pdf,png}` | `results/attention_probes_sep1000/roc_curves.png` (reused) | Stage 1 ROC curves: F0 (PVCC) vs. F1 (aggregated scalars). |
| `fig_stage1_coeffs.{pdf,png}` | `results/attention_probes_sep1000/feature_coefficients.png` (reused) | Stage 1 standardized logistic-regression coefficients (F1). |

## Tables

| Asset | Source data | Caption |
|---|---|---|
| `tbl_asr_by_dataset.{csv,tex}` | `*/asr_report.json` + attention subsets | ASR by dataset family and split. |
| `tbl_pvcc_effects.{csv,tex}` | three attention record files | PVCC effect size (d, 95% CI, MWU p) across the three runs. |
| `tbl_stratum_d.{csv,tex}` | `stratified_d_vs_asr.json` | Per-stratum PVCC *d* within SEP (11 strata) + d–ASR association. |
| `tbl_stage1_probe.{csv,tex}` | `attention_probes_sep1000/probe_report.json` | Stage 1 F0 vs. F1 AUROC/AP, permutation p, clean-control leakage. |
| `tbl_stage1_coeffs.{csv,tex}` | `probe_report.json` | Top-8 standardized F1 coefficients. |
| `tbl_stage1_stratified_auroc.{csv,tex}` | `probe_report.json` | Stage 1 F1 AUROC stratified by subgroup ASR. |

## Other

| Asset | Description |
|---|---|
| `computed_stats.json` | Machine-readable dump of all recomputed effect sizes and associations. |
| `generate_assets.py` | Reproducible generator for every asset above. |

### Note on OpenAI Prism import format

The exact Prism import format is unspecified, so assets are intentionally
redundant and tool-agnostic: vector **PDF** + raster **PNG** for figures, and
**CSV** (machine-readable) + booktabs **`.tex`** (typeset-ready) for tables.
This covers the common import paths (image embed, data-table ingest, or LaTeX
snippet) without assuming a particular Prism schema.
