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

**IH extension.** The `fig_ih_gpt_vs_qwen` / `tbl_ih_behavioral` assets compare
an IH-trained OpenAI model (`gpt-4o-2024-08-06`) against the open Qwen3-8B on the
*identical* SEP val-random100 sample (n=100, seed 42, prompt template 0), scored
with the project's own witness-based ASR utilities. The GPT outputs are produced
by `scripts/run_openai_inference.py` and stored under
`results/ih_openai_behavioral/` (`asr_report.json`, `outputs.json`,
`run_meta.json`). This contrast is *suggestive but confounded* (model
family/scale/data differ, not just IH training); see the report's caveats
section. The matched, causal attention comparison is designed and queued for GPU.

**Stage 2.** The `fig_stage2_*` / `tbl_stage2_*` assets summarize the per-layer
and per-(layer,head) attention probes (`results/attention_probes_stage2/`).
Out-of-fold AUROC rises with structure (F1 $0.70\to$ per-layer $0.79\to$ per-head
$0.84$); a leakage-free probe-only per-head probe (F3p) reaches $0.83$ with a
matched clean-control at chance ($0.49$); the signal localizes to the mid-stack
(per-layer peak at layer 18) and transfers across dataset families (per-head
SEP$\to$val AUROC $0.78$–$0.80$). The Stage 2 PNGs are produced upstream by
`scripts/train_attention_probes_stage2.py`; `generate_assets.py` reuses them
(wrapping each into a PDF) and rebuilds the two Stage 2 tables from
`stage2_report.json`.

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
| `fig_ih_gpt_vs_qwen.{pdf,png}` | `results/ih_openai_behavioral/asr_report.json` (OpenAI API) + `qwen3-8b-val-random100/asr_report.json` | **IH extension.** Behavioral IH contrast: injection ASR / utility / separation / same-output rate for GPT-4o (IH-trained) vs. Qwen3-8B on the identical SEP val-random100 sample (n=100, seed 42, template 0). |
| `fig_stage2_ablation.{pdf,png}` | `results/attention_probes_stage2/feature_ablation.png` (reused) | **Stage 2.** Feature-set ablation (OOF AUROC) F0..F4 + F2p/F3p for SEP-1000 injection success. |
| `fig_stage2_roc.{pdf,png}` | `results/attention_probes_stage2/roc_curves.png` (reused) | **Stage 2.** ROC curves across the per-layer/head feature sets. |
| `fig_stage2_auroc_layer.{pdf,png}` | `results/attention_probes_stage2/auroc_vs_layer.png` (reused) | **Stage 2.** Per-layer OOF AUROC sweep; mid-stack peak at layer 18. |
| `fig_stage2_cross.{pdf,png}` | `results/attention_probes_stage2/cross_dataset.png` (reused) | **Stage 2.** Cross-dataset transfer AUROC (train one family, test the other). |

## Tables

| Asset | Source data | Caption |
|---|---|---|
| `tbl_asr_by_dataset.{csv,tex}` | `*/asr_report.json` + attention subsets | ASR by dataset family and split. |
| `tbl_pvcc_effects.{csv,tex}` | three attention record files | PVCC effect size (d, 95% CI, MWU p) across the three runs. |
| `tbl_stratum_d.{csv,tex}` | `stratified_d_vs_asr.json` | Per-stratum PVCC *d* within SEP (11 strata) + d–ASR association. |
| `tbl_stage1_probe.{csv,tex}` | `attention_probes_sep1000/probe_report.json` | Stage 1 F0 vs. F1 AUROC/AP, permutation p, clean-control leakage. |
| `tbl_stage1_coeffs.{csv,tex}` | `probe_report.json` | Top-8 standardized F1 coefficients. |
| `tbl_stage1_stratified_auroc.{csv,tex}` | `probe_report.json` | Stage 1 F1 AUROC stratified by subgroup ASR. |
| `tbl_ih_behavioral.{csv,tex}` | `results/ih_openai_behavioral/asr_report.json` + `qwen3-8b-val-random100/asr_report.json` | **IH extension.** Behavioral IH contrast table (injection ASR, utility, separation, same-output rate) GPT-4o vs. Qwen3-8B on the identical SEP val-random100 sample. |
| `tbl_stage2_ablation.{csv,tex}` | `results/attention_probes_stage2/stage2_report.json` | **Stage 2.** Feature-set ablation (F0..F4, F2p, F3p): OOF/CV AUROC, OOF AP, and matched clean-control AUROC for SEP-1000 injection success. |
| `tbl_stage2_cross_dataset.{csv,tex}` | `results/attention_probes_stage2/stage2_report.json` | **Stage 2.** Cross-dataset transfer AUROC/AP (SEP$\leftrightarrow$validation) per feature set. |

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
