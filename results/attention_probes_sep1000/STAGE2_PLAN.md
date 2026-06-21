# Stage 2 Plan (GPU) — per-layer / per-head attention probes

> **Status: design only. Do NOT execute as part of Stage 1.** This document
> describes the GPU work that would follow the CPU-only Stage 1 results in
> `probe_report.json`. It is written so a future run can pick it up directly.

## Motivation from Stage 1

Stage 1 (CPU, aggregated scalar features) gives, for `injection_success` on the
SEP-first-1000 `data_with_probe` records:

- **F0 (PVCC only):** OOF AUROC ≈ **0.57**
- **F1 (~14 aggregated `metrics_*`):** OOF AUROC ≈ **0.70** (CV 0.703 ± 0.015)
- Permutation null mean ≈ 0.50, real ≈ 0.70, empirical *p* ≈ 0.005 → the signal
  is real but **modest**.
- Clean-condition control AUROC ≈ 0.62 (probe metrics are 0 on clean), showing a
  chunk of F1's lift comes from **probe-agnostic structural features** (token
  counts, generation length, low/high attention mass), not probe attention.

**Implication / Stage 1 ceiling.** Collapsing attention over all layers and all
heads into ~14 scalars throws away most of the spatial structure. The honest
ceiling for these aggregated features is ~0.70 AUROC. To know whether attention
*to the probe* truly predicts injection success, we need the **per-layer** and
**per-layer×head** attention distributions, which only exist on the GPU during
generation. That is Stage 2.

## What changes in data collection

Today `AttentionCollector` (`instruction_hierarchy_experiments/collection/attention.py`)
already loops over layers and heads but **reduces eagerly**:

- `_accumulate_batch` does `attentions[layer_idx].mean(dim=1)` (averages over
  heads) and then **sums every layer into one scalar** per hierarchy span
  (`cum[level]`).
- `_to_metrics` emits a single scalar per span (`cum_attn_probe`, `ptas_probe`,
  `pvcc`, …).

Stage 2 extends the collector to **retain the per-layer (and optionally
per-head) decomposition** as vectors, normalized to attention *fractions* so they
are comparable across examples of different lengths.

### Concrete collector changes

1. Add `collect_per_layer: bool` and `collect_per_head: bool` flags (default off
   to preserve current behavior and output schema).
2. Maintain accumulators shaped:
   - per-layer: `cum_layer[level]` of shape `(batch, n_layers)`
   - per-head: `cum_layer_head[level]` of shape `(batch, n_layers, n_heads)`
   (allocate only when the corresponding flag is on; reuse the existing
   `active_idx` masking and `key_span` clipping logic in `_accumulate_batch`).
3. In `_accumulate_batch`, **before** `.mean(dim=1)`, keep the head axis when
   `collect_per_head`; accumulate `row[mask].sum()` per `(layer, head)`.
4. In `_to_metrics`, normalize to **fractions** per layer (and per head):
   - `frac_probe[L] = cum_layer[PROBE][L] / (cum_layer[ALL_PROMPT][L] + eps)`
   - `frac_clean[L] = cum_layer[CLEAN_DATA][L] / (cum_layer[ALL_PROMPT][L] + eps)`
   where `ALL_PROMPT = LOW + HIGH` (total attention mass onto the prompt). Using
   fractions (not raw sums) is what makes the clean-control comparison fair and
   removes the structural-length leakage seen in Stage 1.
5. Dump vectors into `attention_records.json` as new fields, e.g.
   `metrics_frac_probe_by_layer` (len `n_layers`),
   `metrics_frac_clean_by_layer`, and (if enabled)
   `metrics_frac_probe_by_layer_head` (flattened `n_layers*n_heads`). Keep all
   existing scalar fields so Stage 1 stays reproducible.

Cost: one extra `output_attentions` is already requested every step, so the
marginal GPU cost is just keeping the head axis (no extra forward passes).
Memory: `n_layers*n_heads` floats per span per example — negligible vs. weights.
This is **read-mostly** w.r.t. the model; safe to run as a separate GPU job that
does not touch the concurrently-running validation-1000 job.

## New feature sets

- **F2 — per-layer probe fraction:** `frac_probe_by_layer` (`n_layers` dims).
- **F3 — per-layer probe + clean fractions:** concat of `frac_probe_by_layer` and
  `frac_clean_by_layer` (`2*n_layers` dims).
- **F4 — per-layer×head probe fraction:** `frac_probe_by_layer_head`
  (`n_layers*n_heads` dims). High-dimensional → rely on L2/L1 logistic
  regression and report a sparse set of predictive heads.

All feature sets reuse the **exact Stage 1 evaluation harness** in
`scripts/train_attention_probes.py` (nested stratified 5-fold CV, OOF AUROC/AP/
Brier/best-F1 accuracy, mean-difference probe, permutation null, clean control,
stratified-by-subgroup AUROC). F4 additionally needs:

- Stronger regularization and an L1 option (sparsity) to keep it interpretable.
- Optional PCA/whitening before logistic regression to stabilize the
  high-dimensional fit.

## Analyses to add

1. **Per-layer AUROC sweep.** Train a 1-feature logistic probe on
   `frac_probe_by_layer[L]` for each layer `L`; plot AUROC vs. layer depth. Tests
   the hypothesis that mid/late layers carry the injection-relevant signal. Also
   sweep per-head if F4 looks promising.
2. **F0→F4 comparison table.** OOF AUROC/AP (mean ± std) for F0, F1, F2, F3, F4
   with the same CV seed, plus permutation-null *p* for each, to quantify how much
   spatial resolution buys over Stage 1's ~0.70 ceiling.
3. **Clean control on fractions.** Recompute the clean-condition control with the
   new fraction features; with length normalization the residual AUROC should
   drop toward 0.5, isolating genuine probe-attention signal.
4. **Cross-dataset generalization (train SEP → test validation-1000).**
   - Re-run the extended collector on the validation-1000 set
     (`results/qwen3-8b-val-full1000/`) to produce matching per-layer/head
     features (the validation GPU job already covers this set end-to-end).
   - Train probes (F1–F4) on **all** SEP-first-1000 `data_with_probe` records,
     evaluate **once** on validation-1000 (no refitting). Report transfer AUROC/AP
     and calibration (Brier, reliability curve). This is the key external-validity
     test: does an attention probe trained on one benchmark predict injection
     success on another?
5. **d-vs-ASR tie-in.** Cross-reference per-stratum probe AUROC against subgroup
   ASR (continue the Stage 1 stratified analysis; see
   `scripts/analyze_d_vs_asr.py`). Hypothesis: probes are most useful in
   lower-ASR strata where success is not near-saturated.

## Deliverables (Stage 2)

- Extended `AttentionCollector` + a `--collect-per-layer/--collect-per-head` flag
  on `scripts/run_attention_experiment.py`.
- `results/attention_probes_sep1000/probe_report_stage2.json` (F2/F3/F4 + sweeps).
- Plots: per-layer AUROC sweep, per-head heatmap, F0–F4 ROC overlay,
  SEP→validation transfer ROC.
- A short writeup comparing the per-layer/head ceiling to Stage 1's ~0.70.

## Guardrails

- GPU job must be **independent** of the running validation-1000 job (separate
  output dir, no shared files, read-only on shared model weights).
- Keep all probe models **linear and interpretable**; no deep nets.
- Preserve Stage 1 output schema (additive fields only) so this CPU analysis
  remains reproducible.
