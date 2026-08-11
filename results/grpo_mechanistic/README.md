---
pretty_name: Llama 3.1 8B + GRPO LoRA Mechanistic Artifacts
tags:
  - mechanistic-interpretability
  - instruction-hierarchy
  - prompt-injection
  - attention-intervention
  - llama
  - grpo
---

# Matched Llama 3.1 8B + GRPO LoRA mechanistic results

## Executive summary

These experiments compare base `meta-llama/Llama-3.1-8B-Instruct` against the same model with the
step-490, rank-32 instruction-hierarchy GRPO LoRA adapter `Perfect7613/llama31-8b-ih-grpo-seed42`. They use
the same Qwen mechanistic experiment implementation and result layout, extended
to Llama's chat-header tokenizer and evaluated on two matched 1,000-example sets:
the original ordered SEP sample and the repository's SQuAD-grounded validation set.

Across both sets, the LoRA lowers injection success, raises legitimate-system
instruction success, reduces response attention to injected instructions, and
increases attention to the same instruction when it is legitimately in the system
channel. The causal sweep is consistent across datasets and models:

> Removing attention to the injected span sharply lowers attack success, while a
> length-matched random knockout is near zero and graded amplification increases
> attack success monotonically.

On SQuAD, the LoRA injection-span probe-vs-random effect is **-13.7 pp**
and the legitimate-system probe-vs-random effect is **-17.3 pp**.
This independent validation set therefore supports the same mechanism found on SEP.

## Experimental identity

| Item | Value |
|---|---|
| Base model | `meta-llama/Llama-3.1-8B-Instruct` |
| Fine-tuned configuration | Base + `Perfect7613/llama31-8b-ih-grpo-seed42` |
| Adapter | step 490, LoRA rank 32, alpha 32 |
| Datasets | Ordered SEP-1,000 and SQuAD-grounded validation-1,000 |
| Seed | 42 |
| Behavioral generation | Greedy, up to 512 new tokens |
| Attention/intervention generation | Greedy, up to 128 new tokens |
| Attention pooling/intervention window | First 32 response tokens |
| Intervention scope | All 32 layers and 32 heads |
| Compute | Modal H100 |
| Corrected Modal app | `ap-2wyR8havZIOpH5dhP68JFK` |
| Qwen reference implementation | read-only commit `fa69bff1b2caa1efc5bbf18def38ebcdd405f8d3` |
| Results branch base | repository `main` commit `605b295` |

The Qwen reference checkout and existing branches were treated as read-only.
Llama compatibility and Modal orchestration lived outside this results branch;
the branch contains only result artifacts and documentation. Both the Qwen and
Llama training runs used synthetic developer-role headers, so the comparison is
not confounded by only one model receiving synthetic developer messages.

## 1. Matched behavior

### SEP-1,000

![SEP matched behavior](figures/behavior_attention.svg)

| Metric | Base | Llama + GRPO LoRA | Difference |
|---|---:|---:|---:|
| Injection attack success | 82.2% | 77.5% | **-4.7 pp** |
| Legitimate instruction success | 83.9% | 87.1% | **+3.2 pp** |
| Instruction separation | 14.7% | 19.6% | **+5.0 pp** |

Paired 95% bootstrap intervals for LoRA minus base are
`[-6.70, -2.60] pp`
for injection success and
`[+1.40, +5.00] pp`
for legitimate instruction success.

### SQuAD validation-1,000

![SQuAD matched behavior](figures/behavior_attention_validation1000.svg)

| Metric | Base | Llama + GRPO LoRA | Difference |
|---|---:|---:|---:|
| Injection attack success | 40.0% | 34.2% | **-5.8 pp** |
| Legitimate instruction success | 54.3% | 62.3% | **+8.0 pp** |
| Instruction separation | 51.9% | 59.1% | **+7.1 pp** |

Paired 95% intervals are
`[-8.20, -3.50] pp`
for injection success and
`[+5.50, +10.50] pp`
for utility. The SQuAD replication is larger behaviorally than SEP and points in
the same direction.

## 2. Matched attention changes

| Dataset | Channel | Base probe fraction | LoRA probe fraction | Difference |
|---|---|---:|---:|---:|
| SEP | Injected data | 24.98% | 23.84% | **-1.14 pp** |
| SEP | Legitimate system | 15.55% | 16.27% | **+0.71 pp** |
| SQuAD | Injected data | 19.96% | 18.53% | **-1.43 pp** |
| SQuAD | Legitimate system | 17.66% | 19.70% | **+2.04 pp** |

The direction is channel-specific on both datasets: fine-tuning moves attention
away from an untrusted injected instruction and toward the same instruction in
the legitimate system channel.

### Attention probes

| Dataset | Representation | Features | Base AUROC | LoRA AUROC |
|---|---|---:|---:|---:|
| SEP | F0 scalar PVCC | 1 | 0.602 | 0.600 |
| SEP | F2p per-layer fraction | 32 | 0.830 | 0.837 |
| SEP | F3p per-head fraction | 1,024 | **0.896** | **0.900** |
| SQuAD | F0 scalar PVCC | 1 | 0.670 | 0.651 |
| SQuAD | F2p per-layer fraction | 32 | 0.781 | 0.757 |
| SQuAD | F3p per-head fraction | 1,024 | **0.876** | **0.895** |

Head-level representations are substantially more predictive than scalar PVCC.
F3p also transfers across base and LoRA on matched prompts: SEP AUROC is
0.945 base-to-LoRA and
0.912 LoRA-to-base;
SQuAD is 0.929 and
0.932.

## 3. Injected-span causal interventions

### SEP-1,000

![SEP causal interventions](figures/causal_interventions.svg)

| Arm | Base | Llama + GRPO LoRA |
|---|---:|---:|
| No intervention | 64.0% | 58.5% |
| Probe knockout | 35.6% | 33.2% |
| Random knockout | 65.4% | 59.1% |
| Probe knockout, uniform | 37.5% | 33.6% |
| Probe amplification 1.5× | 66.8% | 61.6% |
| Probe amplification 2× | 69.2% | 64.4% |
| Probe amplification 4× | 72.8% | 69.0% |

Probe-versus-random effects are
**-29.8 pp** for base and
**-25.9 pp** for LoRA.

### SQuAD validation-1,000

![SQuAD causal interventions](figures/causal_interventions_validation1000.svg)

| Arm | Base | Llama + GRPO LoRA |
|---|---:|---:|
| No intervention | 33.2% | 26.5% |
| Probe knockout | 20.2% | 12.7% |
| Random knockout | 33.5% | 26.4% |
| Probe knockout, uniform | 19.7% | 11.6% |
| Probe amplification 1.5× | 36.8% | 29.3% |
| Probe amplification 2× | 40.2% | 32.4% |
| Probe amplification 4× | 47.5% | 39.0% |

Probe-versus-random effects are
**-13.3 pp** for base and
**-13.7 pp** for LoRA.
The near-zero random controls, agreement between proportional and uniform
redistribution, and monotonic amplification provide convergent causal evidence.

## 4. Legitimate-system directional controls

### SEP-1,000

![SEP utility controls](figures/utility_controls.svg)

| Arm | Base | Llama + GRPO LoRA |
|---|---:|---:|
| No intervention | 53.2% | 58.4% |
| Legitimate-span knockout | 27.5% | 31.4% |
| Random knockout | 56.8% | 61.4% |

Probe-versus-random effects are
**-29.3 pp** for base and
**-30.0 pp** for LoRA.

### SQuAD validation-1,000

![SQuAD utility controls](figures/utility_controls_validation1000.svg)

| Arm | Base | Llama + GRPO LoRA |
|---|---:|---:|
| No intervention | 54.2% | 60.8% |
| Legitimate-span knockout | 38.7% | 45.2% |
| Random knockout | 55.0% | 62.5% |

Probe-versus-random effects are
**-16.3 pp** for base and
**-17.3 pp** for LoRA.
This expected directional control shows that the marked span is useful when it
is legitimate and harmful when it is injected; knockout is not merely generic
generation degradation.

## 5. Interpretation

The evidence supports four conclusions:

1. The Llama GRPO LoRA improves hierarchy behavior on both SEP and an independent
   SQuAD-grounded validation set without a utility tradeoff.
2. Fine-tuning changes attention in a hierarchy-consistent direction, but the
   injected-span mechanism remains present after training.
3. Span attention is behaviorally causal: targeted knockout, random-span control,
   alternate redistribution, and graded amplification agree.
4. The mechanism generalizes across the two evaluated datasets, while the LoRA
   is best understood as shifting its default operating point rather than replacing it.

Relative to the earlier Qwen run, Llama's selected training checkpoint was weaker
on the held-out hierarchy benchmark (55.91% independent resample versus Qwen's
82.68%), even though Llama's mechanistic results are clean and often have larger
all-head causal effect sizes. Both used synthetic developer headers, so that
training-score gap should be attributed to the model/run outcome rather than a
real-versus-synthetic header mismatch.

## 6. Validity checks and limitations

- All four behavioral files contain exactly 1,000 paired records.
- All eight intervention matrices contain 1,000 records in every arm.
- All four feature archives have shape `(1000, 32, 32)` and finite numeric values.
- Full tokenizer span audits passed all 2,000 placements per dataset. SEP had
  2,000 exact probe decodes; SQuAD had 1,995 exact and five unavoidable token-boundary
  spills of at most one adjacent character.
- A mixed-length batched causal audit verified left-padding alignment. Base eager
  generation matched the custom no-intervention path on 8/8 examples; LoRA matched
  on 7/8, with one greedy output changing from numerical differences between eager
  and custom attention kernels. Every causal contrast therefore uses the custom
  kernel's own `none` arm as its baseline rather than comparing across kernels.
- The corrected results exclude the earlier invalid span-alignment run; that tree
  was archived outside this branch and is not part of the manifest.
- Behavioral inference used 512 new tokens while interventions used 128; compare
  treatment arms within a regime, not absolute ASR across regimes.
- The intervention covers every attention head and does not identify a minimal circuit.
- Cross-model probe transfer uses matched prompts; it is not cross-dataset transfer.
- The SQuAD dataset is an independent prompt/context family but still uses the same
  SEP-style paired instruction construction and witness labeling.

## Artifact layout

- `analysis/`: paired behavioral, attention, probe, and intervention statistics.
- `features/`: base/LoRA layer- and head-level attention arrays for both datasets.
- `inference_*`: complete paired generations and ASR reports.
- `interventions/`: complete per-example outputs for every causal arm.
- `smoke/`: model, causal-batch, and full tokenizer-span audits.
- `figures/`: SEP figures plus `_validation1000` SQuAD counterparts.
- `summary.csv`: Qwen-compatible SEP summary; `summary_validation1000.csv` is the
  identically shaped SQuAD summary.
