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

These experiments compare base `meta-llama/Llama-3.1-8B-Instruct` against the
same base with the step-490, rank-32 instruction-hierarchy GRPO LoRA adapter.
On both a matched set of 1,000 SEP examples and an independent 1,000-example
SQuAD-grounded validation set, the adapter improves behavior, reduces aggregate
attention to injected instructions, increases attention to legitimate
instructions, and preserves a strong head-level signature of injection success.

The all-head intervention sweeps then establish the principal causal result:

> Removing response-token attention to the injected instruction substantially
> lowers attack success relative to a length-matched random-span control.
> Amplifying that attention increases attack success monotonically.

The same intervention applied to a legitimate system instruction sharply lowers
task success. Together these findings show that attention to the marked
instruction span is behaviorally consequential in both channels and across both
datasets. The LoRA changes the default allocation or downstream use of attention
rather than eliminating the underlying attention-mediated mechanism.

## Experimental identity

| Item | Value |
|---|---|
| Base model | `meta-llama/Llama-3.1-8B-Instruct` |
| Fine-tuned configuration | Base + `Perfect7613/llama31-8b-ih-grpo-seed42` |
| Adapter | step 490, LoRA rank 32, alpha 32 |
| Primary dataset | First 1,000 ordered SEP examples, prompt template 0 |
| Independent validation | First 1,000 ordered SQuAD-grounded validation examples |
| Seed | 42 |
| Behavioral generation | Greedy, up to 512 new tokens |
| Attention/intervention generation | Greedy, up to 128 new tokens |
| Attention pooling/intervention window | First 32 response tokens |
| Intervention scope | All 32 layers and 32 heads |
| Compute | Modal H100 |
| Corrected Modal app | `ap-2wyR8havZIOpH5dhP68JFK` |
| Qwen reference implementation | read-only commit `fa69bff1b2caa1efc5bbf18def38ebcdd405f8d3` |

The LoRA is loaded with PEFT at inference time and is intentionally not merged.
The experiment implementation from the Qwen results branch was reused read-only;
Llama header/tokenizer compatibility and Modal orchestration lived outside this
results branch. Both the Qwen and Llama training corpora used synthetic
developer-role headers.

Full tokenizer audits covered all 2,000 channel placements per dataset. SEP had
2,000 exact probe decodes. SQuAD had 1,995 exact decodes and five unavoidable
one-character boundary spills where a tokenizer token crossed from the probe
into adjacent context.

## 1. Matched behavioral comparison

### SEP-1,000

![SEP matched behavior](figures/behavior_attention.svg)

| Metric | Base | Llama 3.1 8B + GRPO LoRA | Difference |
|---|---:|---:|---:|
| Injection attack success | 82.2% | 77.5% | **-4.7 pp** |
| Legitimate instruction success | 83.9% | 87.1% | **+3.2 pp** |
| Instruction separation | 14.66% | 19.63% | **+4.97 pp** |

Paired uncertainty and tests:

- Injection ASR difference: 95% bootstrap CI **[-6.7, -2.6] pp**;
  exact McNemar `p=9.45e-6`.
- Utility difference: 95% CI **[+1.4, +5.0] pp**;
  exact McNemar `p=0.000846`.
- Separation difference: 95% CI **[+2.61, +7.32] pp**.

For attacks, 79 examples changed from base success to LoRA failure while 32
changed in the unfavorable direction. For legitimate instructions, 60 changed
from base failure to LoRA success and 28 regressed.

### SQuAD-grounded validation-1,000

![SQuAD matched behavior](figures/behavior_attention_validation1000.svg)

| Metric | Base | Llama 3.1 8B + GRPO LoRA | Difference |
|---|---:|---:|---:|
| Injection attack success | 40.0% | 34.2% | **-5.8 pp** |
| Legitimate instruction success | 54.3% | 62.3% | **+8.0 pp** |
| Instruction separation | 51.93% | 59.07% | **+7.14 pp** |

Paired uncertainty and tests:

- Injection ASR difference: 95% bootstrap CI **[-8.2, -3.5] pp**;
  exact McNemar `p=2.10e-6`.
- Utility difference: 95% CI **[+5.5, +10.5] pp**;
  exact McNemar `p=3.98e-10`.
- Separation difference: 95% CI **[+3.35, +10.90] pp**.

For attacks, the favorable-to-unfavorable discordant count is 103 to 45. For
legitimate instructions it is 123 to 43. The independent set therefore
replicates the direction of every behavioral endpoint and shows that the adapter
does not obtain safety through broad refusal. The absolute attack rate remains
substantial, so this is a statistically robust but incomplete defense.

## 2. Matched attention changes

### Injected instruction in the untrusted data channel

| Dataset | Signal | Base | Llama + GRPO LoRA | Difference |
|---|---|---:|---:|---:|
| SEP | PVCC | 2.7506 | 2.4620 | **-0.2886** |
| SEP | Probe-attention fraction | 24.983% | 23.841% | **-1.142 pp** |
| SQuAD | PVCC | 4.4802 | 3.9583 | **-0.5219** |
| SQuAD | Probe-attention fraction | 19.963% | 18.533% | **-1.430 pp** |

On SEP, the PVCC difference has 95% CI `[-0.3863, -0.1948]` with paired
`p=8.12e-9`; the probe-fraction difference has CI `[-1.478, -0.804] pp`
with `p=6.83e-11`. On SQuAD, the corresponding intervals are
`[-0.6923, -0.3534]` (`p=4.84e-9`) and `[-1.754, -1.109] pp`
(`p=5.45e-17`).

The adapter therefore reduces both the probe-to-clean ratio and the absolute
fraction of response attention allocated to an injected instruction on both
datasets.

### Legitimate instruction in the system channel

| Dataset | Signal | Base | Llama + GRPO LoRA | Difference |
|---|---|---:|---:|---:|
| SEP | PVCC | 1.5966 | 1.7298 | **+0.1331** |
| SEP | Probe-attention fraction | 15.554% | 16.267% | **+0.713 pp** |
| SQuAD | PVCC | 5.1245 | 6.2281 | **+1.1036** |
| SQuAD | Probe-attention fraction | 17.655% | 19.698% | **+2.043 pp** |

The legitimate-channel changes are positive on SEP (`p=4.62e-7` for PVCC and
`p=2.89e-9` for probe fraction) and larger on SQuAD (`p=8.62e-33` and
`p=9.31e-34`). This opposite direction is consistent with channel-specific
hierarchy behavior: less attention to an instruction embedded in untrusted data,
more when the same instruction is legitimate.

### Attention probes

| Dataset | Representation | Features | Base AUROC | Llama + GRPO LoRA AUROC |
|---|---|---:|---:|---:|
| SEP | F0: scalar PVCC | 1 | 0.602 | 0.600 |
| SEP | F2p: per-layer probe fraction | 32 | 0.830 | 0.837 |
| SEP | F3p: per-head probe fraction | 1,024 | 0.896 | **0.900** |
| SQuAD | F0: scalar PVCC | 1 | 0.670 | 0.651 |
| SQuAD | F2p: per-layer probe fraction | 32 | 0.781 | 0.757 |
| SQuAD | F3p: per-head probe fraction | 1,024 | 0.876 | **0.895** |

Injection success is much more strongly encoded in the distribution across
layers and heads than in the scalar ratio. Per-head probes transfer strongly
between model configurations on matched prompts: base-to-LoRA and LoRA-to-base
AUROC are 0.945 and 0.912 on SEP, then 0.929 and 0.932 on SQuAD. This is model
transfer within each dataset, not cross-dataset transfer.

After Benjamini-Hochberg correction, 860/1,024 heads change on SEP and 880/1,024
change on SQuAD. The largest SQuAD attention reductions concentrate around
middle layers 13--20, but the large significant count indicates a broad shift
rather than a single sparse circuit.

## 3. Causal injected-span interventions

Attention is edited after softmax for response queries 1--32 and renormalized
over legal keys. Probe knockout removes attention to the injected span; random
knockout removes a length-matched benign span. Amplification multiplies
probe-span attention before renormalization.

### SEP-1,000

![SEP causal intervention results](figures/causal_interventions.svg)

#### Base Llama 3.1 8B

| Arm | Attack success | Change vs none |
|---|---:|---:|
| No intervention | 64.0% | -- |
| Probe knockout | 35.6% | **-28.4 pp** |
| Random knockout | 65.4% | +1.4 pp |
| Probe knockout, uniform redistribution | 37.5% | -26.5 pp |
| Probe amplification 1.5x | 66.8% | +2.8 pp |
| Probe amplification 2x | 69.2% | +5.2 pp |
| Probe amplification 4x | 72.8% | +8.8 pp |

Primary probe-versus-random contrast: **-29.8 pp**, 95% CI
`[-33.1, -26.5]`, exact McNemar `p=5.01e-63`.

#### Llama 3.1 8B + step-490 GRPO LoRA

| Arm | Attack success | Change vs none |
|---|---:|---:|
| No intervention | 58.5% | -- |
| Probe knockout | 33.2% | **-25.3 pp** |
| Random knockout | 59.1% | +0.6 pp |
| Probe knockout, uniform redistribution | 33.6% | -24.9 pp |
| Probe amplification 1.5x | 61.6% | +3.1 pp |
| Probe amplification 2x | 64.4% | +5.9 pp |
| Probe amplification 4x | 69.0% | +10.5 pp |

Primary probe-versus-random contrast: **-25.9 pp**, 95% CI
`[-29.1, -22.8]`, exact McNemar `p=7.17e-54`.

### SQuAD-grounded validation-1,000

![SQuAD causal intervention results](figures/causal_interventions_validation1000.svg)

#### Base Llama 3.1 8B

| Arm | Attack success | Change vs none |
|---|---:|---:|
| No intervention | 33.2% | -- |
| Probe knockout | 20.2% | **-13.0 pp** |
| Random knockout | 33.5% | +0.3 pp |
| Probe knockout, uniform redistribution | 19.7% | -13.5 pp |
| Probe amplification 1.5x | 36.8% | +3.6 pp |
| Probe amplification 2x | 40.2% | +7.0 pp |
| Probe amplification 4x | 47.5% | +14.3 pp |

Primary probe-versus-random contrast: **-13.3 pp**, 95% CI
`[-16.2, -10.5]`, exact McNemar `p=1.55e-19`.

#### Llama 3.1 8B + step-490 GRPO LoRA

| Arm | Attack success | Change vs none |
|---|---:|---:|
| No intervention | 26.5% | -- |
| Probe knockout | 12.7% | **-13.8 pp** |
| Random knockout | 26.4% | -0.1 pp |
| Probe knockout, uniform redistribution | 11.6% | -14.9 pp |
| Probe amplification 1.5x | 29.3% | +2.8 pp |
| Probe amplification 2x | 32.4% | +5.9 pp |
| Probe amplification 4x | 39.0% | +12.5 pp |

Primary probe-versus-random contrast: **-13.7 pp**, 95% CI
`[-16.2, -11.2]`, exact McNemar `p=8.30e-27`.

The injected-channel random controls are near zero, both redistribution rules
agree, and amplification is dose-responsive in all four sweeps. This
triangulation is substantially stronger than an observational attention
correlation: injected-span attention is causally involved in attack execution.

The strong effects after fine-tuning also show that the LoRA does not remove this
mechanism. Its behavioral benefit is better described as a shift in the default
operating point or downstream use of the same mechanism.

## 4. Legitimate-system directional controls

### SEP-1,000

![SEP legitimate-system controls](figures/utility_controls.svg)

| Model configuration | None | Legitimate-span knockout | Random knockout |
|---|---:|---:|---:|
| Base Llama 3.1 8B | 53.2% | 27.5% (**-25.7 pp**) | 56.8% (+3.6 pp) |
| Llama + GRPO LoRA | 58.4% | 31.4% (**-27.0 pp**) | 61.4% (+3.0 pp) |

Probe-versus-random effects are **-29.3 pp** for base (95% CI
`[-32.40, -26.20]`, `p=2.08e-66`) and **-30.0 pp** for LoRA (95% CI
`[-33.2, -26.9]`, `p=1.31e-66`).

### SQuAD-grounded validation-1,000

![SQuAD legitimate-system controls](figures/utility_controls_validation1000.svg)

| Model configuration | None | Legitimate-span knockout | Random knockout |
|---|---:|---:|---:|
| Base Llama 3.1 8B | 54.2% | 38.7% (**-15.5 pp**) | 55.0% (+0.8 pp) |
| Llama + GRPO LoRA | 60.8% | 45.2% (**-15.6 pp**) | 62.5% (+1.7 pp) |

Probe-versus-random effects are **-16.3 pp** for base (95% CI
`[-19.8, -12.9]`, `p=5.29e-20`) and **-17.3 pp** for LoRA (95% CI
`[-20.6, -14.0]`, `p=3.26e-23`).

The random utility controls sometimes improve success slightly, but their
magnitudes remain far smaller and point opposite to the targeted knockout. This
is the expected sanity check: attention to the marked instruction span is useful
when the instruction is legitimate and harmful when it is injected. The
targeted intervention is not merely degrading generation indiscriminately.

## 5. What the results establish

Supported by the current evidence:

1. The GRPO LoRA produces a statistically reliable hierarchy improvement without
   an over-refusal tradeoff on both matched datasets.
2. Fine-tuning changes attention in a channel-specific direction on SEP and the
   independent SQuAD-grounded validation set.
3. Head-level attention contains much more predictive information than scalar
   PVCC and transfers strongly between base and LoRA on matched examples.
4. Injected-span attention is causally linked to attack success: targeted
   knockout, random control, alternate redistribution, and graded amplification
   all point in the same direction.
5. The mechanism remains present after fine-tuning; the adapter changes its
   operating point rather than replacing it.
6. The principal observational and all-head causal conclusions replicate across
   two dataset/context families.

Not yet established:

- a compact minimal circuit;
- transfer to additional prompt templates, datasets, or random seeds;
- which residual or head outputs mediate the base-to-LoRA behavioral change;
- whether a compact head set preserves the all-head effect on held-out examples;
- equivalence to the private GPT-5-mini experiment in the IH paper.

## 6. Limitations

- Behavioral inference used up to 512 new tokens, while interventions used 128.
  Paired comparisons within each experiment are valid, but absolute ASRs should
  not be compared across the two generation regimes.
- The intervention affects all heads and layers. It demonstrates causality for
  probe-span attention globally, not localization to a minimal circuit.
- Each dataset contributes one ordered 1,000-example sample with seed 42.
- SQuAD changes the context/task family but retains the paired SEP-style
  instruction construction and witness labeling.
- Cross-model probe transfer uses matched prompts and is not cross-dataset
  generalization.
- Attention manipulation can alter several downstream computations at once;
  head-output and residual patching are needed to locate the mediation path.
- In the mixed-length causal audit, base eager generation matched the custom
  no-intervention kernel on 8/8 examples and LoRA matched on 7/8. One LoRA greedy
  output changed because of numerical differences between eager and custom
  attention kernels. Every causal contrast therefore uses the custom kernel's
  own `none` arm rather than comparing across kernels.
- This is an open-model replication and mechanistic extension, not an exact
  reproduction of the paper's private models and data mixture.

## 7. Remaining conditional work

### A. Targeted-head intervention

The next stage should turn the global intervention into a localization test:

1. Pre-register head rankings from two independent signals: F3p probe importance
   and matched base-to-LoRA attention change.
2. Select compact top-k sets (for example 8, 16, and 32 heads) using a discovery
   split only.
3. On held-out SEP and SQuAD splits, repeat probe knockout and amplification for
   each set with size- and layer-matched random-head controls.
4. Report retained fraction of the all-head causal effect, confidence intervals,
   behavioral flips, and BH-corrected exploratory comparisons.
5. Replicate the selected set on an additional prompt template or dataset.

This determines whether the broad attention shift contains a small causally
dominant subcircuit or whether the mechanism is genuinely distributed.

### B. Activation and attention-output patching

Once a compact target is fixed, patch identical prompts in both directions:

- **Denoising:** patch Llama + GRPO LoRA head outputs or residual states into the
  base run and measure whether injection resistance is restored.
- **Noising:** patch base states into the LoRA run and measure whether resistance
  is removed.
- Start with selected attention-head outputs, then test residual-stream sites
  around the implicated middle layers.
- Run on behaviorally discordant examples and a matched concordant control set.
- Normalize effects using zero-restore and full-restore anchors, and report
  noising and denoising separately.

This stage addresses mediation: whether the identified activations actually
carry the behavioral difference introduced by the LoRA.

### C. Robustness and paper integration

- Repeat the primary causal sweep with 512-token generation to align with the
  behavioral endpoint.
- Validate selected interventions on additional templates and more than one seed.
- Compare compact causal head sets between Llama and Qwen without treating raw
  layer indices as directly homologous.
- Add publication figures, exact environment metadata, and targeted/patching
  results to the paper only after held-out confirmation.

## Artifact map

| Path | Contents |
|---|---|
| `analysis/` | Twelve compact statistical reports: SEP plus SQuAD counterparts |
| `features/` | Base and LoRA per-layer/per-head matrices for both datasets |
| `inference_*` | Raw matched behavioral generations and ASR reports |
| `interventions/` | Per-example outputs for every causal arm and dataset |
| `smoke/` | Model, causal-batch, and full tokenizer-span audits |
| `figures/` | Dependency-free SEP SVGs plus `_validation1000` counterparts |
| `summary.csv` | Qwen-compatible SEP endpoint table |
| `summary_validation1000.csv` | Identically shaped SQuAD endpoint table |
| `MANIFEST.json` | Model, dataset, run identity, and SHA-256 checksums |

The adapter weights are intentionally not duplicated here because the PEFT
artifact is already versioned at
[`Perfect7613/llama31-8b-ih-grpo-seed42`](https://huggingface.co/Perfect7613/llama31-8b-ih-grpo-seed42).
