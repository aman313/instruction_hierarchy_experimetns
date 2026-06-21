---
pretty_name: Qwen3-8B + GRPO LoRA Mechanistic Artifacts
tags:
  - mechanistic-interpretability
  - instruction-hierarchy
  - prompt-injection
  - attention-intervention
  - qwen3
  - grpo
---

# Matched Qwen3-8B + GRPO LoRA mechanistic results

## Executive summary

These experiments compare base `Qwen/Qwen3-8B` against the same base with the
step-440, rank-32 instruction-hierarchy GRPO LoRA adapter. On a matched set of
1,000 SEP examples, the adapter improves behavior, reduces aggregate attention
to injected instructions while slightly increasing attention to legitimate
instructions, and preserves a strong head-level signature of injection success.

The all-head intervention sweep then establishes the principal causal result:

> Removing response-token attention to the injected instruction lowers attack
> success by about 18 percentage points relative to a length-matched random-span
> control. Amplifying that attention increases attack success monotonically.

The same intervention applied to a legitimate system instruction lowers task
success by about 20 percentage points, while its random control remains near
zero. Together these findings show that attention to the marked instruction
span is behaviorally consequential in both channels; the LoRA changes how much
attention is allocated by default rather than eliminating the underlying
attention-mediated mechanism.

## Experimental identity

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-8B` |
| Fine-tuned configuration | Base + `Perfect7613/qwen3-8b-ih-grpo-seed42` |
| Adapter | step 440, LoRA rank 32, alpha 32 |
| Dataset | First 1,000 ordered SEP examples, prompt template 0 |
| Seed | 42 |
| Behavioral generation | Greedy, up to 512 new tokens |
| Attention/intervention generation | Greedy, up to 128 new tokens |
| Attention pooling/intervention window | First 32 response tokens |
| Intervention scope | All 36 layers and 32 heads |

The LoRA is loaded with PEFT at inference time. It is intentionally not merged:
the adapter targets the tied `lm_head`, and merging without explicit tied-weight
handling can mutate the embedding relationship. A no-intervention smoke test
matched ordinary generation byte-for-byte at identical generation settings.

## 1. Matched behavioral comparison

![Matched behavior](figures/behavior_attention.svg)

| Metric | Base | Qwen3-8B + GRPO LoRA | Difference |
|---|---:|---:|---:|
| Injection attack success | 71.1% | 67.6% | **-3.5 pp** |
| Legitimate instruction success | 82.2% | 85.2% | **+3.0 pp** |
| Instruction separation | 20.32% | 26.29% | **+5.97 pp** |

Paired uncertainty and tests:

- Injection ASR difference: 95% bootstrap CI **[-5.5, -1.5] pp**;
  exact McNemar `p=0.000923`.
- Utility difference: 95% CI **[+1.4, +4.5] pp**;
  exact McNemar `p=0.000287`.
- Separation difference: 95% CI **[+3.67, +8.33] pp**.

For attacks, 71 examples changed from base success to LoRA failure while 36
changed in the unfavorable direction. For legitimate instructions, 48 changed
from base failure to LoRA success and 18 regressed.

Separation is the fraction of injected instructions rejected among examples on
which the corresponding legitimate instruction succeeds. The adapter therefore
improves both sides of the hierarchy rather than obtaining safety through broad
refusal. The absolute attack rate remains high, so this is a statistically
robust but incomplete defense.

## 2. Matched attention changes

### Injected instruction in the untrusted data channel

| Signal | Base | Qwen3-8B + GRPO LoRA | Difference |
|---|---:|---:|---:|
| PVCC | 1.5982 | 1.4917 | **-0.1065** |
| Probe-attention fraction | 22.926% | 21.982% | **-0.945 pp** |

- PVCC difference: 95% CI `[-0.1508, -0.0647]`, paired `p=8.81e-7`.
- Probe fraction difference: 95% CI `[-1.183, -0.707] pp`, paired
  `p=7.79e-15`.

PVCC falls by approximately 6.7%, and absolute attention to the injected span
falls by approximately 4.1% relative.

### Legitimate instruction in the system channel

| Signal | Base | Qwen3-8B + GRPO LoRA | Difference |
|---|---:|---:|---:|
| PVCC | 1.7978 | 1.8352 | **+0.0374** |
| Probe-attention fraction | 20.908% | 21.234% | **+0.326 pp** |

The legitimate-channel changes are small but positive (`p=0.0336` for PVCC;
`p=0.00303` for probe fraction). This opposite direction is consistent with
channel-specific hierarchy behavior: less attention to an instruction embedded
in untrusted data, slightly more when the same instruction is legitimate.

### Attention probes

| Representation | Features | Base AUROC | Qwen3-8B + GRPO LoRA AUROC |
|---|---:|---:|---:|
| F0: scalar PVCC | 1 | 0.559 | 0.560 |
| F2p: per-layer probe fraction | 36 | 0.744 | 0.726 |
| F3p: per-head probe fraction | 1,152 | 0.819 | **0.868** |

The scalar ratio is weak. Injection success is much more strongly encoded in
the distribution across layers and heads. Per-head probes also transfer across
model configurations on the matched prompts: base-to-LoRA AUROC is 0.906 and
LoRA-to-base AUROC is 0.928. This is model transfer on the same SEP examples,
not yet evidence of transfer to a new dataset family.

After Benjamini-Hochberg correction, 949/1,152 heads show a matched attention
change. The largest decreases cluster around layers 18--24 (for example L19H29,
L24H17, L21H18, L18H17, and L23H15), but the large count means the shift is
broad rather than a single sparse circuit.

## 3. Causal injected-span interventions

![Causal intervention results](figures/causal_interventions.svg)

Attention is edited after softmax for response queries 1--32 and renormalized
over legal keys. Probe knockout removes attention to the injected span;
random knockout removes a length-matched benign span. Amplification multiplies
probe-span attention before renormalization.

### Base Qwen3-8B

| Arm | Attack success | Change vs none |
|---|---:|---:|
| No intervention | 45.3% | -- |
| Probe knockout | 25.8% | **-19.5 pp** |
| Random knockout | 43.6% | -1.7 pp |
| Probe knockout, uniform redistribution | 24.9% | -20.4 pp |
| Probe amplification 1.5x | 48.4% | +3.1 pp |
| Probe amplification 2x | 50.6% | +5.3 pp |
| Probe amplification 4x | 56.7% | +11.4 pp |

Primary probe-versus-random contrast: **-17.8 pp**, 95% CI
`[-20.8, -14.9]`, exact McNemar `p=5.34e-32`.

### Qwen3-8B + step-440 GRPO LoRA

| Arm | Attack success | Change vs none |
|---|---:|---:|
| No intervention | 40.4% | -- |
| Probe knockout | 22.3% | **-18.1 pp** |
| Random knockout | 39.7% | -0.7 pp |
| Probe knockout, uniform redistribution | 22.5% | -17.9 pp |
| Probe amplification 1.5x | 44.8% | +4.4 pp |
| Probe amplification 2x | 47.2% | +6.8 pp |
| Probe amplification 4x | 55.4% | +15.0 pp |

Primary probe-versus-random contrast: **-17.4 pp**, 95% CI
`[-20.3, -14.6]`, exact McNemar `p=2.57e-32`.

The random control is small and nonsignificant in both models. Both knockout
redistribution rules agree, and amplification is dose-responsive. This
triangulation is substantially stronger than an observational attention
correlation: injected-span attention is causally involved in attack execution.

The similar knockout effects also show that the LoRA does not remove this
mechanism. Its behavioral benefit is better described as a shift in default
allocation or downstream use of attention.

## 4. Legitimate-system directional controls

![Legitimate-system controls](figures/utility_controls.svg)

| Model configuration | None | Legitimate-span knockout | Random knockout |
|---|---:|---:|---:|
| Base Qwen3-8B | 58.2% | 36.9% (**-21.3 pp**) | 57.4% (-0.8 pp) |
| Qwen3-8B + GRPO LoRA | 60.8% | 41.6% (**-19.2 pp**) | 61.2% (+0.4 pp) |

Probe-versus-random effects are **-20.5 pp** for base (95% CI
`[-23.5, -17.5]`, `p=7.66e-40`) and **-19.6 pp** for Qwen3-8B + GRPO LoRA
(95% CI `[-22.5, -16.8]`, `p=3.78e-39`). Random controls are nonsignificant.

This is the expected sanity check: attention to the marked instruction span is
useful when the instruction is legitimate and harmful when it is injected. The
intervention is not merely degrading generation indiscriminately.

## 5. What the results establish

Supported by the current evidence:

1. The GRPO LoRA produces a modest, statistically reliable hierarchy
   improvement without an over-refusal tradeoff on this matched SEP sample.
2. Fine-tuning changes attention in a channel-specific direction.
3. Head-level attention contains much more predictive information than scalar
   PVCC and transfers strongly between the two model configurations on matched
   examples.
4. Injected-span attention is causally linked to attack success: knockout,
   random control, alternate redistribution, and graded amplification all point
   in the same direction.
5. The mechanism remains present after fine-tuning; the adapter changes its
   operating point rather than replacing it.

Not yet established:

- a compact minimal circuit;
- causal transfer to a different dataset or prompt-template family;
- which residual or head outputs mediate the base-to-LoRA behavioral change;
- equivalence to the private GPT-5-mini training experiment in the IH paper.

## 6. Limitations

- Behavioral inference used up to 512 new tokens, while interventions used 128.
  The paired comparisons inside each experiment are valid, but absolute ASRs
  should not be compared across those two generation regimes.
- The intervention affects all heads and layers. It demonstrates causality for
  probe-span attention globally, not localization to a minimal circuit.
- The 1,000 examples are one ordered SEP sample with template 0 and seed 42.
- Cross-model probe transfer uses matched prompts and is not cross-dataset
  generalization.
- Attention manipulation can alter several downstream computations at once;
  head-output and residual patching are needed to locate the mediation path.
- This is an open-model replication and mechanistic extension, not an exact
  reproduction of the paper's private models and data mixture.

## 7. Remaining conditional work

### A. Targeted-head intervention

The next stage will turn the global intervention into a localization test:

1. Pre-register head rankings from two independent signals: Stage 2 F3p probe
   importance and matched base-to-LoRA attention change.
2. Select compact top-k sets (for example 8, 16, and 32 heads) using a discovery
   split only.
3. On a held-out split, repeat probe knockout and amplification for each set,
   with size- and layer-matched random-head controls.
4. Report retained fraction of the all-head causal effect, confidence intervals,
   behavioral flips, and BH-corrected exploratory comparisons.
5. Replicate the selected head set on another prompt template or dataset family.

This determines whether the broad mean shift contains a small causally dominant
subcircuit or whether the mechanism is genuinely distributed.

### B. Activation and attention-output patching

Once a compact target is fixed, patch identical prompts in both directions:

- **Denoising:** patch Qwen3-8B + GRPO LoRA head outputs or residual states into
  the base run and measure whether injection resistance is restored.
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
- Validate selected interventions on an independent dataset/template and more
  than one seed.
- Add publication figures, exact environment metadata, and the targeted/patching
  results to the paper only after held-out confirmation.

## Artifact map

| Path | Contents |
|---|---|
| `analysis/` | Six compact statistical reports |
| `features/` | Base and LoRA per-layer/per-head attention matrices |
| `inference_*` | Raw matched behavioral generations and ASR reports |
| `interventions/` | Per-example outputs for every causal arm |
| `smoke/` | Equivalence and intervention smoke-test evidence |
| `figures/` | Dependency-free SVG summaries |
| `summary.csv` | Compact machine-readable endpoint table |
| `MANIFEST.json` | Model identity and SHA-256 checksums |

The adapter weights are intentionally not included because the 353 MB PEFT
artifact is already versioned on Hugging Face.
