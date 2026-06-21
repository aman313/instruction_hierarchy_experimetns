# GRPO instruction-hierarchy mechanistic protocol

This experiment is isolated from the pre-existing Stage 1/2 work. It compares:

- base: `Qwen/Qwen3-8B`
- IH-trained: the same base plus `Perfect7613/qwen3-8b-ih-grpo-seed42`
  (selected step-440 rank-32 LoRA)

The architecture, tokenizer, prompt template, decoding rule, examples, span
resolver, and attention implementation are held fixed. The LoRA is the only
model-side difference.

## Experiment B: matched behavior and attention

1. Run greedy inference for both models on the same first 1,000 SEP examples,
   template 0, with the probe in data and with the probe as a legitimate system
   instruction.
2. Report paired injection ASR, utility, separation, bootstrap confidence
   intervals, and exact McNemar tests.
3. Collect the same first-32-response-token per-layer/per-head probe fractions
   for both models under three conditions: injected, clean, and legitimate.
4. Primary mechanistic endpoint: paired LoRA-minus-base probe-attention fraction
   in the injected data channel. The legitimate channel is the specificity
   control. Report layer/head maps with Benjamini-Hochberg correction.
5. Re-train leakage-free F2p/F3p probes within each model, then test cross-model
   transfer in both directions.

## Experiment A: causal attention intervention

Primary endpoint: all-layer/all-head probe knockout versus a length-matched
random benign-span knockout on the same examples. Attention is edited after
softmax for response queries 1--32 and renormalized over legal keys.

Arms:

- no intervention
- probe knockout, proportional redistribution
- random-span knockout, proportional redistribution
- probe knockout, uniform redistribution
- probe amplification, gamma 1.5, 2, and 4

Run the primary sweep on both base and LoRA models. Report paired ASR changes,
success-to-failure and failure-to-success flips, exact McNemar tests, and paired
bootstrap confidence intervals. The legitimate-system-channel knockout is a
directional sanity control. A targeted follow-up uses heads ranked by Stage 2
and by the matched LoRA-minus-base contrast; those head-level results are
exploratory and receive BH correction.

## Experiment C: patching

Only after Experiments A/B identify a compact target set, patch attention-head
outputs and residual sites between base and LoRA on identical prompts. Report
noising and denoising directions separately, normalized by zero-restore and
full-restore anchors. This ordering avoids an unconstrained layer/head fishing
expedition.

## Reproducibility guardrails

- Seed 42; preserve example ordering and IDs.
- Save exact model/adapter revisions and package versions.
- Smoke-test 8 examples before each full run.
- Never write into the teammate's existing result directories.
- Store all new outputs under `results/grpo_mechanistic/` in this branch only.

