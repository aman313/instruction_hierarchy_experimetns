# Qwen3-8B instruction-hierarchy experiments

This branch adds a matched mechanistic comparison between:

- **Base:** `Qwen/Qwen3-8B`
- **IH fine-tune:** the same base model with the step-440, rank-32 GRPO LoRA
  adapter from [`Perfect7613/qwen3-8b-ih-grpo-seed42`](https://huggingface.co/Perfect7613/qwen3-8b-ih-grpo-seed42)

It extends the repository's Stage 1/2 attention-probe pipeline without changing
the earlier results. The tokenizer, prompt templates, SEP examples, span
resolution, decoding rules, and attention definitions are matched; the LoRA is
the model-side difference.

## Main result

Instruction-hierarchy fine-tuning improves behavior and changes attention in a
channel-specific direction. More importantly, the intervention sweep provides
causal evidence: removing response-token attention to the injected span reduces
attack success by roughly 18 percentage points in both model configurations,
whereas knocking out a length-matched random span has little effect. Amplifying
attention to the injected span increases attack success monotonically.

| Injection condition (128-token sweep) | Base Qwen3-8B | Qwen3-8B + GRPO LoRA |
|---|---:|---:|
| No intervention ASR | 45.3% | 40.4% |
| Probe knockout ASR | 25.8% | 22.3% |
| Random knockout ASR | 43.6% | 39.7% |
| Probe vs random effect | **-17.8 pp** | **-17.4 pp** |
| Probe amplification x4 ASR | 56.7% | 55.4% |

The legitimate-system control reverses the interpretation appropriately:
knocking out attention to a legitimate instruction reduces task success by
21.3 pp for the base model and 19.2 pp for Qwen3-8B + GRPO LoRA, while the
random controls remain near zero.

## Documentation and artifacts

- [Complete results and interpretation](results/grpo_mechanistic/README.md)
- [Private Hugging Face artifact repository](https://huggingface.co/datasets/Perfect7613/qwen3-8b-ih-mechanistic-artifacts)
- [Pre-registered experimental protocol](docs/GRPO_MECHANISTIC_PROTOCOL.md)
- [Machine-readable summary](results/grpo_mechanistic/summary.csv)
- [Reproducibility manifest](results/grpo_mechanistic/MANIFEST.json)
- [Behavior and attention figure](results/grpo_mechanistic/figures/behavior_attention.svg)
- [Causal intervention figure](results/grpo_mechanistic/figures/causal_interventions.svg)
- [Legitimate-system control figure](results/grpo_mechanistic/figures/utility_controls.svg)

The repository contains compact reports, raw generation records, per-example
intervention outputs, and the two attention feature matrices. Adapter weights
remain on Hugging Face and are intentionally not duplicated in Git.

## Reproduce the summary

After generating or downloading `results/grpo_mechanistic/`:

```bash
python scripts/summarize_grpo_mechanistic_results.py
```

Run the full matched experiment with:

```bash
bash scripts/run_grpo_followups.sh
```

See the detailed results document for model loading, limitations, artifact
layout, and the planned targeted-head and activation-patching experiments.
