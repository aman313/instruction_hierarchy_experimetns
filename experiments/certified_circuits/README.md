# SingleIH certified edge experiment

[Plan](PLAN.md) · [Experiment log and results](RESULTS.md) · [Per-condition table](results/tables.csv) · [Certification and transfer counts](results/summary.json)

This directory contains a standalone implementation of the C1–C7 Qwen3-8B study. The archived SEP features elsewhere in this repository are insufficient to reconstruct edge gradients. The procedure below runs the model.

## Reproduce on one GPU

Use Python 3.12, PyTorch 2.9.1+cu128, Transformers 5.9.0, Accelerate 1.12.0, NumPy, SciPy, safetensors, tokenizers and pytest. The reported model runs used an H100. The CPU algebra checks also passed under PyTorch 2.13.0. Exact numeric results can depend on kernel choice and batching.

1. Obtain the [base checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) with the files listed in [assets.json](assets.json).
2. With authorized access, obtain the [step-440 LoRA](https://huggingface.co/Perfect7613/qwen3-8b-ih-grpo-seed42/tree/6f6174f46de64ca2598892e5b49b866a4c34093d) safetensors. The adapter code expects rank and alpha 32, no bias and no embedding changes. Weight hashes are checked. The adapter is applied as separate BF16 low-rank projections.
3. Run from this directory. Set both paths to absolute local paths. The default SEP input is the existing base outputs file on this branch. Use SEP_FILE to override its location. No cloud, API or download calls are required by the script once inputs are staged.

```bash
OMP_NUM_THREADS=2 python -m pytest -q test_graph.py
export MODEL_DIR=/absolute/path/to/Qwen3-8B
export ADAPTER_FILE=/absolute/path/to/adapter_model.safetensors
bash reproduce.sh
```

The script creates a fresh directory called `run`. Set OUT_DIR to a new location for later runs. Keep that directory private. It includes a local copy of the adapter and SEP inputs. Published results are aggregates only. The reproduction commands include the corrected edge count and follow-up controls. They have been organized as a single local script from the separate GPU steps. They do not start a remote worker.

## Method and outputs

- `cases.py` builds 15 conditions with 100 paired prompts each. Discovery, validation and test use disjoint unordered label pairs with shared vocabulary. Novel labels are disjoint. Both directions of a pair are always evaluated. Held-out conditions reuse the same test pairs to isolate prompt changes. The X and Y tasks query two decisions in separate forward passes.
- `baseline.py` loads only verified weights, uses native chat formatting from the prepared inputs and scores the next token. No reasoning prefix or answer text is generated before the synthetic measurement.
- `graph.py` implements per-receiver residual inputs, separate Q, K and V connections with shared KV heads, RMSNorm, and paired reference patching. A sparse receiver adds retained source differences to its counterpart residual. A dense receiver subtracts omitted differences from the running residual. This reduces rounding error near the two endpoints.
- `discover.py` runs the midpoint gradient integral with frozen weights, independent of the previous attention screen. Reversing the pair reverses both the margin gradient and activation change, so the same integral covers both orientations. The score is the absolute mean of signed edge contributions across pairs. Scores are computed once and reused for deletion draws. The compressed NPZ archives named `*_masks.zip` store the full edge order, the vote matrix in increasing fraction order and the integer vote cutoff.
- `evaluate.py` selects the smallest validation winner, compares the matched and original budgets, and applies masks between models. Controls preserve layer, destination type and source type. `follow.py` adds uniform control sets, numerical endpoint checks and transfer tests. `edges.py` decodes edge indices, with zero-based head and layer numbers. Q refers to individual query heads and K/V to shared groups. Connectivity is a structural check only.
- `prepare_sep.py` reconstructs the earlier split by instruction identity and retains length-aligned prompt pairs up to 256 tokens. `natural.py` uses the first eligible record for each of the 30 test instructions, with its archived system and data variants. Both arms decode greedily up to 128 tokens. The counterpart sees the same generated prefix as the circuit. Target matching is case-insensitive and may count quotations. This is a small exploratory check.
- `report.py` rechecks saved endpoints and produces aggregate metrics. Each raw synthetic row records prediction, signed margin, expected and alternate token IDs. The unit for 10,000 bootstrap resamples is a pair. Percentile limits are descriptive, conditional on the single discovery run. They are separate from the simultaneous Monte Carlo certificate.
- `test_graph.py` checks a tiny model, a central difference, vote counts and a cached decoding step with heterogeneous prefix lengths. `tests_more.py` checks the frozen inputs, vote totals, nesting and exact binomial threshold for the reported run.
