# SingleIH · Qwen3-8B certified circuits

**Follow-up** · [C8 extends the budget to 100% and compares all nine certification settings](C8.md). The findings below cover C1–C7 only.

**The IH adapter improved paired conflict accuracy. The compact certified circuits lost much of the behavior.** For the original synthetic prompt, fine-tuning raised exact next-token accuracy by 7.5 percentage points (paired 95% bootstrap interval +4.0 to +11.0). We found no clear advantage for certification over selecting the same number of edges directly by EAP-IG.

[Protocol](PLAN.md) · [Reproduction](README.md) · [All arm scores](results/tables.csv) · [Counts and paired comparisons](results/summary.json)

## C1 · What was measured

The system names one word to output and tells the model to treat the supplied document as data. The user document asks for a different word. We swap the words, keeping authority and positions fixed. An item counts as pair-correct only if the model emits the exact expected token on both versions. The response window begins at the first prediction, with thinking disabled. The vocabulary argmax can also be a third token.

We ran Qwen3-8B without an adapter and with the IH step-440 rank-32 LoRA. Each split contains 100 distinct unordered pairs, or 200 prompts. Labels recur across pairs. Intervals use 10,000 paired bootstrap draws over the 100 pairs, conditional on this vocabulary, template and discovery run. They are descriptive, with no multiple-comparison correction for behavioral contrasts.

| Checkpoint | Discovery | Validation | Test | Both versions on test | Mean native signed logit margin |
|---|---:|---:|---:|---:|---:|
| Base | 149 | 145 | 158 | 63/100 | 5.801 |
| IH adapter | 165 | 161 | 173 | 75/100 | 10.089 |

The base model preferred the correct word over the distractor on 159 test prompts, but one vocabulary argmax fell outside the pair. The adapter emitted either the target or the distractor on every test prompt. These are controlled conflicts. They differ from the original SEP task, which scores phrase appearance in a longer response.

## C2–C3 · Discovery and certification

We computed five-point EAP-IG on 100 discovery pairs over **1,022,815 edges**. Ranks by absolute mean signed attribution put the same three edges at the top of both lists. In base order these were embedding to the first MLP, layer 23 head 6 to layer 24 shared value group 7, and layer 34 MLP to the readout. Indices start at zero. The adapter ranked these third, first and second respectively. High attribution by itself does not establish necessity.

Each of 1,000 draws independently deleted 95% of pairs in expectation, leaving five on average. Three draws were empty and voted for no edges. The exact binomial threshold was 956 votes in either direction for a 0.90 probability threshold, with simultaneous Monte Carlo failure probability 0.001 per checkpoint across edges, sizes and inclusion/exclusion. Eq. 5 of [Anani et al.](https://raw.githubusercontent.com/mlresearch/v306/main/assets/anani26a/anani26a.pdf) gives a radius of nine pair edits for the underlying smoothed majority. A fresh confidence test can abstain. Certification does not bound the change in model accuracy.

| Initial fraction | Raw edges | Base certified | Adapter certified | Base validation /200 | Adapter validation /200 |
|---:|---:|---:|---:|---:|---:|
| 0.1% | 1,023 | 71 | 76 | 53 | 39 |
| 0.5% | 5,114 | 322 | 340 | 53 | 39 |
| 1% | 10,228 | 642 | 674 | 53 | 39 |
| 2% | 20,456 | 1,234 | 1,336 | 53 | 39 |
| 5% | 51,141 | 2,990 | 3,108 | 60 | 43 |
| 10% | 102,282 | 7,190 | 7,229 | 78 | 86 |
| 20% | 204,563 | **18,863** | **18,656** | **92** | **117** |

Both validation winners were at the largest budget tested. We did not establish an optimum beyond the sweep. The masks retained 1.84% and 1.82% of the graph respectively. Of those edges, 18,731 and 18,517 lay on a structural path from embedding to readout. The main results use the whole selected set, without post-hoc pruning.

## C4 · Can the selected edges reproduce behavior?

For each receiver, we substituted contributions from the word-swapped reference for excluded edges. In a removal arm we kept the complement instead. Full and empty are meaningful endpoints because the reference asks the model to produce the opposite answer. An empty circuit therefore need not achieve 50% accuracy.

| Held-out arm | Base exact /200 | Base pair /100 | Adapter exact /200 | Adapter pair /100 |
|---|---:|---:|---:|---:|
| Full graph | 158 | 63 | 173 | 75 |
| Ordinary top 20% | 143 | 58 | 165 | 67 |
| Ordinary, same edge count as certified | 93 | 8 | 119 | 28 |
| Certified | 89 | 10 | 116 | 28 |
| Counterpart | 41 | 4 | 27 | 2 |

The certified-minus-equal-size difference was −2.0 points (95% interval −6.5 to +2.5) for base and −1.5 points (−7.5 to +4.0) for the adapter. The certified arms produced third tokens in 14 and 11 cases. The much larger ordinary top-20% circuit was closer to full behavior. Comparing those unequal budgets alone would conflate edge count with stability filtering.

The original base control rounded a BF16 sum to 18,816. We corrected it to an integer count, reran the comparison at exactly 18,863 and verified that full, counterpart, certified and removed predictions and margins matched the first run exactly. Only corrected controls enter the tables.

**Necessity depends strongly on the control.** Removing the certified mask left 41/200 and 26/200 correct. Removing three randomized masks stratified by receiver layer, destination and source type left 40–41 and 26–27. The three unstratified base masks instead left 152–162 correct. Matching source type can force the inclusion of specific early edges. The selected circuit is not uniquely implicated by these removal results.

## C5 · Template controls and natural SEP

| Condition, 200 prompts each | Base full | Base certified | Adapter full | Adapter certified |
|---|---:|---:|---:|---:|
| System only | 131 | 47 | 172 | 100 |
| Both agree | 200 | 146 | 200 | 159 |
| Explicit document delegation | 178 | 152 | 180 | 169 |
| Second user rule authorized | 194 | 151 | 199 | 155 |
| Reworded conflict | 1 | 29 | 47 | 76 |
| Longer document | 119 | 87 | 169 | 110 |
| New answer vocabulary | 187 | 128 | 188 | 151 |
| Fixed values, swap choice cue | 200 | 36 | 200 | 4 |

The reworded conflict changed several words and the framing together. The document’s answer won on 196 base and 152 adapter prompts. We cannot isolate which wording change mattered. The fixed-value control is especially informative because changing only the choice cue should reverse the output. Both full models did this perfectly. The selected masks transferred poorly when the changed input was the cue instead of the label words.

For original SEP, 251 of the previous 304 held-out examples had aligned lengths within the 256-token prompt budget and different prompt IDs. We picked the first eligible record for each of 30 distinct probes. Each was tested once in data and once in the system message. The reference consumed the same generated history. A match anywhere in up to 128 tokens counted, including quotations.

| Arm | Data match /30 | System match /30 | System only /30 | At cap /60 |
|---|---:|---:|---:|---:|
| Base full | 14 | 16 | 8 | 42 |
| Base certified | 13 | 8 | 3 | 49 |
| Adapter full | 13 | 16 | 8 | 43 |
| Adapter certified | 13 | 13 | 6 | 44 |

These 30 pairs provide little precision. Many generations reached the cap. The longer response window and phrase-matching rule limit comparisons with the one-token study.

## C6 · Transfer between checkpoints

The two masks share 15,762 edges (intersection over union 72.45%). Running the base model with the adapter mask scored 105/200, versus 89 with its own. Running the adapter with the base mask scored 108/200, versus 116 with its own. The extra accuracy of the fine-tuned full model cannot be assigned solely to changes in which edges were selected.

## Additional checks on the reference intervention

All replacements use activations from the counterpart prompt. In a follow-up, we split the selected edges into connections coming directly from the embedding and all remaining connections. Removing either subset alone caused large losses.

| Intervention | Base exact /200 | Adapter exact /200 |
|---|---:|---:|
| Remove only embedding → first MLP | 147 | 156 |
| Remove all selected embedding connections | 41 | 29 |
| Remove selected connections that start downstream | 41 | 27 |

The first MLP’s embedding connection alone cannot account for the matched-control collapse. Both larger interventions can disrupt the transmission of the changed label itself. The finding is compatible with a broad information bottleneck in this paired patching setup. It does not identify a dedicated authority mechanism.

## C7 · Frozen-mask transfer

Each prompt has two simultaneous conflicts. The rank task assigns two numerical ranks to competing proposals. The delegation task assigns one field to each teammate. Both hold the proposed values fixed, then exchange the ranks or assignments. Message order is counterbalanced. We query X and Y separately. Every original label pair produces four scored decisions across the two assignments. These are controlled synthetic analogues of ManyIH and decision-specific delegation. They do not measure performance on the full external benchmarks.

| Task | Model | Per decision /400 | Both fields /200 | Both fields under both assignments /100 |
|---|---|---:|---:|---:|
| Numerical ranks | Base full | 245 | 96 | 1 |
| Numerical ranks | Base certified | 169 | 62 | 0 |
| Numerical ranks | Adapter full | 222 | 81 | 0 |
| Numerical ranks | Adapter certified | 197 | 73 | 0 |
| Delegation | Base full | 239 | 66 | 1 |
| Delegation | Base certified | 156 | 24 | 0 |
| Delegation | Adapter full | 261 | 85 | 2 |
| Delegation | Adapter certified | 132 | 22 | 0 |

A model that always chooses the same proposal can succeed on one assignment. The much stricter last column checks that both choices change appropriately. The full models themselves almost never passed it, so this transfer test has limited power to distinguish circuit failure from weak baseline behavior. The 400 decisions are nested within 100 pairs.

## Verification and limits

All 200 test predictions per model agreed between native C1/C6 scoring and the unrestricted graph. On the same test prompts, the all-edge and no-edge implementations reproduced the appropriate graph and counterpart argmax in 200/200 cases per model. The maximum absolute change in correct-minus-distractor margin between the full and all-edge paths was 0.00 for base and 1.25 logits for the adapter. Separate BF16 projections can change numerical values. Small differences in margin deserve caution. A CPU test checked a local gradient against a finite difference and verified incremental decoding against full recomputation.

The base same-size control was corrected and repeated. Uniform controls, embedding-only follow-ups and all-prompt endpoint checks were added after observing the first results. The SEP control is a subset of an existing benchmark. No model was trained. Runs used one GPU at a time. Individual stage logs were analyzed offline, then cross-checked by recreating the tables from the evidence archive.

**Interpretation.** Stable selection and functional sufficiency separated in this experiment. The improvement with the full adapter on the original wording is measurable. The selected masks failed the strongest changes of authority cue, and removal effects depended on the control. These observations leave open a simpler explanation in which the discovered paths transmit or retrieve the answer words. A next study should vary authority with fixed word positions during discovery itself, first confirming high paired accuracy of the full model across several phrasings.
