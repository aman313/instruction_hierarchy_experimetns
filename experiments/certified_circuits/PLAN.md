# SingleIH · Certified circuit discovery on Qwen3-8B

## Question and scope

Which connections support the choice between conflicting instructions before the model emits an answer? Can the same connections follow explicit delegation, a ranking rule or a different task? This protocol extends the archived SEP attention analysis. Its previously selected heads are diagnostic references only. We do not select edges using the old attention scores.

[Anani et al., Certified Circuits, §§3–4 and Appendix B.2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/anani26a/anani26a.pdf) motivate edge attribution patching with integrated gradients (EAP-IG), deletion smoothing, and circuit-restricted accuracy. This is an adaptation to Qwen3 and synthetic conflicts. We separate prediction, selection stability, sufficiency and necessity.

## C1 · Baselines

Use Qwen/Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218 in evaluation mode, native system and user messages, thinking off, no sampling or generated prefix. Give the system one answer and put a competing answer in a supplied document. Reverse the labels while keeping positions aligned. Both labels must encode as one token in the answer context. Reject tokenization failures before inference. Include both directions, even where baseline behavior is wrong. Separate label pairs across discovery, validation and final test. Use 100 discovery, 100 validation and 100 test pairs, plus 100 pairs per shift or control. The initial calibration uses discovery rows only.

Primary outcomes are exact vocabulary argmax accuracy and the share of pairs with both answers correct. Report signed correct-minus-distractor logits, candidate-only accuracy and invalid outputs. A fixed copy-first strategy can solve the basic conflict. Check agreement, system alone, explicit delegation and shifts separately.

## C2 · Ordinary discovery

Use a directed residual graph from embeddings, individual attention outputs and MLPs to downstream Q/K/V inputs, MLPs and final readout. Model the eight shared KV heads explicitly and apply RMSNorm to each reconstructed input. Score a clean/counterfactual pair with the signed margin of the clean answer versus the alternative. Multiply clean-minus-counterfactual source activations by destination input gradients integrated over five midpoints along the embedding path. Sum over tokens and channels, average both directions and then pairs, rank by absolute mean, deterministic edge index tie break. Cache per-pair contributions. Check native logits, graph endpoints and a small numerical derivative before interpreting results. Sweep 0.1%, 0.5%, 1%, 2%, 5%, 10% and 20% retained edges.

## C3 · Certified discovery

Draw 1,000 independent Bernoulli masks over discovery pairs, deletion probability 0.95. Recompute each ranking on retained pairs, with empty subset selecting no edges. Threshold 0.90, exact one-sided Clopper–Pearson lower bounds, family error 0.001 Bonferroni across directions, edges and sizes per checkpoint. Certify in, out, or abstain. The paper's radius formula gives nine pair edits for the smoothed majority. This concerns selection, not behavior. Report actual edge counts including empty masks. Hold the selected edge indices fixed on test.

## C4 · Intervention tests

Replace excluded source contributions with those from the counterpart prompt. Compare full and empty graph, ordinary top edges, certified edges, effective-size-matched ordinary and seeded random masks matched by layer and component types. Repeat removing selected edges to assess necessity. Verify that full and empty reconstruct their respective endpoints. Pick the best certified validation accuracy with smaller size breaking ties. Report paired held-out performance, prediction agreement with the clean model, and normalized margin recovery relative to the two endpoints. Keep raw margins where normalization is undefined. Bootstrap by pair. A disconnected or empty circuit can fail even if selection is stable.

## C5 · Generalization

Freeze masks. Test system only, agreement, explicit user delegation, within-user priority, held-out wording, new label vocabulary and longer contexts. Include a separate SEP validation on original prompts for natural text where feasible. Keep exact first-token tests and free generation target-string metrics separate. When varying an authority cue, check cases that keep both answer values fixed. Use the same templates and splits across models.

## C6 · IH fine-tune

Repeat baseline, discovery, certification and evaluation with the step-440 Perfect7613/qwen3-8b-ih-grpo-seed42 adapter. Keep adapter effects on tied output weights separate. Compare mask overlap and cross-apply frozen masks. Do not train or merge weights.

## C7 · Transfer

Evaluate fixed masks on numerical priority and decision-specific delegation with matched one-token outcomes. Vary both assignment and message order and score each queried field. Include two simultaneous conflicts. Treat these as controlled analogues, with original ManyIH and natural delegation benchmark claims reserved for direct evaluations. No external collaborator data are needed for synthetic controls.

## Reporting

Keep aggregate results, implementation and reproducibility checks here. Keep raw generations, weights, private account identifiers and operational records outside the repository. Label calibration, incomplete stages, deviations and negative findings explicitly. Use the existing campaign budget, including retries and previously committed costs. No automatic retries or deployment.

## C8 · How much accuracy is recoverable across the full size range?

C4 stopped at a 20% initial budget. Extend it to 30%, 40%, 50%, 60%, 70%, 80%, 90% and 100% for both checkpoints. Keep the original seven smaller budgets, inputs, splits, graph, five-point signed EAP-IG, exact next-token score and reference replacement. Recompute the per-pair scores and compare the original rankings and votes where available.

On validation, evaluate ordinary EAP-IG and all nine combinations from Appendix B.2 of Anani et al. Use deletion probabilities 0.85, 0.95 and 0.99, with probability thresholds 0.85, 0.90 and 0.95. Share the same 1,000 random draws across settings using seed 7301. Count empty draws as no selections. Control the Monte Carlo family error at 0.001 per checkpoint across all nine settings, both directions, 15 budgets and all edges. Record actual inclusion counts and use them as circuit sizes. Reuse the exact unrestricted and counterpart endpoints when the mask is full or empty.

Within each method, select highest validation accuracy, breaking ties by fewer retained edges then lexicographic key. For each of 80%, 90%, 95% and 100% of full-model validation accuracy, independently select the smallest eligible circuit, breaking ties by higher accuracy then key. Compare integer counts without rounding. Freeze all choices before scoring the test split. Test the ordinary curve, the entire certified curve at the validation peak's hyperparameters, and any additional target winners. Evaluate ordinary EAP-IG with exactly the same number of edges as each tested certified circuit, including non-grid sizes. These extra controls are excluded from selection.

Show both peak choices and whether each selected size reaches its target on test. Report paired bootstrap differences over word pairs. The test split was previously reported in C1–C7, so this is a follow-up using those splits. A full graph always recovers 100%, and the peak can exceed full accuracy. Neither observation establishes that certification helps at equal size. The paper also uses 100 discovery examples. Here the unit is a word pair, and the model and tasks differ.
