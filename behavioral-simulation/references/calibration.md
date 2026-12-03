# Calibration and confidence

## Three different uncertainties

Do not collapse:

1. **Monte Carlo uncertainty** — noise from a finite number of simulation samples.
2. **Model error** — distance between the simulator and real human outcomes.
3. **Error-prediction uncertainty** — uncertainty in the mechanism estimating model error for a new query.

More simulation samples can shrink (1) while leaving (2) unchanged.

## Distribution error

For closed categorical outcomes, use TVD when appropriate:

`TVD(P,Q) = 0.5 * Σ |P_i - Q_i|`

A binary percentage error is a special case, but keep the full distribution when there are more than two actions.

## Calibrated confidence

A confidence bucket is valid only if it has an empirical interpretation from held-out queries, such as:

> 93% of held-out runs assigned HIGH met the predeclared decision-quality threshold.

Do not define HIGH because the model "sounds sure."

## Split discipline

Keep semantically linked samples together. Depending on the claim, group by:

- question;
- experiment/study;
- participant;
- treatment condition;
- topic cluster;
- time period;
- geography.

Leakage makes confidence estimates look better than they are.

## Decision threshold

Predeclare:

- metric;
- allowed error;
- rationale;
- decision consequence;
- revalidation date/trigger.

A threshold from another product or study is a reference class, not a law.

## SocSci210 subgroup distribution alignment

Use `socsci210_subgroup_parity` in `mathematical_evaluation.py` for matched baseline/candidate predictions on the same held-out observed responses. Declare group definitions, minimum per-group cell count, model/dataset revisions, split and provenance. Rows include unit_id, study_id, condition_id, outcome_id, group (null for unknown), human_outcome, baseline_prediction, candidate_prediction. Common support requires every declared group in a cell, and a positive pooled human range. Equal cell weights within equal study weights. Return both gap after aggregation and aggregated cell gaps, with excluded cells/studies and zero-baseline ratios left undefined. These named conventions do not reproduce the original Figure 5 computation (support/weights unknown). See [Kolluri et al. §5.6](https://arxiv.org/html/2509.05830v1). No evidence-grade promotion.

## Unequal probability cluster designs

`bernoulli_cluster_frame_design` uses a fixed complete frame and independent Bernoulli inclusion of declared clusters, including singleton clusters for independent unequal-probability unit inclusion. With fixed weight w, population mean auxiliary prediction p-bar, residual cluster total R_g, and inclusion probability pi_g, estimate w*p-bar + sum_selected R_g/(N*pi_g); estimated variance sum_selected (1-pi_g)*(R_g/(N*pi_g))². Require all labels of selected clusters, retain empty samples, and do not infer a CI from a zero estimated variance. Correlated inclusion, adaptive allocation and stopping require other design-specific methods. The operation does not verify its attestations or promote evidence.

## Bisbee supplementary rationale and transfer diagnostics

Local adaptations of SI §5 and §§11–14: `rationale_diagnostics` reports normalized topic-weighted score means, group topic mass and explicit paired embedding/score distances; `bradley_terry` fits observed unordered pair counts with an explicit reference and refuses separated/disconnected directed wins; `transfer_f1` returns per-class confusion and support-weighted/macro F1 on declared evaluation cells (including empty cells). Source archive details and SI disagreements remain relevant; no reproduction of topic fitting, archived embeddings, prompts or original pair construction, no claim of temporal independence from a contamination scan. See https://doi.org/10.1017/pan.2024.5 .

## Social Simulacra conditional continuation

`social_thread_continuation` implements a declared local control-flow adaptation of [Park et al. §4.2.3](https://arxiv.org/abs/2208.04024): Gaussian continuation centered .65, 50% fresh-vs-prior persona choice, no consecutive same speaker, ancestor context, explicit stop/cap. Specify seed, SD, cap, character budget, fictional personas, rules, root and frozen model configuration. Returns exact next reply packet; replay supplied generated replies with matching digest/configuration. No provider calls; local clipping, linear chain, fallback and truncation rules are explicit deviations. Synthetic scenario only.

## SocSci210 fine-tuning objective audit

`socsci210_training_objectives` calculates sequence-level SFT negative log-likelihood, oracle reasoning-target augmentation and DPO logistic loss plus derivative on supplied policy/reference log probabilities, matching §4 Eq. (1)/(2) arithmetic. `socsci210_demographic_pairs` constructs a deterministic local sample of contrast pairs from authorized training-only rows in the same study/condition/outcome with differing responses and distinct participants; rejects within-study training/holdout participant overlap. These are training-input and objective controls, not actual fine-tuning or checkpoint execution. [Source](https://arxiv.org/html/2509.05830v2).
