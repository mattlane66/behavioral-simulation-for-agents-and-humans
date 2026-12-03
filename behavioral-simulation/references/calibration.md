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
