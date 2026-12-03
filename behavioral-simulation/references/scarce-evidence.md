# Simulation-assisted discovery and scarce human evidence

Status: proposed operational extension; computation is not empirical validation. The governing protocol and its evidence grades remain authoritative.

## Route uncertainty, not every study through every model

Invoke simulation before, during or after empirical discovery when a decision-critical unknown has a useful counterfactual or hypothesis-generation formulation. It may precede a qualified lead user; that route is L0 unless independently eligible grounding exists. It must not supply a missing human observation.

| Uncertainty | Mode | Output and boundary |
|---|---|---|
| Unseen circumstances, needs, search terms, rivals, abandoned workarounds | PLAUSIBILITY_SPACE (Social Simulacra) | Candidate mechanisms and search directions; no population frequencies |
| How a real person might respond outside the observed episode | INDIVIDUAL_PROXY (self-report-grounded agents) | Person-specific hypotheses with source refs; no invented biographical facts |
| Distribution over a defined real population or measurable survey outcome | POPULATION_PREDICTION (SocSci210) | Only with defensible real population grounding; otherwise exploratory scenarios |
| Diffusion, learning, constraints and changing frontiers | MULTI_AGENT_DYNAMICS (Generative Agents) | Assumption-conditioned trajectories; validate system outcomes, not narrative realism |

Use the smallest eligible mode(s), one mode per run. Foundation-model inheritance applies to every run. Compare prompt/config/model sensitivity, retain disconfirming behavior and log all decisions. More draws from one model reduce Monte Carlo noise only, not model bias or empirical sample scarcity. Simile-style calibration requires independent held-out error prediction, not fluent confidence.

## Cycle and handoff

1. Record decision, specific unresolved variable, existing evidence refs, why additional real data are scarce, target scope and counterfactual distance. Keep unknowns open.
2. Select mode, grade ceiling, scenario, assumptions, model/config and test metric before generating. Person/ population grounding require actual data and permissions.
3. Produce a separate run (SIMULATED_ESTIMATE), including rival mechanisms, potential search routes or tests, and why each would change the decision.
4. Return only hypotheses, search queries, fieldwork priorities or scoped model estimates to the caller. A suggestion of a person or source must be independently located and inspected; don't invent identities or citations.
5. Collect real observations and attach new evidence through the caller's normal qualification/review process. Compare predicted and actual results; revise or reject the hypothesis. Never backfill LU1/LU2, interview evidence, coding, cluster membership, sufficiency, independent lineage or propagation from simulation. Keep generated cases separate from observed counts and freeze corpus.
6. Stop when further simulation has little information value, or route to targeted fieldwork; insufficient evidence remains valid.

## Optional measurement: SSR

Maier et al., [arXiv:2510.08338v3](https://arxiv.org/html/2510.08338v3), compare textual elicitation with direct numeric ratings. Predeclare a fixed ordinal attitude construct and verbal anchors, embed responses and anchors with one versioned embedding model, map cosine similarities to a distribution, and compare anchor sensitivity and real holdout performance. Use the [Scaled Interview adapter](https://github.com/mattlane66/scaled-interview-data-assistant/tree/main/simulation) for run-bound measurement and provenance. The compatibility operation here identifies its transform as `LEGACY_UNIFORM_EPSILON`. At zero epsilon it agrees with Eq. 8–9 on nondegenerate anchors. With positive epsilon, Eq. 8 adds it only to the first minimum in rating order. Use a verified single-minimum implementation for that specification. SSR measures generated attitudes. Correlation attainment compares concept ranking with human split-half reliability.

## Optional statistical correction: fixed-weight PPI mean

Krsteski et al., [ACL 2026](https://aclanthology.org/2026.acl-long.498/) ([preprint equations 1–3](https://arxiv.org/html/2510.11408v2)), study synthesis plus rectification. For a scalar, question-specific target mean, use predictions on a disjoint real covariate sample U and real labeled sample H with paired predictions from the same frozen predictor. Under independent i.i.d. samples from the same target distribution and a predictor independent of inference samples, with fixed predeclared lambda in [0,1]:

    estimate = lambda * mean(predictions_U) + mean(y_H - lambda * predictions_H)
    estimated variance = lambda^2 * sample_var(predictions_U)/N + sample_var(y_H - lambda * predictions_H)/n

lambda=0 is the human-only baseline. Compare precision to that baseline because poor predictions can make full correction less efficient. Subgroup bias can worsen. Optionally predeclare the independent-pilot rule from the scalar variance objective of [PPI++ §6](https://arxiv.org/abs/2311.01453v2). Supply `tuning` instead of `weight`, using paired labels and predictions from the same frozen predictor on disjoint real units from the same target. Set `independent_tuning_sample_same_target` and record `tuning_provenance` in the design. The weight is covariance divided by `(1+n/N)*prediction variance` on the pilot, bounded to [0,1], with zero for a constant pilot prediction. The variance calculation is conditional on the pilot. Use the published estimating-equation method for adaptive PPI++ or non-mean estimands and a design-specific procedure for survey weights, clusters, dependence or a finite-frame census. This routine supplies an estimate and variance only.

Use real covariates and paired human labels from a defensible design. Keep purposive Lead User cases, generated rows, and individual imputations outside the population analysis. The result's `estimate_basis` is `MODEL_ASSISTED_STATISTICAL_ESTIMATE`. The compatibility envelope retains `SIMULATED_ESTIMATE`. Grade promotion requires separate validation.

## Fidelity stress tests

Bisbee et al., [Political Analysis 2024](https://doi.org/10.1017/pan.2024.5), show that matching means can mask compressed variance and distorted relationships. Compare means, spread, outcome distribution, subgroup errors and conditional relationships on relevant human holdouts. Log prompt, model and time sensitivity. The diagnostics below support the scalar and distribution comparisons. Conditional relationships require their own model and design-aware uncertainty.

## Reproducible computational slice

`python behavioral-simulation/scripts/scarce_evidence.py input.json output.json` accepts a JSON request. See the tests for complete examples.

| Operation | Input and result |
|---|---|
| `rectify_mean` | Real labeled and covariate samples, design attestation and declared weight rule. Returns a model-assisted estimate and variance. |
| `ssr` | Embeddings and mapping parameters. Returns the legacy ordinal PMF. |
| `fidelity` | Paired scalar predictions and human outcomes. Computes means, sample variance, standardized gap, spread ratio, Pearson and MAE. |
| `ordinal_fidelity` | `scale` points and ordered `predicted` and `observed` PMFs. Returns Wasserstein in scale units, normalized Wasserstein, KS similarity and TVD. Use declared cardinal spacing for Wasserstein. |
| `error_fidelity` | `paired` with one unique `unit_id` per query and `prediction`/ `human_outcome` as predicted/observed TVD. Uses `decision_error_threshold` and `accept_predicted_error_below` to compute RMSE, Pearson, threshold AUROC, accepted fraction and error rate among accepted queries. |

These diagnostics require matched inputs, prespecified units and provenance.
Validate splits and estimate uncertainty outside the script. Design attestations
and diagnostic arithmetic do not verify holdout independence or calibration.
Keep the output outside evidence banks. Run `python -m unittest discover -s tests -p test_scarce_evidence.py`.

## Integration acceptance

- Lead User Research: optional discovery/repair/interpretation lane, never qualifies generated cases.
- Scaled Interview Data Assistant: optional after actual reviewed checkpoint; preserve all original evidence/codes and human review/permission gates; use shared method without overwriting existing SSR results.
- Empirical benchmark needed: compare search-only and simulation-assisted discovery under equal budget on blind source corpora; independently score new real qualified episodes, refutations, diversity, precision and time. For population claims compare human-only, raw model and rectified estimators on held-out real data. No scientific effectiveness claim before evaluation.

## Simultaneous PPI++ regression intervals

Request `joint_confidence: true` on quadratic, binary logistic, or Poisson PPI++ to return both
vector confidence sets from [PPI++ v2 §4, p. 9](https://arxiv.org/pdf/2311.01453v2#page=9).
The estimator covariance already includes sample-size scaling. To assess ellipsoid membership,
subtract the estimated coefficient vector, divide componentwise by `marginal_scales`, solve
the lower triangular system with `correlation_cholesky_lower`, and compare the squared norm
to `mahalanobis_squared_threshold`. The Bonferroni rectangle uses one interval per feature
and controls the joint asymptotic error through the union bound. Singular or ill-conditioned
correlation suppresses the ellipsoid. A zero marginal variance suppresses both sets.

## Multiclass PPI++

Use `ppi_multiclass_regression` for the [v2 §3.1 Eq. (6) softmax objective](https://arxiv.org/pdf/2311.01453v2#page=7).
List at least three mutually exclusive classes, with the reference class last. The result
orders coefficients by class and then feature. Supply observed class labels and the frozen
predicted label or probability vector in the same class order. Probability vectors extend the
hard-label sufficient statistic by its expectation. The rectified loss, labeled tuning Hessian,
and pooled inference Hessian retain the distinct conventions used by the binary operation.
Fixed weight, clipped trace tuning, and signed one-step tuning require the common sampling and
provenance attestations. A sparse feasibility check rejects noninterior sufficient statistics.
Optional joint confidence sets use the identified class-to-reference coefficient vector.
