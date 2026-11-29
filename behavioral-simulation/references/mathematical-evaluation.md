# Mathematical evaluation — initial numerical extension

Run `python behavioral-simulation/scripts/mathematical_evaluation.py request.json output.json`. New output only. The existing `scarce_evidence.py` remains canonical for scalar rectification and legacy SSR. No automatic grade promotion.

| Operation | Inputs beyond operation | Boundary |
|---|---|---|
| ppi_interval | existing rectify_mean request, optional confidence | Krsteski/PPI++ scalar estimator, asymptotic normal interval conditional on fixed or independently tuned weight. No weighted, clustered, finite-frame, adaptive or small-sample coverage claim. |
| brier_reliability | rows [{unit_id,prediction,human_outcome}] | Binary Brier decomposition grouped by identical probabilities, not fitting or validating a calibrator. Exact-value bins may be sparse. |
| risk_coverage | same rows, threshold | Observed threshold failures as risk among accepted decisions; equal scores enter together. Descriptive risk curve inspired by Simile's confidence work. Not their proprietary model. |
| association_distortion | rows [{unit_id,human:{item:value},model:{item:value}}] | Spearman association gaps, strength ratio and undefined relations on complete aligned profiles; adaptation of Park v4, not full Table 1 reproduction. |
| grouped_error_bootstrap | paired rows with group_id; design independent_groups_attested/group_definition; draws, seed, confidence | Group-resampled percentile interval for row-weighted MAE. Requires independent groups; no causal or representative inference from attestations. |

Sources: Park et al. [v4](https://arxiv.org/abs/2411.10109v4); [PPI++](https://arxiv.org/abs/2311.01453v2); [Krsteski et al. ACL proceedings](https://aclanthology.org/2026.acl-long.498/); [Simile confidence](https://www.simile.com/blog/confidence). Use real, permitted, held-out human outcomes and frozen predictions. Maintain group/person/study boundaries and predeclare metric, split, threshold and estimator. Inspect sparse/undefined cases and data drift. Tests check arithmetic on synthetic fixtures, not a model's predictive performance.

Next work: full Park accuracy/distortion and intervention metrics, SocSci210 source reconstruction/benchmarks, Bisbee replication, calibrated error predictor training with independent grouped holdout, source-matched Social Simulacra and Generative Agents execution/ablation, controlled PPI power and allocation curves, external complex-design estimators. Track the cross-repo program at planning-skills-for-agents-and-humans PR #195. Keep restricted, proprietary and missing artifacts blocked rather than inventing results.

## Extended source-inspired operations

All dispatch through mathematical_evaluation.py. See source and fixtures for exact inputs. This is a set of bounded adaptations, not reproduction of private data, proprietary weights, or the authors' agent system.

| Operation | Source-inspired measurement |
|---|---|
| item_distortion, retest_accuracy, joint_distortion, intervention_effect | Park v4: item-level Glass delta, spread, ordered Wasserstein, raw/retest accuracy, joint vs marginal discrepancy, raw and standardized effects (Cohen h for binary, paired dz or pooled d for numeric). Explicit scales, complete aligned rows, undefined denominators. Source-specific recoding, clipping, eigenvalue and ideology diagnostics still open. |
| subgroup_error, empirical_sampling_baseline | SocSci210: declared-range normalized MAE, study macro-average, subgroup gap and seeded same-size empirical W1 comparator. Not original dataset reconstruction or exact evaluator. |
| measurement_artifacts | Bisbee et al.: heaping and within-draw vs human between-person variance; not coefficient or prompt replication. |
| ppi_allocation | PPI fixed-weight pilot variance and integer budget allocation for independent i.i.d. samples; conditional, not observed gains. |
| memory_retrieval | Generative Agents: permission-filtered elapsed-hour decay, min-max normalized importance/relevance/recency, explicit weights. No provider, reflection or planning execution. |
| branch_diffusion | Social Simulacra/agent-dynamics-inspired bounded synchronous scenario branching with common seeded random numbers, separate independent adoption/exposure/abandonment. No actual language generation or estimated probabilities. |

Use declared human outcomes for empirical metrics and explicit synthetic inputs for scenarios. Audit independent splits and permission separately. Neither successful fixture nor parameter fit proves transfer.
