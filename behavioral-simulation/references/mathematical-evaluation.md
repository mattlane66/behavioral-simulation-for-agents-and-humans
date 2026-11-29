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
