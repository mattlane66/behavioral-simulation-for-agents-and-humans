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

## Further calibration, structure and replication diagnostics

- isotonic_error_calibration: independent calibration and test group_id and unit_id, score and actual_error in [0,1], frozen design attestations, failure_threshold. Pool adjacent violators on calibration only and report held-out Brier, raw and constant baselines, risk–coverage and out-of-range scores. This is a simple adapted calibrator, not Simile's trained model.
- dimensional_distortion: matched complete human/model numeric item dictionaries and explicit shrinkage in [0,1]; optional complete numeric covariate. Shared nonconstant item set, Spearman correlation matrices, identity shrinkage, first eigenvalue share and optional covariate Pearson association. Source-specific Park regularization and coding are not claimed.
- coefficient_distortion: matched rows with declared complete common numeric feature dictionary, human_outcome and prediction; QR linear least squares. Report coefficient differences and sign reversal. No causal inference or source-specific Bisbee reanalysis.
- fixed_frame_replay: full known outcome frame with one frozen prediction per unit, fixed weight, label_counts, draws and seed. Common sampled labels without replacement, human-only and rectified point-error curves, no i.i.d. confidence interval. Not a reconstruction of Krsteski's exact Table 2 or training allocation.

All are callable through the same CLI. Source datasets and prospective independent outcomes are still essential for actual validation.

## Fixed finite-frame design estimator (SRS without replacement)

The operation `fixed_frame_design` is a fixed-weight generalized difference estimator, not adaptive PPI++. Supply a complete `frame` of unique unit IDs and frozen predictions, `labels` with unique sampled IDs and human outcomes, `weight` in [0,1], and `design` attestations: `complete_frame_attested`, `srs_without_replacement_attested`, `weight_frozen_before_sampling`, and `predictions_frozen_before_sampling`. All must be true. The labels must be drawn by simple random sampling without replacement; purposive public retrieval is not eligible.

For N frame units, n sampled labels, fixed prediction f and weight w, let r=y-wf. The estimate is w times frame mean(f) plus sample mean(r). Estimated design variance is (1-n/N) times sample variance(r)/n. See [Sample Surveys, Chapter 6, Simple Random Sampling](https://homepages.ecs.vuw.ac.nz/~rarnold/STAT392/SampleSurveysBook/_book/simple-random-sampling.html). A census returns the observed mean and zero design variance; a zero sample residual variance otherwise does not imply known truth. No confidence interval is emitted. There is no design-independent validity claim for stratification, clustering, unequal probabilities or adaptive tuning.

The executable oracle test enumerates every possible sample for a five-unit frame and compares mean estimates and average estimated variance to the exact sampling distribution. This is numerical assurance only, not a replication of Krsteski or PPI++ empirical results. Use the existing mathematical evaluation CLI with the operation and fields above.

## Same-label scalar PPI++ (source-specific mean estimator)

The existing `ppi_interval` operation accepts `tuning_mode: "SAME_LABEL_PPI_PLUS_PLUS"` as an explicit opt-in. Unlike the independent-pilot option, it estimates the unconstrained tuning weight on the same labeled sample used for inference, using pooled labeled and unlabeled prediction variance. See [Angelopoulos, Duchi and Zrnic, PPI++ v2, Example 6.1 and Algorithm 2](https://arxiv.org/html/2311.01453v2). Supply the normal labeled and unlabeled rows and design metadata, with `tuning_rule_predeclared: true` in place of a frozen weight attestation; omit `weight` and `tuning`. All independent i.i.d., same-target, frozen-predictor and provenance attestations remain mandatory. In particular, selecting the rule after seeing outcomes or using the outcomes to train the predictor is not authorized by this operation.

For labeled outcomes y and predictions p, unlabeled predictions u, n labeled and N unlabeled units, the estimated weight is Cov(y,p)/[(1+n/N) Var(p pooled with u)]. The center is mean(y)+weight*(mean(u)-mean(p)). The asymptotic variance estimate is Var(y-weight*p)/n + weight^2*Var(p pooled with u)/N. All empirical moments divide by their sample size, with no clipping of negative or above-one weights. Constant pooled predictions fall back to weight zero. A zero estimated variance suppresses the interval. This is asymptotic, not a finite-sample unbiasedness or guaranteed coverage/gain claim. Independent pairwise-difference arithmetic tests exercise the public dispatcher, including out-of-range weights, unequal sample sizes, degenerate predictions and rejected designs. No finite-frame, clustered, weighted, adaptively sampled or general M-estimator claim follows. No original experimental data or external providers were used.

## SocSci210 source-defined metrics

`socsci210_evaluate` implements the two metrics stated in [Kolluri et al., v1 §3.2](https://arxiv.org/html/2509.05830v1). Supply one matched observed/predicted numeric response per `unit_id`, with `study_id`, `condition_id`, `outcome_id`, `human_outcome` and `prediction`. Make unit IDs unique across studies and repeated participant responses. The design must include `holdout_predictions_attested: true`, dataset and model revisions, split ID and provenance. The source defines normalization using the observed ground-truth range for the specific condition/outcome, individual accuracy as one minus the normalized response-level MAE averaged within study then across studies, and distribution distance as normalized empirical W1 averaged across cells within study then across studies. This implementation preserves the separate aggregations and flags predictions outside observed extrema rather than clipping. Constant ground-truth ranges fail closed; source code for the authors' degenerate-cell policy was not established. Independent CDF-integration tests verify W1, including unequal cell sizes and study weighting.

The [published dataset](https://huggingface.co/datasets/socratesft/SocSci210) exposes participant, task and condition split mappings. The public dataset viewer reports 2,901,390 rows and approximately 1.45 GB; its displayed study_id class count is 185, whereas the paper reports 210 studies. This discrepancy must be reconciled against versioned source files, not silently treated as a completed replay. The [project repository](https://github.com/akaashkolluri/socrates) links models and notes use of LLaMA-Factory for fine-tuning; the repository listing inspected did not provide a standalone original evaluator. No full dataset download, training or model prediction replay has been executed in this session. Dataset row IDs, held-out split membership and model provenance must be verified independently. The metrics are executable, but no empirical fidelity or source reproduction claim is authorized.
