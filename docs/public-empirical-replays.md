# Public empirical replays

Executed November 30, 2026. Downloads and code extraction were from public
source deposits. No raw source record was copied into this repository.

| Evaluation | Result | Scope |
|---|---|---|
| Bisbee et al. Table 1 | Reproduced all ten reported sample sizes, and recalculated the weighted 2012 null and two later gap distributions | Independent Python implementation of the authors' R calculation, using the original Dataverse inputs. This shows distortion in one hypothetical power analysis. Figures, original generation and other regressions remain open. |
| SocSci210 | Counted 210 studies and 2,901,390 responses across all 17 original Parquet shards. The supplied study membership is 170 seen and 40 unseen. | Two non-LLM baselines on a new participant-disjoint split within the 40 studies. The authors' fine-tuned model and exact participant assignments were outside this replay. |

For Bisbee, the independently implemented power calculation uses a noncentral
(t) distribution with (n-1) degrees of freedom and noncentrality
(sqrt{n}|delta|/sigma), where (delta) is the later estimated gap minus
the weighted 2012 gap. The two-sided R default uses the upper tail in this
calculation. The calculated integer thresholds were 129 vs 16 at 80% power
and 299 vs 35 at 99%, matching the authors' artifact.
[Dataverse](https://doi.org/10.7910/DVN/VPN481) ·
[Aggregate replay](../evals/bisbee-table1-results.json)

For SocSci210, the conditional median had 75.65% normalized individual accuracy
and 0.23994 distribution distance. Sampling the calibration distribution had
68.05% accuracy and 0.03461 distribution distance, where smaller is better.
Both scored 238,914 holdout responses in 801 condition/outcome cells. Two cells
with zero holdout response range were reported and excluded. An independent
participant split and evidently distinct predictive objectives explain why the
metrics move in different directions. These are within-study baselines that see
a calibration sample from each eligible cell. Avoid comparing them directly
with the paper's unseen-study model.
[Paper §3.2](https://arxiv.org/html/2509.05830v1) ·
[Pinned dataset](https://huggingface.co/datasets/socratesft/SocSci210/tree/048481111a4425ed83dc0eacf15f8431f252b21a) ·
[Aggregate replay](../evals/socsci210-public-results.json)

Run from a local Python environment after retrieving the licensed source inputs
to a private working directory. The Bisbee inputs are the prepared RDS and
2012 raw text named in `MS_Table1.R`; the SocSci210 inputs are all Parquet files
and `metadata/participant_mapping.json` in one local directory.

```bash
python evals/bisbee_table1.py path/to/anes_timeseries_2012_rawdata.txt path/to/ANES_LLM_combined.rds
python evals/socsci210_public_baseline.py path/to/socsci210
```

Bisbee uses pandas, pyreadr and SciPy. SocSci210 uses PyArrow and the existing
simulation evaluator. Results are empirical benchmark computations. They do
not validate Lead User recommendations or raise any simulation's evidence grade.

### SocSci210 source-style reference comparators

With seed `20261130` the public replay combined both participant halves in the 40 designated test studies for the reference comparators. It retained 482,568 public responses across 801 cells and omitted 74 responses across two constant cells. The continuous uniform benchmark gave expected accuracy 0.610361 and distribution W1 0.196399. The 100 within-cell bootstrap draws gave macro W1 0.013162. The published evaluator, exact draw schedule, repeated-person resampling convention and model outputs remain unaudited at this scale. The [aggregate receipt](../evals/socsci210-reference-comparators-results.json) preserves the dataset revision and seed.

### Bisbee Eq. (1) / Figure 3 original prepared-data reconstruction

`evals/bisbee_figure3.py` reconstructs the target-group by wave interaction regressions using the original Dataverse paired RDS. Across 82,830 prepared input rows, it fit 22 regressions and estimated 440 slope contrasts. The human and synthetic estimates had opposite signs on 129 contrasts. With CR1 and respondent-cluster degrees of freedom, 176 interaction p-values fell below .05. A separate QR fit in each source arm agreed with the pooled interaction differences to within 1.40e-12. The receipt includes input SHA-256, aggregate coefficients and uncertainty. This independently reconstructs the published specification. Exact comparison with the archived R/fixest run and the plotted source points remains open. [Aggregate results](../evals/bisbee-figure3-results.json)
