# FRP shear contribution study reproduction

This project implements Rasheed and Zainy’s cross-database validation and hierarchical errors-in-variables model using the supplied Zhao et al. Table S1 workbook and the original Wang et al. raw workbook. The response is the **FRP contribution to shear resistance, V_f in kN**. The study PDF supplies the method. The workbooks supply the observations and the source references.

The reconstruction runs all five validation regimes and the uncertainty analysis. The authors’ reconciliation files and executable code are mentioned in the paper’s data-availability statement, but I could not locate a downloadable copy on the article page. The original fold assignments, search grids, and several data-cleaning and benchmark choices are therefore reconstructed here. The paper reports 828 retained rows and 130 shared specimens. The explicitly documented rules below yield 835 retained rows and 168 unambiguous raw pairs. The local results are an independent protocol reproduction and will differ from the paper’s numerical tables. [Rasheed and Zainy, DOI 10.2478/cee-2027-0026](https://doi.org/10.2478/cee-2027-0026)

## Data attribution

- **DB-A** is the workbook accompanying Wang et al. (2023), deposited by Xingxing Zou. The workbook is included as published. [Mendeley Data, version 1](https://doi.org/10.17632/rhv5xcg7wf.1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **DB-B** is Table S1 from Zhao, Zhu, Xu, Chen, and Shi (2025). The workbook was extracted from the supplement and is included with its original contents. [Zhao et al. and supplementary materials](https://www.mdpi.com/2075-5309/15/11/1908) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The outputs in `results/` document the harmonisation and analysis performed by this project.

## Run the study

Use Python 3.13. The supplied DB-B workbook and the public DB-A workbook are already in [data](data/). On macOS, install `libomp` if XGBoost reports a missing OpenMP library.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m shear_study --jobs 6 --output results
```

A run trains all six learners in the nested folds and samples four chains in every Bayesian fit. To reproduce the delivered run, keep the default 4,000 retained draws and 1,500 burn-in sweeps per chain. Use a fresh output directory to preserve the delivered files. Set `--jobs 1` on a machine with fewer cores. The program records input hashes, package versions, and sampling counts in [summary.json](results/summary.json).

## Step-by-step implementation

### 1. Locate the experimental tables

Read the second sheet, `Raw Dataset - 442 Specimens`, in [Wang’s workbook](data/wang-2023-supplement.xlsx). The first sheet contains the filtered 315-specimen subset. Read the 455 numbered specimen rows from `Sheet1` in [Zhao’s Table S1](data/zhao-2025-table-s1.xlsx), extracted directly from the attached ZIP. The Zhao paper identifies Table S1 as its experimental dataset. The Cai et al. PDF describes residual shear resistance after fire, a different response and experiment population, and contributes no observations to this implementation. [Wang source data](https://doi.org/10.17632/rhv5xcg7wf.1) · [Zhao et al.](https://doi.org/10.3390/buildings15111908) · [Cai et al.](https://doi.org/10.1186/s40069-019-0358-8)

### 2. Recover provenance before filtering

In each workbook, forward-fill the reference and year within the specimen blocks. In Wang’s workbook the sparse `Ref.` column identifies the specimen block. The populated `Reference number` column at the end of the row is a bibliography index. Join the block references to their bibliography entries. The Zhao reference numbers resolve to [the extracted bibliography](data/zhao-references.csv). Every specimen retains its database, original worksheet row, specimen label, reference, year, and canonical programme ID. [Implementation](shear_study/data.py) · [Complete specimen audit](results/specimen_provenance.csv)

### 3. Harmonise units, missing values, and feature definitions

Convert Wang’s FRP modulus from MPa to GPa and its FRP ratio from a decimal fraction to a percentage. Keep beam dimensions and FRP thickness in mm, concrete strength and reinforcement strengths in MPa, the transverse steel ratio in percent, and fibre orientation in degrees. Use the concrete strength as tabulated by each source and retain its different definitions in the data lineage. Parse `/` as missing. Set missing stirrup yield strength to zero when transverse steel ratio is zero.

Use the paper’s configuration mapping (1 = U-jacket, 2 = side-bonded, 3 = fully wrapped). Encode the three configurations independently for the point models. When both FRP strip width and spacing equal 1 mm, mark a continuous sheet. Derive the model’s width-to-spacing ratio as `(rho_f_pct / 100) * bw / (2 * tf)` for every specimen, and retain the tabulated division for auditing. The latter produces a ratio of 40 for DB-B specimen Z6-Fab, compared with 0.998 from the FRP ratio. Apply a 0.0001 tolerance above one for rounding in the input percentages. This flags 15 DB-B ratios, which remain in the analysis. [Harmonisation code](shear_study/data.py) · [Data audit](results/data_audit.csv) · [Configuration cross-tabulation](results/configuration_agreement.csv)

### 4. Identify overlapping specimens by source and label

Use [the study crosswalk](data/study-crosswalk.csv) to link the source reports. Combine duplicate reference numbers and link repeated programmes across reports where the specimen series can be traced. Remove case and punctuation from labels and apply only the listed [study-specific label aliases](data/specimen-label-aliases.csv). Match the canonical specimen ID within the reconciled study or repeated series. Matching uses source references and specimen labels exclusively.

The transfer exclusion list contains all cross-source candidate IDs, including IDs with multiple rows in either source. Only one-to-one pairs enter the agreement statistics. V5 uses the subset of those pairs retained on both sides after the target and duplicate filters. [Candidate exclusions](results/transfer_exclusions.csv) · [One-to-one pairs](results/paired_specimens.csv)

### 5. Filter rows and quantify source discrepancies

Exclude a row when V_f is missing or nonpositive, since the regression models use its logarithm. Within each database, keep the first of any rows with identical harmonised model inputs and V_f. Geometry, group membership, and outcomes are preserved in the audit, including for excluded rows. This leaves 438 Wang rows and 397 Zhao rows. The Zhao workbook has 57 missing V_f values. The implemented duplicate key finds 4 Wang and 1 Zhao duplicates.

Use two-sample Kolmogorov–Smirnov tests for the eight distributions in Figure 2. For matched beams, report the equality rate, the median and 90th percentile absolute difference divided by the larger recorded magnitude, and the sample standard deviation of the log ratio. Compute target R² with each transcription as the reference, both overall and by agreement on measured web width and depth. [Harmonised rows](results/harmonised_data.csv) · [Distribution tests](results/distribution_shift.csv) · [Transcription statistics](results/transcription_agreement.csv) · [Target agreement](results/target_agreement.csv)

### 6. Construct the five validation regimes

| Regime | Training and evaluation |
| --- | --- |
| V1 | Run shuffled five-fold within-database CV in Wang and Zhao separately. |
| V2 | Run separate five-fold CV for Wang and Zhao using whole experimental programmes as groups. |
| V3 | Train on each database in turn and score on the other. Remove the identified shared IDs from both databases before fitting or scoring. |
| V4 | Pool the two harmonised databases and run five-fold CV by canonical experimental programme. Shared records remain in the same fold. |
| V5 | Fit once on the nonshared Wang rows and score twice on an identical set of matched physical beams, first as transcribed by Wang, then by Zhao. |

Use seed 42 for shuffled V1 folds. Use size-balanced scikit-learn `GroupKFold` for grouped folds, with its default unshuffled group assignment. The code checks programme separation in V2 and V4, and specimen separation between training and evaluation in V3 and V5. V3 can include distinct specimens from the same paper on opposite sides, consistent with the specimen-based exclusion in §5.1. The split CSV contains the record and programme IDs on both sides of every experiment. [Validation code](shear_study/validation.py) · [Split assignments](results/split_assignments.csv)

### 7. Tune the six learners inside the training partitions

For each outer training partition, use a separate five-fold grid search grouped by programme. Minimise mean squared error of ln(V_f) on the inner validation folds. Fit median imputation inside each pipeline. Fit standardisation for Ridge, SVR, and MLP inside the same pipeline. Refit the selected pipeline on the outer training partition and exponentiate its log predictions.

| Learner | Search grid |
| --- | --- |
| Ridge | Regularisation α ∈ {0.01, 0.1, 1, 10, 100} |
| RBF-SVR | C ∈ {0.3, 1, 3, 10}, ε ∈ {0.05, 0.15}, γ ∈ {scale, 0.01} |
| MLP | Two hidden layers, widths (32, 16) or (64, 32), α ∈ {0.001, 0.01, 0.1}. Adam with up to 1,000 iterations. |
| Random forest | 200 trees, maximum depth ∈ {5, 10, unlimited}, minimum leaf size ∈ {1, 3} |
| XGBoost and XGB-mono | Tree count ∈ {100, 300}, depth ∈ {2, 4}, learning rate ∈ {0.03, 0.10} |

Set positive XGB-mono constraints on `bw`, `d`, `tf`, `rhof`, and `Ef`. The other features are unconstrained. The paper specifies the learner families, log target, grouping, and monotonic variables. The grid, tuning criterion, seed 42 for stochastic models, and optimiser settings are reproducible choices for this implementation. The grid-search CSV records chosen settings and MLP convergence warnings. [Selected hyperparameters](results/grid_search.csv)

### 8. Score point accuracy and check extrapolation

Aggregate all held-out predictions in each regime and subset before computing R² on the kN and log scales. Compute the mean and median of predicted/measured, its sample coefficient of variation, and the fraction of overpredictions only for observed V_f ≥ 5 kN. Keep every positive target in R². Flag a test record if any observed feature lies outside its training partition’s observed min/max or if a binary feature has an unseen value. Report the training-range feature names and scores inside and outside the range in both transfer directions. [Point metrics](results/point_metrics.csv) · [Per-specimen predictions](results/point_predictions.csv) · [Extrapolation metrics](results/transfer_range_metrics.csv)

### 9. Specify the hierarchical errors-in-variables model

Use the six log predictors in Table B1 (web width, depth, shear span/depth, concrete strength, FRP modulus, FRP ratio). Use the transverse steel ratio, full-wrap and side-bonded indicators with U-jacket as the reference, and the 45° indicator as directly observed covariates. Centre and scale the predictors using only the relevant training rows. Learn a programme random intercept with standard deviation τ and a within-programme residual with standard deviation σ on the log-kN scale.

Use the paper’s Table 3 log-scale transcription SDs of 0.001, 0.016, 0.069, 0.093, 0.241, and 0.059 in predictor order. Divide by the training-fold scale of each log predictor before forming the diagonal measurement-error covariance. Use target transcription SD 0.121 as a separate additive component. These published constants were estimated from the paper’s source compilations. Keeping them fixed reproduces §6.1, and the grouped calibration is conditional on those constants. The agreement statistics in Step 5 are exported independently, since the reconstructed pairing differs from the paper’s pairing.

Use priors N(0, 25) for the intercept, N(0, 1) for each standardised coefficient, N(0, 1.5²) for the latent standardised logs, and inverse-gamma(shape 2, scale 0.5) for σ² and τ². [Bayesian implementation](shear_study/hierarchical.py)

### 10. Sample the joint posterior and check convergence

A Gibbs sweep samples the latent error-free log response, regression coefficients, programme offsets, latent predictor block, and both variance components. The latent response update represents the separate target transcription error while preserving an inverse-gamma conditional for σ². Draw programme effects on the unit scale given τ and rescale them for the conjugate variance update. Factor the shared latent-predictor precision once per sweep and apply it to all observations.

Fit four independently seeded chains. Each keeps 4,000 draws after 1,500 burn-in sweeps. Fit the companion model on the pooled data with both transcription error components set to zero, keeping the same predictors and priors. For each fit, check rank-normalised split R-hat, bulk and tail effective sample sizes, and Monte Carlo standard error. Compute ICC as τ²/(τ² + σ²) for each draw. [Posterior diagnostics](results/mcmc_diagnostics.csv) · [Variance decomposition](results/variance_decomposition.csv) · [Full posterior draws](results/posterior_draws.npz)

### 11. Validate prediction intervals on unseen programmes

Refit the HB-EIV model inside each V4 training fold. For each posterior draw, condition on the measured test inputs, propagate their transcription error, draw a new random effect per unseen programme and independent within-programme and target transcription residuals. Exponentiate the predictive distribution to kN. Export the posterior predictive mean, equal-tailed 90% and 95% intervals, and the 5th percentile as the characteristic V_f. The 90% interval uses the 5th and 95th percentiles. Compute empirical coverage, the median ratio of upper to lower bound, and how frequently observed values fall below the predicted 5th percentile. [Per-specimen predictive intervals](results/predictive_intervals.csv) · [Calibration data](results/interval_calibration.csv)

### 12. Compare unfitted design equations and explain the fitted model

Compute nominal FRP contributions from the ACI 440.2R-17 effective-strain equations and a nominal CFRP-form fib Bulletin 14 benchmark, with d used for the unrecorded effective FRP depth. Use the available concrete strength in each source, measured FRP values, and a 45° crack angle. Treat U-jackets and side bonds as unanchored where anchorage is unreported. The ACI calculation uses an active bond length and a nonnegative bond-reduction factor. The fib calculation uses the rupture strain expression for full wraps and the lower of the rupture and debonding expressions for partial wraps. The benchmarks are unfitted and use no strength or environmental reduction factors. The inputs are insufficient to reconstruct all material-specific code branches or the original benchmarking script. [ACI 440.2R-17 §11.4](https://studylib.net/doc/27981776/aci-440-2r-17-guide-for-the-design) · [fib Bulletin 14 equations and nominal comparison](https://www.mdpi.com/2673-4109/2/4/47) · [Benchmark metrics](results/design_metrics.csv)

Use TreeSHAP on the log-prediction scale for the pooled held-out XGBoost predictions from V4. Tune and fit XGBoost separately to Wang and Zhao to compare their feature rankings, based on mean absolute SHAP values. Report Spearman’s ρ and Kendall’s τ for the two rankings. [SHAP rankings](results/shap_rankings.csv) · [Pooled out-of-fold SHAP values](results/pooled_oof_shap.csv)

### 13. Reconcile the reproduction against the paper

The paper describes 99 unique source studies for DB-A and 59 for DB-B, with 35 shared study references, and also reports 167 pooled programmes. Its listed study counts imply 123 distinct references if 35 are shared. Those counts measure different quantities or involve grouping information unavailable from the paper. The pooled programme count of 116 in this project follows the [local crosswalk](data/study-crosswalk.csv) and can be audited row by row.

The paper’s 130 pairs and V3 evaluation sizes of 231 and 262 also require different overlap or filtering rules. In the local run, the auditable crosswalk and aliases identify 181 candidate keys and 168 unambiguous pairs. A key can have multiple transcriptions. V3 evaluates 218 Zhao and 246 Wang specimens, and V5 evaluates 164 matched specimens in each transcription. All identifiers, ambiguous candidates, and exclusions are included in the outputs. R² and interval coverage below refer to the local study run. [Study paper, Tables 2–5 and §8](https://doi.org/10.2478/cee-2027-0026) · [Local data audit](results/data_audit.csv) · [Candidate exclusions](results/transfer_exclusions.csv)

## Results

### XGBoost point predictions

| Regime | Evaluation subset | n | Local R² | Paper R² |
| --- | --- | ---: | ---: | ---: |
| V1 | DB-A | 438 | 0.566 | 0.672 |
| V1 | DB-B | 397 | 0.332 | 0.694 |
| V2 | DB-A | 438 | 0.407 | 0.391 |
| V2 | DB-B | 397 | 0.154 | 0.216 |
| V3 | A → B | 218 | 0.054 | 0.213 |
| V3 | B → A | 246 | 0.153 | 0.211 |
| V4 | merged | 835 | 0.322 | 0.449 |
| V5 | curation A | 164 | 0.253 | 0.348 |
| V5 | curation B | 164 | 0.174 | 0.372 |

R² uses the original kN scale. The reported values in the last column come from Table 4. [Full scores for all six learners](results/point_metrics.csv) · [Paper, Table 4](https://doi.org/10.2478/cee-2027-0026)

The grid search logged 19 MLP iteration-limit warnings across the fold fits and refits. In transfer from Zhao to Wang the MLP’s R² was −5.58 × 10⁹ on the kN scale and −4.13 on the log scale. The largest error was an out-of-range prediction for A-133, where a measured 45.14 kN was predicted as about 60.1 million kN. This row alone contributed about 58% of the squared error in that evaluation. The predictions and scores retain this outcome. [Grid-search log](results/grid_search.csv) · [Per-specimen point predictions](results/point_predictions.csv)

### Hierarchical model on unseen programmes

| Quantity | Local result | Paper result |
| --- | ---: | ---: |
| Posterior predictive mean R² | 0.385 | 0.422 |
| Observed 90% interval coverage | 91.5% | 91.8% |
| Observed 95% interval coverage | 95.2% | 96.4% |
| Observed below predicted 5th percentile | 6.7% | 6.3% |
| Median 90% upper/lower ratio | 11.9× | 11.7× |
| Full-model programme ICC | 38.2% | 38.0% |

Across the two full fits and five outer-fold fits, the maximum rank-normalised R-hat was 1.0054. The smallest bulk and tail effective sample sizes were 1064 and 1900. [MCMC diagnostics](results/mcmc_diagnostics.csv) · [Paper, §§7.5–7.6](https://doi.org/10.2478/cee-2027-0026)

[Per-beam predictions and characteristic values](results/predictive_intervals.csv) · [Calibration figure](results/figures/05-predictive-calibration.png) · [All figures](results/figures/) · [Run metadata](results/summary.json)
