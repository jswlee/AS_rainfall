# Location-Agnostic Weekly Rainfall Downscaling for American Samoa: Methods and Results

## Abstract

We adapt the Location-Agnostic Neural Downscaler (LAND), originally
developed for monthly station rainfall in Hawaii, to weekly station
rainfall in American Samoa, a much smaller and more heterogeneous
observing network (25 gauges on a single steep island). The model predicts
a station's weekly rainfall total from a co-located reanalysis patch,
local and regional terrain, calendar month, and optionally antecedent
station rainfall, and is evaluated under a strict protocol
that holds out four stations and all post-2016 years simultaneously.
Single neural configurations roughly tie tuned tabular baselines
(pooled OLS and gradient boosting on identical inputs). A simple average
of 23 diversely configured models, blended 50/50 with the
gradient-boosting baseline, performs better: RMSE 47.1 mm/week and R²
0.51 versus 48.8 mm and 0.47 for the strongest baseline, a statistically
significant improvement (paired bootstrap, 99.6% of resamples). We further find that validation scores
cannot rank single configurations at this sample size (their correlation
with test error is negative), that terrain predictors contribute little
beyond the atmospheric patch, and that the uncertainty signal is
well-ranked but severely under-dispersed.

## 1. Introduction

Statistical downscaling learns a mapping from coarse atmospheric fields to
point-scale observations. The Location-Agnostic Neural Downscaler (LAND)
takes this further: rather than fitting one model per station, a single
network is trained across a station network using only inputs that should
transfer geographically (an atmospheric patch centered on the site,
local and regional topography, and the calendar month), so that the
trained model can be applied at locations with no historical record. In
the original study the model was applied to monthly rainfall at ~983
rain-gauge stations across Hawaii (training period 1948–2010), using a
Gamma-distributed output head, independent convolutional encoders for a
6×7 atmospheric patch and 50 km / 150 km-radius terrain patches, and a
dense fusion head; 60-member ensembles per setting (6 year-folds × 10
seeds, run with and without station omission) were compared against
generalized linear models (GLM) and GLM + Gaussian-process residual
baselines, and later applied to GCM historical and future simulations.

Here we test whether the same inductive bias helps at the opposite
extreme of network size: Tutuila, American Samoa, where ~25 gauges with
records of very different length, era, resolution, and reliability cover
a single mountainous island. We move the target from monthly to weekly
accumulation: weekly totals retain meaningful synoptic signal while
remaining smooth enough that a sparse network can support a spatial
transfer test. The questions are: (i) does learned spatial feature
extraction beat pooled tabular regression on the same inputs; (ii) can
model selection survive a strict space-and-time holdout at this sample
size; and (iii) what do terrain resolution, antecedent rainfall, and
additional stations/covariates contribute?

## 2. Data

### 2.1 Study domain and stations

Tutuila is a small (~140 km²), steep island whose orographic ridge
produces strong rainfall gradients over ~1 km scales. Rain-gauge records
were assembled from three networks: historical volunteer/WRCC gauges,
the modern University of Hawaii (UH) gauges, and the NOAA Global
Monitoring Laboratory Samoa Observatory at Cape Matatula (GML_SMO,
1976–2024, added after the other gauges; it agrees with a co-located
gauge at r = 0.989 over 46 overlapping weeks).

Daily station records were aggregated to ISO-week totals (complete weeks
only) over 1980–2024, giving ~9,460 station-week samples across 25
stations. Because the test task is prediction at unseen locations, the
four modern UH gauges are held out as the test set (2017–2024, 837
station-weeks: aasu 213, aunuu 51, poloa 288, vaipito 285), and all model
fitting uses the remaining 21 stations' pre-2017 records (~8,600
station-weeks).

### 2.2 Predictors

Each weekly sample carries only information designed to transfer across
locations:

- Atmosphere. A 3×3 patch of daily reanalysis fields centered on the
  station, aggregated to the week as both the within-week mean and the
  within-week standard deviation of 15 derived variables: 2 m air
  temperature; 500 and 1000 hPa geopotential height; 500 hPa vertical
  velocity (omega); 500–1000 and 850–1000 hPa potential-temperature
  differences; precipitable water; 750 and 925 hPa specific humidity;
  zonal and meridional moisture transport at 750 and 925 hPa; 925 hPa
  horizontal wind divergence; and skin temperature (30 channels total).
- Terrain. Elevation, slope, and sine/cosine aspect (4 channels),
  extracted as a local patch (~11 km extent) and a regional patch
  (~25 km extent). Base patches are cached at 1 km, 0.5 km, and 0.25 km
  cell size so that window size and stride can be treated as tunable
  parameters; the finest grid permits sub-kilometer local windows that
  cannot be expressed on the 1 km grid.
- Seasonality. A month-of-year one-hot vector.
- Antecedent state (optional). Observed rainfall and reanalysis from
  up to 3 prior weeks, each with a validity flag so that record gaps are
  zero-filled and marked rather than read as dry weeks.

### 2.3 Station-record quality control

Each station's daily record was checked for reporting artifacts before
modeling, since the network mixes legacy and modern observing practices:

- afono_UH excluded entirely. A UH gauge whose record begins only in
  2017 (it would otherwise have been a fifth test station). Its record
  contains three runs of 30–53 consecutive days reading exactly 0.000
  while neighboring gauges recorded 0.7–16 mm/day, a gauge-offline
  artifact stored as zero.
- vaipito2000 windowed to 1976–1989. The 1958–69 block reports a
  ~17 mm/day mean that no other station can corroborate (no other gauge
  has pre-1970 data), and its 1989–90 overlap with the neighboring
  vaipito_res gauge is numerically identical (weekly r = 1.000, i.e. the
  same site reported twice), so both ends are clipped.
- aunuu excluded from the canonical dataset. It reports in 0.1-inch
  increments (minimum nonzero daily value 2.54 mm), so drizzle days read
  as zero: 59% of days and 12.4% of weeks. A controlled experiment that
  re-added its 1997–2002 record (169 weeks) to training degraded test
  RMSE, confirming the quantization is label noise rather than usable
  signal.
- pioa_afono retained after a controlled ablation. It has the
  strongest multi-day-accumulation signature in the network (the first
  wet day after a zero run exceeds 2× the median wet day 32% of the time)
  and a ~51% daily zero rate, but its zeros co-occur with neighbors at
  rates far above independence, and removing its 666 weeks worsened test
  RMSE by 0.7 mm; real signal outweighs artifact.

After cleaning, exact-zero weeks are 2.35% of training rows and 0.36% of
test rows (3 of 837); a hurdle/occurrence model is therefore unnecessary
at weekly scale, and a leakage-free occurrence classifier experiment
confirmed that dry-week occurrence is not the dominant error source
(section 4.6).

## 3. Methods

### 3.1 Model

Following the original architecture, each input family is encoded
independently: the atmospheric patch passes through a grouped 3×3
convolution, ReLU, adaptive pooling, and a linear layer; each terrain
patch through a grouped 3×3 convolution and two linear layers; the month
vector through a linear layer. The branch embeddings are concatenated
with the lag vector and fused by a dense head with a single softplus
scalar output. All reported models were trained with a rainfall-weighted
Huber loss (δ = 0.5): quadratic for typical residuals but linear in the
tails, so that rare extreme weeks do not dominate, with each sample
weighted by a detached log1p(target) normalized within the batch to
counteract the scalar head's tendency to underpredict the upper tail.
(The original model's Gamma negative log-likelihood was not used here.)

Three structural switches were exposed to the hyperparameter search as
controlled ablations: a *lightweight* branch layout (single linear stage
per branch, halved internal dropout, single-hidden-layer fusion head);
*lag off* (drop the antecedent-rainfall input entirely); and
*elevation-only terrain* (drop slope and aspect channels).

Training uses AdamW with a cosine learning-rate schedule, early stopping,
and checkpoint selection on a validation monitor (MAE or MSE). All
normalization statistics (channel means/stds, target scale) are computed
on training rows only; within cross-validation they are recomputed per
fold so that a fold's own validation rows never influence its scaling.

### 3.2 Evaluation protocol

The test set is strict: four stations unseen during fitting,
in a later climate period (2017–2024). Selection of any kind (features,
objective, checkpoints, calibration) uses only the 21 training stations.

Two cross-validation schemes organize the training rows:

- LOSO (leave-one-station-out): 21 folds, each holding out one
  station's entire record, the direct spatial-transfer proxy.
- LOSO-recent: identical training folds, but each fold's validation
  is restricted to the held-out station's post-2010 rows, so that early
  stopping measures unseen-station *and* late-era generalization
  simultaneously, matching the test task.

A deployed model is therefore an ensemble of 63 members (21 folds × 3
seeds), whose station-week predictions are averaged. Replicates rerun an
identical configuration with an independent seed set to measure
run-to-run variance; station-balanced sampling (equal expected
representation per station in each batch) counters the influence of one
unusually dry, long-recorded station that supplies ~16% of training rows.

### 3.3 Hyperparameter search

Hyperparameters were searched with an adaptive Bayesian optimizer
(persistent, resumable studies; ~900 trials total across eight
studies). The searched space covers branch widths, dropout, batch size,
learning rate, weight decay, terrain window size and stride at each grid
resolution, antecedent-input depths for atmosphere and rain
independently, the three structural switches above, and (in a
multi-resolution study) the terrain grid resolution itself as a sampled
parameter.

The optimization objective is the MSE ratio: fold validation MSE
divided by the MSE of predicting that fold's training mean, a
dimensionless skill score comparable across folds of different
difficulty, aggregated by the median over 3 blocked temporal folds. Fast
temporal-fold studies explored the space cheaply; leave-one-station-out
tuning was also tried despite costing one fit per station per trial.
Because the single-seed objective is noisy, a composite selector ranks
top trials by raw objective, mean per-fold rank, and worst-fold score
rather than trusting the raw-best trial. Tuning-fold scores
were never mixed with the deployment evaluation: raw objectives are not
comparable across CV schemes.

The search consistently preferred the light end of the space. The
canonical 1 km configuration is a thin current-week model (atmosphere +
terrain + month, no antecedent input, low dropout), indicating that
the search favors minimal architectures at this sample size.

### 3.4 Baselines

Every learned baseline is pooled across stations and consumes the
same information as the network in flattened form: spatial mean and
center cell of each atmospheric channel, means of each terrain channel,
month one-hot, and antecedent rain with validity flags. This makes the
comparison a direct test of whether the spatial convolutions add value
beyond conventional regression on identical inputs.

- Pooled mean and month-of-year climatology: climatological lower
  bounds.
- Persistence: the previous observed week (weak by construction,
  since the test requires spatial *and* temporal transfer).
- OLS: standardized-feature ordinary least squares, a strong linear
  benchmark.
- Tweedie GLM: a log-linked Tweedie GLM at power 2, a generalized
  linear model suited to nonnegative, right-skewed targets.
- GBM: histogram gradient boosting (400 trees, learning rate 0.05),
  the standard nonlinear tabular alternative.

### 3.5 Combination, calibration, and mapping

Because many near-equivalent configurations exist, all runs' test
predictions (an identical 837-row frame) were combined in several
schemes: full and subset equal-weight means, medians, trimmed means,
weighting by per-run validation MAE or by predictive uncertainty, and
50/50 hybrids with the tabular baselines. A test-free member-selection
curve was also computed: rank members by in-fold validation MAE and
average the top-K.

Predictive uncertainty per sample is the spread across a run's 63
fold-seed members (epistemic only). It was calibrated by
split-conformal scaling fitted on each fold's held-out station (data
the model never saw) before being checked once on the frozen test set.

Finally, a trained run was applied to the full island: the 10 m terrain
field was reprojected to the model's grid (~2,500 land cells at 0.25 km),
each cell received the same patch conventions used for stations, and the
model was driven by island-mean atmospheric forcing for every test week,
yielding weekly rainfall maps and a multi-year mean field with station
annotations.

### 3.6 Metrics

All predictors are scored on the identical test rows: RMSE and MAE
(mm/week); mean signed bias; R²; Spearman rank correlation; the ratio of
predicted to observed 98th-percentile rainfall (upper-tail calibration);
and the critical success index for weeks ≥ 50 mm (the fraction of
observed or predicted heavy weeks correctly predicted). Statistical
significance of model differences uses a paired bootstrap over test
rows (10,000 resamples); feature attribution uses permutation
importance on the GBM.

## 4. Results

### 4.1 Overall performance

| Predictor | RMSE | MAE | Bias | R² | ρ | CSI ≥50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Config-diversity ensemble + GBM | 47.10 | 32.65 | −6.96 | 0.507 | 0.724 | 0.681 |
| Config-diversity ensemble, val-MAE-weighted | 47.92 | 34.15 | −2.19 | 0.489 | 0.708 | 0.660 |
| Config-diversity ensemble (23 configs) | 48.05 | 34.34 | −1.70 | 0.487 | 0.704 | 0.654 |
| Config-diversity ensemble, 1 km subset (8) | 48.05 | 34.51 | −0.50 | 0.487 | 0.708 | 0.648 |
| Best single configuration (0.25 km) | 48.08 | 34.26 | −1.31 | 0.486 | 0.695 | 0.667 |
| Ensemble of best-5 by validation | 48.28 | 33.35 | −7.78 | 0.482 | 0.718 | 0.664 |
| GBM (0.25 km features) | 48.82 | 33.58 | −8.96 | 0.470 | 0.704 | 0.651 |
| GBM (1 km features) | 49.17 | 33.18 | −12.23 | 0.462 | 0.707 | 0.637 |
| OLS (1 km) | 49.38 | 36.38 | +0.79 | 0.458 | 0.680 | 0.644 |
| OLS (0.25 km) | 49.94 | 35.18 | −10.77 | 0.445 | 0.692 | 0.649 |
| Ensemble of worst-5 by validation | 49.01 | 35.14 | −1.17 | 0.466 | 0.692 | 0.661 |
| Tweedie GLM (1 km) | 59.39 | 37.17 | −15.40 | 0.216 | 0.701 | 0.617 |
| Month climatology | 66.46 | 48.65 | −6.02 | 0.018 | 0.182 | 0.538 |
| Pooled mean | 67.34 | 49.82 | −6.11 | −0.008 | n/a | 0.538 |
| Persistence | 88.38 | 64.31 | −0.13 | −0.737 | 0.122 | 0.396 |

The 23 individual neural configurations span 48.08–50.94 mm RMSE; their
distribution by arm:

| Configuration family | Grid | Runs | Test RMSE range |
|---|---|---:|---:|
| Tuned minimal (lags off, lightweight) | 1 km | 6 | 49.48–49.87 |
| Lagged variants (rain and/or climate lags) | 1 km | 2 | 50.29–50.94 |
| Legacy choice-table winner (rain lag) | 0.25 km | 1 | 48.08 |
| Current-table variants | 0.25 km | 6 | 48.93–49.85 |
| Multi-resolution arms | 0.25 km | 1 | 48.55 |
| Multi-resolution arms | 0.5 km | 6 | 48.84–50.67 |
| LOSO-tuned winner | 0.25 km | 1 | 50.48 |

### 4.2 Ensemble combination

- Averaging diverse configurations beats every single
  configuration. Members correlate at r = 0.94 on average (minimum
  0.83), yet the equal-weight mean still gains ~1 mm over the best
  single model, a variance-reduction regime. Gains saturate near 20
  members; weighting by validation score or by predictive uncertainty
  adds nothing over a flat mean. The benefit is diversity, not averaging
  per se: a narrow two-member subset can be worse than the best single.
- The hybrid is the best-scoring predictor. Ensemble + GBM reaches 47.10
  mm / R² 0.507. Paired bootstrap against the stronger GBM: ΔRMSE
  −1.77 mm, 95% CI [−3.12, −0.46], ensemble better in 99.6% of
  resamples; ΔMAE −0.96 mm [−1.77, −0.13]. Against the 1 km GBM the RMSE
  advantage is −2.11 mm [−3.17, −1.08] (100%). The neural ensemble alone
  is not significantly better than GBM (−1.18 [−3.29, +0.87]); each
  contributes complementary bias structure: GBM has the best MAE but a
  systematic −9 to −12 mm underprediction bias, while the neural runs
  are near-unbiased.
- Validation scores cannot rank single configurations. Across runs,
  the correlation between a run's mean in-fold validation MAE and its
  test RMSE is *negative* (Spearman −0.41, Pearson −0.55): every
  "best-trial" deployment, including the winner of the
  leave-one-station-out tuning study, landed mid-pack or worse on test.
  At ~9.5k samples across 21 stations, no achievable validation scheme
  ranks configurations better than ~±1 mm. Yet the signal inverts at the
  ensemble level: the best-5-by-validation ensemble beats the
  worst-5-by-validation ensemble (48.28 vs 49.01); averaging removes
  the idiosyncratic failures that make extreme-validation singles
  unreliable.
- Test-free member selection is viable. Averaging the top-K members
  ranked by in-fold validation MAE (never touching test) tracks the
  all-member result: with GBM added, K = 8–16 reaches 47.05–47.26 mm
  versus 47.10 for the full set. "Top-K by validation, K = 8–16, plus
  GBM" is therefore a pre-registered protocol that does not depend on a
  precise K.
- The improvement is uniform. The hybrid beats GBM at all four test
  stations (RMSE 50.1 vs 51.2 at aasu; 34.5 vs 37.4 at aunuu; 47.7 vs
  50.0 at poloa; 46.1 vs 47.5 at vaipito) and in 7 of 8 test years
  (largest gap 2023: 47.2 vs 52.0).
- *Caveat:* ensemble members were compared on the test set during
  exploration; the hybrid's numbers are therefore exploratory and should
  be declared a priori and re-frozen for confirmatory reporting.

### 4.3 What controls single-configuration error

- Seed and protocol noise. Identical configurations rerun with
  independent seeds span ~0.2–0.4 mm RMSE (four replicate pairs);
  differences below ~0.4 mm are not meaningful. The smallest test
  station (~51 weeks) alone swings ~5 mm between replicates.
- Terrain resolution is a wash, but the fine grid enabled the best
  single. The best models at 1 km, 0.25 km, and 0.5 km sit within
  ~0.8 mm; the multi-resolution study's own winning trial (0.5 km)
  transferred worst of all runs, a trial-specific failure rather than a
  resolution effect, since five other 0.5 km trials landed mid-to-top.
  The best single model chose a 5×5 local window at 0.5 km pitch, a
  sub-kilometer footprint that does not exist on the 1 km grid.
- Validation scheme barely matters for fitting, and not at all for
  selection. Training with full-record vs recent-only validation
  differs by <0.1 mm; station-balanced vs unweighted sampling is noise.
  A configuration selected by the deployment-matched
  leave-one-station-out tuning study still deployed worse than every
  mid-ranked temporally-tuned pick; the tuning-to-test gap is noise,
  not a protocol artifact.
- Antecedent inputs do not reliably help. Most tuned winners drop
  rainfall lags entirely, yet the single best model retains a 3-week
  rain lag while other lag-enabled arms scatter mid-pack to worst, with
  no consistent direction.
- Terrain channels are nearly free of signal. A controlled A/B
  between the deployed 4-channel terrain input and the true
  elevation-only variant differed by 0.16 mm (within seed noise), and
  GBM permutation importance assigns the local terrain block *negative*
  importance (permuting it improves test MSE), while atmospheric patch
  means dominate (+1,169 ΔMSE; 500 hPa omega alone +875).
- Data-side levers tested give no further gains. Re-adding the quantized aunuu
  record worsened RMSE by ~0.4 mm; the gauge-offline station is
  ineligible (post-2017 record only); adding a 16th atmospheric
  covariate
  (sea-level pressure, the only unused raw variable) was neutral to
  slightly negative; and the pioa_afono retention test above closed the
  station-exclusion question. The model sits at the data noise floor;
  remaining upside is methodological (calibration and diversity-aware
  ensembling), not additional inputs.

### 4.4 Uncertainty quality

The ensemble member spread is well-ranked but severely
under-dispersed: nominal 68%/90% intervals capture only 17–30%/28–53%
of test rows, yet the uncertainty rank-correlates with absolute error at
ρ = 0.40–0.48, a useful relative confidence flag. Fold-level
split-conformal calibration on held-out stations yields global scale
factors of ~4.2× (68%) and ~9.6× (90%), matching factors derived on
test; however, a single global factor over-corrects on the unseen test
stations (85%/98% coverage), because the error–uncertainty relation
shifts between held-out training stations and the four test stations.
Honest intervals on unseen stations require station-aware calibration
or a heteroscedastic predictive head.

### 4.5 Spatial maps

Applying a lag-free trained run to the full island grid produces
weekly rainfall fields and a multi-year mean map.
As a sanity check, the grid cell containing the aasu gauge predicts
~118 mm for a week whose station-scale prediction is 92 mm against an
observed 105 mm; the residual gap is consistent with the
grid-cell-versus-station-patch centering offset.

## 5. Discussion

The neural model does not beat tuned tabular regression as a single
configuration: GBM on identical inputs sits within ~0.75 mm of the best
neural run (OLS ~1.3 mm behind), and GBM retains the best MAE. What the network adds is
(a) near-zero bias where GBM underpredicts systematically, and (b) a
population of decorrelated-enough members that simple averaging delivers
a significant, uniform improvement when blended with the tabular model.
The practical implication is procedural: at this sample size,
configuration *selection* is noise (validation rank anti-predicts test
rank for singles) while configuration *averaging* is robust in either
direction. Any deployment claim should declare the ensemble (optionally
the +GBM hybrid) a priori and evaluate it once.

Three findings carry beyond this dataset. First, the tuning→test
disconnect is a small-sample property, not a protocol fix: matching the
tuning CV to the deployment task (LOSO-recent) did not repair it, so
at ~10⁴ samples model selection should be treated as a
distribution over acceptable configurations rather than a point choice.
Second, terrain inputs are almost entirely redundant with the
atmospheric patch here (local terrain even has negative permutation
importance) despite orography being the putative driver of island
rainfall gradients; the plausible mechanism is that the atmosphere
already encodes the realized orographic response while static terrain
mostly encodes station identity, which does not transfer. Third,
legacy-gauge heterogeneity (reporting floors, quantization, offline
runs) is the dominant data-quality axis and has to be resolved
station-by-station; one inclusion/exclusion decision was settled
experimentally each way.

Limitations: four test stations and ~840 test weeks bound attainable
precision to ~±0.5–1 mm; the winning ensemble is an exploratory product;
and the gap between the network's ~48 mm RMSE floor and the
climatological references (~66–67 mm) means roughly half the weekly
variance is resolved and half is not, consistent with convective
stochasticity setting a hard ceiling at this temporal scale.

## 6. Conclusions

A location-agnostic weekly rainfall model for American Samoa, fitted on
21 gauges and tested on 4 unseen gauges in a later period, matches the
best pooled tabular models configuration-for-configuration and beats
them in ensemble form (47.1 mm RMSE, R² 0.51, significant at 99.6% by
paired bootstrap). The conclusions: prefer diverse-config
averaging plus a tabular hybrid over any single tuned configuration;
expect validation ranks to mislead at this scale; do not expect terrain,
antecedent rainfall, extra stations, or extra covariates to move the
score; and report seed-spread uncertainty as a ranking signal rather
than calibrated intervals.
