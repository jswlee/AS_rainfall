# LAND_AS: Weekly Rainfall Downscaling for American Samoa

`LAND_AS` adapts the Location-Agnostic Neural Downscaler (LAND) from
`LocationAgnosticNeuralDownscaling` to station rainfall in American Samoa.
The package supports three output heads on the same architecture:

1. `gamma`: distributional LAND head (Gamma NLL).
2. `huber`: scalar positive-rainfall model trained with Huber,
   rainfall-weighted Huber, or Tweedie-deviance loss.
3. `bern_gamma`: Bernoulli occurrence + Gamma amount hurdle head, used for
   the zero-inflated daily dataset.

The package is organized by pipeline stage: `s1_prepare` (raw data to dataset
NPZ), `s2_dataset` (splits, lags, normalization, CV folds, loaders),
`s3_model` (architectures, losses, metrics), `s4_train` (Optuna tuning and
LOSO ensemble training), and `s5_evaluate` (run evaluation, baselines,
cross-run ensembling, conformal calibration, island-wide mapping).

The purpose of this directory is to determine whether location-agnostic
spatial feature learning is useful for a very small, spatially heterogeneous
rainfall problem, and to compare it fairly against simpler climatological and
tabular baselines.

## 1. Scientific problem and evaluation protocol

The target is total weekly rainfall at a rain-gauge station. The model
receives only information that should transfer across locations:

- current-week atmospheric reanalysis around the station;
- local and regional topography around the station;
- calendar month;
- recent observed rainfall at the same station (optional, tuned off in the
  winning configs).

This is a downscaling problem because the model must infer a point-scale
station total from coarse atmospheric fields plus local geographic context.
It is also a spatial-transfer problem: the final test stations are absent
from model fitting.

### 1.1 The strict split

The test split is deliberately harder than random row splitting
(`config.py`, `s2_dataset/data.py::_station_roles`/`_split`):

- Training: all stations not in `config.TEST_STATIONS`, `year <= 2016`
  (21 stations after QC, ~8,600 weekly rows).
- Test: `aasu_UH`, `aunuu_UH`, `poloa_UH`, `vaipito_UH`, `year > 2016` —
  837 rows (aasu 213, aunuu 51, poloa 288, vaipito 285), identical across
  every run and baseline.
- Validation during training: leave-one-station-out (LOSO) over the 21
  training stations, one fold per station.

Test predictions therefore require generalization to both unseen locations
and a later climate period. No test sample is used for architecture
selection, objective selection, checkpoint selection, or calibration.

### 1.2 CV modes

`cv_folds(bundle, mode=...)` in `s2_dataset/data.py` builds the folds:

- `loso`: one fold per training station (21 folds); validation = all of the
  held-out station's rows.
- `loso_recent`: same folds, but validation restricted to the held-out
  station's years >= `LOSO_RECENT_YEAR_START` (2010), so early stopping
  measures unseen-station *and* late-era generalization like the test set.
  Train indices are identical to `loso`.
- `kfold`: station-grouped spatial k-fold.
- `temporal`: contiguous blocks of pre-2017 years held out; all stations
  appear on both sides. Cheap proxy for the space+time test task; used for
  tuning because LOSO tuning costs one fit per station per trial.
- `both`: LOSO + temporal folds.

## 2. Methodology

### 2.1 Data pipeline (`s1_prepare`, `s2_dataset`)

`LAND_AS.s1_prepare.prepare` runs the builders in `s1_prepare/`
(`load_raw.py` → `build_features.py` → `assemble_dataset.py`). It expects:

- station metadata: `raw_data/AS/station_locations.csv`
- daily station rainfall CSVs: `raw_data/AS/final_rainfall_per_station/`
- daily reanalysis NetCDFs: `raw_data/AS/climate_variables_daily_1980-2024/`
- terrain raster: `raw_data/AS/DEM/10m_tutuila_3band.tif`

Raw data is located at `<repo root>/raw_data/AS` (monorepo layout) or
`LAND_AS/raw_data/AS` (standalone layout) — whichever exists.

#### QC rules (`s1_prepare/config.py`)

Applied at load time by `load_daily_rainfall`; evidence in
`notebooks/00_qc_evidence.ipynb` (figures in `output/figures/qc_evidence/`):

- `afono_UH` is excluded entirely (`QC_EXCLUDE_STATIONS`): it recorded
  exactly 0.000 for 30-53 consecutive days in three runs (2022-08..10,
  2022-10..11, 2024-07..08) while neighbouring gauges recorded real rain —
  gauge-offline stored as zero. It was a test station, so its removal
  shrinks the test set to four stations and does not touch training.
- `vaipito2000` is windowed to 1976-01-01..1989-09-30
  (`QC_VALID_DATE_RANGES`): the uncorroborated 1958-69 block (no other
  station has pre-1970 data) and the 1989-90 overlap that is identical to
  `vaipito_res` (weekly r = 1.000 — the same site reported twice) are
  dropped.
- `aunuu` was excluded from the canonical build: it reports in 0.1-inch
  increments (min nonzero = 2.54 mm), so drizzle reads as zero (59% of
  days). It was re-included 2026-11-06 for a train-side augmentation
  experiment (section 3.4), which confirmed the exclusion was correct. The
  current `QC_EXCLUDE_STATIONS` holds only `afono_UH`, so rebuilding the
  canonical NPZ today would pull aunuu's 169 quantized weeks back in —
  keep `aunuu` in the exclusion list (or use `--out-tag`) unless the
  augmentation variant is intended. `pioa_afono` was audited as a third
  exclusion candidate and **retained** (section 3.4).
- `GML_SMO` (NOAA GML Samoa Observatory; 1976-2024) was added after the
  initial build — it was invisible because station discovery is
  metadata-driven and no `GML_SMO` row existed in
  `station_locations.csv`. Against the co-located `matatula` gauge over 46
  overlapping weeks: r = 0.989, mean abs diff 4.8 mm on ~48 mm means. It
  contributes 1,463 station-weeks and is the driest training station
  (37.7 mm/week vs 47-104 elsewhere), which is part of why
  `--balanced-stations` exists.

The canonical `weekly_dataset.npz` contains 25 stations (21 train + 4 test,
so 21 LOSO folds) and ~9,460 weekly samples. The previous snapshot is
preserved as `data/weekly_dataset_OLD.npz`. Named variants built with
`--out-tag`: `weekly_dataset_0p25km_aunuu.npz` (26 stations, 9,628 rows)
and `weekly_dataset_0p25km_aunuu_slp.npz` (same plus a 16th covariate).

`--daily` writes `data/daily_dataset.npz` instead: one sample per
station-day (69,384 rows), 15 current-day climate channels (no within-week
std block), `config.LAG_DAYS = 7` lag depth, ~43% dry days, 20 train
stations → 20 LOSO folds, 5,914 test rows.

#### Feature caches

`prepare()` caches station-centered feature files under
`LAND_AS/data/features/`:

- `reanalysis_daily.npz`: daily `3 x 3` patches for 15 derived atmospheric
  variables (temperature, heights, omega, theta differences, precipitable
  water, humidity, moisture transports, 925 hPa divergence, skin temp).
- `dem.npz`: local and regional terrain patches with 4 channels —
  elevation, slope, sin(aspect), cos(aspect). Max stored extents:
  local `11 x 11` @ 1 km, regional `25 x 25` @ 1 km; runtime crops are
  `(patch_size, stride_multiple)` drawn from `DEM_LOCAL_CHOICES` /
  `DEM_REGIONAL_CHOICES` in `s2_dataset/data.py`.

`--dem-cell-km` rebuilds the base patches at another resolution over the
same extents, writing tagged files (`dem_0p25km.npz` = 45x45/101x101 at
0.25 km; `weekly_dataset_0p25km.npz` etc.) instead of overwriting the 1 km
caches. A choice's effective spacing is `stride_multiple * dem_cell_km`.
Downstream stages select the dataset with `--dataset`.

#### Weekly assembly and runtime lags

Each weekly sample (complete ISO weeks only) contains:

- 15 weekly mean + 15 within-week-std atmospheric channels (30 total);
- month one-hot; weekly rainfall total; station DEM index; station, year,
  month, week-start metadata.

`load_data()` materializes `LAG_WEEKS = 3` prior weeks of observed rainfall
plus validity flags (missing lags are zero-filled and flagged, not treated
as observed dry weeks) and lagged reanalysis blocks. `climate_lag_weeks`
and `rain_lag_weeks` (0-3, tuned independently) select how much is actually
fed to the model; `use_lag=0` forces `rain_lag_weeks=0`.

Normalization uses the pre-2017 training split only; for CV,
`normalized_bundle()` rebuilds stats per fold (fold-local normalization,
written as `seed_<N>_normalization.json` next to each checkpoint). The
run-level `normalization.json`/`split.json` record the all-training-row
settings.

### 2.2 Model and losses (`s3_model`)

The model (`s3_model/model.py`) encodes each input family independently —
grouped `3 x 3` conv + pooling + linear for the atmospheric patch, grouped
conv + two linear layers for each DEM patch, linear for month — then fuses
them with the lag vector in a dense head. The original LAND uses the same
independent-branch design; this implementation adds the lag input and
adapts dimensions to weekly AS inputs.

Output heads (`model_type`):

- `gamma`: softplus → positive Gamma concentration + scale; point
  prediction = `concentration x scale`; Gamma NLL ignores exact-zero weeks
  (2.35% of train rows post-QC). `rainfall_weight=true` scales samples by
  detached `log1p(target)` normalized within the batch.
- `huber`: same trunk, one softplus scalar. `loss_type` selects `huber`
  (delta 0.5 default), `huber_weighted` (same detached `log1p` weight), or
  `tweedie` (compound Poisson-Gamma unit deviance; `p` estimated from the
  variance-mean power law at `p = 1.61 +- 0.13` weekly / `1.63 +- 0.11`
  daily by `scripts/estimate_tweedie_p.py`).
- `bern_gamma`: Bernoulli logit + Gamma (alpha, scale); point prediction
  `sigmoid(p) * alpha * scale`; for the daily dataset (~43% dry days),
  with fold-local `pos_weight = n_dry/n_wet` and `--lambda-bce`.

Architecture ablation switches (searchable in `--search-space broad`):

- `lightweight` (0/1): slimmer single-linear branches with `dropout/2`
  inside each and a single-hidden-layer fusion head.
- `use_lag` (0/1): 0 forces `rain_lag_weeks=0`, dropping antecedent rain.
- `dem_elev_only` (0/1): 1 sets `dem_channels=1` (elevation only).

`monitor: "mae"|"mse"` selects the early-stopping/checkpoint metric;
histories always record both val MAE and MSE.

### 2.3 Tuning and training (`s4_train`)

`tune.py` runs Optuna studies (SQLite-backed, resumable). Key flags:

- `--search-space core|broad|narrow`. `broad` searches model width
  (`climate_multiplier` 4-16, `dem_units` {16-96}, `month_units` {8-64},
  `hidden_units` {128-384}), `dropout` 0.1-0.7, `batch_size` 64-2048,
  `learning_rate` 1e-6..3e-3, `weight_decay`, `dem_size` 4-12, DEM crops,
  both lag depths 0..3, and the three ablation switches. `narrow` is the
  dem025v2-informed refinement (lags/elev-only fixed to winners, mid-size
  DEM windows, lr 3e-5..5e-4).
- `--opt-metric mse_ratio`: validation MSE divided by the fold's
  train-mean-climatology MSE — comparable across folds of different
  difficulty.
- `--cv-mode` and `--fold-agg median`: temporal 3-fold is the cheap search
  proxy; `loso*` is reserved for final training (21 fits per trial).
- `--dataset` is repeatable: passing two NPZs adds `dem_cell_km` to the
  search space (the `demres` study tuned across 0.25/0.5 km datasets).

`evaluate.py --study NAME` and `train.py --study NAME` apply a composite
robust-trial selector (raw objective + mean per-fold rank + worst-fold
score over the top trials) instead of the raw-best trial; `--trial N`
overrides. Do not compare raw objectives across `cv-mode` values.

`train.py` trains one model per CV fold per seed — 21 folds x 3 seeds = 63
checkpoints for the standard LOSO run — and writes an ensemble test
prediction. Key flags: `--study`/`--trial`/`--hyperparameters`,
`--cv-mode loso|loso_recent`, `--balanced-stations` (equalized per-station
sampling weight), `--seeds`, `--seed-offset` (independent seed sets for
same-config reruns), `--daily`, `--dataset`.

Runs trained before 2026-11-06 silently dropped tune.py's *derived*
overrides (`use_lag=0 → rain_lag_weeks=0`, `dem_elev_only=1 →
dem_channels=1`) — deployed models got full DEM channels / lag inputs even
when the trial had them off. `train.py` now re-applies them; the measured
impact was negligible (+0.16 mm RMSE for true elev-only on t62 — section
3.4) but config-level interpretation of older runs is confounded. Their
`hyperparameters.json` records what was actually trained.

Retained studies under `output/tuning/`:

| Study | Trials | Space | CV | Dataset |
|---|---:|---|---|---|
| `weekly_land_v3_huber_rw_temporal_broad` | 45 | broad | temporal | 1 km |
| `weekly_land_v3_huber_rw_recent_broad` | 30 | broad | loso_recent (1 fold/trial, 100 epochs) | 1 km |
| `weekly_land_v3_huber_dem025_temporal_broad` | 40 | broad | temporal | 0.25 km (old choice table) |
| `weekly_land_v3_huber_dem025v2_temporal_broad` | 40 | broad | temporal | 0.25 km |
| `weekly_land_v3_huber_dem025v3_temporal_narrow` | 300 | narrow | temporal | 0.25 km |
| `weekly_land_v3_huber_dem025v4_temporal_broad` | 80 | broad | temporal | 0.25 km |
| `weekly_land_v3_huber_demres_temporal_broad` | 300 | broad | temporal | {0.25, 0.5} km multi-res |
| `weekly_land_v3_huber_dem025_loso_broad` | 68 | broad | loso_recent | 0.25 km |

The canonical 1 km study's robust pick is trial 34 (`mse_ratio` 0.529):
`climate_lag=0, rain_lag=0, climate_multiplier=15, dem_units=32,
month_units=16, hidden_units=128, dropout=0.161, batch=512, lr=6.4e-4,
weight_decay=3.4e-4, dem_size=7, local_dem_cfg=1, regional_dem_cfg=4,
lightweight=1` — the tuner migrated to a thin current-week atmosphere +
terrain model with no antecedent-rainfall input.

### 2.4 Baselines (`s5_evaluate/baselines`)

All learned test baselines are pooled across stations, like LAND — the test
stations have no pre-2017 observations, so no legitimate per-station test
model exists. The flattened feature matrix mirrors the neural inputs:
patch-mean + center-cell of the 30 climate channels, means of the 4 local
and 4 regional DEM channels, month one-hot, rainfall lags + validity masks.
This is a fair test of whether the spatial convolutions add value beyond
conventional regression on identical information.

| Baseline | Predictor | Purpose |
|---|---|---|
| `pooled_mean` | pooled training mean | lower bound |
| `month_climatology` | pooled month-of-year mean | seasonal reference |
| `persistence` | lag-1 observed week | autocorrelation reference (weak under spatial+temporal transfer) |
| `ols` | StandardScaler + LinearRegression on flattened features | strong linear benchmark |
| `tweedie_glm` | Tweedie GLM, power=2 log-link | skew-aware statistical analog of the Gamma head |
| `gbm` | HistGradientBoostingRegressor (400 trees, lr 0.05) | pragmatic nonlinear tabular benchmark; competitive with the neural ensemble |
| `station_climatology` | held-out station's own in-sample month means | LOSO-only, optimistic by design; quantifies station identity vs transferable signal (saved in `fold_metrics.json`, not a valid test model) |

`baselines/evaluate.py --all-runs --folds` refits all baselines on the same
training rows and writes per-model metrics. Outputs land in
`output/baselines/` (1 km), `baselines_dem0p25km/` (0.25 km features),
`baselines_daily/` (daily, CSI threshold 25 mm/day vs 50 mm/week),
`baselines_OLD/` (prior snapshot). Key files: `test_metrics.json`,
`test_metrics_by_station.{json,csv,md}`, `test_predictions.npz`,
`model_metrics.json`, `fold_metrics.json`. (The daily metrics file predates
a rename and labels the linear baseline `ridge`.)

### 2.5 Evaluation, ensembling, calibration, mapping (`s5_evaluate`)

- `evaluate.py --run NAME`: ensemble test metrics →
  `output/runs/<run>/evaluation/test_metrics.json` +
  `test_predictions.npz` (predicted, uncertainty = per-fold-seed std,
  observed, stations, years — aligned 837-row frame shared by all runs).
  `--study NAME` prints the robust-trial ranking instead.
- `ensemble.py`: globs every run's `test_predictions.npz` plus both
  baseline prediction files, verifies alignment, and scores singles,
  LAND subsets, aggregation variants (median, trimmed, uncertainty- and
  val-MAE-weighted), and LAND+baseline hybrids →
  `output/ensembles/{ensemble_table.csv, ensemble_summary.json,
  best_ensemble_predictions.npz}`. `run_val_score` (mean in-fold best val
  MAE) supplies the test-free member ranking.
- `conformal.py --run NAME`: fold-level split-conformal calibration —
  each LOSO fold model predicts its held-out station (legitimate
  calibration data), pooled |residual|/sigma quantiles give a global scale
  factor, then coverage is measured once on the frozen test set.
- `map2d.py --run NAME`: island-wide maps. Reprojects the 10 m DEM to the
  run's `dem_cell_km` grid (~2,545 land cells at 0.25 km), slices
  local/regional patches per cell, drives all fold checkpoints with
  station-mean reanalysis forcing for each test week →
  `output/maps/<run>/{maps.npz, mean_rainfall.tif, map.png}`. Requires a
  lag-free run (antecedent inputs only exist on station series). Coastal
  cells contaminated by DEM nodata sentinels are flagged ocean.
- `scripts/dm_baseline_check.py`: refits the pooled baselines on the
  external `Daily_Modeling` split for cross-checks.
- `scripts/estimate_tweedie_p.py`: variance-mean power-law estimate of the
  Tweedie power for a dataset NPZ.
- `provenance.py`: snapshots source files + manifest (git commit/dirty,
  command, package versions, dataset SHA-256) into each study/run/eval
  `code_snapshot/`; the first snapshot wins on resumes.

## 3. Results

All weekly numbers below are on the identical 837-row test set (4 UH
stations, post-2016). `uncertainty` in predictions is the std across the
run's 3 seeds per fold (epistemic only).

### 3.1 Test leaderboard

From `output/ensembles/ensemble_table.csv` (23-member ensemble, current
runs) and `output/baselines*/test_metrics.json`. DEM = terrain grid
resolution; "—" = 1 km default dataset.

| Model | DEM | RMSE | MAE | Bias | R2 | Spearman | CSI>=50 |
|---|---|---:|---:|---:|---:|---:|---:|
| **hybrid: LAND-mean(23) + GBM(1km)** | — | **47.10** | 32.65 | -6.96 | **0.507** | **0.724** | 0.681 |
| hybrid: LAND-mean(23) + GBM(0.25km) | — | 47.10 | 33.00 | -5.33 | 0.507 | 0.721 | 0.679 |
| LAND-mean, notbal runs (n=2) | — | 47.77 | 33.91 | -2.69 | 0.493 | 0.720 | 0.668 |
| LAND-mean(23), val-MAE-weighted | — | 47.92 | 34.15 | -2.19 | 0.489 | 0.708 | 0.660 |
| LAND-mean(23), unc-weighted | — | 47.92 | 33.75 | -4.70 | 0.489 | 0.711 | 0.664 |
| LAND-mean(23) | — | 48.05 | 34.34 | -1.70 | 0.487 | 0.704 | 0.654 |
| LAND-mean, 1 km runs only (n=8) | — | 48.05 | 34.51 | -0.50 | 0.487 | 0.708 | 0.648 |
| `dem025_recent_bal` (best single, rain_lag=3, old choice table) | 0.25 | 48.08 | 34.26 | -1.31 | 0.486 | 0.695 | 0.667 |
| LAND-mean, trimmed | — | 48.14 | 34.43 | -1.56 | 0.485 | 0.703 | 0.657 |
| LAND-mean, best-5 by val | — | 48.28 | 33.35 | -7.78 | 0.482 | 0.718 | 0.664 |
| `demres025_recent_bal_t62` | 0.25 | 48.55 | 34.43 | -2.67 | 0.476 | 0.696 | 0.653 |
| GBM baseline | 0.25 | 48.82 | **33.58** | -8.96 | 0.470 | 0.704 | 0.651 |
| `demres_recent_bal_t69` | 0.5 | 48.84 | 35.45 | +0.92 | 0.470 | 0.692 | 0.653 |
| `demres_recent_bal_t98` | 0.5 | 48.86 | 35.68 | +2.84 | 0.469 | 0.689 | 0.651 |
| `dem025v2_recent_bal_2` | 0.25 | 48.93 | 35.03 | -1.80 | 0.468 | 0.692 | 0.661 |
| `dem025v3_recent_bal_t263` | 0.25 | 49.00 | 34.55 | -4.04 | 0.466 | 0.686 | 0.655 |
| `demres_recent_bal_t69_2` | 0.5 | 49.03 | 35.42 | -0.23 | 0.466 | 0.685 | 0.643 |
| LAND-mean, worst-5 by val | — | 49.01 | 35.14 | -1.17 | 0.466 | 0.692 | 0.661 |
| GBM baseline | 1 | 49.17 | **33.18** | -12.23 | 0.462 | 0.707 | 0.637 |
| `demres_recent_bal_t271` | 0.5 | 49.25 | 35.68 | +2.84 | 0.461 | 0.688 | 0.651 |
| `dem025v3_recent_bal_t111` | 0.25 | 49.25 | 35.10 | -2.63 | 0.461 | 0.681 | 0.648 |
| `dem025v2_recent_bal` | 0.25 | 49.27 | 35.31 | -1.77 | 0.460 | 0.687 | 0.651 |
| OLS baseline | 1 | 49.38 | 36.38 | +0.79 | 0.458 | 0.680 | 0.644 |
| `recent_bal` | 1 | 49.48 | 35.87 | +2.70 | 0.456 | 0.685 | 0.639 |
| `loso_bal` | 1 | 49.48 | 35.84 | +2.11 | 0.456 | 0.687 | 0.642 |
| `recent_notbal` | 1 | 49.49 | 36.34 | +2.87 | 0.455 | 0.675 | 0.648 |
| `demres_recent_bal_t120` | 0.5 | 49.52 | 35.23 | -2.10 | 0.455 | 0.687 | 0.646 |
| `recent_bal_lowlr` | 1 | 49.57 | 36.45 | +4.05 | 0.454 | 0.679 | 0.655 |
| `dem025v4_recent_bal_t68` (lags on) | 0.25 | 49.84 | 35.14 | -4.07 | 0.448 | 0.687 | 0.660 |
| `dem025v4_recent_bal` | 0.25 | 49.85 | 35.46 | -2.28 | 0.448 | 0.681 | 0.647 |
| `loso_bal_2` | 1 | 49.86 | 36.00 | -0.07 | 0.447 | 0.669 | 0.646 |
| `recent_bal_2` | 1 | 49.87 | 36.29 | +1.89 | 0.447 | 0.674 | 0.654 |
| OLS baseline | 0.25 | 49.94 | 35.18 | -10.77 | 0.445 | 0.692 | 0.649 |
| `rw_recent_broad_notbal` (lags on) | 1 | 50.29 | 34.17 | -8.25 | 0.438 | 0.708 | 0.674 |
| `dem025_loso_recent_bal_t3` | 0.25 | 50.48 | 35.03 | -10.89 | 0.433 | 0.673 | 0.615 |
| `demres_recent_bal` (robust pick t158) | 0.5 | 50.67 | 35.73 | -7.85 | 0.429 | 0.666 | 0.640 |
| `rw_recent_broad` (lags on) | 1 | 50.94 | 34.83 | -9.29 | 0.423 | 0.699 | 0.650 |
| Tweedie GLM | — | 59.4 | 37.1 | -15 | 0.21 | 0.70 | 0.62 |
| Month climatology | — | 66.46 | 48.65 | -6.02 | 0.018 | 0.182 | 0.538 |
| Pooled mean | — | 67.34 | 49.82 | -6.11 | -0.008 | — | 0.538 |
| Persistence | — | 88.38 | 64.31 | -0.13 | -0.737 | 0.122 | 0.396 |

Not shown: three data/architecture-variant runs evaluated after the
ensemble was last refreshed — `t62_aunuu` 48.98, `t62_aunuu_slp` 49.12
(variant NPZs), `t62_elev1` 48.71 (canonical 0.25 km NPZ) — see
section 3.4.

### 3.2 Ensemble analysis

- **Averaging diverse configs beats every single model.** Members
  correlate at r = 0.94 mean (min 0.83), yet equal-weight averaging still
  gains ~1 mm over the best single — a variance-reduction regime.
  Weighting by val MAE or predictive uncertainty changes results only
  marginally vs a flat mean, and gains saturate around n≈20 (adding
  members now moves RMSE ~0.05). A narrow 2-member subset can still be
  worse than the best single (`loss_rainw` = 50.49): the benefit is
  diversity, not averaging per se.
- **The hybrid is the headline result.** LAND-mean(23)+GBM = 47.10 /
  R2 0.507. Paired bootstrap (10k resamples over test rows): vs the
  stronger GBM, dRMSE **-1.77 mm, CI95 [-3.12, -0.46], P(ens better) =
  99.6%**; dMAE -0.96 [-1.77, -0.13]. vs GBM(1km): -2.11 [-3.17, -1.08],
  P = 100%. LAND-mean alone vs GBM: -1.18 [-3.29, +0.87] (measured at
  n=20) — not significant without GBM in the mix. The win is uniform across stations and years
  (section 3.3). Caveat: members were compared on test, so treat the
  hybrid as exploratory unless declared a priori and re-frozen.
- **Tuning-CV does not predict single-run test rank.** Across runs,
  Spearman(mean fold val-MAE, test RMSE) = **-0.41** (Pearson -0.55): the
  best-validating singles deploy worst — every "best-trial" pick
  (temporal studies' t158/t75, loso study's t3, lowest-fold-val t120)
  underperformed mid-rank picks. At ~9.5k samples / 21 stations, no
  achievable validation scheme ranks configs better than ~±1 mm RMSE.
- **But val scores do order ensembles**: best-5-by-val (48.28) beats
  worst-5-by-val (49.01); averaging washes out the idiosyncratic failure
  modes that make extreme-val singles unreliable.
- **Test-free member selection works**: ranking members by in-fold val
  MAE and averaging the top-K tracks the all-member ensemble —

| top-K by val MAE | LAND-only | +GBM |
|---|---:|---:|
| 1 | 50.29 / 0.438 | 48.10 / 0.485 |
| 5 | 48.28 / 0.482 | 47.53 / 0.498 |
| 8 | 47.83 / 0.491 | 47.26 / 0.503 |
| 12 | 47.82 / 0.492 | 47.09 / 0.507 |
| 16 | 47.88 / 0.490 | 47.05 / 0.508 |
| 23 (all) | 48.05 / 0.487 | 47.10 / 0.507 |

  The K-curve is flat for K >= 8, so "average top-K by in-fold val MAE,
  K = 8-16, + GBM" is a defensible pre-registered protocol that does not
  touch test labels.

### 3.3 Per-station and per-year breakdown

Per-station RMSE, hybrid(23)+GBM vs the stronger GBM (0.25 km):

| Station | n | Hybrid | GBM | R2 (hybrid vs GBM) |
|---|---:|---:|---:|---|
| `aasu_UH` | 213 | 50.10 | 51.22 | 0.506 vs 0.484 |
| `aunuu_UH` | 51 | 34.51 | 37.39 | 0.572 vs 0.498 |
| `poloa_UH` | 288 | 47.72 | 50.03 | 0.427 vs 0.370 |
| `vaipito_UH` | 285 | 46.11 | 47.54 | 0.548 vs 0.519 |

The hybrid beats GBM at **all four** test stations and in 7 of 8 test
years (largest gap 2023: 47.2 vs 52.0; only 2017 is a wash, n=35).
`aunuu_UH` has only ~51 test weeks, so single-run RMSE there swings ~5 mm
between identical-config reruns — the largest seed sensitivity in the
table. Full station x model matrices:
`output/baselines/test_metrics_by_station.{md,csv,json}` and
`notebooks/04_results_comparison.ipynb`.

### 3.4 Ablations and data levers

- **Seed noise is ~0.2-0.4 mm RMSE**: identical-config reruns —
  `t69` 48.84 vs `t69_2` 49.03, `dem025v2` 49.27 vs `_2` 48.93,
  `loso_bal` 49.48 vs `_2` 49.86, `recent_bal` 49.48 vs `_2` 49.87.
  Single-run differences below ~0.4 mm are not meaningful.
- **DEM resolution is a wash at run level but 0.25 km produced the best
  singles.** Best per grid: 48.08 (0.25, old choice table), 48.55
  (0.25 multi-res arm), 48.84 (0.5). The multi-res study's own winner
  (0.5 km t158) deployed worst of all runs (50.67) — trial-specific
  failure, not a resolution effect (t69/t98/t271/t120 from the same study
  all landed mid-to-top). The 0.25 km winner chose a 5x5 local window at
  0.5 km pitch that cannot be expressed on the 1 km grid.
- **CV protocol is near-neutral for training**: `loso` vs `loso_recent`
  differ by <0.1 mm on identical configs; balanced vs unweighted sampling
  is noise. But tuning under the deployment CV mode itself
  (`dem025_loso_broad` → deployed t3) produced the worst current-table
  run — the tuning→test gap is noise, not a CV-protocol artifact.
- **Antecedent-rainfall lags show no reliable benefit.** The tuned
  winners mostly disable them (`rain_lag=0`), yet the single best run
  (`dem025_recent_bal`, 48.08) keeps rain_lag=3 — while other lag-enabled
  arms scatter mid-pack to poor (`rw_recent_broad` 50.94/50.29 with
  rain+climate lags 3; `dem025v4_t68` 49.84; `dem025v3_t111/t263`
  49.25/49.00). On daily data the lag/nolag comparison is a wash
  (17.55 vs 17.59).
- **Lower learning rate (`_lowlr`, ~7x down)** trades metrics: slightly
  better extremes (98th-pct bias -23.5%, CSI 0.655) for a +4.05 mm bias —
  a tradeoff, not a gain.
- **Tuned-vs-deployed mismatch A/B** (`t62_elev1`, true elev-only config):
  48.71 vs deployed 4-channel t62's 48.55 — +0.16 mm, within seed noise.
  Consistent with GBM permutation importance: climate patch-means
  dominate (+1169 dMSE; omega_500 alone +875), while **local DEM is
  net-negative (-64)** — permuting it *improves* test MSE.
  `output/ensembles/gbm_importance.json`.
- **Station levers are exhausted**: adding aunuu's 169 quantized weeks
  hurt (48.55 → 48.98 — the QC exclusion validated); `afono_UH` is
  ineligible (post-2017 record only); adding a 16th covariate (`slp`,
  32 channels) is neutral-negative (49.12); the DEM elevation-vs-4ch
  distinction is noise (above). The weekly model sits at the data noise
  floor; remaining upside is methodological (calibration, diversity-aware
  ensembling), not inputs.
- **`pioa_afono` stays in**: its exclusion worsened test RMSE
  49.32 → 50.02 — its 666 weeks carry more signal than artifact despite a
  ~51% daily zero rate and a multi-day-accumulation signature (post-gap
  wet day >2x median 32% of the time).

### 3.5 Uncertainty and calibration

Seed-std uncertainty is **severely under-dispersed but well-ranked**:

- nominal 68%/90% intervals capture only 17-30%/28-53% of test rows;
- Spearman(uncertainty, |error|) = 0.40-0.48 per run — useful as a
  relative confidence flag;
- `conformal.py` fold-level calibration on held-out stations gives scale
  factors ~4.2x (68%) / ~9.6x (90%), matching test-derived factors — but a
  single global factor over-corrects on test stations (85%/98% coverage),
  because the sigma/error relation shifts between held-out train stations
  and the four test stations. Honest coverage on unseen stations needs
  station-aware calibration or a heteroscedastic head.

### 3.6 Daily-frequency comparison

`--daily` runs (`daily_land_huber_v1`, `v2_nolag`; scalar Huber head,
5,914 test rows, 20 folds):

| Model | RMSE | R2 | MAE |
|---|---:|---:|---:|
| 0.3·LAND + 0.7·GBM hybrid | **16.06** | **0.330** | — |
| GBM | 16.29 | 0.327 | 8.70 |
| ridge/OLS | 16.30 | 0.327 | 9.21 |
| LAND 2-run mean | 17.45 | — | — |
| `daily_land_huber_v1` | 17.55 | 0.200 | 11.94 |
| `daily_land_huber_v2_nolag` | 17.59 | 0.196 | 11.65 |
| month climatology | 19.80 | 0.006 | 11.99 |
| persistence | 24.51 | -0.524 | 13.21 |
| Tweedie GLM | 31.44 | -1.507 | 9.22 |

At daily scale LAND alone clearly loses to tabular baselines (+1.3 mm
RMSE): daily rainfall is dominated by stochastic convective noise
(ceiling ~R2 0.33) and antecedent lags do not help (v1 vs v2 is a wash).
The spatial/terrain signal contributes only as a low-weight ensemble
member at daily granularity; weekly aggregation washes out the noise —
the frequency contrast is a documented finding. (The 0.3/0.7 hybrid
weight is exploratory: single run, 1 seed, weight test-fit.)

### 3.7 Island-wide maps

`map2d.py` produced full-island weekly rainfall fields from
`demres025_recent_bal_t62` (lag-free, 0.25 km): 65x131 grid, ~2,545 land
cells, 246 test weeks → `output/maps/<run>/{maps.npz, mean_rainfall.tif,
map.png}` (also `_t62_elev1`). Sanity at `aasu_UH`'s cell: map ~118 mm vs
the model's own station prediction 92 mm and obs 105 mm — the residual
gap is the grid-cell-vs-station-patch centering offset.

### 3.8 Data QC findings

The pre-cleaning audit (`notebooks/01_data_prep_eda.ipynb`,
`00_qc_evidence.ipynb`) found the train/test low-end shift is a
station/source-composition issue, not a temporal regime shift or a
preprocessing bug: pre-QC training had 197/6,686 exact-zero weeks (2.95%)
concentrated in a few legacy gauges with 0.01-0.1-inch reporting floors;
the modern UH test network has almost none. Post-cleaning: 143/6,078
train (2.35%), 3/837 test (0.36%). Residual zeros co-occur across
neighbouring gauges at 3-15x the independence rate — largely real dry
weeks. A leakage-free LOSO wet/dry classifier reaches ROC AUC ~0.88, but
probability-scaling amount predictions improves OOF MAE by only
~0.2-0.3 mm and still predicts ~20-27 mm on dry weeks — occurrence is not
the dominant error source, which is why Bernoulli-Gamma stays a
controlled challenger rather than the weekly default (and why it exists
for the ~43%-dry daily dataset).

### 3.9 Interpretation

- **Defensible headline model: the config-diversity ensemble + GBM.**
  Single-config "best" selection is noise at this sample size; averaging
  diverse configs is robust and the hybrid's lead over GBM is
  statistically significant (section 3.2). For reporting, it should be
  declared a priori and evaluated once.
- **The neural model roughly ties tuned tabular baselines singly** and
  only clearly leads in ensemble form. GBM has the best single-model MAE
  but a systematic -9 to -12 mm bias; LAND runs are near-unbiased; OLS
  sits between — model choice trades calibration for typical-case
  accuracy. GBM importance attributes nearly all signal to the climate
  channels; terrain features are neutral-to-negative at this sample size.
- **Tweedie GLM underperforms on this split** (R2 0.21, -15 mm bias):
  with 4 test stations and post-2016 years its negative bias dominates;
  split composition matters.
- **Remaining upside is methodological**, not data-side: every station/
  covariate/DEM-channel lever tested was flat or negative (section 3.4).
- Earlier exploratory code and outputs (a daily temporal encoder,
  full-data retraining without validation) were removed from the active
  tree; they are not represented here and should not be cited.

## 4. Commands

```powershell
# rebuild the canonical dataset (weekly); add --daily for the daily NPZ,
# --dem-cell-km 0.25 for the 0.25 km DEM variant, --out-tag NAME for a
# tagged experiment variant
.\venv\Scripts\python.exe -m LAND_AS.s1_prepare.prepare `
  --start-date 1980-01-01 --end-date 2024-12-31 --rebuild

# tune (representative broad weekly study)
.\venv\Scripts\python.exe -m LAND_AS.s4_train.tune `
  --study weekly_land_v3_huber_rw_temporal_broad `
  --model-type huber --loss-type huber_weighted --huber-delta 0.5 `
  --opt-metric mse_ratio --cv-mode temporal --folds 3 --fold-agg median `
  --search-space broad --trials 40 --epochs 500 --patience 50 --min-epochs 30

# robust-trial report; train the selected trial under deployment CV
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.evaluate --study <study>
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study <study> --cv-mode loso --balanced-stations `
  --run <run> --seeds 3 --epochs 500 --patience 50 --workers 4

# evaluate; refit baselines; ensemble battery; conformal; maps
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.evaluate --run <run>
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.baselines.evaluate --all-runs --folds
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.ensemble
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.conformal --run <run>
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.map2d --run <run>
```

Add `--daily` to tune/train/evaluate/baselines for the daily pipeline
(`bern_gamma` head available via `--model-type bern_gamma`; completed
daily runs used `huber` + `huber_weighted`). Add `--dataset PATH` for
non-default DEM resolutions.

Sequencing caution: `load_data()` reads the dataset NPZ at process start —
never run tuning while that file is being rebuilt.

## 5. Repository and output map

```text
LAND_AS/
├── config.py                    # split (TEST_STATIONS, TRAIN_YEAR_END), lags, paths, DEFAULTS
├── provenance.py                # code/git/dataset-hash snapshot writer
├── requirements.txt
├── s1_prepare/                  # raw -> NPZ
│   ├── prepare.py               #   entry: --daily --dem-cell-km --out-tag --rebuild
│   ├── config.py                #   raw paths, QC rules, DEM/reanalysis configs
│   ├── load_raw.py              #   station/climate/DEM ingestion + QC application
│   ├── build_features.py        #   feature caches (shared by weekly + daily)
│   └── assemble_dataset.py      #   NPZ assembly (weekly + daily)
├── s2_dataset/data.py           # split, lags, crops, fold-local norm, CV folds, loaders
├── s3_model/                    # model.py (heads/losses), engine.py (fit/predict), metrics.py
├── s4_train/                    # tune.py (Optuna), train.py, parallelize.py
├── s5_evaluate/
│   ├── evaluate.py              #   run eval + robust trial selector
│   ├── ensemble.py              #   cross-run prediction averaging + hybrids
│   ├── conformal.py             #   fold-level split-conformal calibration
│   ├── map2d.py                 #   island-wide rainfall maps
│   └── baselines/               #   models.py (baseline impls), evaluate.py
├── scripts/                     # dm_baseline_check.py, estimate_tweedie_p.py
├── notebooks/                   # see section 6
├── experiment_log.md            # running record of jobs and findings
├── next-steps.md                # candidate experiments + promotion controls
└── output/
    ├── runs/<run>/              #   fold_*/seed_*.{pt,history,normalization}.json,
    │                            #   hyperparameters.json, split.json, code_snapshot/,
    │                            #   evaluation/{test_metrics.json,test_predictions.npz}
    ├── tuning/<study>/          #   study.db, trials.csv, best.json, code_snapshot/
    ├── baselines/               #   1 km pooled baselines + aligned run comparisons
    ├── baselines_dem0p25km/     #   same on 0.25 km features
    ├── baselines_daily/         #   daily (CSI 25 mm/day)
    ├── baselines_OLD/           #   preserved metrics from a prior dataset snapshot
    ├── ensembles/               #   ensemble_table.csv, ensemble_summary.json,
    │                            #   gbm_importance.json, mean18_metrics.json
    ├── maps/<run>/              #   maps.npz, mean_rainfall.tif, map.png
    ├── figures/                 #   qc_evidence/, data_prep/, comparison/, training/,
    │                            #   viz/, land_style/
    └── *.json                   #   staged fixed-config HPs (daily_hubv*, hp_tweedie_*)
```

## 6. Notebooks

```text
notebooks/
├── 00_qc_evidence.ipynb        # figures proving each station-cleaning rule
├── 01_data_prep_eda.ipynb      # raw/prepared data + low-end shift audit
├── 02_tuning_eda.ipynb         # Optuna study and split diagnostics
├── 03_training_eda.ipynb       # LOSO histories and run evaluation
├── 04_results_comparison.ipynb # baselines and runs together
├── 05_land_style_figures.ipynb # LAND-style figures adapted to American Samoa
└── viz.ipynb                   # data coverage/zero-rate/maps/features/architecture tour
```

## 7. Reproducibility

Training and evaluation write `code_snapshot/` (source files +
`manifest.json`) under each study/run/evaluation directory. The manifest
records source SHA-256s, command line, Python executable/version, package
versions, git commit + dirty status, and dataset path/size/SHA-256. Run
metadata also includes `hyperparameters.json`, `normalization.json`,
`split.json`, fold histories, and checkpoints. `experiment_log.md` is the
chronological record of what was launched and why.

## 8. Promotion criteria

A candidate should not be promoted on one metric. Compare at least RMSE,
MAE, bias, R2, Spearman, 98th-percentile predicted/observed ratio, CSI
>= 50 mm, low-end rates (<1/5/10 mm and mean prediction on observed dry
weeks), conditional error by observed-rainfall bins, station-level errors,
and predicted variance by station — under paired station folds, seed
replicates, and station-cluster bootstrap intervals rather than pooled
means alone (identical configs span ~0.4 mm RMSE; val-CV rank does not
predict test rank for singles). Any neural candidate must also be checked
against OLS and GBM, which are legitimate alternatives rather than trivial
baselines — the standing question is what the learned spatial
representation explains that they do not already.
