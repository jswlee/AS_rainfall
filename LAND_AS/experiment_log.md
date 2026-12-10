# Experiment log

Running record of tuning/training jobs: what was launched, why, and what
happened. Commands are given as run from the repo root.

## 2026-11-04 — post-demres follow-up batch

### Context (what we learned from `weekly_land_v3_huber_demres_temporal_broad`)

The 300-trial multi-resolution study (0.25 vs 0.5 km DEM cells, broad space,
temporal 3-fold CV, median mse_ratio) finished with best trial 158 @ 0.5197
choosing **0.5 km**. But the trained deployment run
(`weekly_land_v3_huber_demres_recent_bal`, loso_recent + balanced, 3 seeds)
scored **RMSE 50.67 / R2 0.429 / bias -7.85 on test — the worst LAND run
yet**, while `weekly_land_v3_huber_dem025_recent_bal` (0.25 km, tuned under
the older choice table) remains best at RMSE 48.08 / R2 0.486.

Interpretation: the 0.5 km advantage observed during tuning was a
**temporal-CV artifact** — the temporal-fold optimum did not transfer to the
strict LOSO + post-2016 deployment protocol. Other demres trends worth
carrying forward: `learning_rate` pressed the 1e-3 ceiling (importance
0.73), `lightweight=0`, `batch_size` 512/1024, `hidden_units` 128/192,
`dem_units` 96, `dem_size` 9-12, both lags 0.

### Code changes made for this batch

- `s4_train/tune.py`: broad/core `learning_rate` ceiling raised 1e-3 -> 3e-3
  (demres top trials were pressed against the ceiling).
- `s4_train/train.py` + `parallelize.py`: new `--seed-offset N` flag so a
  rerun of an identical config draws an independent seed set
  (`seed = SEED + offset + n`). Default 0 = unchanged behavior.
  (`evaluate.py` globs `fold_*/seed_*.pt`, so offset seeds evaluate
  transparently.)

### Job 1 — LOSO-CV tuning on 0.25 km (running)

Question: does tuning under the *deployment* CV mode (`loso_recent`) produce
a config that actually transfers to test? All previous studies tuned on
3 temporal folds; the demres result suggests that mismatch is costly.

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.tune `
  --study weekly_land_v3_huber_dem025_loso_broad `
  --model-type huber --loss-type huber_weighted --huber-delta 0.5 `
  --opt-metric mse_ratio --cv-mode loso_recent --fold-agg median `
  --search-space broad --trials 60 --epochs 500 --patience 50 --min-epochs 30 `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz
```

Notes: loso CV ignores `--folds` (one fold per training station = 21 fits
per trial), so this study is expensive — expected to take days. It is fully
resumable: safe to Ctrl+C and rerun the same command, and
`evaluate --study` works on partial results. Output dir:
`output/tuning/weekly_land_v3_huber_dem025_loso_broad/` (new; nothing
overwritten).

Status: launched 2026-11-04. **Stopped 2026-11-04 at 14/60 trials**
(best 0.2255, trial 3). Fully resumable — rerun the same command to
continue; `evaluate --study`/`train --study` already work on the partial
results.

### Job 2 — independent-seed rerun of the best current-table model (running)

Question: `dem025_recent_bal` (RMSE 48.08) beats GBM (48.82) by 0.74 mm —
inside observed seed noise. A second 63-model ensemble with an independent
seed draw gives a 2-point estimate of run-to-run variance.

NOTE (2026-11-04): first attempt targeted `dem025_recent_bal` and failed on
every fold with "list index out of range". That run was tuned under the
*old* km-based DEM choice table; its `local_dem_cfg` index is out of range
for the current 7-entry stride table and can only be retrained from its
code snapshot. Redirected to `dem025v2_recent_bal` (RMSE 49.27) — the best
run under the current choice table — so the rerun measures seed noise on a
config the current code can actually build.

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study weekly_land_v3_huber_dem025v2_temporal_broad `
  --cv-mode loso_recent --balanced-stations `
  --run weekly_land_v3_huber_dem025v2_recent_bal_2 `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz `
  --seeds 3 --seed-offset 100 --epochs 500 --patience 50 --workers 4
```

Then:

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.evaluate `
  --run weekly_land_v3_huber_dem025v2_recent_bal_2 `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz
```

Status: launched 2026-11-04 (corrected command).

RESULT (2026-11-04): test RMSE 48.93, MAE 35.03, bias -1.80, R2 0.468,
Spearman 0.692 — vs the original dem025v2 run's 49.27 / 0.460. Independent
seeds moved RMSE by ~0.35 mm. Implication for the LAND-vs-GBM claim (GBM
48.82): dem025v2 scored 49.27 and 48.93 across two seed draws — both
*behind* GBM, so the earlier "beats GBM" result from the old-table dem025
run (48.08) does not replicate under the current choice table. LAND-vs-GBM
is a statistical tie on current evidence.

### Job 3 — alternate demres trial on 0.5 km (queued/concurrent)

Question: was the demres test regression trial-specific? Trial 271 belongs
to the second-best cluster (local (4,2) = 3.5 km, regional (5,2) = 4.5 km,
lr 9.9e-4, batch 1024, hidden 128). If it also fails on test, the 0.5 km
resolution itself (or the temporal-CV protocol) is implicated, not just
trial 158.

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study weekly_land_v3_huber_demres_temporal_broad `
  --cv-mode loso_recent --balanced-stations `
  --run weekly_land_v3_huber_demres_recent_bal_t271 `
  --dataset LAND_AS/data/weekly_dataset_0p5km.npz `
  --seeds 3 --epochs 500 --patience 50 --workers 4 --trial 271
```

Then:

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.evaluate `
  --run weekly_land_v3_huber_demres_recent_bal_t271 `
  --dataset LAND_AS/data/weekly_dataset_0p5km.npz
```

Status: launched 2026-11-04.

RESULT (2026-11-04): test RMSE 49.25, MAE 35.68, bias +2.84, R2 0.461,
Spearman 0.688 — far better than trial 158's run (50.67 / 0.429 / -7.85)
though still behind the best 0.25 km runs (48.08). So the demres test
regression was largely *trial-specific*: trial 158's config (regional
(10,1) = 5 km window, lr 8.8e-4) transferred poorly, not the 0.5 km
resolution itself. 0.5 km is competitive but hasn't beaten 0.25 km.

### Job 4 — fast temporal broad re-tune on 0.25 km (running)

Question: the loso-CV tune (Job 1) is too slow to be practical (~1
trial/hour). This 80-trial temporal study densely resamples the broad
space on 0.25 km under the current choice table and the raised lr ceiling
(3e-3) — the fast proxy for "is there a better current-table config".

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.tune `
  --study weekly_land_v3_huber_dem025v4_temporal_broad `
  --model-type huber --loss-type huber_weighted --huber-delta 0.5 `
  --opt-metric mse_ratio --cv-mode temporal --folds 3 --fold-agg median `
  --search-space broad --trials 80 --epochs 500 --patience 50 --min-epochs 30 `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz
```

Status: launched 2026-11-04.

RESULT (2026-11-04): 80/80 trials. Raw best trial 69 @ 0.5211 — best
single-resolution objective yet. Robust selector picked **trial 75**
(0.5254, mean_rank 6.0): local (2,1) = 0.5 km, regional (5,2) = 2.5 km,
lr 1.26e-3 (in the extended ceiling zone), batch 1024, dropout 0.57,
hidden 384, dem_size 11, lightweight, elevation-only, no lags. Training
launched as `weekly_land_v3_huber_dem025v4_recent_bal` (Job 6).

### Job 5 — second alternate demres trial on 0.5 km (running)

Trial 69 comes from a different demres winner cluster (local (5,1) = 2.5
km, regional (8,2) = 8 km, lr 7.1e-4, batch 512, hidden 192, dem_size 12)
— a second probe of whether 0.5 km transfer is robust beyond t271.

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study weekly_land_v3_huber_demres_temporal_broad `
  --cv-mode loso_recent --balanced-stations `
  --run weekly_land_v3_huber_demres_recent_bal_t69 `
  --dataset LAND_AS/data/weekly_dataset_0p5km.npz `
  --seeds 3 --epochs 500 --patience 50 --workers 4 --trial 69
```

Status: launched 2026-11-04.

RESULT (2026-11-04): test RMSE 48.84, MAE 35.45, bias +0.92, R2 0.470,
Spearman 0.692 — best current-table test score yet; statistically a dead
heat with GBM (48.82 / 0.470). Second 0.5 km run in a row to land near the
top, so 0.5 km transfer looks genuinely competitive — the earlier demres
flop was trial-158-specific.

### Job 6 — train dem025v4 winner (running)

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study weekly_land_v3_huber_dem025v4_temporal_broad `
  --cv-mode loso_recent --balanced-stations `
  --run weekly_land_v3_huber_dem025v4_recent_bal `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz `
  --seeds 3 --epochs 500 --patience 50 --workers 4
```

Then:

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s5_evaluate.evaluate `
  --run weekly_land_v3_huber_dem025v4_recent_bal `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz
```

Status: launched 2026-11-04.

RESULT (2026-11-04): test RMSE 49.85, MAE 35.46, bias -2.28, R2 0.448,
Spearman 0.681 — worse on test than t69 (48.84) despite a better tuning
objective (0.5254 vs demres t69's ~0.546). Third data point showing
**temporal-CV rank does not predict loso_recent test rank**: demres t69
(tuned objective 0.546) deployed best, dem025v4 t75 (0.5254) deployed
mid-table. Directly motivates the slow loso-CV tune (Job 1).

## 2026-11-05 — loso-CV transfer test batch

### Job 7 — train loso-tune winner (running)

Question: does a config tuned under the *deployment* CV mode transfer to
test better than temporal-tuned ones? Three prior cases showed
temporal-CV rank fails to predict test rank. The loso study's robust pick
(trial 3, objective 0.2255) differs markedly from temporal winners: it
*uses* antecedent inputs (climate_lag=1, rain_lag=2) and the full
4-channel DEM (elev_only=0), plus lr 1.4e-3, batch 1024, hidden 384,
lightweight=0, local (3,1)=0.75 km, regional (6,2)=3 km.

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study weekly_land_v3_huber_dem025_loso_broad `
  --cv-mode loso_recent --balanced-stations `
  --run weekly_land_v3_huber_dem025_loso_recent_bal_t3 `
  --dataset LAND_AS/data/weekly_dataset_0p25km.npz `
  --seeds 3 --epochs 500 --patience 50 --workers 4 --trial 3
```

Then evaluate with `--run weekly_land_v3_huber_dem025_loso_recent_bal_t3
--dataset LAND_AS/data/weekly_dataset_0p25km.npz`.

Status: launched 2026-11-05.

RESULT (2026-11-05): test RMSE 50.48, MAE 35.03, bias -10.89, R2 0.433,
Spearman 0.673 — **worst current-table run yet**. This is the decisive
negative result: even tuning under the deployment CV mode did not fix the
transfer problem. The tuning→test gap is not a CV-protocol artifact —
it's noise: at ~9.5k samples / 21 stations, no achievable validation
scheme ranks configs better than ~±1 mm RMSE resolution. Configurations
that look best under any CV exploit fold-specific structure (this run's
lag+full-DEM config also had the *lowest in-fold val MAEs* of any run —
and still deployed worst). Practical implication: stop chasing a single
"best" config; config-diversity ensembling or val-score selection + one
frozen test eval is the defensible framing.

### Job 8 — resume loso tune (running)

Same command as Job 1; Optuna continues the study from trial 15. Stop
anytime; partial results usable.

Status: resumed 2026-11-05.

### Analysis — config-diversity ensemble (2026-11-05, RESULT)

Averaged the saved `test_predictions.npz` of all 18 aligned LAND runs
(same 837-row test set; spans 1 km/0.25 km/0.5 km, old and new choice
tables, different studies/seeds):

- **ENS-MEAN all-18: RMSE 47.96, MAE 34.25, bias -1.82, R2 0.489,
  Spearman 0.706, CSI50 0.658** — beats every single run (best single:
  dem025 at 48.08) and beats GBM (48.82) by ~0.9 mm.
- ENS-MEAN 1km-only (8 runs): 48.05 — averaging "mediocre" runs beats
  nearly every current-table single.
- ENS-MEAN current-table (10): 48.22; 0.25km-only (6): 48.57; 0.5km-only
  (3): 48.81; median ensembles slightly worse than means.
- Per-station (all-18): aasu 51.18 / aunuu 35.52 / poloa 48.00 /
  vaipito 47.38 RMSE.

Artifacts: `output/ensembles/mean18_test_predictions.npz`,
`mean18_metrics.json`.

### Analysis — full ensemble battery + val→test anti-correlation (2026-11-05, RESULT)

New script `LAND_AS/s5_evaluate/ensemble.py` (`python -m
LAND_AS.s5_evaluate.ensemble`): loads every run's aligned
`test_predictions.npz` + both baseline prediction files, scores every
single model and a battery of combinations (subset means by
resolution/balancing/loss, median/trimmed/uncertainty-weighted/
val-MAE-weighted aggregations, LAND+baseline hybrids), writes
`output/ensembles/{ensemble_table.csv, best_ensemble_predictions.npz,
ensemble_summary.json}`.

Headline (full table in `ensemble_table.csv`):

- **LAND-mean(18)+GBM(0.25km): RMSE 47.09, R2 0.507, Spearman 0.722** —
  best output in the repo, ~0.9 mm better than LAND-only mean and ~1.7
  mm better than GBM alone.
- LAND-mean(18): 47.96/0.489; val-MAE-weighted 47.83/0.491; 1km-only
  mean (8 runs): 48.05/0.487 — every ensemble beats every single run
  (best single 48.08).
- Member predictions correlate r=0.93 mean (0.83 min) — yet equal-mean
  still gains ~1 mm. Weighting schemes add nothing over flat mean.
- **Spearman(per-run mean fold val-MAE, test RMSE) = -0.41
  (Pearson -0.55)**: best-validating runs deploy *worst* — the
  quantitative signature of the CV→test transfer failure. The loso and
  temporal "best trials" all landed at the bottom of the test table.

Interpretation: selection noise >> selection signal; the equal-weight
config-diversity ensemble (optionally +GBM) is the defensible headline
model. For the paper it should be declared a priori and evaluated once —
the current numbers are exploratory since members were compared on test.

### Job 9 — train demres t98 + t120 (diverse 0.5 km ensemble members) — DONE

Test results (2026-11-05):

- `demres_recent_bal_t98` (loc0/reg7, hid192, lr 2.8e-4): **RMSE 48.86,
  R2 0.469, bias +2.84** — ~ties t69 as best current-table single (yet
  another non-"best-trial" pick winning).
- `demres_recent_bal_t120` (loc1/reg7, hid320, dem_elev_only=0): RMSE
  49.52, R2 0.455 — had the *lowest fold val MAEs of any run* and lands
  mid-table, consistent with the val→test anti-correlation.

Re-ran `s5_evaluate/ensemble.py` with n=20 members:

- `hybrid|LANDall+gbm1km` / `+gbm025`: **RMSE 47.07/47.08, R2 0.507** —
  unchanged best.
- LAND-mean(20): 48.00/0.488 (vs 47.96 at n=18 — diminishing returns).
- New probe `best5_by_val` (48.28) vs `worst5_by_val` (49.03): val
  scores DO discriminate ensemble quality directionally even while
  anti-predictive for single runs — averaging removes the idiosyncratic
  failures that make extreme-val singles unreliable.

Paired bootstrap (10k resamples over 837 test rows, seed 0):

- `hybrid|LANDall+gbm1km` vs GBM(0.25km, stronger baseline):
  **dRMSE = -1.77 mm, CI95 [-3.12,-0.46], P(ens better)=99.6%;
  dMAE = -0.96 mm, CI95 [-1.77,-0.13]** — statistically significant.
- vs GBM(1km): dRMSE -2.11, CI [-3.17,-1.08], P=100%.
- LAND-mean(20) alone vs GBM(1km): -1.18, CI [-3.29,+0.87], 86.8%
  (not significant without GBM in the mix).

### Job 10 — three more diverse ensemble members (running, post-sleep restart)

After a host sleep (loso tune survived, reached 22/60), launched three
runs to fill the ensemble's missing diversity axes alongside the tune:

```powershell
# 0.25km ARM of the multi-res demres study (config tuned with resolution as a choice):
--run weekly_land_v3_huber_demres025_recent_bal_t62 `
--dataset .../weekly_dataset_0p25km.npz --trial 62
# genuinely lag-enabled config (rain_lag=3, use_lag=1, lw=1) from dem025v4:
--run weekly_land_v3_huber_dem025v4_recent_bal_t68 `
--dataset .../weekly_dataset_0p25km.npz --trial 68
# independent-seed rerun of best current-table single:
--run weekly_land_v3_huber_demres_recent_bal_t69_2 `
--dataset .../weekly_dataset_0p5km.npz --trial 69 --seed-offset 100
```

(same prefix: `--study <study> --cv-mode loso_recent --balanced-stations
--seeds 3 --epochs 500 --patience 50 --workers 4`)

Notes:
- First launch attempt crashed all three runs: simultaneous 4-worker
  dataset loads during post-sleep recovery exhausted RAM (plus CUDA
  context errors). Relaunched staggered.
- t68 crashed a second time at 4 workers — lag-enabled configs allocate
  ~1.2 GB CPU per fold; relaunched at `--workers 2` after t62 finished
  (folds 0/2/3 completed and resume automatically).
- `demres025_t62`: **RMSE 48.55, R2 0.476, bias -2.67, Spearman 0.696** —
  new best current-table single.
- `dem025v4_t68` (lag-enabled): RMSE 49.84, R2 0.448 — antecedent-rain
  lags did not help a single model either.
- `demres_t69_2` (t69, seeds +100): RMSE 49.03 vs t69's 48.84 —
  same-config seed spread ~0.2 mm.

Ensemble re-run at n=23: `hybrid|LANDall+gbm1km` still best at
**47.10 / R2 0.507**; LAND-mean(23) = 48.05. Ensemble benefit has
saturated — adding members now moves RMSE by ~0.05 mm.

Paused 2026-11-05 evening at 33/60 trials banked (GPU idle). Resume
tomorrow with the same tune command — Optuna continues from `study.db`.

### Analysis — hybrid per-station/per-year breakdown (2026-11-06, RESULT)

`hybrid|LANDall(23)+gbm1km` vs the stronger baseline (GBM 0.25 km) — the
win is uniform, not driven by one station or year:

Per-station RMSE (hybrid vs GBM):
- aasu_UH (n=213):   50.10 vs 51.22  (R2 0.506 vs 0.484)
- aunuu_UH (n=51):   34.51 vs 37.39  (R2 0.572 vs 0.498)
- poloa_UH (n=288):  47.72 vs 50.03  (R2 0.427 vs 0.370)
- vaipito_UH (n=285): 46.11 vs 47.54 (R2 0.548 vs 0.519)

Per-year RMSE: hybrid wins 7/8 years (2023: 47.20 vs 51.97, R2 0.484 vs
0.375 is the biggest gap); only 2017 is a wash (70.38 vs 69.80, n=35).

### Analysis — uncertainty calibration (2026-11-06, RESULT)

`uncertainty` in test_predictions.npz = std across the 3 seeds per run
(epistemic/model-disagreement only — no aleatoric noise, no bias).

- **Severely under-dispersed**: "68%" intervals capture 17–30% of test
  rows; "90%" intervals capture 28–53%. Ensemble member-std same (19% /
  28% / 35% at 1σ/90%/95%).
- **But well-ranked**: Spearman(uncertainty, |error|) = 0.40–0.48 across
  every run — useful as a relative confidence flag, not an interval.
- **To calibrate**: multiply σ by ~4×/5×/7×/10× for 68/80/90/95%
  coverage (empirical quantiles on test — a conformal calibration on
  held-out fold predictions would be the proper way). Or skip σ and use
  conformal half-widths directly (90% ≈ 60 mm).
- Recommendation: report uncertainty as a confidence *ranking*, or apply
  fold-level conformal calibration before claiming intervals.

### Analysis — GBM permutation importance (2026-11-06, RESULT)

HistGBM refit on train split (0.25 km dataset), permutation importance
on test (8 repeats, dMSE). Groups:

- climate patch-means: **+1168.9** (dominant; omega_500_mean_pmean alone
  +874.8 — 500 hPa vertical motion is the weather signal)
- climate center-cells: +426.0
- month one-hot: +19.1; regional DEM: +8.6; lags: +8.3
- **local DEM: -64.4** — negative importance; permuting local DEM
  *improves* test MSE (GBM overfit station-specific terrain quirks)

Output: `output/ensembles/gbm_importance.json`.

### Analysis — test-free member-selection sweep (2026-11-06, RESULT)

Ranked all 23 runs by in-fold best val MAE (never touches test), then
averaged the top-K:

| K | ens RMSE/R2 | ens+GBM RMSE/R2 |
|---|---|---|
| 1 | 50.29/0.438 | 48.10/0.485 |
| 5 | 48.28/0.482 | 47.53/0.498 |
| 8 | 47.83/0.491 | 47.26/0.503 |
| 12 | 47.82/0.492 | 47.09/0.507 |
| 16 | 47.88/0.490 | 47.05/0.508 |
| 23 (all) | 48.05/0.487 | 47.10/0.507 |

Val-selected ensembles track the all-member ensemble to within ~0.1 mm
and the top-16-by-val hybrid (47.05) is the best number yet. The K-curve
is flat for K>=8, so "average top-K members by in-fold val MAE, K=8-16,
+ GBM" is a defensible pre-registered protocol that does not depend on a
precise K — resolving the ensemble-selection question without touching
test labels.

### BUG FOUND — tuned-vs-deployed architecture mismatch (2026-11-06)

In `tune.py`, `dem_elev_only=1` and `use_lag=0` are *derived* overrides
applied in-memory at trial time (`hp["dem_channels"]=1`,
`hp["rain_lag_weeks"]=0`) — but only the *sampled* flags land in
`trial.params`. `train.py` then restored params verbatim, so deployed
runs silently differed from their tuned trials:

- **`dem_elev_only=1` → trained with all 4 DEM channels** (11/24 runs:
  t62, t69, t98, t271, t69_2, t120 is elev=0 so unaffected, dem025v2 ×2,
  dem025v4, t68, loso_bal, recent_bal, rw ×2 — plus daily_land_huber_v1).
  Verified from checkpoint `dem.0.weight` in-channels = 4.
- **`use_lag=0` + `rain_lag_weeks>0` → trained with lag inputs**
  (dem025v2, dem025v2_2: lag_dim=6; dem025v4: lag_dim=2).

Impact: run metrics remain internally consistent (each checkpoint was
trained and evaluated with the same architecture — all numbers stand),
but config-level interpretation is confounded: "elevation-only wins in
tuning" cannot be inferred from deployed models that secretly had 4
channels, and part of the tuning→test transfer gap may be that deployed
models literally were not the tuned ones.

Fix (forward-only): `train.py` now re-applies `use_lag=0 →
rain_lag_weeks=0` and `dem_elev_only → dem_channels=1` after loading
study params. Existing runs are NOT retroactively modified; their
hyperparameters.json remains the record of what was actually trained.
A/B experiment idea: retrain a winner with its true tuned config
(e.g. t62 with dem_channels=1) to quantify the mismatch's effect.

### Job 9b — original entry (superseded by results above)

```powershell
.\venv\Scripts\python.exe -m LAND_AS.s4_train.train `
  --study weekly_land_v3_huber_demres_temporal_broad `
  --cv-mode loso_recent --balanced-stations `
  --run weekly_land_v3_huber_demres_recent_bal_t98 `
  --dataset LAND_AS/data/weekly_dataset_0p5km.npz `
  --seeds 3 --epochs 500 --patience 50 --workers 4 --trial 98
# same command with --run ..._t120 --trial 120
```

Why: the ensemble wants more 0.5 km members (3 vs 15); t98 (loc0/reg7,
hid192, lr 2.8e-4) and t120 (loc1/reg7, hid320, dem_elev_only=0) are
top-15 demres trials in basins disjoint from t69/t271. On completion:
`evaluate --run` each, then rerun `ensemble` (globs all runs).

### Expected artifacts (all new paths — nothing overwritten)

- `output/tuning/weekly_land_v3_huber_dem025_loso_broad/` (resumable; running at low priority)
- `output/tuning/weekly_land_v3_huber_dem025v4_temporal_broad/`
- `output/runs/weekly_land_v3_huber_dem025v2_recent_bal_2/`
- `output/runs/weekly_land_v3_huber_demres_recent_bal_t271/`
- `output/runs/weekly_land_v3_huber_demres_recent_bal_t69/`

Note: all three jobs share one GPU concurrently (~9 training streams);
wall-clock per job is inflated but total GPU-hours are the same. Jobs 2
and 3 are checkpointed per fold and resume if interrupted; the tune
resumes from its sqlite study DB.

### Job 10 — island-wide 2D rainfall maps (2026-11-06)

`s5_evaluate/map2d.py`: reads the 10 m DEM GeoTIFF once, average-
reprojects to the dataset's dem_cell_km grid (0.25 km → 65×131 cells,
~2545 land cells), slices -1-padded local/regional base patches per cell,
applies the run's DEM CHOICES crop + channel depth read from the
checkpoint, and drives the model with station-mean reanalysis forcing
for each of the 246 test weeks (63 checkpoints, ~3 seeds × 21 folds).
Outputs: `output/maps/<run>/{maps.npz, map.png, mean_rainfall.tif}`.

Requires lag-free runs (climate_lag=0, lag_dim=0) — antecedent inputs
only exist on station series. First run: demres025 t62.

Fixed during smoke test: the source tif's slope band carries -32768
nodata sentinels; average reprojection smeared them into ~577 coastal
cells producing ~2000 mm spikes. Cells with impossible slope/aspect or
NaN are now flagged ocean before channel build (dataset convention:
valid slope ∈ [-1, 63]).

Sanity: at aasu_UH's cell, map ~118 mm vs the model's own station test
prediction 92 mm and obs 105 mm — right ballpark; residual gap is the
grid-cell-vs-station-patch centering offset.

### A/B readout — tuned-vs-deployed mismatch impact (t62_elev1)

Retrained demres025 t62 with the derived override re-applied (true
elev-only, dem.0 in_channels = 1, verified) vs the deployed run (which
secretly had all 4 DEM channels):

| run | dem_in | RMSE | R2 | rho |
|---|---:|---:|---:|---:|
| t62 (deployed) | 4 | 48.55 | 0.476 | 0.696 |
| t62_elev1 (true tuned config) | 1 | 48.71 | 0.472 | 0.689 |

Delta +0.16 mm RMSE for the true elev-only model — within seed noise
(~0.2 mm). The mismatch is real but its measured impact on this config
is negligible: the extra DEM channels neither rescued nor hurt the
deployed model. Consistent with GBM importance (DEM features ≈ 0 or
negative importance) — the elevation-vs-full-DEM distinction matters
little at this sample size. Config-level interpretation caveat stands
for paper claims, but deployed runs are not meaningfully broken.

### Daily-frequency LAND — evaluated (2026-11-06)

daily_land_huber_v1 (huber, dem_cell_km=1, climate_lag 0, rain_lag 3,
use_lag 1 — note: dem_elev_only=1 in hp json but trained with 4ch DEM,
same mismatch bug): 20/21 loso folds completed (fold_20 crashed
silently — no checkpoint, no log tail; last write 08:44).

Daily-scale test (5914 rows, 4 stations, 2017-2024):

| model | RMSE | R2 |
|---|---:|---:|
| LAND single run | 17.55 | 0.200 |
| GBM (4-station subset) | 16.28 | 0.311 |
| OLS/ridge | 16.30 | 0.327 |
| month climatology | 19.80 | 0.006 |
| 0.3·LAND + 0.7·GBM | **16.06** | **0.330** |
| 0.5/0.5 mean | 16.21 | 0.318 |

At daily scale LAND ALONE clearly loses to tabular baselines (+1.27 mm
RMSE) — daily rainfall is dominated by stochastic convective noise no
model resolves (ceiling ~R2 0.33). The hybrid still edges GBM, but only
by ~0.2 mm and with a low optimal LAND weight (~0.3) — the spatial/terrain
signal helps less at daily granularity than weekly, where aggregation
washes out the noise. Exploratory: single run, 1 seed, weight test-fit.
A real daily ensemble would need 2+ more configs (~14 h GPU each).

### Fold-level conformal calibration (2026-11-06)

`s5_evaluate/conformal.py`: each LOSO fold model predicts its held-out
station's rows (never-seen data -> legitimate calibration, no test
leakage); pooled |resid|/sigma quantiles give a global scale factor.

t62 result: factors 4.15x (68%) / 9.64x (90%) — nearly identical to the
test-derived factors (4.1/9.6), confirming the under-dispersion is real
and not a test-fit artifact. Applied to test: calibrated 68% interval
covers 85%, 90% covers 98% — a single global factor OVER-corrects:
the sigma/error relation differs between held-out train stations and
the four test stations. Takeaway for the paper: seed-std uncertainty is
(a) a good error-ranking signal and (b) fixable toward honest coverage
only with station-aware calibration or a heteroscedastic head — global
conformal gets the right order but not the right coverage on unseen
stations. Per-fold held-out 1sigma coverage ranged 0.11-0.59 (nominal
0.68), i.e. the under-dispersion is universal across stations.

### Daily lag ablation + correction (2026-11-06)

Correction: the daily dataset has only 20 train stations -> 20 LOSO
folds. daily_land_huber_v1's 20 checkpoints were COMPLETE, not a
fold_20 crash as logged earlier.

daily_land_huber_v2_nolag (same config, use_lag=0/rain_lag=0): RMSE
17.59 / R2 0.196 vs v1 (rain_lag=3) 17.55 / 0.200 — removing antecedent
rain changes nothing. Daily LAND's deficit vs GBM (16.28) is NOT a lag
artifact; the model simply lacks signal at daily granularity. 2-config
LAND mean: 17.45. Best daily hybrid remains 0.3*LAND + 0.7*GBM = 16.06
(R2 0.330) — LAND contributes only as a low-weight ensemble member at
daily scale. Frequency contrast is now a documented finding: weekly
LAND is competitive alone; daily LAND is not.

### Jobs 11-12 — data-level arms: aunuu re-inclusion + slp channel (2026-11-06)

Item 3 assessment: afono_UH cannot join the train set (record starts
2017-08-24, no pre-2017 data; its bad runs are all post-2016). aunuu
(1997-2002, co-located with aunuu_UH) was re-included instead:
removed from QC_EXCLUDE_STATIONS, added --out-tag to prepare.py,
rebuilt -> weekly_dataset_0p25km_aunuu.npz = 9628 rows (+169 aunuu
weeks 1997-2002, 0.1-inch quantized gauge). Arm: t62 config retrained
on it (run: ..._t62_aunuu) vs the 48.55 baseline.

Item 4 assessment: ERA5 cells are 0.25 deg (~28 km); the 3x3 patch
(~84 km) already covers the island so a bigger patch adds only ocean.
Instead found slp (sea-level pressure) is the only raw variable never
consumed -> added to DAILY_VARIABLE_CONFIGS (32 channels) -> rebuilding
weekly_dataset_0p25km_aunuu_slp.npz. Arm: t62 retrained on it next.
NOTE: the slp build necessarily includes aunuu (exclusion change is
global); disambiguate with a pure _slp build if either arm wins.

### aunuu arm result (2026-11-06)

t62_aunuu: RMSE 48.98 / R2 0.467 vs baseline t62 48.55 / 0.476 — the
169 quantized-gauge weeks did not help (slightly hurt; at aunuu_UH
itself 35.99 RMSE). The original QC exclusion is validated: aunuu's
0.1-inch quantization is label noise, not usable signal. afono_UH
remains ineligible (post-2017 only). Data-side conclusion: the train
set was already maximal; gains must come from covariates, not stations.

### slp arm result — data levers exhausted (2026-11-07)

t62_aunuu_slp (32ch, aunuu + slp_mean/slp_std): RMSE 49.12 / R2 0.464 —
slightly worse than aunuu-only (48.98) and baseline (48.55). slp's
marginal contribution is ~-0.14 mm vs the aunuu arm, i.e. neutral to
mildly negative: the model already reads synoptic pressure implicitly
through hgt/omega/moisture channels.

Data-side conclusion (all three levers tested, all flat/negative):
- more stations: aunuu -0.43 (label noise), afono_UH ineligible
- more DEM channels: elev1 vs 4ch ~0.16 (noise)
- more covariates: slp ~neutral

Weekly model sits at the data noise floor; remaining upside is
methodological (validation-fit output calibration, diversity-aware
ensemble selection), not additional inputs.
