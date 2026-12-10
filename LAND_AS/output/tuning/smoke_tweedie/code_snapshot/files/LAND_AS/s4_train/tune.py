"""Stage 4 entry point: Optuna hyperparameter tuning over CV folds.

Each trial samples HPs, trains on every fold from s2_dataset.data.cv_folds
(kfold/LOSO/temporal/both) via s3_model.engine.fit, and returns the
fold-aggregated objective. Writes output/tuning/<study>/{study.db,best.json,
trials.csv} -- best.json is what train.py loads via --study/--trial.

Usage: python -m LAND_AS.s4_train.tune --study NAME [options]
"""
import argparse
from pathlib import Path

import numpy as np
import optuna
import torch

from LAND_AS import config
from LAND_AS.s2_dataset.data import (
    DEM_LOCAL_CHOICES,
    DEM_REGIONAL_CHOICES,
    crop_from_hp,
    cv_folds,
    load_data,
    loaders,
    model_metadata,
    normalized_bundle,
)
from LAND_AS.s3_model.engine import device, fit, save_json
from LAND_AS.s3_model.model import build_model
from LAND_AS.provenance import TRAIN_SOURCE_FILES, snapshot_code


def main():
    parser = argparse.ArgumentParser(description="Tune the weekly American Samoa LAND model.")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min-epochs", type=int, default=30,
                        help="early stopping is not allowed before this many epochs")
    parser.add_argument("--opt-metric", default="mae", choices=["mae", "mse", "mse_ratio"],
                        help="objective and checkpoint monitor; mse_ratio divides validation MSE by each fold's train-mean MSE")
    parser.add_argument("--cv-mode", default="kfold", choices=["kfold", "loso", "loso_recent", "temporal", "both"],
                        help="validation fold design: spatial k-fold/LOSO, blocked years, or LOSO+temporal")
    parser.add_argument("--fold-agg", default="mean", choices=["mean", "median"],
                        help="aggregate fold scores by mean or median")
    parser.add_argument("--model-type", default="gamma", choices=["gamma", "huber", "bern_gamma"],
                        help="output head to tune")
    parser.add_argument("--loss-type", default="huber", choices=["huber", "huber_weighted", "tweedie"],
                        help="scalar-head loss when --model-type huber")
    parser.add_argument("--huber-delta", type=float, default=0.5)
    parser.add_argument("--tweedie-p", type=float, default=1.5,
                        help="Tweedie power when --loss-type tweedie; estimate with "
                             "scripts/estimate_tweedie_p.py (weekly ~1.6)")
    parser.add_argument("--lambda-bce", type=float, default=1.0,
                        help="occurrence-loss weight when --model-type bern_gamma")
    parser.add_argument("--rainfall-weight", action="store_true",
                        help="weight the Gamma amount NLL by log1p(target); ignored by scalar Huber")
    parser.add_argument("--balanced-stations", action="store_true",
                        help="sample training weeks with equal expected station weight")
    parser.add_argument("--search-space", default="core", choices=["core", "broad", "narrow"],
                        help="core retunes v5-sensitive knobs; broad also searches model width, dropout, "
                             "batch size, and DEM size; narrow is the dem025v2-informed space (lags and "
                             "ablations fixed, mid-size DEM windows only)")
    parser.add_argument("--daily", action="store_true",
                        help="tune on daily_dataset.npz (lag weeks become lag days)")
    parser.add_argument("--dataset", type=str, action="append", default=None,
                        help="dataset NPZ to tune on (default: the config path for the freq); "
                             "repeat the flag to tune across datasets — each trial then also "
                             "samples dem_cell_km to pick which one it trains on")
    parser.add_argument("--study", default="weekly_land")
    args = parser.parse_args()

    freq = "daily" if args.daily else "weekly"
    dataset_paths = ([Path(p) for p in args.dataset]
                     if args.dataset else [config.dataset_path_for(freq)])
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    # Keyed by DEM cell size; rows/splits are identical across resolutions so
    # a single fold set serves every bundle — only the DEM arrays differ.
    bundles = {}
    for p in dataset_paths:
        b = load_data(path=p, freq=freq)
        bundles[b.metadata.get("dem_cell_km", 1.0)] = b
    dem_cell_km = next(iter(bundles))
    bundle = bundles[dem_cell_km]
    dataset_path = dataset_paths[0]
    folds = cv_folds(bundle, count=args.folds, mode=args.cv_mode)
    if not folds:
        raise ValueError(f"{args.cv_mode} produced no validation folds; use --folds >= 2")
    output = config.TUNING_DIR / args.study
    output.mkdir(parents=True, exist_ok=True)
    snapshot_code(output / "code_snapshot", TRAIN_SOURCE_FILES, dataset_path=dataset_path)
    print(f"using device: {device()}")
    print(f"{args.cv_mode} CV for tuning: {len(folds)} folds; aggregation={args.fold_agg}")

    def objective(trial):
        # Fixed knobs live in config.DEFAULTS; only params with measured
        # importance are searched (v5: lr >> rain_lag ~ local_dem_cfg >> rest).
        if len(bundles) > 1:
            cell_km = trial.suggest_categorical("dem_cell_km", sorted(bundles))
        else:
            cell_km = dem_cell_km
        trial_bundle = bundles[cell_km]
        hp = {
            **config.DEFAULTS,
            "model_type": args.model_type,
            "rainfall_weight": args.rainfall_weight,
            "balanced_stations": args.balanced_stations,
            "dem_cell_km": cell_km,
        }
        if args.search_space == "narrow":
            # dem025v2-informed space: elevation-only DEM, no antecedent lags,
            # lightweight branch, and the DEM windows / widths that scored well.
            hp.update({
                "climate_lag_weeks": 0,
                "rain_lag_weeks": 0,
                "lightweight": 1,
                "dem_channels": 1,
                "learning_rate": trial.suggest_float("learning_rate", 3e-5, 5e-4, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 2e-4, log=True),
                "local_dem_cfg": trial.suggest_categorical("local_dem_cfg", [2, 3, 4, 6]),
                "regional_dem_cfg": trial.suggest_categorical("regional_dem_cfg", [2, 4, 6, 7, 8]),
                "climate_units": int(bundle.metadata["climate_block"])
                    * trial.suggest_int("climate_multiplier", 5, 13),
                "dem_units": trial.suggest_categorical("dem_units", [32, 96]),
                "month_units": trial.suggest_categorical("month_units", [16, 64]),
                "hidden_units": trial.suggest_categorical("hidden_units", [256, 320, 384]),
                "dropout": trial.suggest_float("dropout", 0.25, 0.65),
                "batch_size": trial.suggest_categorical("batch_size", [64, 512, 2048]),
                "dem_size": trial.suggest_int("dem_size", 6, 10),
            })
        else:
            hp.update({
                "climate_lag_weeks": trial.suggest_int("climate_lag_weeks", 0, bundle.metadata["lag_max"]),
                "rain_lag_weeks": trial.suggest_int("rain_lag_weeks", 0, bundle.metadata["lag_max"]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
                "local_dem_cfg": trial.suggest_int("local_dem_cfg", 0, len(DEM_LOCAL_CHOICES) - 1),
                "regional_dem_cfg": trial.suggest_int("regional_dem_cfg", 0, len(DEM_REGIONAL_CHOICES) - 1),
            })
        # climate_units must be a multiple of the channel count, which grows
        # with climate_lag_weeks; keep the per-channel conv width fixed so
        # every lag depth stays compatible (core = DEFAULTS width, broad = searched).
        channels = int(bundle.metadata["climate_block"]) * (1 + hp["climate_lag_weeks"])
        if args.search_space == "broad":
            hp.update({
                "climate_units": channels * trial.suggest_int("climate_multiplier", 4, 16),
                "dem_units": trial.suggest_categorical("dem_units", [16, 32, 64, 96]),
                "month_units": trial.suggest_categorical("month_units", [8, 16, 32, 64]),
                "hidden_units": trial.suggest_categorical("hidden_units", [128, 192, 256, 320, 384]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.7),
                "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512, 1024, 2048]),
                "dem_size": trial.suggest_int("dem_size", 4, 12),
                # Architecture ablations (DM-style lightweight branch,
                # dropping antecedent-rain input, elevation-only DEM).
                "lightweight": trial.suggest_categorical("lightweight", [0, 1]),
            })
            if not trial.suggest_categorical("use_lag", [0, 1]):
                hp["rain_lag_weeks"] = 0
            if trial.suggest_categorical("dem_elev_only", [0, 1]):
                hp["dem_channels"] = 1
        elif args.search_space == "core":
            hp["climate_units"] = channels * (
                config.DEFAULTS["climate_units"] // bundle.metadata["climate_block"]
            )
        if args.model_type == "huber":
            hp["loss_type"] = args.loss_type
            hp["huber_delta"] = args.huber_delta
            hp["tweedie_p"] = args.tweedie_p
        if args.model_type == "bern_gamma":
            hp["lambda_bce"] = args.lambda_bce
        print(f"trial {trial.number} hps: "
              + ", ".join(f"{k}={v}" for k, v in hp.items()))
        crop = crop_from_hp(hp)
        trial_metadata = model_metadata(trial_bundle, climate_lag=hp["climate_lag_weeks"], rain_lag=hp["rain_lag_weeks"], dem_channels=hp.get("dem_channels"))
        scores, raw_scores = [], []
        fit_monitor = "mse" if args.opt_metric in ("mse", "mse_ratio") else "mae"
        for train_index, val_index in folds:
            fold_bundle = normalized_bundle(trial_bundle, train_index)
            fold_loaders = loaders(
                fold_bundle, {"train": train_index, "val": val_index}, hp["batch_size"],
                crop=crop, balance_stations=hp["balanced_stations"],
            )
            model = build_model(hp, trial_metadata)
            fit_kwargs = {}
            if args.model_type == "bern_gamma":
                # pos_weight for the occurrence BCE: fold-local class ratio
                fold_target = fold_bundle.arrays["target"][train_index]
                n_wet = int((fold_target > 0).sum())
                fit_kwargs["dry_wet_ratio"] = (len(train_index) - n_wet) / max(n_wet, 1)
                fit_kwargs["lambda_bce"] = hp["lambda_bce"]
            _, score = fit(
                model, fold_loaders["train"], fold_loaders["val"], args.epochs, args.patience,
                hp["learning_rate"], hp["weight_decay"], fold_bundle.stats["target_scale"], device(),
                rainfall_weight=hp["rainfall_weight"], monitor=fit_monitor,
                min_epochs=args.min_epochs, huber_delta=hp.get("huber_delta", 0.5),
                loss_type=hp.get("loss_type"), tweedie_p=hp.get("tweedie_p", 1.5), **fit_kwargs,
            )
            raw_scores.append(score)
            if args.opt_metric == "mse_ratio":
                target = fold_bundle.arrays["target"][val_index].numpy()
                baseline = np.mean(fold_bundle.arrays["target"][train_index].numpy())
                denominator = np.mean((target - baseline) ** 2)
                score = score / max(float(denominator), 1e-8)
            scores.append(score)
        trial.set_user_attr("fold_scores", scores)
        trial.set_user_attr("fold_scores_raw", raw_scores)
        aggregate = np.median(scores) if args.fold_agg == "median" else np.mean(scores)
        return float(aggregate)

    storage = f"sqlite:///{output / 'study.db'}"
    study = optuna.create_study(
        study_name=args.study, storage=storage, load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
    )
    study.optimize(objective, n_trials=args.trials, catch=(RuntimeError, ValueError))
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError(f"No trials completed successfully ({len(study.trials)} attempted)")
    best = dict(study.best_params)
    # Persist fixed settings and the tuning objective so trained runs reproduce it
    best.update({
        "monitor": "mse" if args.opt_metric == "mse_ratio" else args.opt_metric,
        "opt_metric": args.opt_metric,
        "min_epochs": args.min_epochs,
        "model_type": args.model_type,
        "rainfall_weight": args.rainfall_weight,
        "balanced_stations": args.balanced_stations,
        "cv_mode": args.cv_mode,
        "fold_agg": args.fold_agg,
        "search_space": args.search_space,
        "dataset_freq": freq,
        "dataset_paths": [str(p) for p in dataset_paths],
    })
    # dem_cell_km is already in best_params when it was a sampled dimension
    best.setdefault("dem_cell_km", dem_cell_km)
    if args.model_type == "huber":
        best["loss_type"] = args.loss_type
        best["huber_delta"] = args.huber_delta
        best["tweedie_p"] = args.tweedie_p
    if args.model_type == "bern_gamma":
        best["lambda_bce"] = args.lambda_bce
    save_json(best, output / "best.json")
    study.trials_dataframe().to_csv(output / "trials.csv", index=False)
    print(f"best {args.opt_metric}={study.best_value:.3f}; parameters saved to {output / 'best.json'}")


if __name__ == "__main__":
    main()
