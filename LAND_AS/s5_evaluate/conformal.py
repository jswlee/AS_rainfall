"""Fold-level split-conformal calibration of saved seed-std uncertainty.

Each LOSO fold model predicts its held-out station's rows (data it never
saw -> legitimate calibration set). Pooled |residual|/sigma quantiles
give a single scale factor applied to test uncertainty; coverage on the
frozen test set is then a fair evaluation of the calibrated intervals.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from LAND_AS.s2_dataset.data import (
    DEM_LOCAL_CHOICES,
    DEM_REGIONAL_CHOICES,
    _crop_patch,
    load_data,
    normalized_bundle,
)
from LAND_AS.s3_model.model import build_model, prediction_mean


def fold_features(bundle, fold_stats, hp, idx, n_dem):
    nb = normalized_bundle(bundle, stats=fold_stats)
    a = nb.arrays
    block = bundle.metadata["climate_block"]
    loc_cfg = DEM_LOCAL_CHOICES[int(hp.get("local_dem_cfg", 0))]
    reg_cfg = DEM_REGIONAL_CHOICES[int(hp.get("regional_dem_cfg", 0))]
    dem_idx = a["station_dem_idx"][idx]
    loc = _crop_patch(a["local_dem"][dem_idx], *loc_cfg)[:, :n_dem]
    reg = _crop_patch(a["regional_dem"][dem_idx], *reg_cfg)[:, :n_dem]
    return {
        "climate": a["climate"][idx][:, :block],
        "local_dem": loc,
        "regional_dem": reg,
        "month": a["month"][idx],
        "lag": np.zeros((len(idx), 0), dtype=np.float32),
    }


def predict(model, feats, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, feats["climate"].shape[0], bs):
            c = {k: torch.as_tensor(v[i : i + bs]) for k, v in feats.items()}
            out.append(prediction_mean(model, model(c)).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="LAND_AS/data/weekly_dataset_0p25km.npz")
    args = ap.parse_args()
    run_dir = Path("LAND_AS/output/runs") / args.run
    hp = json.loads((run_dir / "hyperparameters.json").read_text())
    bundle = load_data(args.dataset)
    n_dem = 4

    z_scores = []  # |residual| / sigma pooled over fold val rows
    folds = sorted(run_dir.glob("fold_*"))
    train_stations = sorted(set(bundle.metadata["stations"][bundle.splits["train"]].astype(str)))
    stations = bundle.metadata["stations"].astype(str)
    years = bundle.metadata["years"]
    for held_out, fd in zip(train_stations, folds):
        val_idx = bundle.splits["train"][(stations[bundle.splits["train"]] == held_out) & (years[bundle.splits["train"]] >= 2000)]
        if len(val_idx) == 0:
            val_idx = bundle.splits["train"][stations[bundle.splits["train"]] == held_out]
        if len(val_idx) == 0 or not list(fd.glob("seed_*.pt")):
            continue
        preds = []
        for ck in sorted(fd.glob("seed_*.pt")):
            stats = json.loads((fd / f"{ck.stem}_normalization.json").read_text())
            sd = torch.load(ck, map_location="cpu", weights_only=True)["state_dict"]
            feats = fold_features(bundle, stats, hp, val_idx, sd["dem.0.weight"].shape[1])
            meta = {"climate_shape": tuple(feats["climate"].shape[1:]),
                    "dem_channels": sd["dem.0.weight"].shape[1], "lag_dim": 0}
            model = build_model(hp, meta).eval()
            model.load_state_dict(sd)
            preds.append(predict(model, feats) * float(stats["target_scale"]))
        preds = np.stack(preds)
        y = bundle.metadata["_raw"]["target"][val_idx]
        resid = np.abs(y - preds.mean(axis=0))
        sigma = preds.std(axis=0) + 1e-6
        z_scores.append(resid / sigma)
        print(f"{held_out:18s} n={len(val_idx):4d} fold-mean cov@1sigma={np.mean(resid <= sigma):.2f}")
    z = np.concatenate(z_scores)
    for cov in (0.68, 0.9):
        print(f"conformal factor for {cov:.0%}: {np.quantile(z, cov):.2f}")

    # Apply to test predictions (mean over members = pred, std = sigma)
    tp = np.load(run_dir / "evaluation" / "test_predictions.npz")
    obs, pred, sig = tp["observed"], tp["predicted"], tp["uncertainty"] + 1e-6
    for cov in (0.68, 0.9):
        q = np.quantile(z, cov)
        print(f"test coverage @ nominal {cov:.0%}: raw={np.mean(np.abs(obs-pred) <= sig):.3f} calibrated={np.mean(np.abs(obs-pred) <= q*sig):.3f}")


if __name__ == "__main__":
    main()
