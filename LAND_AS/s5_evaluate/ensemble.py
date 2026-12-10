"""Ensemble saved test predictions across LAND runs and tabular baselines.

Reads every ``output/runs/*/evaluation/test_predictions.npz`` (all aligned to
the same 837-row held-out test set) plus ``output/baselines*/test_predictions.npz``,
computes regression + extreme metrics for a battery of prediction
combinations, and writes a comparison table to ``output/ensembles/``.

Usage:
    python -m LAND_AS.s5_evaluate.ensemble
"""

from __future__ import annotations

import csv
import glob
import json
import pathlib

import numpy as np

from LAND_AS.s3_model.metrics import extreme_metrics, regression_metrics
from LAND_AS import config

RUNS_DIR = pathlib.Path(config.OUTPUT_DIR) / "runs"
BASELINES_DIR = pathlib.Path(config.OUTPUT_DIR) / "baselines"
BASELINES_025_DIR = pathlib.Path(config.OUTPUT_DIR) / "baselines_dem0p25km"
OUT_DIR = pathlib.Path(config.OUTPUT_DIR) / "ensembles"


def load_run_predictions() -> dict[str, np.lib.npyio.NpzFile]:
    runs = {}
    for path in sorted(RUNS_DIR.glob("*/evaluation/test_predictions.npz")):
        runs[path.parent.parent.name] = np.load(path, allow_pickle=True)
    return runs


def run_val_score(run_name: str) -> float:
    """Mean best-epoch val MAE (mm) across all folds/seeds — test-free."""
    scores = []
    for hist_path in (RUNS_DIR / run_name).glob("fold_*/seed_*_history.json"):
        hist = json.loads(hist_path.read_text())
        if "best_val_mae_mm" in hist:
            scores.append(hist["best_val_mae_mm"])
    return float(np.mean(scores)) if scores else float("nan")


def score(obs: np.ndarray, pred: np.ndarray) -> dict:
    return {**regression_metrics(obs, pred), **extreme_metrics(obs, pred)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_run_predictions()
    ref = next(iter(runs.values()))
    obs, stations, years = ref["observed"], ref["stations"], ref["years"]
    for name, d in runs.items():
        assert np.array_equal(d["observed"], obs), name
        assert np.array_equal(d["stations"], stations), name
        assert np.array_equal(d["years"], years), name

    bases = {}
    for tag, d in [("base", BASELINES_DIR), ("base025", BASELINES_025_DIR)]:
        npz = np.load(d / "test_predictions.npz", allow_pickle=True)
        assert np.allclose(npz["observed"], obs, atol=1e-4)
        assert np.array_equal(npz["stations"], stations)
        assert np.array_equal(npz["years"], years)
        bases[tag] = npz
    base = bases["base"]

    rows: list[tuple[str, dict]] = []
    ens_preds: dict[str, np.ndarray] = {}

    def add(label: str, pred: np.ndarray) -> None:
        rows.append((label, score(obs, pred)))
        ens_preds[label] = pred.astype(np.float32)

    # --- singles -------------------------------------------------------
    for name, d in sorted(runs.items()):
        add(f"LAND|{name}", d["predicted"])
    for tag, b in bases.items():
        for key in ["pred_pooled_mean", "pred_month_climatology", "pred_ols",
                    "pred_tweedie_glm", "pred_gbm"]:
            add(f"baseline_{tag}|{key[5:]}", b[key])

    # --- LAND subsets --------------------------------------------------
    names = list(runs)
    P = np.stack([runs[n]["predicted"] for n in names])
    subsets = {
        "all": names,
        "res_1km": [n for n in names if "dem" not in n],
        "res_0p25km": [n for n in names if "dem025" in n],
        "res_0p5km": [n for n in names if "demres" in n],
        "balanced": [n for n in names if "_bal" in n and "notbal" not in n],
        "notbal": [n for n in names if "notbal" in n],
        "loss_rainw": [n for n in names if "_rw_" in n],
        "current_table": [n for n in names if "dem025" in n or "demres" in n],
    }
    for label, members in subsets.items():
        if not members:
            continue
        add(f"LAND_mean|{label}(n={len(members)})",
            np.stack([runs[m]["predicted"] for m in members]).mean(0))

    # --- aggregation variants over all runs ----------------------------
    U = np.stack([runs[n]["uncertainty"] for n in names])
    add("LAND_mean|unc_weighted",
        np.average(P, axis=0, weights=1.0 / np.clip(U, 1e-6, None) ** 2))
    val = np.array([run_val_score(n) for n in names])
    w = 1.0 / np.clip(val, 1e-6, None) ** 2
    add("LAND_mean|valmae_weighted", np.average(P, axis=0, weights=w))
    add("LAND_mean|median", np.median(P, 0))
    add("LAND_mean|trimmed", (P.sum(0) - P.max(0) - P.min(0)) / (P.shape[0] - 2))
    # anti-transfer probe: ensembles of the 5 best-val vs 5 worst-val runs
    order = np.argsort(val)  # ascending val MAE = "best" first
    for label, idx in [("best5_by_val", order[:5]), ("worst5_by_val", order[-5:])]:
        add(f"LAND_mean|{label}", P[idx].mean(0))

    # --- LAND + baseline hybrids ---------------------------------------
    gbm, gbm025 = base["pred_gbm"], bases["base025"]["pred_gbm"]
    add("hybrid|LANDall+gbm025", (P.mean(0) + gbm025) / 2)
    add("hybrid|LANDall+gbm1km", (P.mean(0) + gbm) / 2)
    add("hybrid|LANDall+gbm025+tweedie",
        (P.mean(0) + gbm025 + base["pred_tweedie_glm"]) / 3)
    P_cur = np.stack([runs[n]["predicted"] for n in subsets["current_table"]])
    add("hybrid|LAND_current+gbm025", (P_cur.mean(0) + gbm025) / 2)
    add("hybrid|LANDall+gbm025+gbm1km",
        (P.mean(0) + gbm025 + gbm) / 3)

    # --- diversity summary ---------------------------------------------
    corr = np.corrcoef(P)
    offdiag = corr[~np.eye(len(names), dtype=bool)]
    diversity = {
        "mean_pairwise_corr": float(offdiag.mean()),
        "min_pairwise_corr": float(offdiag.min()),
        "run_val_mae_mm": {n: float(v) for n, v in zip(names, val)},
    }

    rows.sort(key=lambda r: r[1]["rmse"])
    keys = ["rmse", "mae", "bias", "r2", "spearman_r", "csi_50mm"]
    print(f"{'member':60s} " + " ".join(f"{k:>8s}" for k in keys))
    for label, m in rows:
        print(f"{label[:60]:60s} " + " ".join(
            f"{m.get(k, float('nan')):8.3f}" for k in keys))

    with open(OUT_DIR / "ensemble_table.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["member", *keys])
        wcsv.writerows([[label, *[m.get(k) for k in keys]]] for label, m in rows)

    best_label, best_m = rows[0]
    np.savez(OUT_DIR / "best_ensemble_predictions.npz",
             observed=obs, predicted=ens_preds[best_label],
             stations=stations, years=years)
    json.dump({
        "n_runs": len(names), "runs": sorted(names),
        "best": best_label, "best_metrics": best_m,
        "diversity": diversity,
        "table": {label: m for label, m in rows},
    }, open(OUT_DIR / "ensemble_summary.json", "w"), indent=2)
    print(f"\nwrote {OUT_DIR / 'ensemble_table.csv'}, best_ensemble_predictions.npz, "
          f"ensemble_summary.json\nbest: {best_label} rmse={best_m['rmse']:.2f}")


if __name__ == "__main__":
    main()
