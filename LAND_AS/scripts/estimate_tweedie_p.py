"""Estimate the Tweedie power p for a dataset NPZ via the variance-mean
power law (Hunt 2025, arXiv:2509.08369): Var(Y_b) = phi * E[Y_b]^p across
station x month-of-year blocks, so OLS of log var on log mean gives p.

Usage: python -m LAND_AS.scripts.estimate_tweedie_p [--dataset PATH]
"""
import argparse

import numpy as np

from LAND_AS import config


def estimate(path):
    with np.load(path, allow_pickle=True) as raw:
        target = raw["rainfall_mm_raw"].astype(float)
        stations = raw["stations"].astype(str)
        years = raw["years"].astype(int)
        months = raw["months"].astype(int)
    train = (np.isin(stations, list(config.TEST_STATIONS), invert=True)
             & (years <= config.TRAIN_YEAR_END))
    key = np.char.add(np.char.add(stations[train], "_m"), months[train].astype(str))
    means, variances = [], []
    for block in np.unique(key):
        y = target[train][key == block]
        if len(y) >= 20 and y.mean() > 0:
            means.append(y.mean())
            variances.append(y.var(ddof=1))
    slope, intercept = np.polyfit(np.log(means), np.log(variances), 1)
    resid = np.log(variances) - (slope * np.log(means) + intercept)
    se = float(np.sqrt((resid @ resid) / (len(means) - 2)
                       / ((np.log(means) - np.log(means).mean()) ** 2).sum()))
    print(f"{path}: {train.sum()} train rows, {len(means)} blocks, "
          f"zeros={100 * (target[train] == 0).mean():.2f}%")
    print(f"  p = {slope:.3f} +- {1.96 * se:.3f}  (R2={1 - (resid @ resid) / ((np.log(variances) - np.log(variances).mean()) ** 2).sum():.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(config.DATASET_PATH))
    args = parser.parse_args()
    estimate(args.dataset)
