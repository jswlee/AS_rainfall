"""Island-wide rainfall maps from a trained LAND run.

Reads the DEM GeoTIFF once, coarsens it to the dataset's ``dem_cell_km``
grid, slices local/regional DEM patches per land cell (same -1 ocean
sentinel + crop conventions as training), drives the model with
station-mean reanalysis forcing for every test week, and writes an npz
of gridded predictions plus a PNG figure.

Requires a lag-free run (climate_lag_weeks=0, lag_dim=0): antecedent
inputs are only defined on station series, not grid cells.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from affine import Affine
from rasterio.warp import Resampling, reproject

from LAND_AS.config import TEST_STATIONS
from LAND_AS.s1_prepare.config import DEM_PATH, STATION_METADATA_PATH
from LAND_AS.s1_prepare.load_raw import load_station_metadata
from LAND_AS.s2_dataset.data import (
    DEM_LOCAL_CHOICES,
    DEM_REGIONAL_CHOICES,
    _crop_patch,
)
from LAND_AS.s3_model.model import build_model, prediction_mean


def coarse_dem(tif_path, cell_km):
    """Read + average-reproject the 10 m DEM to a cell_km grid; -> (4,H,W), lats, lons."""
    src = rasterio.open(tif_path)
    b = src.bounds
    mean_lat = np.deg2rad((b.top + b.bottom) / 2)
    dlat = cell_km / 111.32
    dlon = cell_km / (111.32 * np.cos(mean_lat))
    rows = int(np.ceil((b.top - b.bottom) / dlat))
    cols = int(np.ceil((b.right - b.left) / dlon))
    dst_tr = Affine(dlon, 0, b.left, 0, -dlat, b.top)
    out = np.empty((3, rows, cols), dtype=np.float32)
    for band in range(3):
        reproject(
            source=rasterio.band(src, band + 1),
            destination=out[band],
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_tr,
            dst_crs=src.crs,
            resampling=Resampling.average,
        )
    elev, slope, aspect = out
    # Source bands carry -32768 nodata that average-reprojection smears
    # into edge cells; a coarse cell contaminated by it has impossible
    # slope/aspect -> flag whole cell as ocean (the -1 sentinel convention
    # the dataset builder uses for out-of-range cells).
    bad = (slope < -10) | (aspect < 0) | (aspect > 360) | np.isnan(out).any(axis=0)
    land = (elev >= 0) & ~bad
    asp = np.deg2rad(aspect)
    dem = np.stack([elev, slope, np.sin(asp), np.cos(asp)]).astype(np.float32)
    dem[:, ~land] = -1.0
    lons = b.left + (np.arange(cols) + 0.5) * dlon
    lats = b.top - (np.arange(rows) + 0.5) * dlat
    return dem, lats, lons, land, dst_tr, src.crs


def base_patch(dem, r, c, size):
    """(4,H,W) slice centered on (r,c), -1-padded out of bounds."""
    half = size // 2
    out = np.full((dem.shape[0], size, size), -1.0, dtype=np.float32)
    r0, r1 = r - half, r + half + 1
    c0, c1 = c - half, c + half + 1
    sr0, sr1 = max(r0, 0), min(r1, dem.shape[1])
    sc0, sc1 = max(c0, 0), min(c1, dem.shape[2])
    out[:, sr0 - r0 : sr1 - r0, sc0 - c0 : sc1 - c0] = dem[:, sr0:sr1, sc0:sc1]
    return out


def predict(model, feats, batch=2048):
    outs = []
    n = feats["climate"].shape[0]
    with torch.no_grad():
        for i in range(0, n, batch):
            chunk = {k: torch.as_tensor(v[i : i + batch]) for k, v in feats.items()}
            outs.append(prediction_mean(model, model(chunk)).cpu().numpy())
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="LAND_AS/data/weekly_dataset_0p25km.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-weeks", type=int, default=0, help="0 = all test weeks")
    args = ap.parse_args()

    run_dir = Path("LAND_AS/output/runs") / args.run
    hp = json.loads((run_dir / "hyperparameters.json").read_text())
    assert hp.get("climate_lag_weeks", 0) == 0, "map2d needs a climate-lag-free run"
    z = np.load(args.dataset, allow_pickle=True)
    raw = {k: z[k] for k in z.files}
    nwk = raw["reanalysis_patches"].shape[0]

    stations = raw["stations"].astype(str)
    test_mask = np.isin(stations, list(TEST_STATIONS)) & (raw["years"] > 2016)
    tidx = np.where(test_mask)[0]
    keys = np.unique(raw["years"][tidx] * 10000 + raw["days"][tidx])
    if args.max_weeks:
        keys = keys[: args.max_weeks]
    weeks = [(k // 10000, k % 10000) for k in keys]
    print(f"{len(weeks)} test weeks, {test_mask.sum()} test rows")

    cell_km = float(hp.get("dem_cell_km", 1.0))
    dem, lats, lons, land, grid_tr, grid_crs = coarse_dem(DEM_PATH, cell_km)
    cells = np.argwhere(land)  # (row, col) land cells
    print(f"grid {dem.shape[1]}x{dem.shape[2]} @ {cell_km} km, {len(cells)} land cells")

    loc_cfg = DEM_LOCAL_CHOICES[int(hp.get("local_dem_cfg", 0))]
    reg_cfg = DEM_REGIONAL_CHOICES[int(hp.get("regional_dem_cfg", 0))]
    loc_base, reg_base = raw["dem_local_raw"].shape[-1], raw["dem_regional_raw"].shape[-1]
    first_sd = torch.load(sorted(run_dir.glob("fold_*/seed_*.pt"))[0], map_location="cpu", weights_only=True)["state_dict"]
    n_dem = first_sd["dem.0.weight"].shape[1]  # trained input depth (4 for pre-fix elev-only runs)
    loc_p = np.empty((len(cells), n_dem, loc_cfg[0], loc_cfg[0]), dtype=np.float32)
    reg_p = np.empty((len(cells), n_dem, reg_cfg[0], reg_cfg[0]), dtype=np.float32)
    for i, (r, c) in enumerate(cells):
        loc_p[i] = _crop_patch(base_patch(dem, r, c, loc_base), *loc_cfg)[:n_dem]
        reg_p[i] = _crop_patch(base_patch(dem, r, c, reg_base), *reg_cfg)[:n_dem]

    ckpts = sorted(run_dir.glob("fold_*/seed_*.pt"))
    climate_blk = raw["reanalysis_patches"]  # (n,30,3,3) raw
    month_oh = raw["month_onehot"]
    # Load every checkpoint + fold stats once: (model, climate stats,
    # pre-normalized dem patches, target_scale)
    members = []
    for ck in ckpts:
        stats = json.loads((ck.parent / f"{ck.stem}_normalization.json").read_text())
        sd = torch.load(ck, map_location="cpu", weights_only=True)["state_dict"]
        meta = {"climate_shape": tuple(raw["reanalysis_patches"].shape[1:]),
                "dem_channels": sd["dem.0.weight"].shape[1], "lag_dim": 0}
        model = build_model(hp, meta).eval()
        model.load_state_dict(sd)
        lm, ls = np.asarray(stats["local_dem_mean"]), np.asarray(stats["local_dem_std"])
        rm, rs = np.asarray(stats["regional_dem_mean"]), np.asarray(stats["regional_dem_std"])
        members.append((
            model,
            np.asarray(stats["climate_mean"], dtype=np.float32),
            np.asarray(stats["climate_std"], dtype=np.float32),
            ((loc_p - lm[:n_dem, None, None]) / ls[:n_dem, None, None]).astype(np.float32),
            ((reg_p - rm[:n_dem, None, None]) / rs[:n_dem, None, None]).astype(np.float32),
            float(stats["target_scale"]),
        ))
    print(f"{len(members)} checkpoints loaded")

    maps = np.full((len(weeks), dem.shape[1], dem.shape[2]), np.nan, dtype=np.float32)
    for w, (yr, dy) in enumerate(weeks):
        rows = tidx[(raw["years"][tidx] == yr) & (raw["days"][tidx] == dy)]
        cl_raw = climate_blk[rows].mean(axis=0)  # station-mean forcing (30,3,3)
        m_oh = month_oh[rows].mean(axis=0)
        m_oh = (m_oh / m_oh.sum()).astype(np.float32)
        acc = np.zeros(len(cells), dtype=np.float64)
        for model, cm, cs, loc_n, reg_n, tscale in members:
            feats = {
                "climate": np.repeat(((cl_raw - cm[:, None, None]) / cs[:, None, None])[None], len(cells), axis=0).astype(np.float32),
                "local_dem": loc_n,
                "regional_dem": reg_n,
                "month": np.repeat(m_oh[None], len(cells), axis=0),
                "lag": np.zeros((len(cells), 0), dtype=np.float32),
            }
            acc += predict(model, feats) * tscale
        acc /= len(members)
        maps[w, cells[:, 0], cells[:, 1]] = acc
        if w % 40 == 0:
            print(f"week {w+1}/{len(weeks)} island-mean {acc.mean():.1f} mm", flush=True)

    out_dir = Path(args.out or f"LAND_AS/output/maps/{args.run}")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_st = load_station_metadata(STATION_METADATA_PATH)
    st_pts = {s: meta_st[s] for s in TEST_STATIONS if s in meta_st}
    np.savez_compressed(
        out_dir / "maps.npz",
        lats=lats, lons=lons, land=land, dem=dem, weeks=np.asarray(weeks),
        maps=maps, mean_map=np.nanmean(maps, axis=0),
    )

    mean_map = np.nanmean(maps, axis=0)
    with rasterio.open(
        out_dir / "mean_rainfall.tif", "w", driver="GTiff",
        height=mean_map.shape[0], width=mean_map.shape[1], count=1,
        dtype="float32", crs=grid_crs, transform=grid_tr, nodata=np.nan,
    ) as dst:
        dst.write(mean_map.astype(np.float32), 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, arr, title in [
        (axes[0], np.where(land, dem[0], np.nan), "Elevation (m)"),
        (axes[1], mean_map, f"LAND mean weekly rainfall {int(weeks[0][0])}-{int(weeks[-1][0])} (mm)"),
        (axes[2], np.where(land, maps[np.nanargmax(np.nanmean(np.where(land, maps, np.nan), axis=(1, 2)))], np.nan), "Wettest week (mm)"),
    ]:
        im = ax.imshow(arr, extent=[lons.min(), lons.max(), lats.min(), lats.max()], origin="upper", cmap="terrain" if ax is axes[0] else "YlGnBu")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=9)
    obs_mean = {s: raw["rainfall_mm_raw"][test_mask & (stations == s)].mean() for s in st_pts}
    for ax in axes:
        for s, pt in st_pts.items():
            ax.scatter(pt["longitude"], pt["latitude"], c="k", s=14)
            ax.annotate(f'{s.split("_")[0]}\n{obs_mean.get(s, np.nan):.0f}mm', (pt["longitude"], pt["latitude"]), fontsize=6, color="k", xytext=(3, 3), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(out_dir / "map.png", dpi=160)
    print(f"wrote {out_dir/'maps.npz'} and {out_dir/'map.png'}")


if __name__ == "__main__":
    main()
