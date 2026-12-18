"""
volumelib.py - sand volume change from the USGS drone height maps (DEMs).

Each Madeira survey comes with a DEM: a height map where every pixel stores the
ground height in metres (NAVD88). Subtracting two DEMs gives the height change.
The model's class maps say WHAT is at each pixel, so the change is only counted
where the model sees sand on both dates (water, buildings, cars and plants are
left out, because their "height" changes for other reasons).

USGS vertical accuracy: RMSE 3.1 cm per survey. A change smaller than the
"level of detection" LOD = 1.96 * sqrt(2) * 0.031 = 0.086 m cannot be told
apart from measurement noise, so it is also reported with those changes removed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin

RMSE = 0.031
LOD = 1.96 * np.sqrt(2) * RMSE          # ~0.086 m
SAND, VEG, WATER, OTHER = 1, 2, 0, 3     # 4-class maps; same ids 0-2 in the 7-class maps


def common_grid(files, res=0.25):
    """Grid (transform, width, height) covering the area shared by all files."""
    b = []
    for f in files:
        with rasterio.open(f) as s:
            b.append(s.bounds)
    left = max(x.left for x in b); right = min(x.right for x in b)
    bottom = max(x.bottom for x in b); top = min(x.top for x in b)
    left, top = np.ceil(left / res) * res, np.floor(top / res) * res
    w, h = int((right - left) // res), int((top - bottom) // res)
    with rasterio.open(files[0]) as s:
        crs = s.crs
    return dict(crs=crs, transform=from_origin(left, top, res, res), width=w, height=h)


def read_on_grid(path, grid, resampling, nodata):
    with rasterio.open(path) as s:
        with WarpedVRT(s, crs=grid["crs"], transform=grid["transform"], width=grid["width"],
                       height=grid["height"], resampling=resampling,
                       src_nodata=s.nodata, nodata=nodata) as v:
            return v.read(1)


def load_stack(surveys, res=0.25):
    """surveys: list of (date, dem_path, class_path). Returns grid, heights, classes."""
    files = [p for _, d, c in surveys for p in (d, c)]
    grid = common_grid(files, res)
    Z, C = [], []
    for date, dem, cls in surveys:
        z = read_on_grid(dem, grid, Resampling.average, np.nan).astype(np.float32)
        z[(z < -50) | (z > 100)] = np.nan
        c = read_on_grid(cls, grid, Resampling.mode, 255).astype(np.uint8)
        Z.append(z); C.append(c)
        print(f"  {date}: loaded")
    return grid, np.stack(Z), np.stack(C)


def volume_table(dates, Z, C, res=0.25, base=0, stable=(OTHER,)):
    """stable: classes that should not change height (four classes: other; seven classes: buildings and roads)."""
    """Sand volume change of every survey against the base survey."""
    a = res * res
    rows = []
    for i, d in enumerate(dates):
        if i == base:
            continue
        dz = Z[i] - Z[base]
        ok = np.isfinite(dz)
        sand = ok & (C[base] == SAND) & (C[i] == SAND)
        land = ok & np.isin(C[base], [SAND, VEG]) & np.isin(C[i], [SAND, VEG])
        stab = ok & np.isin(C[base], stable) & np.isin(C[i], stable)   # roads/buildings: should not move
        sig = sand & (np.abs(dz) >= LOD)
        rows.append({
            "survey": d,
            "sand area compared (m2)": sand.sum() * a,
            "net sand change (m3)": np.nansum(dz[sand]) * a,
            "mean height change (m)": np.nanmean(dz[sand]),
            "eroded (m3)": np.nansum(dz[sig & (dz < 0)]) * a,
            "deposited (m3)": np.nansum(dz[sig & (dz > 0)]) * a,
            "net change above LOD (m3)": np.nansum(dz[sig]) * a,
            "area changed beyond LOD (%)": 100 * sig.sum() / max(sand.sum(), 1),
            "sand+vegetation net change (m3)": np.nansum(dz[land]) * a,
            "stable-area median shift (m)": np.nanmedian(dz[stab]) if stab.any() else np.nan,
        })
    return pd.DataFrame(rows)


def dz_map(Z, C, i, base=0):
    dz = Z[i] - Z[base]
    dz[~((C[base] == SAND) & (C[i] == SAND))] = np.nan
    return dz
