"""Loads the elevation, soil, rainfall, land-ownership and wetland layers and reprojects
them onto one UTM 10N grid (EPSG:32610) set by the clipped DEM.

Outputs
-------
output/dem_utm.tif       elevation (m), float32
output/k_factor.tif      RUSLE K-factor (soil erodibility), float32
output/r_factor.tif      rainfall erosivity R (MJ·mm/ha/h/yr), float32
output/ownership.tif     penalty multiplier  (1 / 3 / 10), float32
output/wetland_mask.tif  1 = excluded (wetland or riparian), float32
output/gpx_utm.npy       (N, 2) float64 — (easting, northing) of existing trail
output/gpx_elev.npy      (N,)   float64 — elevation along existing trail (m)

Returns (from run_phase1)
--------------------------
A dict called "layers" containing all arrays plus rasterio profile / transform
and the (row, col) grid indices of the Castle Rock start and Waddell Beach end.
"""

from pathlib import Path

import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import Polygon, box as shapely_box
from pyproj import Transformer
import gpxpy

from config import (
    OUTPUT_DIR,
    MAPS_DIR,
    DEM_PATH,
    PRISM_PATH,
    SSURGO_SHP,
    SSURGO_TAB,
    CPAD_SHP,
    NWI_GPKG,
    GPX_PATH,
    BBOX_GEO,
    START_LATLON,
    END_LATLON,
    UTM_CRS,
    GEO_CRS,
    NODATA,
    COMP_COL_COMPPCT,
    COMP_COL_COKEY,
    COMP_COL_MUKEY,
    HORIZ_COL_HZDEPT,
    HORIZ_COL_KFFACT,
    HORIZ_COL_COKEY,
    CPAD_ACCESS_PENALTIES,
    PENALTY_PRIVATE,
    PRISM_R_COEFF,
    PRISM_R_EXP,
)


def _log(msg: str, indent: int = 0) -> None:
    print("  " * indent + msg)


def _save_raster(arr: np.ndarray, profile: dict, path: Path) -> None:
    """Write a float32 array to a compressed GeoTIFF, storing NaN as NODATA."""
    out = np.where(np.isnan(arr), NODATA, arr).astype(np.float32)
    p = {**profile, "dtype": "float32", "count": 1, "nodata": NODATA, "compress": "lzw"}
    with rasterio.open(path, "w", **p) as dst:
        dst.write(out, 1)
    _log(f"→ {path.name}", 2)


def _bbox_in_crs(target_crs) -> Polygon:
    """Return the study bounding box as a Shapely polygon in *target_crs*."""
    box_geo = shapely_box(
        BBOX_GEO["west"],
        BBOX_GEO["south"],
        BBOX_GEO["east"],
        BBOX_GEO["north"],
    )
    crs_str = str(target_crs).upper()
    if crs_str in ("EPSG:4326", "EPSG:4269"):
        return box_geo
    gdf = gpd.GeoDataFrame(geometry=[box_geo], crs=GEO_CRS)
    return gdf.to_crs(target_crs).geometry.iloc[0]


def _clip_and_reproject(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clip a GeoDataFrame to the study bbox, then reproject to UTM 10N."""
    bbox_native = _bbox_in_crs(gdf.crs)
    # Spatial filter first (fast), then precise clip
    candidates = gdf[gdf.geometry.intersects(bbox_native)].copy()
    clipped = gpd.clip(candidates, bbox_native)
    return clipped.to_crs(UTM_CRS)


# Step 1: DEM


def load_and_clip_dem() -> tuple[np.ndarray, dict]:
    """
    Read the USGS 1/3 arc-second DEM tile, clip to the study bbox,
    and reproject to UTM 10N with bilinear interpolation.

    The resulting (H, W) float32 array and rasterio profile become the
    canonical template grid for every subsequent rasterization step.
    """
    _log("Step 1 — DEM: clip + reproject to UTM 10N")

    with rasterio.open(DEM_PATH) as src:
        window = window_from_bounds(
            BBOX_GEO["west"],
            BBOX_GEO["south"],
            BBOX_GEO["east"],
            BBOX_GEO["north"],
            src.transform,
        )
        clipped = src.read(1, window=window).astype(np.float32)
        clip_transform = src.window_transform(window)
        src_crs = src.crs
        src_nodata = src.nodata

    if src_nodata is not None:
        clipped[clipped == src_nodata] = np.nan

    _log(f"Clipped (geo)  : {clipped.shape[0]} rows × {clipped.shape[1]} cols", 1)
    _log(f"Elev in AOI    : {np.nanmin(clipped):.1f} – {np.nanmax(clipped):.1f} m", 1)

    # Compute UTM transform that preserves the ~9.1 m pixel size
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs,
        UTM_CRS,
        clipped.shape[1],
        clipped.shape[0],
        left=BBOX_GEO["west"],
        bottom=BBOX_GEO["south"],
        right=BBOX_GEO["east"],
        top=BBOX_GEO["north"],
    )

    dem_utm = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=clipped,
        destination=dem_utm,
        src_transform=clip_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=UTM_CRS,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )

    cell_m = dst_transform.a
    _log(
        f"UTM grid       : {dem_utm.shape[0]} rows × {dem_utm.shape[1]} cols  "
        f"({dst_h * cell_m / 1000:.1f} km × {dst_w * cell_m / 1000:.1f} km)",
        1,
    )
    _log(f"Cell size      : {cell_m:.2f} m", 1)

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": dst_w,
        "height": dst_h,
        "count": 1,
        "crs": UTM_CRS,
        "transform": dst_transform,
        "nodata": NODATA,
        "compress": "lzw",
    }

    _save_raster(dem_utm, profile, OUTPUT_DIR / "dem_utm.tif")
    return dem_utm, profile


# Step 2: K-factor (SSURGO)


def _parse_ssurgo_kfactor() -> dict[str, float]:
    """
    Build a mapping from mukey to K-factor from the SSURGO tabular files.

    Join chain
    ----------
    soilmu_a_aoi.MUKEY
        → comp.txt  [col -2 = mukey, col -1 = cokey, col 1 = comppct_r]
            → chorizon.txt  [col -2 = cokey, col 4 = hzdept_l, col 85 = kffact_r]

    For each mukey:
      - take all components; for each component take the topmost horizon's kffact_r
      - compute weighted average by component percentage
    """
    # comp.txt maps mukey to a list of (cokey, comppct_r)
    mukey_comps: dict[str, list[tuple[str, float]]] = {}
    with open(SSURGO_TAB / "comp.txt") as fh:
        for line in fh:
            r = line.strip().split("|")
            if len(r) < 3:
                continue
            mukey = r[COMP_COL_MUKEY].strip('"')
            cokey = r[COMP_COL_COKEY].strip('"')
            try:
                pct = float(r[COMP_COL_COMPPCT].strip('"'))
            except (ValueError, IndexError):
                pct = 0.0
            if mukey:
                mukey_comps.setdefault(mukey, []).append((cokey, pct))

    # chorizon.txt maps cokey to kffact_r of the topmost horizon
    cokey_top_k: dict[str, float] = {}
    cokey_horizons: dict[
        str, list[tuple[float, float]]
    ] = {}  # cokey to [(depth, kffact)]

    with open(SSURGO_TAB / "chorizon.txt") as fh:
        for line in fh:
            r = line.strip().split("|")
            if len(r) <= HORIZ_COL_KFFACT:
                continue
            cokey = r[HORIZ_COL_COKEY].strip('"')
            k_str = r[HORIZ_COL_KFFACT].strip('"')
            dep_str = r[HORIZ_COL_HZDEPT].strip('"')
            if not cokey or not k_str:
                continue
            try:
                kffact = float(k_str)
                depth = float(dep_str) if dep_str else 9999.0
            except ValueError:
                continue
            cokey_horizons.setdefault(cokey, []).append((depth, kffact))

    # Keep only the shallowest (lowest hzdept_l) horizon per cokey
    for cokey, horizons in cokey_horizons.items():
        horizons.sort(key=lambda x: x[0])
        cokey_top_k[cokey] = horizons[0][1]

    # weighted average K per mukey
    mukey_kfact: dict[str, float] = {}
    for mukey, comps in mukey_comps.items():
        valid = [(cokey_top_k[c], p) for c, p in comps if c in cokey_top_k]
        if not valid:
            mukey_kfact[mukey] = np.nan
            continue
        total_pct = sum(p for _, p in valid)
        if total_pct > 0:
            mukey_kfact[mukey] = sum(k * p for k, p in valid) / total_pct
        else:
            mukey_kfact[mukey] = float(np.mean([k for k, _ in valid]))

    n_valid = sum(1 for v in mukey_kfact.values() if not np.isnan(v))
    _log(f"SSURGO mukeys with K : {n_valid} / {len(mukey_kfact)}", 1)
    return mukey_kfact


def build_kfactor_raster(profile: dict) -> np.ndarray:
    """
    Join SSURGO K-factor to map-unit polygons and rasterize to the UTM template.

    Fallback K = 0.30 for any map unit without tabular data
    (conservative / matching project brief default).
    """
    _log("Step 2 — K-factor: SSURGO tabular join → rasterize")

    mukey_kfact = _parse_ssurgo_kfactor()

    gdf = gpd.read_file(SSURGO_SHP)
    gdf["kfactor"] = gdf["MUKEY"].astype(str).map(mukey_kfact)

    # Fallback for unresolved map units: use the area mean (more accurate than
    # the project-brief default of 0.30 now that we have real data)
    resolved = gdf["kfactor"].dropna()
    FALLBACK_K = float(resolved.mean()) if len(resolved) > 0 else 0.30
    n_missing = gdf["kfactor"].isna().sum()
    if n_missing:
        _log(
            f"Filling {n_missing} unresolved map units with area mean K = {FALLBACK_K:.3f}",
            1,
        )
    gdf["kfactor"] = gdf["kfactor"].fillna(FALLBACK_K).astype(float)

    _log(
        f"K-factor per polygon : {gdf['kfactor'].min():.3f} – "
        f"{gdf['kfactor'].max():.3f}  mean = {gdf['kfactor'].mean():.3f}",
        1,
    )

    # Sort descending so lower (more erodible) values are painted last and win overlaps
    gdf_utm = gdf.to_crs(UTM_CRS).sort_values("kfactor", ascending=False)
    shapes = [
        (geom, val)
        for geom, val in zip(gdf_utm.geometry, gdf_utm["kfactor"])
        if geom is not None and not geom.is_empty
    ]

    k_arr = rasterize(
        shapes=shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=float(FALLBACK_K),  # area mean outside SSURGO coverage
        dtype=np.float32,
        all_touched=False,
    )

    _log(
        f"K-factor raster      : {k_arr.min():.3f} – {k_arr.max():.3f}  "
        f"mean = {k_arr.mean():.3f}",
        1,
    )

    _save_raster(k_arr, profile, OUTPUT_DIR / "k_factor.tif")
    return k_arr


# Step 3: R-factor (PRISM)


def build_rfactor_raster(profile: dict) -> np.ndarray:
    """
    Clip the CONUS PRISM 30-year annual precipitation raster to the study area,
    bilinearly upsample from about 928 m to the 9.1 m UTM grid, then convert

        R = PRISM_R_COEFF · P ^ PRISM_R_EXP   (Brown & Foster 1987)
        with P in mm/yr and R in MJ·mm / ha·h·yr
    """
    _log("Step 3 — R-factor: PRISM clip + resample → RUSLE conversion")

    with rasterio.open(PRISM_PATH) as src:
        window = window_from_bounds(
            BBOX_GEO["west"],
            BBOX_GEO["south"],
            BBOX_GEO["east"],
            BBOX_GEO["north"],
            src.transform,
        )
        ppt = src.read(1, window=window).astype(np.float32)
        ppt_transform = src.window_transform(window)
        ppt_crs = src.crs
        ppt_nodata = src.nodata

    if ppt_nodata is not None:
        ppt[ppt == ppt_nodata] = np.nan

    _log(
        f"PRISM clipped  : {ppt.shape}  PPT "
        f"{np.nanmin(ppt):.0f} – {np.nanmax(ppt):.0f} mm/yr",
        1,
    )

    # Bilinear upsample to 9.1 m UTM grid
    # (PRISM is ~928 m; each PRISM cell becomes ~93×93 DEM cells)
    ppt_utm = np.full((profile["height"], profile["width"]), np.nan, dtype=np.float32)
    reproject(
        source=ppt,
        destination=ppt_utm,
        src_transform=ppt_transform,
        src_crs=ppt_crs,
        dst_transform=profile["transform"],
        dst_crs=UTM_CRS,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )

    # precipitation P to erosivity R
    valid = ppt_utm > 0
    r_arr = np.full_like(ppt_utm, np.nan)
    r_arr[valid] = PRISM_R_COEFF * (ppt_utm[valid] ** PRISM_R_EXP)

    _log(
        f"PPT in UTM grid: {np.nanmin(ppt_utm):.0f} – {np.nanmax(ppt_utm):.0f} mm/yr", 1
    )
    _log(
        f"R-factor range : {np.nanmin(r_arr):.1f} – {np.nanmax(r_arr):.1f} "
        f"MJ·mm/ha/h/yr",
        1,
    )

    _save_raster(r_arr, profile, OUTPUT_DIR / "r_factor.tif")
    return r_arr


# Step 4: ownership penalty surface (CPAD)


def build_ownership_raster(profile: dict) -> np.ndarray:
    """
    Rasterize CPAD land holdings as a penalty multiplier surface.

    ACCESS_TYP mapping
    ------------------
    "Open Access"       → 1.0  (public parkland)
    "Restricted Access" → 3.0  (land trusts, restricted open-space)
    anything else       → 10.0 (private / unknown)
    Background (no CPAD feature) → 10.0 (assume private)

    Polygons are painted in descending penalty order so public land
    always wins over private where they overlap.
    """
    _log("Step 4 — Ownership: CPAD → penalty multiplier raster")
    _log("Loading CPAD (statewide) — clipping to study area ...", 1)

    gdf = gpd.read_file(CPAD_SHP)
    gdf_clip = _clip_and_reproject(gdf)
    _log(f"CPAD features in AOI : {len(gdf_clip)}", 1)

    # any unrecognised ACCESS_TYP counts as private
    gdf_clip["penalty"] = (
        gdf_clip["ACCESS_TYP"]
        .map(CPAD_ACCESS_PENALTIES)
        .fillna(PENALTY_PRIVATE)
        .astype(float)
    )

    # Paint highest penalties first so public land (1.0) overwrites
    gdf_clip = gdf_clip.sort_values("penalty", ascending=False)

    shapes = [
        (geom, val)
        for geom, val in zip(gdf_clip.geometry, gdf_clip["penalty"])
        if geom is not None and not geom.is_empty
    ]

    own_arr = rasterize(
        shapes=shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=PENALTY_PRIVATE,  # outside all CPAD polygons = private
        dtype=np.float32,
        all_touched=False,
    )

    total = own_arr.size
    labels = {1.0: "Public (open)", 3.0: "Restricted", 10.0: "Private/unknown"}
    for val, label in labels.items():
        n = int((own_arr == val).sum())
        _log(f"  {label:22s} : {n:7,d} cells  ({100 * n / total:.1f} %)", 1)

    _save_raster(own_arr, profile, OUTPUT_DIR / "ownership.tif")
    return own_arr


# Step 5: wetland and riparian exclusion mask (NWI)


def build_wetland_mask(profile: dict) -> np.ndarray:
    """
    Union the NWI CA_Wetlands and CA_Riparian polygon layers, clip to the
    study area, and rasterize as a binary exclusion mask.

    1 = cell is excluded (wetland or riparian corridor)
    0 = passable
    """
    _log("Step 5 — Wetland/riparian exclusion mask (NWI)")

    frames: list[gpd.GeoDataFrame] = []
    for layer in ("CA_Wetlands", "CA_Riparian"):
        _log(f"Loading NWI layer : {layer} ...", 1)
        gdf = gpd.read_file(NWI_GPKG, layer=layer)
        gdf_clip = _clip_and_reproject(gdf)
        _log(f"  {len(gdf_clip)} features in AOI", 1)
        if len(gdf_clip) > 0:
            frames.append(gdf_clip[["geometry"]].copy())

    if not frames:
        _log("No wetland features in AOI — returning zero mask", 1)
        wet_arr = np.zeros((profile["height"], profile["width"]), dtype=np.float32)
        _save_raster(wet_arr, profile, OUTPUT_DIR / "wetland_mask.tif")
        return wet_arr

    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        crs=UTM_CRS,
    )

    shapes = [
        (geom, 1.0)
        for geom in combined.geometry
        if geom is not None and not geom.is_empty
    ]

    # all_touched=True is conservative, so any cell whose boundary is touched is excluded
    wet_arr = rasterize(
        shapes=shapes,
        out_shape=(profile["height"], profile["width"]),
        transform=profile["transform"],
        fill=0.0,
        dtype=np.float32,
        all_touched=True,
    )

    n_wet = int(wet_arr.sum())
    pct = 100.0 * n_wet / wet_arr.size
    _log(f"Excluded cells : {n_wet:,d}  ({pct:.1f} % of AOI)", 1)

    _save_raster(wet_arr, profile, OUTPUT_DIR / "wetland_mask.tif")
    return wet_arr


# Step 6: existing trail from GPX


def load_gpx_track(profile: dict) -> tuple:
    """
    Parse the Skyline-to-Sea GPX file, project to UTM 10N, and compute
    grid (row, col) indices for the start and end endpoints.

    Returns
    -------
    gpx_utm  : (N, 2) float64  — (easting, northing) in UTM m
    gpx_elev : (N,)   float64  — elevation (m); NaN where unavailable
    start_rc : (row, col)      — Castle Rock SP on the UTM grid
    end_rc   : (row, col)      — Waddell Beach on the UTM grid
    """
    _log("Step 6 — GPX: load existing trail, project to UTM 10N")

    with open(GPX_PATH) as fh:
        gpx = gpxpy.parse(fh)

    pts = [p for trk in gpx.tracks for seg in trk.segments for p in seg.points]
    lats = np.array([p.latitude for p in pts])
    lons = np.array([p.longitude for p in pts])
    elevs = np.array([p.elevation if p.elevation is not None else np.nan for p in pts])

    t = Transformer.from_crs(GEO_CRS, UTM_CRS, always_xy=True)
    eastings, northings = t.transform(lons, lats)
    gpx_utm = np.column_stack([eastings, northings])

    _log(f"Track points   : {len(pts)}", 1)
    _log(f"Easting range  : {eastings.min():.0f} – {eastings.max():.0f} m", 1)
    _log(f"Northing range : {northings.min():.0f} – {northings.max():.0f} m", 1)
    _log(f"Elev range     : {np.nanmin(elevs):.0f} – {np.nanmax(elevs):.0f} m", 1)

    np.save(OUTPUT_DIR / "gpx_utm.npy", gpx_utm)
    np.save(OUTPUT_DIR / "gpx_elev.npy", elevs)

    def _latlon_to_rc(lat: float, lon: float) -> tuple[int, int]:
        e, n = t.transform(lon, lat)
        tf = profile["transform"]
        col = int((e - tf.c) / tf.a)
        row = int((n - tf.f) / tf.e)  # tf.e is negative
        row = max(0, min(row, profile["height"] - 1))
        col = max(0, min(col, profile["width"] - 1))
        return row, col

    start_rc = _latlon_to_rc(*START_LATLON)
    end_rc = _latlon_to_rc(*END_LATLON)

    _log(f"Start (Castle Rock) → grid row {start_rc[0]}, col {start_rc[1]}", 1)
    _log(f"End   (Waddell Bch) → grid row {end_rc[0]},  col {end_rc[1]}", 1)

    return gpx_utm, elevs, start_rc, end_rc


# Diagnostic overview plot


def plot_phase1_overview(layers: dict) -> None:
    """
    Quick-look 2×3 figure showing all five rasters with the GPX trail overlaid.
    Saved to output/maps/phase1_overview.png.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    profile = layers["profile"]
    tf = profile["transform"]
    gpx_utm = layers["gpx_utm"]
    h, w = profile["height"], profile["width"]

    # Extent in km relative to SW corner (for intuitive axis labels)
    west_m = tf.c
    south_m = tf.f + tf.e * h

    def _to_km(arr_utm):
        """Convert an (N,2) UTM array to km offsets from the SW corner."""
        return np.column_stack(
            [
                (arr_utm[:, 0] - west_m) / 1000,
                (arr_utm[:, 1] - south_m) / 1000,
            ]
        )

    extent_km = [0, w * tf.a / 1000, 0, h * (-tf.e) / 1000]  # [left,right,bot,top]
    gpx_km = _to_km(gpx_utm)

    # Panels: (data, title, colormap, symmetric?)
    panels = [
        (layers["dem"], "DEM — Elevation (m)", "terrain", False),
        (layers["k_factor"], "RUSLE K-factor", "YlOrBr", False),
        (layers["r_factor"], "Rainfall Erosivity R", "Blues", False),
        (layers["ownership"], "Ownership Penalty", "RdYlGn_r", False),
        (layers["wetland_mask"], "Wetland / Riparian Exclusion", "Blues", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    axes_flat = axes.flatten()

    for ax, (data, title, cmap, _) in zip(axes_flat[:5], panels):
        disp = np.where(data == NODATA, np.nan, data)
        im = ax.imshow(
            disp,
            extent=extent_km,
            origin="upper",
            cmap=cmap,
            interpolation="nearest",
        )
        plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        ax.plot(
            gpx_km[:, 0], gpx_km[:, 1], "r-", lw=0.8, alpha=0.7, label="Existing trail"
        )
        ax.plot(gpx_km[0, 0], gpx_km[0, 1], "g^", ms=6, zorder=5, label="Start")
        ax.plot(gpx_km[-1, 0], gpx_km[-1, 1], "bs", ms=6, zorder=5, label="End")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Easting offset (km)")
        ax.set_ylabel("Northing offset (km)")

    # Panel 6: composite thumbnail (DEM hillshade + ownership tint)
    ax6 = axes_flat[5]
    dem_disp = np.where(layers["dem"] == NODATA, np.nan, layers["dem"])

    # Simple hillshade from DEM gradient
    dy, dx = np.gradient(np.nan_to_num(dem_disp), tf.a)
    hillshade = 1 - (0.7 * (-dx + dy) / (np.nanmax(np.abs([-dx + dy])) + 1e-6))
    hillshade = np.clip(hillshade, 0, 1)

    # Overlay ownership as semi-transparent colour
    own = layers["ownership"]
    own_norm = mcolors.Normalize(vmin=1, vmax=10)
    own_rgba = plt.cm.RdYlGn_r(own_norm(own))
    own_rgba[..., 3] = 0.4  # alpha

    ax6.imshow(
        hillshade,
        extent=extent_km,
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="bilinear",
    )
    ax6.imshow(own_rgba, extent=extent_km, origin="upper", interpolation="nearest")
    ax6.plot(
        gpx_km[:, 0], gpx_km[:, 1], "r-", lw=1.2, alpha=0.9, label="Existing trail"
    )
    ax6.plot(gpx_km[0, 0], gpx_km[0, 1], "g^", ms=7, zorder=5)
    ax6.plot(gpx_km[-1, 0], gpx_km[-1, 1], "bs", ms=7, zorder=5)
    ax6.set_title("Composite: hillshade + ownership", fontsize=10, fontweight="bold")
    ax6.set_xlabel("Easting offset (km)")
    ax6.set_ylabel("Northing offset (km)")
    ax6.legend(fontsize=7, loc="upper right")

    fig.suptitle(
        "Phase 1 — Preprocessed Data Layers\n"
        "Skyline-to-Sea Trail Optimisation  (UTM 10N / EPSG:32610)",
        fontsize=13,
        fontweight="bold",
    )

    out_path = MAPS_DIR / "phase1_overview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Overview figure → {out_path}")


def run_phase1() -> dict:
    """
    Execute all six preprocessing steps in order.

    Returns a 'layers' dict consumed by phase2_calculus.py and beyond.
    """
    print("=" * 62)
    print("  PHASE 1 — DATA PREPROCESSING")
    print("=" * 62)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "sensitivity").mkdir(exist_ok=True)
    print()

    dem, profile = load_and_clip_dem()
    print()
    k_factor = build_kfactor_raster(profile)
    print()
    r_factor = build_rfactor_raster(profile)
    print()
    ownership = build_ownership_raster(profile)
    print()
    wetland_mask = build_wetland_mask(profile)
    print()
    gpx_utm, gpx_elev, start_rc, end_rc = load_gpx_track(profile)

    layers = {
        "dem": dem,
        "k_factor": k_factor,
        "r_factor": r_factor,
        "ownership": ownership,
        "wetland_mask": wetland_mask,
        "profile": profile,
        "transform": profile["transform"],
        "gpx_utm": gpx_utm,
        "gpx_elev": gpx_elev,
        "start_rc": start_rc,
        "end_rc": end_rc,
    }

    print()
    _log("Generating Phase 1 overview figure ...")
    plot_phase1_overview(layers)

    tf = profile["transform"]
    h, w = profile["height"], profile["width"]
    print()
    print("=" * 62)
    print("  Phase 1 complete")
    print(
        f"  Grid          : {h} rows × {w} cols  ({h * tf.a / 1000:.1f} km × {w * tf.a / 1000:.1f} km)"
    )
    print(f"  Cell size     : {tf.a:.2f} m")
    print(f"  DEM range     : {np.nanmin(dem):.0f} – {np.nanmax(dem):.0f} m")
    print(f"  K range       : {k_factor.min():.3f} – {k_factor.max():.3f}")
    print(f"  R range       : {np.nanmin(r_factor):.1f} – {np.nanmax(r_factor):.1f}")
    print(f"  Start cell    : row {start_rc[0]}, col {start_rc[1]}")
    print(f"  End cell      : row {end_rc[0]},  col {end_rc[1]}")
    print("=" * 62)

    return layers


if __name__ == "__main__":
    run_phase1()
