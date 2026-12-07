"""Builds the exclusion mask, the land-use and sensitive-area penalty surface, and a
static cost raster for the maps, from the Phase 1 and Phase 2 layers.

Inputs (from output/ after Phases 1-2)
---------------------------------------
dem_utm.tif           elevation surface
k_factor.tif          RUSLE K-factor
r_factor.tif          rainfall erosivity R
ownership.tif         land-use penalty multiplier  (1 / 3 / 10)
wetland_mask.tif      NWI wetland / riparian binary  (1 = excluded)
calculus_layers.tif   Phase 2 multi-band raster (bands by index):
                        3 = slope, 4 = laplacian, 7 = flow_accum, 8 = streams

Steps
-----
1. Slope exclusion   — cells where slope > slope_max are impassable
2. Riparian buffer   — Euclidean distance transform on stream network;
                       cells within riparian_buffer_m are excluded
3. Exclusion mask    — union: slope_excl | wetland | riparian
4. Sensitive-area proximity — distance transform on (wetlands ∪ streams);
                       exponential decay multiplier added to penalty surface
5. Penalty surface   P(x,y) = ownership × proximity_multiplier
6. Cost surface      static approximation for visualisation:
                       m_viz = K · slope^1.3 · (1 + α · max(0, ∇²f)) · R
                       c_viz = w_b · slope²
                       cost  = (m_viz + c_viz) · P
                       (∇²f > 0 at concave hollows in standard math convention;
                        the brief writes max(0,−∇²f) under an inverted sign
                        convention — both express the same physical penalty)

Outputs
-------
output/exclusion_mask.tif   binary: 1 = excluded, 0 = traversable
output/penalty.tif          P(x,y) multiplier
output/cost_surface.tif     visualisation cost raster
output/maps/phase3_*.png    diagnostic maps
"""

from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource

from config import OUTPUT_DIR, MAPS_DIR, PARAMS, NODATA, MAINT_GRADE_EXP


# Band indices in calculus_layers.tif  (1-based rasterio convention)
_BAND = {
    "fx": 1,
    "fy": 2,
    "slope": 3,
    "laplacian": 4,
    "hess_lam1": 5,
    "hess_lam2": 6,
    "flow_accum": 7,
    "streams": 8,
}


def _log(msg: str, indent: int = 0) -> None:
    print("  " * indent + msg, flush=True)


def _save_raster(arr: np.ndarray, profile: dict, path: Path, nodata=None) -> None:
    nd = nodata if nodata is not None else NODATA
    out = np.where(np.isnan(arr), nd, arr).astype(np.float32)
    p = {**profile, "count": 1, "dtype": "float32", "nodata": nd, "compress": "lzw"}
    with rasterio.open(path, "w", **p) as dst:
        dst.write(out, 1)
    _log(f"→ {path.name}", 2)


def _hillshade(dem: np.ndarray, cell_size: float) -> np.ndarray:
    ls = LightSource(azdeg=315, altdeg=45)
    dem_f = np.where(np.isnan(dem), np.nanmean(dem), dem)
    return ls.hillshade(dem_f, vert_exag=2, dx=cell_size, dy=cell_size).astype(
        np.float32
    )


def _km_extent(profile: dict):
    tf = profile["transform"]
    h, w = profile["height"], profile["width"]
    west_m = tf.c
    south_m = tf.f + tf.e * h
    return [0, w * tf.a / 1000, 0, h * (-tf.e) / 1000], west_m, south_m


def _utm_to_km(xy, west_m, south_m):
    return np.column_stack([(xy[:, 0] - west_m) / 1000, (xy[:, 1] - south_m) / 1000])


# Step 1: slope exclusion


def build_slope_exclusion(slope: np.ndarray) -> np.ndarray:
    """
    Binary mask: 1 where slope > slope_max (terrain too steep to route through).
    NaN cells (outside DEM) are also marked excluded.
    """
    _log("Step 1 — Slope exclusion")
    threshold = PARAMS["slope_max"]
    excl = (~np.isfinite(slope)) | (slope > threshold)
    n = int(excl.sum())
    pct = 100 * n / slope.size
    _log(f"slope_max = {threshold}  |  excluded cells : {n:,d}  ({pct:.1f}%)", 1)
    return excl.astype(np.float32)


# Step 2: riparian buffer (distance transform on the stream network)


def build_riparian_buffer(
    streams: np.ndarray, cell_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Euclidean distance in metres from each cell to the nearest stream cell.
    Returns (dist_m, riparian_excl) where riparian_excl is 1 within
    riparian_buffer_m of any stream cell.
    """
    _log("Step 2 — Riparian buffer (distance transform on stream network)")

    stream_binary = np.isfinite(streams) & (streams >= 1.0)
    n_stream = int(stream_binary.sum())
    _log(f"Stream cells : {n_stream:,d}", 1)

    # EDT: distance (in pixels) from each cell to the nearest stream cell
    dist_px = distance_transform_edt(~stream_binary)
    dist_m = dist_px * cell_size

    buf_m = PARAMS["riparian_buffer_m"]
    riparian_excl = (dist_m <= buf_m) & np.isfinite(streams)

    n_buf = int(riparian_excl.sum())
    _log(
        f"Buffer = {buf_m} m  |  riparian excluded : {n_buf:,d}  "
        f"({100 * n_buf / stream_binary.size:.1f}%)",
        1,
    )

    return dist_m, riparian_excl.astype(np.float32)


# Step 3: combined exclusion mask


def build_exclusion_mask(
    slope_excl: np.ndarray,
    wetland_mask: np.ndarray,
    riparian_excl: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """
    Union of all exclusion layers.  Cells outside the valid DEM are also excluded.

    Returns binary float32 array: 1 = excluded, 0 = traversable.
    """
    _log("Step 3 — Combined exclusion mask")

    excl = (
        (slope_excl >= 1.0) | (wetland_mask >= 1.0) | (riparian_excl >= 1.0) | (~valid)
    )
    mask = excl.astype(np.float32)

    n_excl = int(excl.sum())
    n_valid = int(valid.sum())
    traversable = n_valid - int((excl & valid).sum())

    _log(f"Total excluded    : {n_excl:,d}  ({100 * n_excl / mask.size:.1f}%)", 1)
    _log(
        f"Traversable cells : {traversable:,d}  "
        f"({100 * traversable / n_valid:.1f}% of valid DEM)",
        1,
    )

    wet_n = int((wetland_mask >= 1.0).sum())
    rip_n = int((riparian_excl >= 1.0).sum())
    slp_n = int((slope_excl >= 1.0).sum())
    _log(f"  Slope exclusion  : {slp_n:,d}", 1)
    _log(f"  Wetland / NWI    : {wet_n:,d}", 1)
    _log(f"  Riparian buffer  : {rip_n:,d}", 1)

    return mask


# Steps 4-5: penalty surface


def build_penalty_surface(
    ownership: np.ndarray,
    wetland_mask: np.ndarray,
    streams: np.ndarray,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    P(x,y) = ownership_penalty × proximity_multiplier

    proximity_multiplier = 1 + sensitive_penalty × exp(−d / sensitive_buffer_m)

    where d = Euclidean distance to nearest 'sensitive feature'
    (wetland cells ∪ stream cells).  This creates a gradient that decays
    from a peak at the boundary of sensitive areas.

    Returns (penalty, dist_to_sensitive_m).
    """
    _log("Steps 4-5 — Sensitive-area proximity → penalty surface")

    # Sensitive features: wetlands + stream network
    wet_binary = np.isfinite(wetland_mask) & (wetland_mask >= 1.0)
    stream_binary = np.isfinite(streams) & (streams >= 1.0)
    sensitive = wet_binary | stream_binary

    n_sens = int(sensitive.sum())
    _log(f"Sensitive feature cells : {n_sens:,d}", 1)

    dist_px = distance_transform_edt(~sensitive)
    dist_m = dist_px * cell_size

    buf = PARAMS["sensitive_buffer_m"]  # e-folding decay distance (m)
    peak = PARAMS["sensitive_penalty"]  # multiplier at boundary

    prox_mult = 1.0 + peak * np.exp(-dist_m / buf)

    # Base penalty from ownership (already reprojected in Phase 1)
    base = np.where(np.isfinite(ownership), ownership, PARAMS["private_land_penalty"])

    penalty = base * prox_mult

    _log(
        f"proximity_multiplier range : {prox_mult.min():.3f} – {prox_mult.max():.3f}", 1
    )
    _log(
        f"Penalty range              : {penalty.min():.2f} – {penalty.max():.2f}  "
        f"(mean {penalty.mean():.2f})",
        1,
    )

    return penalty.astype(np.float32), dist_m.astype(np.float32)


# Step 6: cost surface (approximation for the maps)


def build_cost_surface(
    slope: np.ndarray,
    laplacian: np.ndarray,
    k_factor: np.ndarray,
    r_factor: np.ndarray,
    penalty: np.ndarray,
) -> np.ndarray:
    """
    Direction-independent approximation of the cost density for visualisation.

    Maintenance cost (RUSLE-based, isotropic approximation):
        m_viz = K · slope^1.3 · (1 + α · max(0, ∇²f)) · R
        ∇²f > 0 at concave hollows (standard convention) → penalised.
        The brief writes max(0,−∇²f) under an inverted sign convention;
        both express: extra erosion penalty in convergent terrain.

    Construction cost (cross-slope proxy):
        c_viz = w_b · slope²

    Combined:
        cost = (m_viz + c_viz) · P
    """
    _log("Step 6 — Cost surface (visualisation approximation)")

    alpha = PARAMS["alpha"]
    w_build = PARAMS["w_build"]

    # Fill NaN in input layers with safe defaults for arithmetic
    slope_f = np.where(np.isfinite(slope), slope, 0.0)
    lap_f = np.where(np.isfinite(laplacian), laplacian, 0.0)
    k_f = np.where(np.isfinite(k_factor), k_factor, 0.30)
    r_f = np.where(np.isfinite(r_factor), r_factor, 1.0)

    m_viz = (
        k_f * (slope_f**MAINT_GRADE_EXP) * (1.0 + alpha * np.maximum(0.0, lap_f)) * r_f
    )
    c_viz = w_build * slope_f**2
    cost = (m_viz + c_viz) * penalty

    nodata_mask = ~np.isfinite(slope)
    cost[nodata_mask] = np.nan

    _log(f"m_viz range  : {np.nanmin(m_viz):.4f} – {np.nanmax(m_viz):.4f}", 1)
    _log(f"c_viz range  : {np.nanmin(c_viz):.4f} – {np.nanmax(c_viz):.4f}", 1)
    _log(
        f"cost range   : {np.nanmin(cost):.4f} – {np.nanmax(cost):.4f}  "
        f"(mean {np.nanmean(cost):.4f})",
        1,
    )

    return cost.astype(np.float32)


# Step 7: maps


def plot_phase3_maps(layers: dict, profile: dict, gpx_utm: np.ndarray) -> None:
    _log("Step 7 — Generating Phase 3 maps")

    tf = profile["transform"]
    cell_m = tf.a
    dem = layers["dem"]
    hs = _hillshade(dem, cell_m)
    extent_km, west_m, south_m = _km_extent(profile)
    gpx_km = _utm_to_km(gpx_utm, west_m, south_m)

    def _base_ax(
        fig,
        ax,
        data,
        cmap,
        title,
        symmetric=False,
        log_scale=False,
        binary=False,
        vmin=None,
        vmax=None,
        cbar_label="",
    ):
        ax.imshow(
            hs,
            extent=extent_km,
            origin="upper",
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="bilinear",
        )

        disp = np.where(
            data == NODATA,
            np.nan,
            data.astype(float) if not isinstance(data, float) else data,
        )
        if log_scale and np.nanmax(disp) > 0:
            disp = np.log10(np.maximum(disp, 1e-6))

        if binary:
            norm = mcolors.BoundaryNorm([0, 0.5, 1.1], 2)
            rgba = plt.get_cmap(cmap)(norm(disp))
        elif symmetric:
            lim = np.nanpercentile(np.abs(disp), 99)
            norm = mcolors.Normalize(vmin=-lim, vmax=lim)
            rgba = plt.get_cmap(cmap)(norm(disp))
        else:
            v0 = vmin if vmin is not None else np.nanpercentile(disp, 1)
            v1 = vmax if vmax is not None else np.nanpercentile(disp, 99)
            norm = mcolors.Normalize(vmin=v0, vmax=v1)
            rgba = plt.get_cmap(cmap)(norm(disp))

        rgba[np.isnan(disp), 3] = 0.0
        rgba[..., 3] = np.where(np.isnan(disp), 0.0, 0.75)

        ax.imshow(rgba, extent=extent_km, origin="upper", interpolation="nearest")
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=ax,
            shrink=0.8,
            pad=0.02,
            label=cbar_label or "",
        )
        ax.plot(gpx_km[:, 0], gpx_km[:, 1], "r-", lw=1.0, alpha=0.75)
        ax.plot(gpx_km[0, 0], gpx_km[0, 1], "g^", ms=6, zorder=5)
        ax.plot(gpx_km[-1, 0], gpx_km[-1, 1], "bs", ms=6, zorder=5)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("E offset (km)", fontsize=7)
        ax.set_ylabel("N offset (km)", fontsize=7)
        ax.tick_params(labelsize=7)

    specs = [
        ("exclusion_mask", "exclusion_mask", "Reds", False, False, True),
        ("riparian_dist_m", "riparian_dist_m", "Blues_r", False, False, False),
        ("penalty", "penalty", "YlOrRd", False, False, False),
        ("cost_surface", "cost_surface", "inferno", False, True, False),
    ]

    for key, fname, cmap, sym, log, binary in specs:
        fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
        titles = {
            "exclusion_mask": "Exclusion Mask  (red = impassable)",
            "riparian_dist_m": "Distance to Nearest Stream (m)",
            "penalty": "Penalty Surface P(x,y)",
            "cost_surface": "Cost Surface (log₁₀, visualisation)",
        }
        _base_ax(
            fig,
            ax,
            layers[key],
            cmap,
            titles[key],
            symmetric=sym,
            log_scale=log,
            binary=binary,
        )
        out = MAPS_DIR / f"phase3_{fname}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        _log(f"→ {out.name}", 2)

    # Overview 2×3
    fig, axes = plt.subplots(2, 3, figsize=(20, 14), constrained_layout=True)
    axf = axes.flatten()

    overview = [
        ("exclusion_mask", "Exclusion Mask", "Reds", False, False, True),
        ("riparian_dist_m", "Dist. to Stream (m)", "Blues_r", False, False, False),
        ("penalty", "Penalty P(x,y)", "YlOrRd", False, False, False),
        ("cost_surface", "Cost Surface (log₁₀)", "inferno", False, True, False),
    ]
    for ax, (key, title, cmap, sym, log, binary) in zip(axf, overview):
        _base_ax(
            fig,
            ax,
            layers[key],
            cmap,
            title,
            symmetric=sym,
            log_scale=log,
            binary=binary,
        )

    # Slope histogram with exclusion thresholds
    ax5 = axf[4]
    slope_vals = layers["slope_raw"].ravel()
    slope_vals = slope_vals[np.isfinite(slope_vals) & (slope_vals >= 0)]
    ax5.hist(slope_vals, bins=120, color="steelblue", edgecolor="none", alpha=0.8)
    ax5.axvline(
        PARAMS["grade_max"],
        color="orange",
        lw=1.5,
        label=f"grade_max = {PARAMS['grade_max']}",
    )
    ax5.axvline(
        PARAMS["slope_max"],
        color="red",
        lw=1.5,
        label=f"slope_max = {PARAMS['slope_max']}",
    )
    ax5.set_xlabel("Slope ‖∇f‖ (m/m)", fontsize=8)
    ax5.set_ylabel("Cell count", fontsize=8)
    ax5.set_title(
        "Slope distribution with exclusion thresholds", fontsize=9, fontweight="bold"
    )
    ax5.legend(fontsize=8)
    ax5.set_yscale("log")

    # Traversable vs excluded breakdown pie
    ax6 = axf[5]
    excl_mask = layers["exclusion_mask"]
    slope_raw = layers["slope_raw"]
    wet = layers["wetland_raw"]
    rip = layers["riparian_raw"]
    valid_mask = np.isfinite(slope_raw)

    only_slope = (slope_raw > PARAMS["slope_max"]) & (wet < 1) & (rip < 1) & valid_mask
    only_wet = (slope_raw <= PARAMS["slope_max"]) & (wet >= 1) & (rip < 1) & valid_mask
    only_rip = (slope_raw <= PARAMS["slope_max"]) & (wet < 1) & (rip >= 1) & valid_mask
    overlap = (excl_mask >= 1) & valid_mask & ~only_slope & ~only_wet & ~only_rip
    traversable = (excl_mask < 1) & valid_mask

    sizes = [
        traversable.sum(),
        only_slope.sum(),
        only_wet.sum(),
        only_rip.sum(),
        overlap.sum(),
    ]
    labels = ["Traversable", "Slope only", "Wetland only", "Riparian only", "Multiple"]
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#9b59b6", "#e67e22"]
    ax6.pie(
        [max(s, 0) for s in sizes],
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 8},
    )
    ax6.set_title("Exclusion breakdown", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Phase 3 — Exclusion Mask & Penalty Surface\n"
        "Skyline-to-Sea Trail Optimisation  (UTM 10N / EPSG:32610)",
        fontsize=13,
        fontweight="bold",
    )
    out = MAPS_DIR / "phase3_overview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"→ {out.name}", 2)


def run_phase3(layers=None) -> dict:
    """
    Execute all Phase 3 steps.

    Parameters
    ----------
    layers : dict, optional
        Accumulated layers dict from Phases 1-2.  If None, all inputs are
        loaded from GeoTIFF files in output/.

    Returns
    -------
    Updated layers dict with keys:
        exclusion_mask, penalty, cost_surface
    """
    print("=" * 62)
    print("  PHASE 3 — EXCLUSION MASK & PENALTY SURFACE")
    print("=" * 62)
    print()

    if layers is None:
        _log("Loading Phase 1-2 outputs from disk ...")

        with rasterio.open(OUTPUT_DIR / "dem_utm.tif") as src:
            dem = src.read(1).astype(np.float32)
            profile = dict(src.profile)
        dem[dem == NODATA] = np.nan

        with rasterio.open(OUTPUT_DIR / "k_factor.tif") as src:
            k_factor = src.read(1).astype(np.float32)
        with rasterio.open(OUTPUT_DIR / "r_factor.tif") as src:
            r_factor = src.read(1).astype(np.float32)
        with rasterio.open(OUTPUT_DIR / "ownership.tif") as src:
            ownership = src.read(1).astype(np.float32)
        with rasterio.open(OUTPUT_DIR / "wetland_mask.tif") as src:
            wetland_mask = src.read(1).astype(np.float32)

        with rasterio.open(OUTPUT_DIR / "calculus_layers.tif") as src:
            slope = src.read(_BAND["slope"]).astype(np.float32)
            laplacian = src.read(_BAND["laplacian"]).astype(np.float32)
            streams = src.read(_BAND["streams"]).astype(np.float32)

        for arr in (slope, laplacian, streams):
            arr[arr == NODATA] = np.nan

        gpx_utm = np.load(OUTPUT_DIR / "gpx_utm.npy")

        layers = {
            "dem": dem,
            "profile": profile,
            "k_factor": k_factor,
            "r_factor": r_factor,
            "ownership": ownership,
            "wetland_mask": wetland_mask,
            "slope": slope,
            "laplacian": laplacian,
            "streams": streams,
            "gpx_utm": gpx_utm,
        }
    else:
        dem = np.where(layers["dem"] == NODATA, np.nan, layers["dem"])
        k_factor = layers["k_factor"]
        r_factor = layers["r_factor"]
        ownership = layers["ownership"]
        wetland_mask = layers["wetland_mask"]
        slope = layers["slope"]
        laplacian = layers["laplacian"]
        streams = layers["streams"]
        profile = layers["profile"]
        gpx_utm = layers["gpx_utm"]

    tf = profile["transform"]
    cell_size = float(tf.a)
    valid = np.isfinite(dem)

    _log(f"Grid      : {profile['height']} × {profile['width']} cells", 1)
    _log(f"Cell size : {cell_size:.2f} m", 1)
    print()

    # Steps 1-3: Exclusion mask
    slope_excl = build_slope_exclusion(slope)
    print()

    dist_to_stream_m, riparian_excl = build_riparian_buffer(streams, cell_size)
    print()

    excl_mask = build_exclusion_mask(slope_excl, wetland_mask, riparian_excl, valid)
    print()

    # Steps 4-5: Penalty surface
    penalty, dist_to_sensitive_m = build_penalty_surface(
        ownership, wetland_mask, streams, cell_size
    )
    print()

    # Step 6: Cost surface
    cost_surface = build_cost_surface(slope, laplacian, k_factor, r_factor, penalty)
    print()

    _log("Saving rasters ...")
    _save_raster(excl_mask, profile, OUTPUT_DIR / "exclusion_mask.tif", nodata=NODATA)
    _save_raster(penalty, profile, OUTPUT_DIR / "penalty.tif")
    _save_raster(cost_surface, profile, OUTPUT_DIR / "cost_surface.tif")
    print()

    # Step 7: Maps
    map_layers = {
        "dem": dem,
        "slope_raw": slope,
        "wetland_raw": wetland_mask,
        "riparian_raw": riparian_excl,
        "exclusion_mask": excl_mask,
        "riparian_dist_m": dist_to_stream_m,
        "penalty": penalty,
        "cost_surface": cost_surface,
    }
    plot_phase3_maps(map_layers, profile, gpx_utm)
    print()

    layers.update(
        {
            "exclusion_mask": excl_mask,
            "penalty": penalty,
            "cost_surface": cost_surface,
            "dist_to_stream": dist_to_stream_m,
        }
    )

    traversable = int(np.sum((excl_mask < 1) & valid))
    total_valid = int(valid.sum())

    print("=" * 62)
    print("  Phase 3 complete")
    print(
        f"  Traversable cells : {traversable:,d}  "
        f"({100 * traversable / total_valid:.1f}% of valid DEM)"
    )
    print(
        f"  Penalty range     : {float(np.nanmin(penalty)):.2f} – "
        f"{float(np.nanmax(penalty)):.2f}"
    )
    print(
        f"  Cost range        : {float(np.nanmin(cost_surface)):.4f} – "
        f"{float(np.nanmax(cost_surface)):.4f}"
    )
    print("  Outputs           : exclusion_mask.tif, penalty.tif, cost_surface.tif")
    print("  Maps              : output/maps/phase3_*.png")
    print("=" * 62)

    return layers


if __name__ == "__main__":
    run_phase3()
