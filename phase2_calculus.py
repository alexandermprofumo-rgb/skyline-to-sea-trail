"""Computes gradients, slope, curvature, flow accumulation and stream cells from the
Phase 1 DEM and writes them as one 8-band GeoTIFF with diagnostic maps.

Steps
-----
1. Gradient       fx = ∂f/∂x,  fy = ∂f/∂y
2. Slope          ‖∇f‖ = √(fx²+fy²)   (dimensionless, m/m)
3. Second deriv.  fxx, fyy, fxy via finite differences on the first derivatives
4. Laplacian      ∇²f = fxx + fyy
                  (standard convention: >0 at concave hollows/channels where
                   water converges; <0 at convex ridges where water disperses.
                   The Phase 4 maintenance cost uses max(0, laplacian) for the
                   flow-convergence erosion penalty — see note in that module.)
5. Hessian λ      closed-form eigenvalues of [[fxx,fxy],[fxy,fyy]]:
                    tr  = fxx + fyy
                    det = fxx·fyy − fxy²
                    λ1,2 = (tr ± √(tr²−4·det)) / 2
6. Flow accum.    D8 steepest-descent routing, cells processed high→low;
                  result in m² upslope contributing area
7. Streams        binary: flow_accum ≥ flow_accum_threshold
8. Maps           hillshade-backed PNG per layer + overview figure

Outputs
-------
output/calculus_layers.tif   8-band GeoTIFF
    Band 1 : fx          ∂f/∂x, easting gradient  (m/m)
    Band 2 : fy          ∂f/∂y, northing gradient (m/m, +ve = uphill north)
    Band 3 : slope       ‖∇f‖  (dimensionless)
    Band 4 : laplacian   ∇²f   (m⁻¹)
    Band 5 : hess_lam1   larger  principal curvature λ₁ (m⁻¹)
    Band 6 : hess_lam2   smaller principal curvature λ₂ (m⁻¹)
    Band 7 : flow_accum  D8 upslope area (m²)
    Band 8 : streams     binary  (1 = stream cell)
output/maps/phase2_*.png     diagnostic maps
"""

from pathlib import Path

import numpy as np
import rasterio

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource

from config import OUTPUT_DIR, MAPS_DIR, PARAMS, NODATA

# Band catalogue
BAND_NAMES = [
    "fx",
    "fy",
    "slope",
    "laplacian",
    "hess_lam1",
    "hess_lam2",
    "flow_accum",
    "streams",
]

# D8 direction table: (Δrow, Δcol)
_D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _log(msg: str, indent: int = 0) -> None:
    print("  " * indent + msg, flush=True)


def _save_multiband(arrays, names, profile: dict, path: Path) -> None:
    """Write a list of float32 arrays as a multi-band GeoTIFF."""
    n = len(arrays)
    p = {**profile, "count": n, "dtype": "float32", "nodata": NODATA, "compress": "lzw"}
    with rasterio.open(path, "w", **p) as dst:
        for i, (arr, name) in enumerate(zip(arrays, names), start=1):
            out = np.where(np.isnan(arr), NODATA, arr).astype(np.float32)
            dst.write(out, i)
            dst.update_tags(i, name=name)
    _log(f"→ {path.name}  ({n} bands)", 2)


def _hillshade(
    dem: np.ndarray, cell_size: float, azimuth: float = 315, altitude: float = 45
) -> np.ndarray:
    """Simple hillshade from DEM array (values 0–1)."""
    ls = LightSource(azdeg=azimuth, altdeg=altitude)
    dem_f = np.where(np.isnan(dem), np.nanmean(dem), dem)
    hs = ls.hillshade(dem_f, vert_exag=2, dx=cell_size, dy=cell_size)
    return hs.astype(np.float32)


# Steps 1-2: gradient and slope


def compute_gradient(
    dem: np.ndarray, cell_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute spatial gradient of the elevation surface.

    np.gradient with a rasterio DEM (origin=top-left, rows go south):
      gy_raw = ∂f/∂row  →  ∂f/∂northing = −gy_raw  (flip sign)
      gx     = ∂f/∂col  →  ∂f/∂easting  =  gx      (no change)

    Returns fy (northing), fx (easting), slope magnitude — all masked to
    NaN wherever the DEM is NaN.
    """
    _log("Step 1 — Gradient (∂f/∂x, ∂f/∂y)")

    valid = np.isfinite(dem)
    dem_f = np.where(valid, dem, 0.0)  # fill NaN so np.gradient works

    gy_raw, gx = np.gradient(dem_f, cell_size, cell_size)
    fy = -gy_raw  # geographic northing direction

    fx = np.where(valid, gx, np.nan)
    fy = np.where(valid, fy, np.nan)

    slope = np.sqrt(fx**2 + fy**2)

    _log(f"fx     : {np.nanmin(fx):.4f} – {np.nanmax(fx):.4f} m/m", 1)
    _log(f"fy     : {np.nanmin(fy):.4f} – {np.nanmax(fy):.4f} m/m", 1)
    _log(
        f"slope  : {np.nanmin(slope):.4f} – {np.nanmax(slope):.4f} "
        f"(mean {np.nanmean(slope):.4f})",
        1,
    )

    steep_pct = 100 * np.nansum(slope > PARAMS["slope_max"]) / np.sum(valid)
    _log(f"Cells > slope_max ({PARAMS['slope_max']}) : {steep_pct:.1f} %", 1)

    return fx, fy, slope


# Steps 3-5: second derivatives, Laplacian, Hessian eigenvalues


def compute_curvature(
    fx: np.ndarray, gy_raw: np.ndarray, cell_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute second-order derivatives and Hessian eigenvalues.

    Inputs
    ------
    fx      : ∂f/∂col  (from np.gradient, not sign-corrected)
    gy_raw  : ∂f/∂row  (from np.gradient, not sign-corrected)
    cell_size : grid spacing (m)

    Returns
    -------
    laplacian : ∇²f = fxx + fyy  (m⁻¹)
    hess_lam1 : larger  eigenvalue of Hessian (m⁻¹)
    hess_lam2 : smaller eigenvalue of Hessian (m⁻¹)
    fxx, fyy, fxy for downstream use (returned as a tuple inside hess_lam2 slot —
    caller unpacks 4 values)

    Note on sign:
    fxx = ∂²f/∂x²  — unaffected by axis orientation
    fyy = ∂²f/∂y²  — ∂²f/∂row² = ∂²f/∂northing²  (sign flips cancel)
    fxy = ∂²f/∂x∂y — gy_raw varies along cols → fxy_raw; true fxy = −fxy_raw
                      but fxy² is identical, so eigenvalues are unaffected
    """
    _log("Steps 3-5 — Second derivatives, Laplacian, Hessian eigenvalues")

    valid = np.isfinite(fx)

    # Second derivatives (compute on zero-filled arrays, re-mask afterward)
    fx_f = np.where(valid, fx, 0.0)
    gy_f = np.where(valid, gy_raw, 0.0)

    # fxx = ∂(gx)/∂col, the second element of the gradient along the x-axis
    # fyy = ∂(gy_raw)/∂row, the first element; equals ∂²f/∂northing² (sign flips cancel)
    # fxy = ∂(gx)/∂row, the first element of the gradient of gx
    #        (= −∂²f/∂x∂northing in geographic coords, but fxy²=same so eigenvalues unaffected)
    fyy_arr, fxy_arr = np.gradient(gy_f, cell_size, cell_size)  # [0]=fyy, [1] unused
    _, fxx_arr = np.gradient(fx_f, cell_size, cell_size)  # [1]=fxx
    fxy_arr, _ = np.gradient(fx_f, cell_size, cell_size)  # [0]=∂(gx)/∂row = fxy proxy

    fxx_arr = np.where(valid, fxx_arr, np.nan)
    fyy_arr = np.where(valid, fyy_arr, np.nan)
    fxy_arr = np.where(valid, fxy_arr, np.nan)

    laplacian = fxx_arr + fyy_arr

    # Hessian eigenvalues (vectorized closed-form for 2×2 symmetric matrix)
    tr = fxx_arr + fyy_arr  # trace = fxx + fyy
    det = fxx_arr * fyy_arr - fxy_arr**2  # determinant
    disc = np.sqrt(np.maximum(0.0, tr**2 - 4.0 * det))  # discriminant (clamped)
    lam1 = (tr + disc) / 2.0  # larger  eigenvalue
    lam2 = (tr - disc) / 2.0  # smaller eigenvalue

    _log(
        f"Laplacian : {np.nanmin(laplacian):.5f} – {np.nanmax(laplacian):.5f} m⁻¹  "
        f"(mean {np.nanmean(laplacian):.5f})",
        1,
    )
    _log(f"λ₁        : {np.nanmin(lam1):.5f} – {np.nanmax(lam1):.5f}", 1)
    _log(f"λ₂        : {np.nanmin(lam2):.5f} – {np.nanmax(lam2):.5f}", 1)

    ridges = np.sum(np.isfinite(laplacian) & (laplacian < -1e-5))
    hollows = np.sum(np.isfinite(laplacian) & (laplacian > 1e-5))
    n_valid = np.sum(np.isfinite(laplacian))
    _log(
        f"Convex ridges : {100 * ridges / n_valid:.1f}%  "
        f"| Concave hollows : {100 * hollows / n_valid:.1f}%  "
        f"| Planar : {100 * (n_valid - ridges - hollows) / n_valid:.1f}%",
        1,
    )

    return laplacian, lam1, lam2


# Steps 6-7: D8 flow accumulation and stream network


def compute_flow_accumulation(
    dem: np.ndarray, cell_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    D8 flow routing: each cell drains to the steepest of its 8 neighbours.
    Cells are processed from highest to lowest elevation so each cell's
    upstream area is fully accumulated before it drains to its neighbour.

    Returns
    -------
    flow_accum : upslope contributing area (m²); NaN outside valid DEM
    streams    : binary mask (1 where flow_accum ≥ threshold)
    """
    _log("Steps 6-7 — D8 flow accumulation + stream network")

    H, W = dem.shape
    cell_area = cell_size**2
    valid = np.isfinite(dem)

    _log("Computing D8 flow directions ...", 1)

    # Distances to each of the 8 neighbours
    dists = np.array(
        [cell_size * (2**0.5 if abs(dr) + abs(dc) == 2 else 1.0) for dr, dc in _D8]
    )

    # For each direction, build a shifted neighbour-elevation array using
    # array slicing (faster than np.roll on masked data).
    max_slope = np.full((H, W), -np.inf, dtype=np.float64)
    flow_dir = np.full((H, W), -1, dtype=np.int8)  # -1 = sink

    for idx, ((dr, dc), dist) in enumerate(zip(_D8, dists)):
        # We want nbr_elev[r, c] = dem[r+dr, c+dc] for all valid (r,c).
        # dst_r/dst_c: rows/cols of cells that have a valid neighbour in this direction.
        # src_r/src_c: the corresponding neighbour rows/cols in dem.
        # for dr=-1, dest rows [1,H) take source rows [0,H-1), so nbr_elev[r]=dem[r-1]
        dst_r = slice(max(0, -dr), min(H, H - dr))
        dst_c = slice(max(0, -dc), min(W, W - dc))
        src_r = slice(max(0, dr), min(H, H + dr))
        src_c = slice(max(0, dc), min(W, W + dc))

        nbr_elev = np.full((H, W), np.nan, dtype=np.float64)
        nbr_elev[dst_r, dst_c] = dem[src_r, src_c]

        slope = (dem - nbr_elev) / dist  # positive means downslope toward the neighbour

        candidate = valid & np.isfinite(nbr_elev) & (slope > max_slope)
        flow_dir[candidate] = idx
        max_slope[candidate] = slope[candidate]

    # Cells with no lower neighbour are sinks (already -1)
    n_sinks = int(np.sum((flow_dir < 0) & valid))
    _log(
        f"Sink/flat cells : {n_sinks:,d}  "
        f"({100 * n_sinks / int(valid.sum()):.1f}% of valid cells)",
        1,
    )

    _log("Accumulating flow (high → low) ...", 1)

    # Precompute flat-index offsets for each D8 direction
    dr_arr = np.array([o[0] for o in _D8], dtype=np.int32)
    dc_arr = np.array([o[1] for o in _D8], dtype=np.int32)

    # Sort valid cells from highest to lowest elevation
    flat_valid = np.where(valid.ravel())[0]
    elev_flat = dem.ravel()[flat_valid]
    order = flat_valid[
        np.argsort(-elev_flat)
    ]  # highest first, so each cell is complete before it drains

    # Each cell starts with 1 unit of flow (itself)
    accum = np.zeros(H * W, dtype=np.float64)
    accum[valid.ravel()] = 1.0

    flow_dir_flat = flow_dir.ravel()

    for flat_idx in order:
        d = flow_dir_flat[flat_idx]
        if d < 0:
            continue  # sink, flow stops here
        r, c = divmod(int(flat_idx), W)
        nr, nc = r + int(dr_arr[d]), c + int(dc_arr[d])
        if 0 <= nr < H and 0 <= nc < W:
            accum[nr * W + nc] += accum[flat_idx]

    flow_accum = accum.reshape(H, W) * cell_area  # cell counts to m²
    flow_accum[~valid] = np.nan

    threshold = PARAMS["flow_accum_threshold"]
    streams = np.where(valid, (flow_accum >= threshold).astype(np.float32), np.nan)

    n_stream = int(np.nansum(streams))
    stream_km = n_stream * cell_size / 1000
    _log(
        f"Flow accum : {np.nanmin(flow_accum):.0f} – {np.nanmax(flow_accum):.2e} m²", 1
    )
    _log(
        f"Stream cells (≥{threshold / 1000:.0f} km² threshold) : "
        f"{n_stream:,d}  ({stream_km:.1f} km of channel)",
        1,
    )

    return flow_accum, streams


# Step 8: diagnostic maps


def _km_extent(profile: dict) -> tuple[list, float, float]:
    """Return imshow extent in km (relative to SW corner) and SW offsets."""
    tf = profile["transform"]
    h = profile["height"]
    w = profile["width"]
    west_m = tf.c
    south_m = tf.f + tf.e * h  # tf.e < 0
    extent = [0, w * tf.a / 1000, 0, h * (-tf.e) / 1000]
    return extent, west_m, south_m


def _utm_to_km(xy_utm: np.ndarray, west_m: float, south_m: float) -> np.ndarray:
    return np.column_stack(
        [
            (xy_utm[:, 0] - west_m) / 1000,
            (xy_utm[:, 1] - south_m) / 1000,
        ]
    )


def _save_layer_map(
    data: np.ndarray,
    title: str,
    cmap: str,
    profile: dict,
    hs: np.ndarray,
    gpx_km: np.ndarray,
    out_path: Path,
    symmetric: bool = False,
    log_scale: bool = False,
    vmin=None,
    vmax=None,
) -> None:
    """Single-layer diagnostic figure with hillshade background."""
    extent_km, _, _ = _km_extent(profile)

    disp = np.where(data == NODATA, np.nan, data.astype(float))

    if log_scale and np.nanmax(disp) > 0:
        disp = np.log10(np.maximum(disp, 1.0))
        cbar_label = "log₁₀"
    else:
        cbar_label = ""

    if symmetric:
        lim = np.nanpercentile(np.abs(disp), 99)
        vmin_, vmax_ = -lim, lim
    else:
        vmin_ = vmin if vmin is not None else np.nanpercentile(disp, 1)
        vmax_ = vmax if vmax is not None else np.nanpercentile(disp, 99)

    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)

    ax.imshow(
        hs,
        extent=extent_km,
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="bilinear",
    )

    norm = mcolors.Normalize(vmin=vmin_, vmax=vmax_)
    rgba = plt.get_cmap(cmap)(norm(disp))
    rgba[..., 3] = 0.75
    rgba[np.isnan(disp), 3] = 0.0

    ax.imshow(rgba, extent=extent_km, origin="upper", interpolation="nearest")

    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        shrink=0.8,
        pad=0.02,
    )
    cbar.set_label(cbar_label or title.split("(")[-1].rstrip(")"), fontsize=9)

    ax.plot(gpx_km[:, 0], gpx_km[:, 1], "r-", lw=1.2, alpha=0.8, label="Existing trail")
    ax.plot(
        gpx_km[0, 0], gpx_km[0, 1], "g^", ms=7, zorder=5, label="Start (Castle Rock)"
    )
    ax.plot(
        gpx_km[-1, 0], gpx_km[-1, 1], "bs", ms=7, zorder=5, label="End (Waddell Beach)"
    )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Easting offset (km)")
    ax.set_ylabel("Northing offset (km)")
    ax.legend(fontsize=8, loc="upper right")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"→ {out_path.name}", 2)


def plot_phase2_maps(
    layers: dict, dem: np.ndarray, profile: dict, gpx_utm: np.ndarray
) -> None:
    """Generate one map per calculus layer plus a 3×3 overview figure."""
    _log("Step 8 — Generating Phase 2 maps")

    extent_km, west_m, south_m = _km_extent(profile)
    tf = profile["transform"]
    cell_m = tf.a
    gpx_km = _utm_to_km(gpx_utm, west_m, south_m)
    hs = _hillshade(dem, cell_m)

    layer_specs = [
        # (key,           title,                                     cmap,         symmetric, log)
        ("slope", "Slope magnitude ‖∇f‖  (m/m)", "YlOrRd", False, False),
        ("fx", "Gradient fx = ∂f/∂x  (E–W, m/m)", "RdBu_r", True, False),
        ("fy", "Gradient fy = ∂f/∂y  (N–S, m/m)", "RdBu_r", True, False),
        (
            "laplacian",
            "Laplacian ∇²f  (m⁻¹; +ve = hollow, −ve = ridge)",
            "PuOr",
            True,
            False,
        ),
        (
            "hess_lam1",
            "Hessian λ₁ — larger principal curvature (m⁻¹)",
            "RdBu_r",
            True,
            False,
        ),
        (
            "hess_lam2",
            "Hessian λ₂ — smaller principal curvature (m⁻¹)",
            "RdBu_r",
            True,
            False,
        ),
        (
            "flow_accum",
            "D8 Flow Accumulation — upslope area (log₁₀ m²)",
            "Blues",
            False,
            True,
        ),
        ("streams", "Stream network  (flow accum ≥ threshold)", "Blues", False, False),
    ]

    for key, title, cmap, sym, log in layer_specs:
        _save_layer_map(
            data=layers[key],
            title=title,
            cmap=cmap,
            profile=profile,
            hs=hs,
            gpx_km=gpx_km,
            out_path=MAPS_DIR / f"phase2_{key}.png",
            symmetric=sym,
            log_scale=log,
        )

    # Overview 3×3 (slope, laplacian, flow_accum, λ1, λ2, streams + terrain class)
    fig, axes = plt.subplots(3, 3, figsize=(20, 17), constrained_layout=True)
    axf = axes.flatten()

    overview_panels = [
        ("slope", "Slope ‖∇f‖", "YlOrRd", False, False),
        ("laplacian", "Laplacian ∇²f", "PuOr", True, False),
        ("hess_lam1", "Hessian λ₁", "RdBu_r", True, False),
        ("hess_lam2", "Hessian λ₂", "RdBu_r", True, False),
        ("flow_accum", "Flow accum (log₁₀)", "Blues", False, True),
        ("streams", "Streams", "Blues", False, False),
    ]

    for ax, (key, title, cmap, sym, log) in zip(axf, overview_panels):
        data = layers[key].astype(float)
        data[data == NODATA] = np.nan

        if log and np.nanmax(data) > 0:
            disp = np.log10(np.maximum(data, 1.0))
        else:
            disp = data

        if sym:
            lim = np.nanpercentile(np.abs(disp), 99)
            norm = mcolors.Normalize(vmin=-lim, vmax=lim)
        else:
            norm = mcolors.Normalize(
                vmin=np.nanpercentile(disp, 1), vmax=np.nanpercentile(disp, 99)
            )

        ax.imshow(
            hs,
            extent=extent_km,
            origin="upper",
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="bilinear",
        )
        rgba = plt.get_cmap(cmap)(norm(disp))
        rgba[..., 3] = 0.75
        rgba[np.isnan(disp), 3] = 0.0
        ax.imshow(rgba, extent=extent_km, origin="upper", interpolation="nearest")

        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.75, pad=0.02
        )
        ax.plot(gpx_km[:, 0], gpx_km[:, 1], "r-", lw=0.9, alpha=0.7)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("E offset (km)", fontsize=7)
        ax.set_ylabel("N offset (km)", fontsize=7)
        ax.tick_params(labelsize=7)

    # Terrain classification panel (ridge / saddle / hollow / flat)
    ax_cls = axf[6]
    lam1 = layers["hess_lam1"].astype(float)
    lam2 = layers["hess_lam2"].astype(float)
    lam1[lam1 == NODATA] = np.nan
    lam2[lam2 == NODATA] = np.nan

    eps = 1e-5
    cls = np.full(lam1.shape, np.nan)
    cls[np.isfinite(lam1) & (lam1 < -eps) & (lam2 < -eps)] = 0  # ridge/dome  (both -ve)
    cls[np.isfinite(lam1) & (lam1 > eps) & (lam2 > eps)] = 1  # hollow/bowl (both +ve)
    cls[np.isfinite(lam1) & (lam1 > eps) & (lam2 < -eps)] = 2  # saddle
    cls[np.isfinite(lam1) & (np.abs(lam1) <= eps) | (np.abs(lam2) <= eps)] = 3  # planar

    cmap_cls = mcolors.ListedColormap(["#d73027", "#4575b4", "#fdae61", "#cccccc"])
    norm_cls = mcolors.BoundaryNorm([0, 1, 2, 3, 4], 4)

    ax_cls.imshow(
        hs,
        extent=extent_km,
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="bilinear",
    )
    rgba_cls = cmap_cls(norm_cls(cls))
    rgba_cls[..., 3] = 0.7
    rgba_cls[np.isnan(cls), 3] = 0.0
    ax_cls.imshow(rgba_cls, extent=extent_km, origin="upper", interpolation="nearest")
    ax_cls.plot(gpx_km[:, 0], gpx_km[:, 1], "k-", lw=0.9, alpha=0.6)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color="#d73027", label="Ridge/dome"),
        Patch(color="#4575b4", label="Hollow/bowl"),
        Patch(color="#fdae61", label="Saddle"),
        Patch(color="#cccccc", label="Planar"),
    ]
    ax_cls.legend(handles=legend_handles, fontsize=6, loc="upper right")
    ax_cls.set_title("Terrain class (Hessian signs)", fontsize=9, fontweight="bold")
    ax_cls.set_xlabel("E offset (km)", fontsize=7)
    ax_cls.set_ylabel("N offset (km)", fontsize=7)

    ax_hist = axf[7]
    slope_vals = layers["slope"].ravel()
    slope_vals = slope_vals[np.isfinite(slope_vals) & (slope_vals >= 0)]
    ax_hist.hist(slope_vals, bins=100, color="steelblue", edgecolor="none", alpha=0.8)
    ax_hist.axvline(
        PARAMS["grade_max"],
        color="red",
        lw=1.5,
        label=f"grade_max={PARAMS['grade_max']}",
    )
    ax_hist.axvline(
        PARAMS["slope_max"],
        color="darkred",
        lw=1.5,
        ls="--",
        label=f"slope_max={PARAMS['slope_max']}",
    )
    ax_hist.set_xlabel("Slope ‖∇f‖ (m/m)", fontsize=8)
    ax_hist.set_ylabel("Cell count", fontsize=8)
    ax_hist.set_title("Slope distribution", fontsize=9, fontweight="bold")
    ax_hist.legend(fontsize=7)
    ax_hist.set_yscale("log")

    ax_fhist = axf[8]
    fa_vals = layers["flow_accum"].ravel()
    fa_vals = fa_vals[np.isfinite(fa_vals) & (fa_vals > 0)]
    ax_fhist.hist(
        np.log10(fa_vals), bins=100, color="navy", edgecolor="none", alpha=0.8
    )
    ax_fhist.axvline(
        np.log10(PARAMS["flow_accum_threshold"]),
        color="red",
        lw=1.5,
        label=f"threshold = {PARAMS['flow_accum_threshold'] / 1000:.0f} km²",
    )
    ax_fhist.set_xlabel("log₁₀ Flow accumulation (m²)", fontsize=8)
    ax_fhist.set_ylabel("Cell count", fontsize=8)
    ax_fhist.set_title("Flow accum distribution", fontsize=9, fontweight="bold")
    ax_fhist.legend(fontsize=7)

    fig.suptitle(
        "Phase 2 — Calculus Layers\n"
        "Skyline-to-Sea Trail Optimisation  (UTM 10N / EPSG:32610)",
        fontsize=13,
        fontweight="bold",
    )

    out = MAPS_DIR / "phase2_overview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"→ {out.name}", 2)


def run_phase2(layers=None) -> dict:
    """
    Execute all Phase 2 steps.

    Parameters
    ----------
    layers : dict, optional
        Output dict from run_phase1().  If None, layers are loaded from
        the GeoTIFF files in output/.

    Returns
    -------
    Updated layers dict with keys:
        fx, fy, slope, laplacian, hess_lam1, hess_lam2, flow_accum, streams
    """
    print("=" * 62)
    print("  PHASE 2 — CALCULUS LAYERS")
    print("=" * 62)
    print()

    if layers is None:
        _log("Loading Phase 1 outputs from disk ...")
        with rasterio.open(OUTPUT_DIR / "dem_utm.tif") as src:
            dem = src.read(1).astype(np.float64)
            profile = dict(src.profile)
        dem[dem == NODATA] = np.nan

        gpx_utm = np.load(OUTPUT_DIR / "gpx_utm.npy")

        layers = {
            "dem": dem,
            "profile": profile,
            "gpx_utm": gpx_utm,
        }
    else:
        dem = layers["dem"].astype(np.float64)
        dem[dem == NODATA] = np.nan
        profile = layers["profile"]
        gpx_utm = layers["gpx_utm"]

    tf = profile["transform"]
    cell_size = float(tf.a)  # metres per pixel (positive)

    _log(f"Grid      : {profile['height']} × {profile['width']} cells", 1)
    _log(f"Cell size : {cell_size:.2f} m", 1)
    _log(f"Valid DEM cells : {int(np.sum(np.isfinite(dem))):,d}", 1)
    print()

    # Step 1-2: Gradient and slope
    valid = np.isfinite(dem)
    dem_f = np.where(valid, dem, 0.0)
    gy_raw, gx = np.gradient(dem_f, cell_size, cell_size)

    fx, fy, slope = compute_gradient(dem, cell_size)
    # Keep gy_raw for the curvature function (needs raw row-gradient)
    gy_raw_clean = np.where(valid, gy_raw, np.nan)
    fx_clean = np.where(valid, gx, np.nan)
    print()

    # Step 3-5: Curvature layers
    laplacian, hess_lam1, hess_lam2 = compute_curvature(
        fx_clean, gy_raw_clean, cell_size
    )
    print()

    # Step 6-7: Flow accumulation
    flow_accum, streams = compute_flow_accumulation(dem, cell_size)
    print()

    calc_layers = {
        "fx": fx.astype(np.float32),
        "fy": fy.astype(np.float32),
        "slope": slope.astype(np.float32),
        "laplacian": laplacian.astype(np.float32),
        "hess_lam1": hess_lam1.astype(np.float32),
        "hess_lam2": hess_lam2.astype(np.float32),
        "flow_accum": flow_accum.astype(np.float32),
        "streams": streams.astype(np.float32),
    }

    _log("Saving calculus_layers.tif ...")
    _save_multiband(
        arrays=[calc_layers[k] for k in BAND_NAMES],
        names=BAND_NAMES,
        profile=profile,
        path=OUTPUT_DIR / "calculus_layers.tif",
    )
    print()

    # Step 8: Maps
    plot_phase2_maps(calc_layers, dem, profile, gpx_utm)
    print()

    layers.update(calc_layers)

    valid_cells = int(np.sum(np.isfinite(dem)))
    slope_arr = calc_layers["slope"]
    grade_frac = float(np.nansum(slope_arr <= PARAMS["grade_max"]) / valid_cells * 100)
    stream_cells = int(np.nansum(streams))

    print("=" * 62)
    print("  Phase 2 complete")
    print(
        f"  Slope range        : {np.nanmin(slope_arr):.4f} – "
        f"{np.nanmax(slope_arr):.4f}  (mean {np.nanmean(slope_arr):.4f})"
    )
    print(
        f"  Cells ≤ grade_max  : {grade_frac:.1f} %  "
        f"(traversable before other exclusions)"
    )
    print(
        f"  Stream cells       : {stream_cells:,d}  "
        f"({stream_cells * cell_size / 1000:.1f} km channel length)"
    )
    print(
        f"  Output             : output/calculus_layers.tif  ({len(BAND_NAMES)} bands)"
    )
    print("  Maps               : output/maps/phase2_*.png")
    print("=" * 62)

    return layers


if __name__ == "__main__":
    run_phase2()
