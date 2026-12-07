"""Computes trail maintenance cost for the optimal and existing routes, reruns the route
for four parameter variants, and draws the final maps and interactive HTML map.

Steps
-----
1.  Compute total maintenance cost M[γ] for both trails (RUSLE integral)
2.  Redraw every Phase-2 calculus-layer map with both trails overlaid
3.  Sensitivity analysis — 4 parameter variants re-run Dijkstra; save trails
    to output/sensitivity/ and draw an overlay comparison map
4.  Interactive HTML — self-contained Leaflet map with OSM tiles, both trails,
    sensitivity variants as toggle layers, statistics panel, and math notes
5.  Update comparison_stats.json with maintenance-cost figures

Outputs
-------
output/sensitivity/<variant>.geojson      optimal route per variant
output/sensitivity/sensitivity_map.png   overlay of all variant routes
output/visualization.html                interactive Leaflet presentation map
output/maps/phase5_layer_<name>.png      calculus layers with both trails
output/comparison_stats.json             updated with M[γ] values
"""

import json
import copy

import numpy as np
import rasterio
import scipy.sparse.csgraph as spg
from pyproj import Transformer

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from config import (
    OUTPUT_DIR,
    MAPS_DIR,
    SENSITIVITY_DIR,
    PARAMS,
    NODATA,
    UTM_CRS,
    GEO_CRS,
    START_LATLON,
    END_LATLON,
    MAINT_GRADE_EXP,
)
from phase4_pathfinding import (
    build_node_map,
    build_cost_graph,
    trace_path,
    verify_raw_path,
    _latlon_to_rc,
    _hillshade,
    _km_extent,
    _utm_to_km,
    _BAND,
)


def _log(msg, indent=0):
    print("  " * indent + msg, flush=True)


def _load_all(profile_only=False):
    """Load every raster output from Phases 1-4 into a single dict."""

    def _rd(path, nodata=NODATA):
        with rasterio.open(path) as s:
            a = s.read(1).astype(np.float32)
        a[a == nodata] = np.nan
        return a

    with rasterio.open(OUTPUT_DIR / "dem_utm.tif") as src:
        dem = src.read(1).astype(np.float64)
        profile = dict(src.profile)
    dem[dem == NODATA] = np.nan
    if profile_only:
        return {"profile": profile, "dem": dem}

    with rasterio.open(OUTPUT_DIR / "calculus_layers.tif") as src:
        fx = src.read(_BAND["fx"]).astype(np.float32)
        fy = src.read(_BAND["fy"]).astype(np.float32)
        slope = src.read(_BAND["slope"]).astype(np.float32)
        laplacian = src.read(_BAND["laplacian"]).astype(np.float32)
        flow_acc = src.read(_BAND["flow_accum"]).astype(np.float32)
        streams = src.read(_BAND["streams"]).astype(np.float32)
    for a in (fx, fy, slope, laplacian, flow_acc, streams):
        a[a == NODATA] = np.nan

    return dict(
        dem=dem,
        profile=profile,
        k_factor=_rd(OUTPUT_DIR / "k_factor.tif"),
        r_factor=_rd(OUTPUT_DIR / "r_factor.tif"),
        ownership=_rd(OUTPUT_DIR / "ownership.tif"),
        wetland_mask=_rd(OUTPUT_DIR / "wetland_mask.tif"),
        excl_mask=_rd(OUTPUT_DIR / "exclusion_mask.tif"),
        penalty=_rd(OUTPUT_DIR / "penalty.tif"),
        cost_surface=_rd(OUTPUT_DIR / "cost_surface.tif"),
        fx=fx,
        fy=fy,
        slope=slope,
        laplacian=laplacian,
        flow_acc=flow_acc,
        streams=streams,
        gpx_utm=np.load(OUTPUT_DIR / "gpx_utm.npy"),
        gpx_elev=np.load(OUTPUT_DIR / "gpx_elev.npy"),
    )


def _nearest_traversable(rc, excl_mask):
    H, W = excl_mask.shape
    r, c = rc
    if excl_mask[r, c] < 1:
        return rc
    for radius in range(1, 300):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) != radius and abs(dc) != radius:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and excl_mask[nr, nc] < 1:
                    return (nr, nc)
    raise RuntimeError("No traversable cell near endpoint")


def _path_rc_to_utm(path_rc, profile):
    tf = profile["transform"]
    rows, cols = path_rc[:, 0], path_rc[:, 1]
    eastings = tf.c + (cols + 0.5) * tf.a
    northings = tf.f + (rows + 0.5) * tf.e
    return np.column_stack([eastings, northings])


def _utm_to_wgs84(xy_utm):
    t = Transformer.from_crs(UTM_CRS, GEO_CRS, always_xy=True)
    lons, lats = t.transform(xy_utm[:, 0], xy_utm[:, 1])
    return lats, lons


def _make_geojson(lats, lons, props):
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(lo), float(la)] for lo, la in zip(lons, lats)
                    ],
                },
                "properties": props,
            }
        ],
    }


# Step 1: maintenance cost M[γ]


def compute_maintenance_cost(
    path_rc, dem, profile, k_factor, r_factor, fx, fy, laplacian, params=None
):
    """
    Integrate the RUSLE maintenance cost density along a cell-sequence path.

    M[γ] = Σ_i  K_i · |g_i|^1.3 · (1 + α · max(0, ∇²f_i)) · R_i · ℓ_i

    where g_i is the along-trail grade for segment i, computed from the
    gradient field averaged over source + neighbour cells, and ℓ_i is
    the segment length in metres.
    """
    if params is None:
        params = PARAMS

    tf = profile["transform"]
    cs = tf.a
    H, W = dem.shape

    rows, cols = path_rc[:, 0], path_rc[:, 1]
    dr = np.diff(rows).astype(float)
    dc = np.diff(cols).astype(float)
    norms = np.hypot(dr, dc)

    # Trail unit-direction vectors (easting, northing)
    Tx = dc / np.where(norms > 0, norms, 1)
    Ty = -dr / np.where(norms > 0, norms, 1)
    ell = norms * cs

    # Average layers over source + neighbour
    r0 = np.clip(rows[:-1], 0, H - 1)
    r1 = np.clip(rows[1:], 0, H - 1)
    c0 = np.clip(cols[:-1], 0, W - 1)
    c1 = np.clip(cols[1:], 0, W - 1)

    def _avg(arr):
        a = arr[r0, c0]
        b = arr[r1, c1]
        return np.where(
            np.isfinite(a) & np.isfinite(b), (a + b) / 2, np.where(np.isfinite(a), a, b)
        )

    fx_m = _avg(np.where(np.isfinite(fx), fx, 0.0))
    fy_m = _avg(np.where(np.isfinite(fy), fy, 0.0))
    lap_m = _avg(np.where(np.isfinite(laplacian), laplacian, 0.0))
    k_m = _avg(np.where(np.isfinite(k_factor), k_factor, 0.30))
    r_m = _avg(np.where(np.isfinite(r_factor), r_factor, 1.0))

    g = fx_m * Tx + fy_m * Ty
    alpha = params["alpha"]

    m_density = (
        k_m * (np.abs(g) ** MAINT_GRADE_EXP) * (1 + alpha * np.maximum(0, lap_m)) * r_m
    )
    M = float(np.nansum(m_density * ell))
    return M, m_density, ell


def compute_maintenance_cost_gpx(
    gpx_utm, dem, profile, k_factor, r_factor, fx, fy, laplacian, params=None
):
    """Same as compute_maintenance_cost, for the GPX trail in continuous UTM coordinates."""
    if params is None:
        params = PARAMS

    tf = profile["transform"]
    cs = tf.a
    H, W = dem.shape

    diffs = np.diff(gpx_utm, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    seg_len = np.where(seg_len > 0, seg_len, 1e-6)

    Tx = diffs[:, 0] / seg_len
    Ty = diffs[:, 1] / seg_len

    mid_e = (gpx_utm[:-1, 0] + gpx_utm[1:, 0]) / 2
    mid_n = (gpx_utm[:-1, 1] + gpx_utm[1:, 1]) / 2

    col_f = np.clip((mid_e - tf.c) / cs - 0.5, 0, W - 1.001)
    row_f = np.clip((mid_n - tf.f) / tf.e - 0.5, 0, H - 1.001)
    r0 = np.floor(row_f).astype(int)
    c0 = np.floor(col_f).astype(int)

    def _samp(arr):
        v = arr[np.clip(r0, 0, H - 1), np.clip(c0, 0, W - 1)]
        return np.where(np.isfinite(v), v, np.nanmean(arr))

    alpha = params["alpha"]
    g = (
        _samp(np.where(np.isfinite(fx), fx, 0.0)) * Tx
        + _samp(np.where(np.isfinite(fy), fy, 0.0)) * Ty
    )
    lap = _samp(np.where(np.isfinite(laplacian), laplacian, 0.0))
    k_v = _samp(np.where(np.isfinite(k_factor), k_factor, 0.30))
    r_v = _samp(np.where(np.isfinite(r_factor), r_factor, 1.0))

    m_density = (
        k_v * (np.abs(g) ** MAINT_GRADE_EXP) * (1 + alpha * np.maximum(0, lap)) * r_v
    )
    M = float(np.nansum(m_density * seg_len))
    return M, m_density, seg_len


# Step 2: calculus layer maps with both trails overlaid


def plot_layer_maps_with_trails(layers, path_utm, gpx_utm):
    _log("Step 2 — Calculus layer maps with both trails overlaid")

    profile = layers["profile"]
    dem = layers["dem"]
    tf = profile["transform"]
    cell_m = tf.a
    hs = _hillshade(dem, cell_m)
    extent_km, west_m, south_m = _km_extent(profile)
    opt_km = _utm_to_km(path_utm, west_m, south_m)
    gpx_km = _utm_to_km(gpx_utm, west_m, south_m)

    layer_specs = [
        ("slope", layers["slope"], "Slope ‖∇f‖ (m/m)", "YlOrRd", False, False),
        ("laplacian", layers["laplacian"], "Laplacian ∇²f (m⁻¹)", "PuOr", True, False),
        (
            "flow_acc",
            layers["flow_acc"],
            "Flow Accumulation (log₁₀ m²)",
            "Blues",
            False,
            True,
        ),
        ("streams", layers["streams"], "Stream Network", "Blues", False, False),
        (
            "cost",
            layers["cost_surface"],
            "Cost Surface (log₁₀)",
            "inferno",
            False,
            True,
        ),
        ("excl", layers["excl_mask"], "Exclusion Mask", "Reds", False, False),
        (
            "penalty",
            layers["penalty"],
            "Penalty Surface P(x,y)",
            "YlOrRd",
            False,
            False,
        ),
    ]

    for key, data, title, cmap, sym, log in layer_specs:
        fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)

        ax.imshow(
            hs,
            extent=extent_km,
            origin="upper",
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="bilinear",
        )

        disp = np.where(np.isnan(data), np.nan, data.astype(float))
        if log and np.nanmax(disp) > 0:
            disp = np.log10(np.maximum(disp, 1e-6))

        if sym:
            lim = np.nanpercentile(np.abs(disp), 99)
            norm = mcolors.Normalize(vmin=-lim, vmax=lim)
        else:
            norm = mcolors.Normalize(
                vmin=np.nanpercentile(disp, 1), vmax=np.nanpercentile(disp, 99)
            )

        rgba = plt.get_cmap(cmap)(norm(disp))
        rgba[np.isnan(disp), 3] = 0.0
        rgba[~np.isnan(disp), 3] = 0.72
        ax.imshow(rgba, extent=extent_km, origin="upper", interpolation="nearest")
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.8, pad=0.02
        )

        ax.plot(
            gpx_km[:, 0],
            gpx_km[:, 1],
            color="#D55E00",
            lw=1.5,
            alpha=0.9,
            label="Existing trail",
            zorder=4,
        )
        ax.plot(
            opt_km[:, 0],
            opt_km[:, 1],
            color="#0072B2",
            lw=2.0,
            alpha=0.9,
            label="Optimal trail",
            zorder=5,
        )
        ax.plot(opt_km[0, 0], opt_km[0, 1], "g^", ms=8, zorder=6, label="Start")
        ax.plot(opt_km[-1, 0], opt_km[-1, 1], "bs", ms=8, zorder=6, label="End")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Easting offset (km)")
        ax.set_ylabel("Northing offset (km)")
        ax.legend(fontsize=8, loc="upper right")

        out = MAPS_DIR / f"phase5_layer_{key}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        _log(f"→ {out.name}", 2)


# Step 3: sensitivity analysis

SENSITIVITY_VARIANTS = [
    {
        "name": "high_w_build",
        "label": "High construction weight (w_b=2.0)",
        "color": "#E69F00",
        "params": {"w_build": 2.0},
    },
    {
        "name": "strict_grade",
        "label": "Strict grade limit (grade_max=0.10)",
        "color": "#CC79A7",
        "params": {"grade_max": 0.10, "grade_preferred": 0.06},
    },
    {
        "name": "high_length_penalty",
        "label": "High length penalty (λ=0.10)",
        "color": "#009E73",
        "params": {"lambda_length": 0.10},
    },
    {
        "name": "high_alpha",
        "label": "Strong convergence penalty (α=5.0)",
        "color": "#56B4E9",
        "params": {"alpha": 5.0},
    },
]


def _run_one_variant(
    variant,
    node_map,
    node_cells,
    H,
    W,
    cell_size,
    fx_f,
    fy_f,
    lap_f,
    k_f,
    r_f,
    P_f,
    excl_f,
    start_node,
    end_node,
    dem,
    profile,
):
    """
    Temporarily patch config.PARAMS, build graph, run Dijkstra, restore.
    Returns (path_rc, path_utm, stats) or None on failure.
    """
    original = copy.deepcopy(PARAMS)
    PARAMS.update(variant["params"])
    try:
        graph = build_cost_graph(
            node_map,
            node_cells,
            H,
            W,
            cell_size,
            fx_f,
            fy_f,
            lap_f,
            k_f,
            r_f,
            P_f,
            excl_f,
        )
        dist, pred = spg.dijkstra(
            graph,
            directed=True,
            indices=start_node,
            return_predecessors=True,
        )
        if np.isinf(dist[end_node]):
            _log(f"  [{variant['name']}] end node unreachable", 1)
            return None
        path_rc = trace_path(pred, start_node, end_node, node_cells)
        if path_rc is None:
            return None
        path_utm = _path_rc_to_utm(path_rc, profile)
        stats = verify_raw_path(
            path_rc, np.where(np.isfinite(dem), dem, np.nan), profile
        )
    finally:
        PARAMS.clear()
        PARAMS.update(original)

    return path_rc, path_utm, stats


def _path_rc_to_utm(path_rc, profile):
    tf = profile["transform"]
    rows, cols = path_rc[:, 0], path_rc[:, 1]
    return np.column_stack([tf.c + (cols + 0.5) * tf.a, tf.f + (rows + 0.5) * tf.e])


def run_sensitivity_analysis(
    layers, node_map, node_cells, start_node, end_node, baseline_path_utm, gpx_utm
):
    _log("Step 3 — Sensitivity analysis")

    profile = layers["profile"]
    dem = layers["dem"]
    tf = profile["transform"]
    H, W = profile["height"], profile["width"]
    cell_size = float(tf.a)

    excl_f = (layers["excl_mask"] >= 1).astype(np.float32)
    fx_f = np.where(np.isfinite(layers["fx"]), layers["fx"], 0.0).astype(np.float32)
    fy_f = np.where(np.isfinite(layers["fy"]), layers["fy"], 0.0).astype(np.float32)
    lap_f = np.where(np.isfinite(layers["laplacian"]), layers["laplacian"], 0.0).astype(
        np.float32
    )
    k_f = np.where(np.isfinite(layers["k_factor"]), layers["k_factor"], 0.30).astype(
        np.float32
    )
    r_f = np.where(np.isfinite(layers["r_factor"]), layers["r_factor"], 1.0).astype(
        np.float32
    )
    P_f = np.where(
        np.isfinite(layers["penalty"]),
        layers["penalty"],
        PARAMS["private_land_penalty"],
    ).astype(np.float32)

    results = []
    trans = Transformer.from_crs(UTM_CRS, GEO_CRS, always_xy=True)

    for v in SENSITIVITY_VARIANTS:
        _log(f"  Running variant: {v['label']} ...", 1)
        res = _run_one_variant(
            v,
            node_map,
            node_cells,
            H,
            W,
            cell_size,
            fx_f,
            fy_f,
            lap_f,
            k_f,
            r_f,
            P_f,
            excl_f,
            start_node,
            end_node,
            dem,
            profile,
        )
        if res is None:
            _log("  Skipped (unreachable)", 1)
            continue

        path_rc, path_utm, stats = res
        _log(
            f"    length={stats['total_length_m'] / 1000:.1f} km  "
            f"max_grade={stats['max_grade'] * 100:.1f}%  "
            f"mean_grade={stats['mean_grade'] * 100:.1f}%",
            1,
        )

        lons, lats = trans.transform(path_utm[:, 0], path_utm[:, 1])
        gj = _make_geojson(
            lats,
            lons,
            {
                "variant": v["name"],
                "label": v["label"],
                "params": v["params"],
                "total_length_m": stats["total_length_m"],
                "max_grade": stats["max_grade"],
                "mean_grade": stats["mean_grade"],
            },
        )
        out = SENSITIVITY_DIR / f"{v['name']}.geojson"
        with open(out, "w") as fh:
            json.dump(gj, fh)
        _log(f"    → {out.name}", 2)

        results.append({**v, "path_utm": path_utm, "stats": stats, "geojson": gj})

    hs = _hillshade(dem, cell_size)
    extent_km, west_m, south_m = _km_extent(profile)
    opt_km = _utm_to_km(baseline_path_utm, west_m, south_m)
    gpx_km = _utm_to_km(gpx_utm, west_m, south_m)

    fig, ax = plt.subplots(figsize=(13, 10), constrained_layout=True)
    ax.imshow(
        hs,
        extent=extent_km,
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="bilinear",
    )

    ax.plot(
        gpx_km[:, 0],
        gpx_km[:, 1],
        color="#D55E00",
        lw=1.6,
        alpha=0.9,
        label="Existing trail",
        zorder=3,
    )
    ax.plot(
        opt_km[:, 0],
        opt_km[:, 1],
        color="#0072B2",
        lw=2.2,
        alpha=0.9,
        label=f"Baseline (w_b={PARAMS['w_build']}, grade_max={PARAMS['grade_max']})",
        zorder=4,
    )

    for res in results:
        v_km = _utm_to_km(res["path_utm"], west_m, south_m)
        L = res["stats"]["total_length_m"] / 1000
        g = res["stats"]["mean_grade"] * 100
        ax.plot(
            v_km[:, 0],
            v_km[:, 1],
            color=res["color"],
            lw=1.6,
            alpha=0.85,
            zorder=4,
            label=f"{res['label']}  ({L:.1f} km, mean grade {g:.1f}%)",
        )

    ax.plot(
        opt_km[0, 0], opt_km[0, 1], "g^", ms=9, zorder=6, label="Start (Castle Rock)"
    )
    ax.plot(
        opt_km[-1, 0], opt_km[-1, 1], "bs", ms=9, zorder=6, label="End (Waddell Beach)"
    )
    ax.set_title(
        "Sensitivity Analysis — Route Variants", fontsize=12, fontweight="bold"
    )
    ax.set_xlabel("Easting offset (km)")
    ax.set_ylabel("Northing offset (km)")
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

    out = SENSITIVITY_DIR / "sensitivity_map.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"→ {out.name}", 2)

    return results


# Step 4: interactive Leaflet HTML


def build_html(comp_stats, opt_geojson, gpx_geojson, sensitivity_results, profile):
    """
    Generate a self-contained Leaflet HTML for class presentation.
    Trail data is embedded as inline GeoJSON; no web server needed.
    """
    opt = comp_stats["optimal"]
    ex = comp_stats["existing"]
    M_o = comp_stats.get("optimal_maintenance_cost", "N/A")
    M_e = comp_stats.get("existing_maintenance_cost", "N/A")

    def _fmt(v, decimals=2):
        return f"{v:.{decimals}f}" if isinstance(v, (int, float)) else str(v)

    # Build sensitivity GeoJSON JS snippets
    sens_js_layers = ""
    sens_legend_html = ""
    for res in sensitivity_results:
        c = res["color"]
        lbl = res["label"].replace('"', '\\"')
        gj = json.dumps(res["geojson"])
        L = res["stats"]["total_length_m"] / 1000
        g = res["stats"]["mean_grade"] * 100
        nm = res["name"]
        sens_js_layers += f"""
    var {nm}_layer = L.geoJSON({gj}, {{
        style: {{color: "{c}", weight: 2.5, opacity: 0.85}}
    }}).bindPopup("<b>{lbl}</b><br>{L:.1f} km · mean grade {g:.1f}%");
    overlayMaps["{lbl}"] = {nm}_layer;
"""
        sens_legend_html += f"""
        <div class="legend-item">
          <span class="swatch" style="background:{c}"></span>
          <span>{lbl}</span>
        </div>
"""

    # WGS84 centre for map init
    tf = profile["transform"]
    H, W = profile["height"], profile["width"]
    t = Transformer.from_crs(UTM_CRS, GEO_CRS, always_xy=True)
    ctr_e = tf.c + W / 2 * tf.a
    ctr_n = tf.f + H / 2 * tf.e
    ctr_lon, ctr_lat = t.transform(ctr_e, ctr_n)

    with rasterio.open(OUTPUT_DIR / "dem_utm.tif") as src:
        to_utm = Transformer.from_crs(GEO_CRS, UTM_CRS, always_xy=True)
        z_start, z_end = (
            float(next(src.sample([to_utm.transform(lon, lat)]))[0])
            for lat, lon in (START_LATLON, END_LATLON)
        )

    grade_o, grade_e = opt["mean_grade"] * 100, ex["mean_grade"] * 100
    len_ratio = opt["total_length_m"] / ex["total_length_m"]
    if isinstance(M_o, float) and isinstance(M_e, float):
        maint_cut = f"{100 * (1 - M_o / M_e):.0f}%"
    else:
        maint_cut = "n/a"
    exceed = opt.get("frac_exceed_grade", float("nan")) * 100
    repo = "https://github.com/alexandermprofumo-rgb/skyline-to-sea-trail"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Skyline-to-Sea trail routing</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
        integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin=""/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
          integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ display: flex; height: 100vh; background: #fff; color: #1a1a1a;
            font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
    #map {{ flex: 1; min-height: 300px; }}
    #panel {{ width: 400px; height: 100vh; overflow-y: auto; padding: 18px 20px;
              border-left: 1px solid #ddd; font-size: 0.85rem; line-height: 1.45; }}
    h1 {{ font-size: 1.25rem; margin-bottom: 6px; }}
    h2 {{ font-size: 0.95rem; margin: 18px 0 6px; padding-bottom: 3px;
          border-bottom: 1px solid #ddd; }}
    .result {{ font-size: 0.95rem; margin: 8px 0 12px; }}
    .keys {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 6px; }}
    .key {{ border: 1px solid #ddd; border-radius: 6px; padding: 8px; }}
    .key .v {{ font: 600 1.15rem ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .key .l {{ font-size: 0.72rem; color: #555; }}
    .opt {{ color: #0072B2; font-weight: 600; }}
    .exist {{ color: #D55E00; font-weight: 600; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; }}
    td, th {{ padding: 3px 4px; text-align: left; border-bottom: 1px solid #eee; }}
    td.n {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .math {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.76rem;
             white-space: pre-wrap; background: #f6f6f6; padding: 8px; border-radius: 4px; }}
    .legend-item {{ display: flex; align-items: center; gap: 8px; margin: 3px 0; }}
    .swatch {{ width: 22px; height: 4px; border-radius: 2px; flex-shrink: 0; }}
    .dot {{ width: 12px; height: 12px; border-radius: 50%; flex-shrink: 0; border: 2px solid #fff;
            box-shadow: 0 0 0 1px #555; }}
    .muted {{ color: #555; font-size: 0.78rem; }}
    ul {{ padding-left: 18px; }}
    a {{ color: #0072B2; }}
    @media (max-width: 760px) {{
      body {{ flex-direction: column; height: auto; }}
      #map {{ height: 55vh; flex: none; }}
      #panel {{ width: 100%; height: auto; border-left: none; border-top: 1px solid #ddd; }}
      .keys {{ grid-template-columns: 1fr 1fr 1fr; }}
      .leaflet-touch .leaflet-bar a {{ width: 44px; height: 44px; line-height: 44px; }}
    }}
  </style>
</head>
<body>
<div id="map" role="region" aria-label="Map of the optimized route (blue) and the existing Skyline-to-the-Sea Trail (orange) from Castle Rock State Park to Waddell Beach"></div>
<div id="panel">
  <h1>Skyline-to-Sea trail routing</h1>
  <p class="muted">Castle Rock State Park to Waddell Beach, Santa Cruz Mountains, California</p>
  <p class="result">A least-cost route over an erosion cost surface built from terrain
    calculus has a mean grade of <span class="opt">{grade_o:.1f}%</span> against
    <span class="exist">{grade_e:.1f}%</span> for the existing trail, and a {maint_cut}
    lower modeled maintenance cost, at {len_ratio:.1f}&times; the length.</p>
  <div class="keys">
    <div class="key"><div class="v">{grade_o:.1f}%</div><div class="l">mean grade, optimized (existing {grade_e:.1f}%)</div></div>
    <div class="key"><div class="v">&minus;{maint_cut}</div><div class="l">modeled erosion maintenance cost</div></div>
    <div class="key"><div class="v">{len_ratio:.1f}&times;</div><div class="l">length ({opt["total_length_m"] / 1000:.1f} vs {ex["total_length_m"] / 1000:.1f} km)</div></div>
  </div>
  <p class="muted">Skills: Python, GIS (rasterio, geopandas, pyproj), graph search, JavaScript/HTML (Leaflet).</p>

  <h2>Comparison</h2>
  <table>
    <tr><th></th><th class="opt">Optimized</th><th class="exist">Existing</th></tr>
    <tr><td>Length</td><td class="n">{opt["total_length_m"] / 1000:.1f} km</td><td class="n">{ex["total_length_m"] / 1000:.1f} km</td></tr>
    <tr><td>Mean grade</td><td class="n">{grade_o:.1f}%</td><td class="n">{grade_e:.1f}%</td></tr>
    <tr><td>Max grade</td><td class="n">{opt["max_grade"] * 100:.1f}%</td><td class="n">{ex["max_grade"] * 100:.1f}%</td></tr>
    <tr><td>Elevation gain</td><td class="n">+{opt["elev_gain_m"]:.0f} m</td><td class="n">+{ex["elev_gain_m"]:.0f} m</td></tr>
    <tr><td>Elevation loss</td><td class="n">{opt["elev_loss_m"]:.0f} m</td><td class="n">{ex["elev_loss_m"]:.0f} m</td></tr>
    <tr><td>Maintenance M[&gamma;]</td><td class="n">{_fmt(M_o, 0)}</td><td class="n">{_fmt(M_e, 0)}</td></tr>
  </table>
  <p class="muted">Both routes are measured on the same 10 m USGS elevation model.
    M[&gamma;] is the RUSLE-weighted integral below, in model units.</p>

  <h2>Map legend</h2>
  <div class="legend-item"><span class="swatch" style="background:#0072B2"></span><span>Optimized route (Dijkstra on the cost graph)</span></div>
  <div class="legend-item"><span class="swatch" style="background:#D55E00"></span><span>Existing Skyline-to-the-Sea Trail (OpenStreetMap)</span></div>
  {sens_legend_html}
  <div class="legend-item"><span class="dot" style="background:#1a1a1a"></span><span>Start: Castle Rock SP lot ({z_start:.0f} m)</span></div>
  <div class="legend-item"><span class="dot" style="background:#ffffff"></span><span>End: Waddell Beach ({z_end:.0f} m)</span></div>
  <p class="muted">Use the layer control on the map to switch base maps and show the sensitivity routes.</p>

  <h2>Method</h2>
  <div class="math">J[&gamma;] = &int;_&gamma; [ m + w_b&middot;c ]&middot;P ds + &lambda;&middot;L[&gamma;]
m = K &middot; |&nabla;f&middot;T|^1.3 &middot; (1 + &alpha;&middot;max(0, &nabla;&sup2;f)) &middot; R
c = |&nabla;f&middot;N|&sup2;   (cross-slope excavation)
P = land-use penalty &times; habitat proximity</div>
  <p class="muted">f is elevation; T and N are the trail direction and its normal. K (soil
    erodibility) and R (rainfall erosivity) are the RUSLE factors. Edges steeper than
    {PARAMS["grade_max"] * 100:.0f}% grade are removed; streams with a {PARAMS["riparian_buffer_m"]} m buffer, wetlands and
    slopes above {PARAMS["slope_max"]} are excluded.</p>

  <h2>Limitations</h2>
  <ul class="muted">
    <li>A model result, not a field-checked trail design.</li>
    <li>The route is {len_ratio:.1f}&times; longer, and {exceed:.1f}% of its path segments still exceed the
      {PARAMS["grade_max"] * 100:.0f}% grade limit when re-measured along the smoothed path.</li>
    <li>A 10 m elevation model cannot resolve tight switchbacks, so grades measured along them are unreliable.</li>
    <li>The existing trail is OpenStreetMap's mapping, which follows a newer alignment near Big Basin
      headquarters than older GPS tracks.</li>
  </ul>

  <h2>Data and credits</h2>
  <p class="muted">Elevation: USGS 3DEP (public domain). Precipitation: PRISM Climate Group,
    Oregon State University. Soils: USDA-NRCS SSURGO. Land ownership: CPAD 2025b
    (calands.org). Wetlands: USFWS National Wetlands Inventory. Existing trail and base map:
    &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors (ODbL).</p>
  <p class="muted">I designed and directed this project; implementation used AI coding tools
    under my direction. Code and data sources: <a href="{repo}">{repo.removeprefix("https://")}</a></p>
</div>

<script>
  var osm = L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 18
  }});
  var topo = L.tileLayer('https://{{s}}.tile.opentopomap.org/{{z}}/{{x}}/{{y}}.png', {{
    attribution: 'Map: &copy; <a href="https://opentopomap.org">OpenTopoMap</a> (CC-BY-SA)',
    maxZoom: 17
  }});

  var map = L.map('map', {{layers: [osm]}}).setView([{ctr_lat:.5f}, {ctr_lon:.5f}], 11);

  var gpxData = {json.dumps(gpx_geojson)};
  var existingLayer = L.geoJSON(gpxData, {{
    style: {{color: "#D55E00", weight: 3, opacity: 0.9}}
  }}).bindPopup("<b>Existing Skyline-to-the-Sea Trail</b><br>{ex["total_length_m"] / 1000:.1f} km &middot; mean grade {grade_e:.1f}%");

  var optData = {json.dumps(opt_geojson)};
  var optLayer = L.geoJSON(optData, {{
    style: {{color: "#0072B2", weight: 4, opacity: 0.95}}
  }}).bindPopup("<b>Optimized route</b><br>{opt["total_length_m"] / 1000:.1f} km &middot; mean grade {grade_o:.1f}%");

  var overlayMaps = {{
    "Existing trail": existingLayer,
    "Optimized route": optLayer,
  }};
  {sens_js_layers}

  existingLayer.addTo(map);
  optLayer.addTo(map);
  map.fitBounds(L.featureGroup([existingLayer, optLayer]).getBounds(), {{padding: [20, 20]}});

  function endpoint(color) {{
    return L.divIcon({{
      html: '<div style="background:' + color + ';width:14px;height:14px;border-radius:50%;border:2px solid white;box-shadow:0 0 0 1px #555;"></div>',
      iconSize: [14, 14], iconAnchor: [7, 7]
    }});
  }}
  L.marker([{START_LATLON[0]}, {START_LATLON[1]}], {{icon: endpoint("#1a1a1a")}})
   .bindPopup("<b>Start</b><br>Castle Rock SP lot ({z_start:.0f} m)").addTo(map);
  L.marker([{END_LATLON[0]}, {END_LATLON[1]}], {{icon: endpoint("#ffffff")}})
   .bindPopup("<b>End</b><br>Waddell Beach ({z_end:.0f} m)").addTo(map);

  L.control.layers(
    {{"OpenStreetMap": osm, "OpenTopoMap": topo}},
    overlayMaps,
    {{collapsed: window.innerWidth < 760, position: "topright"}}
  ).addTo(map);
  L.control.scale({{metric: true, imperial: false}}).addTo(map);
</script>
</body>
</html>"""
    return html


def run_phase5(layers=None):
    print("=" * 62)
    print("  PHASE 5 — ANALYSIS, SENSITIVITY & VISUALIZATION")
    print("=" * 62)
    print()

    if layers is None:
        _log("Loading all outputs from disk ...")
        layers = _load_all()
    else:
        # Layers passed in from Phase 4 still carry the NODATA sentinel.
        layers["dem"] = np.where(layers["dem"] == NODATA, np.nan, layers["dem"]).astype(
            np.float64
        )

    profile = layers["profile"]
    dem = layers["dem"]
    tf = profile["transform"]
    H, W = profile["height"], profile["width"]
    cell_size = float(tf.a)
    gpx_utm = layers["gpx_utm"]

    with open(OUTPUT_DIR / "optimal_trail.geojson") as fh:
        opt_gj = json.load(fh)
    opt_coords = opt_gj["features"][0]["geometry"]["coordinates"]  # [[lon,lat],...]
    opt_lons = np.array([c[0] for c in opt_coords])
    opt_lats = np.array([c[1] for c in opt_coords])
    t_fwd = Transformer.from_crs(GEO_CRS, UTM_CRS, always_xy=True)
    opt_e, opt_n = t_fwd.transform(opt_lons, opt_lats)
    path_utm = np.column_stack([opt_e, opt_n])

    # Rebuild path_rc for the raw-cell computations
    excl_mask = layers["excl_mask"]
    start_rc = _nearest_traversable(_latlon_to_rc(*START_LATLON, profile), excl_mask)
    end_rc = _nearest_traversable(_latlon_to_rc(*END_LATLON, profile), excl_mask)

    # Step 1: Maintenance cost
    _log("Step 1 — Computing maintenance cost M[γ]")
    node_map, node_cells = build_node_map(excl_mask)
    start_flat = start_rc[0] * W + start_rc[1]
    end_flat = end_rc[0] * W + end_rc[1]
    start_node = int(node_map[start_flat])
    end_node = int(node_map[end_flat])

    # Rebuild path_rc from Dijkstra (re-run; fast since graph is cached via OS)
    excl_f = (excl_mask >= 1).astype(np.float32)
    fx_f = np.where(np.isfinite(layers["fx"]), layers["fx"], 0.0).astype(np.float32)
    fy_f = np.where(np.isfinite(layers["fy"]), layers["fy"], 0.0).astype(np.float32)
    lap_f = np.where(np.isfinite(layers["laplacian"]), layers["laplacian"], 0.0).astype(
        np.float32
    )
    k_f = np.where(np.isfinite(layers["k_factor"]), layers["k_factor"], 0.30).astype(
        np.float32
    )
    r_f = np.where(np.isfinite(layers["r_factor"]), layers["r_factor"], 1.0).astype(
        np.float32
    )
    P_f = np.where(
        np.isfinite(layers["penalty"]),
        layers["penalty"],
        PARAMS["private_land_penalty"],
    ).astype(np.float32)

    _log("  Re-running Dijkstra to recover raw path_rc ...", 1)
    graph = build_cost_graph(
        node_map, node_cells, H, W, cell_size, fx_f, fy_f, lap_f, k_f, r_f, P_f, excl_f
    )
    dist, pred = spg.dijkstra(
        graph, directed=True, indices=start_node, return_predecessors=True
    )
    path_rc = trace_path(pred, start_node, end_node, node_cells)

    M_opt, m_dens_opt, ell_opt = compute_maintenance_cost(
        path_rc,
        dem,
        profile,
        layers["k_factor"],
        layers["r_factor"],
        layers["fx"],
        layers["fy"],
        layers["laplacian"],
    )
    M_gpx, m_dens_gpx, ell_gpx = compute_maintenance_cost_gpx(
        gpx_utm,
        dem,
        profile,
        layers["k_factor"],
        layers["r_factor"],
        layers["fx"],
        layers["fy"],
        layers["laplacian"],
    )
    _log(f"  M[γ] optimal  : {M_opt:,.1f}  (RUSLE units × m)", 1)
    _log(f"  M[γ] existing : {M_gpx:,.1f}  (RUSLE units × m)", 1)
    reduction = (M_gpx - M_opt) / M_gpx * 100 if M_gpx > 0 else 0
    _log(f"  Reduction     : {reduction:.1f}%", 1)
    print()

    with open(OUTPUT_DIR / "comparison_stats.json") as fh:
        comp_stats = json.load(fh)
    comp_stats["optimal_maintenance_cost"] = M_opt
    comp_stats["existing_maintenance_cost"] = M_gpx
    comp_stats["maintenance_cost_reduction_pct"] = reduction
    with open(OUTPUT_DIR / "comparison_stats.json", "w") as fh:
        json.dump(comp_stats, fh, indent=2)
    _log("  → comparison_stats.json updated", 1)
    print()

    # Step 2: Layer maps with trails
    plot_layer_maps_with_trails(layers, path_utm, gpx_utm)
    print()

    # Step 3: Sensitivity analysis
    sens_results = run_sensitivity_analysis(
        layers,
        node_map,
        node_cells,
        start_node,
        end_node,
        path_utm,
        gpx_utm,
    )
    print()

    # Step 4: HTML visualization
    _log("Step 4 — Building interactive HTML visualization")
    trans = Transformer.from_crs(UTM_CRS, GEO_CRS, always_xy=True)

    opt_gj_out = opt_gj  # already loaded above

    gpx_lons, gpx_lats = trans.transform(gpx_utm[:, 0], gpx_utm[:, 1])
    gpx_geojson = _make_geojson(
        gpx_lats,
        gpx_lons,
        {
            "name": "Existing Skyline-to-Sea Trail",
            "total_length_km": float(
                np.hypot(*np.diff(gpx_utm, axis=0).T).sum() / 1000
            ),
        },
    )

    html = build_html(comp_stats, opt_gj_out, gpx_geojson, sens_results, profile)
    out_html = OUTPUT_DIR / "visualization.html"
    with open(out_html, "w") as fh:
        fh.write(html)
    _log(f"→ {out_html.name}  ({len(html) // 1024} KB)", 2)
    print()

    print("=" * 62)
    print("  Phase 5 complete — all deliverables produced")
    print(
        f"  M[γ] optimal  : {M_opt:,.0f}   existing : {M_gpx:,.0f}"
        f"   (-{reduction:.1f}%)"
    )
    print(f"  Sensitivity variants run : {len(sens_results)}")
    print("  Layer maps    : output/maps/phase5_layer_*.png")
    print("  Sensitivity   : output/sensitivity/")
    print("  HTML          : output/visualization.html")
    print("=" * 62)

    return layers


if __name__ == "__main__":
    run_phase5()
