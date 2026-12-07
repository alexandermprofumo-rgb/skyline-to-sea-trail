"""Builds a direction-dependent cost graph over the DEM grid and finds the least-cost
trail from Castle Rock to Waddell Beach with Dijkstra's algorithm.

Inputs (from output/ after Phases 1-3)
---------------------------------------
dem_utm.tif            elevation surface
k_factor.tif           RUSLE K-factor
r_factor.tif           rainfall erosivity R
exclusion_mask.tif     binary: 1 = impassable
penalty.tif            P(x,y) land-use / sensitive-area multiplier
calculus_layers.tif    Phase 2 bands  (fx, fy, slope, laplacian, …)
gpx_utm.npy            existing trail waypoints (UTM)

Steps
-----
1. Node-index map: assign compact integer IDs to traversable cells
2. Build directed edge costs for each of n_neighbors directions:
     T  = unit trail-direction vector  (easting, northing)
     N  = unit cross-trail vector  (⊥ T)
     g  = ∇f · T   (along-trail grade,  dimensionless)
     n  = ∇f · N   (cross-slope,         dimensionless)
   Constraints:
     |g| > grade_max  → edge cost = ∞  (omitted from graph)
   Cost per edge:
     m   = K · |g|^1.3 · (1 + α · max(0, ∇²f)) · R   [RUSLE maintenance]
     c   = w_b · n²                                      [construction]
     w   = (m + c) · P · ℓ  +  λ · ℓ                  [total edge weight]
   Soft grade penalty (grade_preferred < |g| ≤ grade_max):
     w  ×= 1 + 4·((|g| − grade_preferred) /
                   (grade_max − grade_preferred))
3. Assemble CSR sparse graph; run scipy Dijkstra from start node
4. Trace predecessor array back from end → start
5. Subsample to about 500 control points and smooth with a cubic spline
6. Verify smoothed path grade and slope constraints
7. Compute comparison statistics vs existing GPX trail
8. Save optimal_trail.gpx, optimal_trail.geojson, comparison_stats.json
9. Generate hillshade overlay map + elevation/grade/cost profile plots

Coordinate convention (easting/northing throughout)
-----------------------------------------------------
A raster cell (row r, col c) sits at:
    easting  = transform.c + (c + 0.5) · cell_size
    northing = transform.f − (r + 0.5) · cell_size        (f is top edge)

Moving from (r, c) → (r+dr, c+dc):
    ΔE = dc · cell_size,   ΔN = −dr · cell_size
    T  = (dc, −dr) / √(dc²+dr²)         unit vector
    ℓ  = √(dc²+dr²) · cell_size          edge length (m)

Note on Laplacian sign
----------------------
Phase 2 uses the standard mathematical Laplacian: ∇²f > 0 at concave
hollows (water converges).  The RUSLE erosion penalty therefore uses
max(0, laplacian) here.  The brief writes max(0, −∇²f) under an
inverted sign convention; both produce the same physical effect.

Outputs
-------
output/optimal_trail.gpx          GPX track
output/optimal_trail.geojson      GeoJSON LineString
output/comparison_stats.json      cost/grade/length metrics
output/maps/phase4_route_map.png  hillshade + both trails
output/maps/phase4_profiles.png   elevation/grade/cost profiles
"""

import json

import numpy as np
import rasterio
import scipy.sparse as sp
import scipy.sparse.csgraph as spg
from scipy.interpolate import splprep, splev
from pyproj import Transformer
import gpxpy
import gpxpy.gpx

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource

from config import (
    OUTPUT_DIR,
    MAPS_DIR,
    UTM_CRS,
    GEO_CRS,
    START_LATLON,
    END_LATLON,
    PARAMS,
    NODATA,
    MAINT_GRADE_EXP,
)

# Extra weight factor at grade_max for the soft grade penalty, so weights reach 5x there
SOFT_GRADE_PENALTY = 4.0
# Target number of control points for the smoothing spline
SPLINE_CONTROL_POINTS = 500


# Band indices in calculus_layers.tif (1-based)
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

# 8-neighbor offsets (dr, dc)
_DIRS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# Extra "knight" moves that add 16-connectivity
_DIRS_16_EXTRA = [
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
]


def _log(msg, indent=0):
    print("  " * indent + msg, flush=True)


def _hillshade(dem, cell_size):
    ls = LightSource(azdeg=315, altdeg=45)
    d = np.where(np.isnan(dem), np.nanmean(dem), dem)
    return ls.hillshade(d, vert_exag=2, dx=cell_size, dy=cell_size).astype(np.float32)


def _km_extent(profile):
    tf = profile["transform"]
    h, w = profile["height"], profile["width"]
    west_m = tf.c
    south_m = tf.f + tf.e * h
    return [0, w * tf.a / 1e3, 0, h * (-tf.e) / 1e3], west_m, south_m


def _utm_to_km(xy, west_m, south_m):
    return np.column_stack([(xy[:, 0] - west_m) / 1e3, (xy[:, 1] - south_m) / 1e3])


def _rc_to_utm(r, c, tf):
    """Cell-centre UTM coordinates for row r, col c."""
    easting = tf.c + (c + 0.5) * tf.a
    northing = tf.f + (r + 0.5) * tf.e  # tf.e < 0
    return easting, northing


def _latlon_to_rc(lat, lon, profile):
    """Snap a lat/lon to the nearest grid cell (row, col)."""
    t = Transformer.from_crs(GEO_CRS, UTM_CRS, always_xy=True)
    e, n = t.transform(lon, lat)
    tf = profile["transform"]
    col = int((e - tf.c) / tf.a)
    row = int((n - tf.f) / tf.e)
    row = max(0, min(row, profile["height"] - 1))
    col = max(0, min(col, profile["width"] - 1))
    return row, col


# Step 1: node-index map


def build_node_map(excl_mask: np.ndarray):
    """
    Assign compact node IDs (0 … N-1) to traversable cells.

    Returns
    -------
    node_map   : (H*W,) int32  — node ID for each flat cell, -1 if excluded
    node_cells : (N, 2) int32  — (row, col) for each node ID
    """
    _log("Step 1 — Building node-index map over traversable cells")

    H, W = excl_mask.shape
    traversable_flat = np.where(excl_mask.ravel() < 1)[0]
    N = len(traversable_flat)

    node_map = np.full(H * W, -1, dtype=np.int32)
    node_map[traversable_flat] = np.arange(N, dtype=np.int32)

    rows, cols = np.divmod(traversable_flat, W)
    node_cells = np.column_stack([rows, cols]).astype(np.int32)

    _log(f"Traversable cells (nodes) : {N:,d}", 1)
    return node_map, node_cells


# Step 2: edge costs, one direction at a time


def _edge_costs_one_direction(
    dr: int,
    dc: int,
    H: int,
    W: int,
    node_map: np.ndarray,
    node_cells: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    laplacian: np.ndarray,
    k_factor: np.ndarray,
    r_factor: np.ndarray,
    penalty: np.ndarray,
    excl_mask: np.ndarray,
):
    """
    Compute directed edge weights from every traversable cell (r,c) to its
    neighbour (r+dr, c+dc), for one grid direction (dr, dc).

    Returns arrays (src_nodes, dst_nodes, weights) for valid edges only.
    """
    norm = (dr**2 + dc**2) ** 0.5
    # Trail-direction unit vector (easting E, northing N):
    #   moving dc cols (east) and dr rows (south in raster) equals
    #   ΔE = dc, ΔN = −dr  (northing increases upward)
    Tx = dc / norm
    Ty = -dr / norm

    alpha = PARAMS["alpha"]
    grade_max = PARAMS["grade_max"]
    grade_pref = PARAMS["grade_preferred"]
    w_build = PARAMS["w_build"]
    lam = PARAMS["lambda_length"]

    rows = node_cells[:, 0]
    cols = node_cells[:, 1]

    r_nbr = rows + dr
    c_nbr = cols + dc

    in_bounds = (r_nbr >= 0) & (r_nbr < H) & (c_nbr >= 0) & (c_nbr < W)
    rows = rows[in_bounds]
    cols = cols[in_bounds]
    r_nbr = r_nbr[in_bounds]
    c_nbr = c_nbr[in_bounds]

    # Neighbour must also be traversable
    nbr_id = node_map[r_nbr * W + c_nbr]
    ok = nbr_id >= 0
    rows = rows[ok]
    cols = cols[ok]
    r_nbr = r_nbr[ok]
    c_nbr = c_nbr[ok]
    nbr_id = nbr_id[ok]

    if len(rows) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)

    # Average gradient and cost-layer values over source + neighbour cells
    def _avg(arr):
        return (arr[rows, cols] + arr[r_nbr, c_nbr]) / 2.0

    fx_m = _avg(fx)
    fy_m = _avg(fy)
    lap_m = _avg(laplacian)
    k_m = _avg(k_factor)
    r_m = _avg(r_factor)
    P_m = _avg(penalty)

    # Along-trail grade and cross-slope
    g = fx_m * Tx + fy_m * Ty  # dimensionless
    n = fx_m * (-Ty) + fy_m * Tx  # dimensionless (perp. component)

    passable = np.abs(g) <= grade_max
    g = g[passable]
    n = n[passable]
    lap_m = lap_m[passable]
    k_m = k_m[passable]
    r_m = r_m[passable]
    P_m = P_m[passable]
    src_node = node_map[rows[passable] * W + cols[passable]]
    dst_node = nbr_id[passable]

    if len(src_node) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)

    # Unit edge length; every edge in one direction has the same length, and the
    # caller multiplies the weights by cell_size after return.
    ell_unit = norm

    m_cost = (
        k_m
        * (np.abs(g) ** MAINT_GRADE_EXP)
        * (1.0 + alpha * np.maximum(0.0, lap_m))
        * r_m
    )

    c_cost = w_build * n**2

    w = (m_cost + c_cost) * P_m * ell_unit + lam * ell_unit

    # Soft penalty for grades between preferred and max
    grade_range = grade_max - grade_pref
    if grade_range > 0:
        soft_mask = np.abs(g) > grade_pref
        if soft_mask.any():
            excess = (np.abs(g[soft_mask]) - grade_pref) / grade_range
            w[soft_mask] *= 1.0 + SOFT_GRADE_PENALTY * excess

    return src_node.astype(np.int32), dst_node.astype(np.int32), w.astype(np.float32)


def build_cost_graph(
    node_map,
    node_cells,
    H,
    W,
    cell_size,
    fx,
    fy,
    laplacian,
    k_factor,
    r_factor,
    penalty,
    excl_mask,
):
    """
    Assemble a directed CSR sparse graph of edge costs.

    Returns scipy.sparse.csr_matrix of shape (N, N).
    """
    n_nbr = PARAMS["n_neighbors"]
    dirs = _DIRS_8 + (_DIRS_16_EXTRA if n_nbr >= 16 else [])
    N = len(node_cells)

    _log(
        f"Step 2 — Building cost graph  "
        f"({n_nbr}-neighbour, {N:,d} nodes, {len(dirs)} directions)"
    )

    all_src, all_dst, all_w = [], [], []
    total_edges = 0

    for dr, dc in dirs:
        src, dst, w = _edge_costs_one_direction(
            dr,
            dc,
            H,
            W,
            node_map,
            node_cells,
            fx,
            fy,
            laplacian,
            k_factor,
            r_factor,
            penalty,
            excl_mask,
        )
        # Scale weights from unit length to metres
        w = w * cell_size
        all_src.append(src)
        all_dst.append(dst)
        all_w.append(w)
        total_edges += len(src)

    src_arr = np.concatenate(all_src)
    dst_arr = np.concatenate(all_dst)
    w_arr = np.concatenate(all_w)

    _log(f"Valid directed edges : {total_edges:,d}", 1)

    graph = sp.csr_matrix(
        (w_arr.astype(np.float64), (src_arr, dst_arr)),
        shape=(N, N),
    )
    return graph


# Step 3: Dijkstra


def run_dijkstra(graph, start_node: int, end_node: int):
    """
    Run Dijkstra from start_node.  Returns (distances, predecessors).
    """
    _log("Step 3 — Running Dijkstra ...")
    dist, pred = spg.dijkstra(
        graph,
        directed=True,
        indices=start_node,
        return_predecessors=True,
    )
    d_end = dist[end_node]
    if np.isinf(d_end):
        _log("WARNING: end node unreachable! Check exclusion mask coverage.", 1)
    else:
        _log(f"Optimal path cost : {d_end:.4f}", 1)
    return dist, pred


# Step 4: trace path


def trace_path(pred, start_node: int, end_node: int, node_cells: np.ndarray):
    """
    Walk the predecessor array from end back to start.

    Returns (N, 2) int array of (row, col) pairs along optimal path,
    or None if unreachable.
    """
    _log("Step 4 — Tracing path from predecessor array")

    path_nodes = []
    node = end_node
    while node != start_node:
        path_nodes.append(node)
        node = int(pred[node])
        if node < 0:
            _log("Path is disconnected — end node unreachable.", 1)
            return None
    path_nodes.append(start_node)
    path_nodes.reverse()

    path_rc = node_cells[path_nodes]  # (n_points, 2)
    _log(f"Raw path length : {len(path_rc):,d} cells", 1)
    return path_rc


# Step 5: smooth path


def smooth_path(path_rc: np.ndarray, profile: dict, n_out: int = 2000):
    """
    Convert the raw grid path to UTM coordinates, keep about SPLINE_CONTROL_POINTS
    of them, fit a cubic spline and sample it at n_out equally spaced points.

    Using subsampling rather than aggressive RDP keeps enough waypoints to
    respect the terrain shape, avoiding the spuriously high post-smooth grades
    that come from a spline cutting straight through steep ridges/hollows.

    The smoothed path is for *visualisation and GPS output*.  Grade statistics
    are computed separately from the raw Dijkstra path (see verify_raw_path).

    Returns (n_out, 2) float64 array of (easting, northing).
    """
    _log("Step 5 — Smoothing path (subsample + cubic spline for visualisation)")

    tf = profile["transform"]
    rows, cols = path_rc[:, 0], path_rc[:, 1]

    eastings = tf.c + (cols + 0.5) * tf.a
    northings = tf.f + (rows + 0.5) * tf.e  # tf.e < 0
    coords = np.column_stack([eastings, northings])

    # Subsample: keep every 10th point + always include first and last
    step = max(1, len(coords) // SPLINE_CONTROL_POINTS)
    idx = np.arange(0, len(coords), step)
    if idx[-1] != len(coords) - 1:
        idx = np.append(idx, len(coords) - 1)
    ctrl = coords[idx]
    _log(
        f"Raw path : {len(coords):,d} pts → {len(ctrl):,d} control pts "
        f"(every {step}th)",
        1,
    )

    # Cubic spline; s=0 makes it pass through every control point
    try:
        tck, _ = splprep([ctrl[:, 0], ctrl[:, 1]], s=0, k=min(3, len(ctrl) - 1))
    except ValueError as e:
        _log(f"Spline failed ({e}); resampling raw path linearly", 1)
        t = np.linspace(0, 1, n_out)
        t_raw = np.linspace(0, 1, len(coords))
        return np.column_stack(
            [np.interp(t, t_raw, coords[:, 0]), np.interp(t, t_raw, coords[:, 1])]
        )

    e_s, n_s = splev(np.linspace(0, 1, n_out), tck)
    path_smooth = np.column_stack([e_s, n_s])

    total_m = np.hypot(*np.diff(path_smooth, axis=0).T).sum()
    _log(f"Smoothed path length : {total_m / 1000:.2f} km", 1)
    return path_smooth


def verify_raw_path(path_rc: np.ndarray, dem: np.ndarray, profile: dict) -> dict:
    """
    Compute grade statistics directly from the raw Dijkstra cell sequence.
    This honours the grade constraint that was enforced during graph construction.
    """
    tf = profile["transform"]
    cs = tf.a
    rows, cols = path_rc[:, 0], path_rc[:, 1]

    H, W = dem.shape
    r0 = np.clip(rows, 0, H - 1)
    c0 = np.clip(cols, 0, W - 1)
    elev = dem[r0, c0]

    # Segment lengths (diagonal vs cardinal)
    dr = np.diff(rows).astype(float)
    dc = np.diff(cols).astype(float)
    seg_len = np.hypot(dr, dc) * cs

    d_elev = np.diff(elev)
    grade = d_elev / np.where(seg_len > 0, seg_len, np.nan)

    total_len = float(seg_len.sum())
    max_grade = float(np.nanmax(np.abs(grade)))
    mean_grade = float(np.nanmean(np.abs(grade)))
    frac_exceed = float(np.nansum(np.abs(grade) > PARAMS["grade_max"]) / len(grade))
    elev_gain = float(np.nansum(np.maximum(0, d_elev)))
    elev_loss = float(np.nansum(np.minimum(0, d_elev)))

    return {
        "total_length_m": total_len,
        "max_grade": max_grade,
        "mean_grade": mean_grade,
        "frac_exceed_grade": frac_exceed,
        "elev_gain_m": elev_gain,
        "elev_loss_m": elev_loss,
        "elevations": elev.tolist(),
        "grades": grade.tolist(),
        "seg_lengths": seg_len.tolist(),
    }


# Step 6: sample the DEM along the path and verify constraints


def sample_dem_along_path(
    path_utm: np.ndarray, dem: np.ndarray, profile: dict
) -> np.ndarray:
    """
    Bilinear-sample the DEM at each path point.  Returns elevation array.
    """
    tf = profile["transform"]
    H, W = dem.shape
    cs = tf.a

    cols_f = (path_utm[:, 0] - tf.c) / cs - 0.5
    rows_f = (path_utm[:, 1] - tf.f) / tf.e - 0.5

    cols_f = np.clip(cols_f, 0, W - 1.001)
    rows_f = np.clip(rows_f, 0, H - 1.001)

    r0 = np.floor(rows_f).astype(int)
    c0 = np.floor(cols_f).astype(int)
    r1 = np.clip(r0 + 1, 0, H - 1)
    c1 = np.clip(c0 + 1, 0, W - 1)
    fr = rows_f - r0
    fc = cols_f - c0

    elev = (
        dem[r0, c0] * (1 - fr) * (1 - fc)
        + dem[r0, c1] * (1 - fr) * fc
        + dem[r1, c0] * fr * (1 - fc)
        + dem[r1, c1] * fr * fc
    )
    elev = np.where(np.isfinite(elev), elev, np.nan)
    return elev


def verify_path(path_utm: np.ndarray, dem: np.ndarray, profile: dict) -> dict:
    """
    Compute along-trail grade at each segment and report constraint violations.
    """
    _log("Step 6 — Verifying smoothed path constraints")

    elev = sample_dem_along_path(path_utm, dem, profile)
    diffs = np.diff(path_utm, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    d_elev = np.diff(elev)
    grade = d_elev / np.where(seg_len > 0, seg_len, np.nan)

    total_len = float(seg_len.sum())
    max_grade = float(np.nanmax(np.abs(grade)))
    mean_grade = float(np.nanmean(np.abs(grade)))
    frac_exceed = float(np.nansum(np.abs(grade) > PARAMS["grade_max"]) / len(grade))
    elev_gain = float(np.nansum(np.maximum(0, d_elev)))
    elev_loss = float(np.nansum(np.minimum(0, d_elev)))

    _log(f"Total length     : {total_len / 1000:.2f} km", 1)
    _log(f"Max grade        : {max_grade:.3f}  ({100 * max_grade:.1f}%)", 1)
    _log(f"Mean grade       : {mean_grade:.3f}  ({100 * mean_grade:.1f}%)", 1)
    _log(f"Segments > grade_max : {100 * frac_exceed:.1f}%", 1)
    _log(f"Elevation gain / loss : +{elev_gain:.0f} m / {elev_loss:.0f} m", 1)

    return {
        "total_length_m": total_len,
        "max_grade": max_grade,
        "mean_grade": mean_grade,
        "frac_exceed_grade": frac_exceed,
        "elev_gain_m": elev_gain,
        "elev_loss_m": elev_loss,
        "elevations": elev.tolist(),
        "grades": grade.tolist(),
        "seg_lengths": seg_len.tolist(),
    }


# Step 7: comparison statistics, optimal against existing trail


def compare_trails(
    opt_stats: dict,
    gpx_utm: np.ndarray,
    gpx_elev: np.ndarray,
    dem: np.ndarray,
    profile: dict,
    k_factor: np.ndarray,
    r_factor: np.ndarray,
    penalty: np.ndarray,
    laplacian: np.ndarray,
) -> dict:
    """
    Compute the same metrics for the existing GPX trail.
    """
    _log("Step 7 — Computing comparison statistics")

    diffs = np.diff(gpx_utm, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    total_gpx = float(seg_len.sum())

    # Elevation along GPX (use GPX elevations if available, else sample DEM)
    if np.isfinite(gpx_elev).sum() > len(gpx_elev) // 2:
        elev_gpx = gpx_elev
    else:
        elev_gpx = sample_dem_along_path(gpx_utm, dem, profile)

    d_elev_gpx = np.diff(elev_gpx)
    grade_gpx = d_elev_gpx / np.where(seg_len > 0, seg_len, np.nan)

    max_grade_gpx = float(np.nanmax(np.abs(grade_gpx)))
    mean_grade_gpx = float(np.nanmean(np.abs(grade_gpx)))
    gain_gpx = float(np.nansum(np.maximum(0, d_elev_gpx)))
    loss_gpx = float(np.nansum(np.minimum(0, d_elev_gpx)))

    _log(f"Existing trail length    : {total_gpx / 1000:.2f} km", 1)
    _log(f"Existing max grade       : {max_grade_gpx:.3f}", 1)
    _log(f"Optimal  length          : {opt_stats['total_length_m'] / 1000:.2f} km", 1)
    _log(f"Optimal  max grade       : {opt_stats['max_grade']:.3f}", 1)

    stats = {
        "optimal": {
            "total_length_m": opt_stats["total_length_m"],
            "max_grade": opt_stats["max_grade"],
            "mean_grade": opt_stats["mean_grade"],
            "frac_exceed_grade": opt_stats["frac_exceed_grade"],
            "elev_gain_m": opt_stats["elev_gain_m"],
            "elev_loss_m": opt_stats["elev_loss_m"],
        },
        "existing": {
            "total_length_m": total_gpx,
            "max_grade": max_grade_gpx,
            "mean_grade": mean_grade_gpx,
            "elev_gain_m": gain_gpx,
            "elev_loss_m": loss_gpx,
        },
        "params": {k: v for k, v in PARAMS.items() if not isinstance(v, (list, dict))},
    }

    with open(OUTPUT_DIR / "comparison_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    _log("→ comparison_stats.json", 2)

    return stats


# Step 8: save GPX and GeoJSON


def save_trail_files(path_utm: np.ndarray, opt_stats: dict) -> None:
    """
    Write optimal_trail.gpx and optimal_trail.geojson to output/.
    """
    _log("Step 8 — Saving GPX and GeoJSON")

    t = Transformer.from_crs(UTM_CRS, GEO_CRS, always_xy=True)
    lons, lats = t.transform(path_utm[:, 0], path_utm[:, 1])

    gpx_obj = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack(name="Optimal Skyline-to-Sea Trail")
    seg = gpxpy.gpx.GPXTrackSegment()
    gpx_obj.tracks.append(track)
    track.segments.append(seg)
    elevs = opt_stats.get("elevations", [None] * len(lats))
    for lat, lon, elv in zip(lats, lons, elevs):
        seg.points.append(
            gpxpy.gpx.GPXTrackPoint(
                lat,
                lon,
                elevation=(
                    float(elv) if elv is not None and not np.isnan(elv) else None
                ),
            )
        )
    with open(OUTPUT_DIR / "optimal_trail.gpx", "w") as fh:
        fh.write(gpx_obj.to_xml())
    _log("→ optimal_trail.gpx", 2)

    coords = [[float(lo), float(la)] for lo, la in zip(lons, lats)]
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "name": "Optimal Skyline-to-Sea Trail",
                    "total_length_km": opt_stats["total_length_m"] / 1000,
                    "max_grade": opt_stats["max_grade"],
                    "mean_grade": opt_stats["mean_grade"],
                    "elev_gain_m": opt_stats["elev_gain_m"],
                    "elev_loss_m": opt_stats["elev_loss_m"],
                },
            }
        ],
    }
    with open(OUTPUT_DIR / "optimal_trail.geojson", "w") as fh:
        json.dump(geojson, fh)
    _log("→ optimal_trail.geojson", 2)


# Step 9: maps and profiles


def plot_route_map(dem, profile, path_utm, gpx_utm, excl_mask, cost_surface):
    _log("Step 9a — Route map")
    tf = profile["transform"]
    cell_m = tf.a
    hs = _hillshade(dem, cell_m)
    extent_km, west_m, south_m = _km_extent(profile)
    opt_km = _utm_to_km(path_utm, west_m, south_m)
    gpx_km = _utm_to_km(gpx_utm, west_m, south_m)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9), constrained_layout=True)

    for ax, data, title, cmap in [
        (axes[0], cost_surface, "Cost Surface + Exclusion + Both Trails", "inferno"),
        (axes[1], excl_mask, "Exclusion Mask + Both Trails", "Reds"),
    ]:
        ax.imshow(
            hs,
            extent=extent_km,
            origin="upper",
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="bilinear",
        )

        disp = np.where(data == NODATA, np.nan, data.astype(float))
        if title.startswith("Cost"):
            disp = np.log10(np.maximum(disp, 1e-6))
        vmin_ = np.nanpercentile(disp, 1)
        vmax_ = np.nanpercentile(disp, 99)
        norm = mcolors.Normalize(vmin=vmin_, vmax=vmax_)
        rgba = plt.get_cmap(cmap)(norm(disp))
        rgba[..., 3] = 0.6
        rgba[np.isnan(disp), 3] = 0.0
        ax.imshow(rgba, extent=extent_km, origin="upper", interpolation="nearest")

        ax.plot(
            gpx_km[:, 0],
            gpx_km[:, 1],
            color="#ff6b6b",
            lw=1.8,
            alpha=0.9,
            label="Existing trail",
            zorder=4,
        )
        ax.plot(
            opt_km[:, 0],
            opt_km[:, 1],
            color="#00d2ff",
            lw=2.2,
            alpha=0.9,
            label="Optimal trail",
            zorder=5,
        )
        ax.plot(
            opt_km[0, 0],
            opt_km[0, 1],
            "g^",
            ms=9,
            zorder=6,
            label="Start (Castle Rock)",
        )
        ax.plot(
            opt_km[-1, 0],
            opt_km[-1, 1],
            "bs",
            ms=9,
            zorder=6,
            label="End (Waddell Beach)",
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Easting offset (km)")
        ax.set_ylabel("Northing offset (km)")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Phase 4 — Optimal vs Existing Trail\nSkyline-to-Sea  (UTM 10N / EPSG:32610)",
        fontsize=13,
        fontweight="bold",
    )
    out = MAPS_DIR / "phase4_route_map.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"→ {out.name}", 2)


def plot_profiles(
    opt_stats: dict,
    gpx_utm: np.ndarray,
    gpx_elev: np.ndarray,
    dem: np.ndarray,
    profile: dict,
    path_utm: np.ndarray,
    laplacian: np.ndarray,
    path_rc: np.ndarray = None,
) -> None:
    _log("Step 9b — Profile plots")

    # Distance along optimal trail (raw path, grade-accurate)
    seg_len = np.array(opt_stats["seg_lengths"])
    dist_opt = np.concatenate([[0], np.cumsum(seg_len)]) / 1000  # km
    elev_opt = np.array(opt_stats["elevations"])
    grade_opt = np.array([np.nan] + opt_stats["grades"])

    # Sample Laplacian along raw path (path_rc) if available, else smooth path
    if path_rc is not None:
        H, W = laplacian.shape
        r0 = np.clip(path_rc[:, 0], 0, H - 1)
        c0 = np.clip(path_rc[:, 1], 0, W - 1)
        lap_along_raw = laplacian[r0, c0]
        # Resample to same length as dist_opt using arc length interpolation
        t_raw = np.linspace(0, 1, len(lap_along_raw))
        t_opt = np.linspace(0, 1, len(dist_opt))
        lap_along = np.interp(t_opt, t_raw, lap_along_raw)
    else:
        tf = profile["transform"]
        cols_f = (path_utm[:, 0] - tf.c) / tf.a - 0.5
        rows_f = (path_utm[:, 1] - tf.f) / tf.e - 0.5
        H, W = laplacian.shape
        r0 = np.clip(np.floor(rows_f).astype(int), 0, H - 1)
        c0 = np.clip(np.floor(cols_f).astype(int), 0, W - 1)
        lap_along = laplacian[r0, c0]

    diffs_gpx = np.diff(gpx_utm, axis=0)
    seg_gpx = np.hypot(diffs_gpx[:, 0], diffs_gpx[:, 1])
    dist_gpx = np.concatenate([[0], np.cumsum(seg_gpx)]) / 1000
    if np.isfinite(gpx_elev).sum() > len(gpx_elev) // 2:
        elev_gpx = gpx_elev
    else:
        elev_gpx = sample_dem_along_path(gpx_utm, dem, profile)

    fig, axes = plt.subplots(
        3, 1, figsize=(14, 11), sharex=False, constrained_layout=True
    )

    # Panel 1: Elevation profiles
    ax = axes[0]
    ax.plot(
        dist_gpx, elev_gpx, color="#ff6b6b", lw=1.5, alpha=0.85, label="Existing trail"
    )
    ax.plot(dist_opt, elev_opt, color="#00aacc", lw=1.8, label="Optimal trail")
    ax.set_ylabel("Elevation (m)", fontsize=9)
    ax.set_title("Elevation Profile", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 2: Grade along optimal trail
    ax2 = axes[1]
    ax2.plot(dist_opt, np.abs(grade_opt) * 100, color="#00aacc", lw=1.2)
    ax2.axhline(
        PARAMS["grade_max"] * 100,
        color="red",
        ls="--",
        lw=1,
        label=f"grade_max = {100 * PARAMS['grade_max']:.0f}%",
    )
    ax2.axhline(
        PARAMS["grade_preferred"] * 100,
        color="orange",
        ls=":",
        lw=1,
        label=f"grade_preferred = {100 * PARAMS['grade_preferred']:.0f}%",
    )
    ax2.set_ylabel("|Grade| (%)", fontsize=9)
    ax2.set_title("Absolute Grade Along Optimal Trail", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.set_xlabel("Distance (km)", fontsize=9)
    ax2.grid(alpha=0.3)

    # Panel 3: Laplacian along optimal trail
    ax3 = axes[2]
    ax3.fill_between(
        dist_opt,
        lap_along,
        0,
        where=lap_along > 0,
        alpha=0.4,
        color="steelblue",
        label="Hollow (∇²f > 0, erosion risk)",
    )
    ax3.fill_between(
        dist_opt,
        lap_along,
        0,
        where=lap_along < 0,
        alpha=0.4,
        color="firebrick",
        label="Ridge  (∇²f < 0)",
    )
    ax3.axhline(0, color="k", lw=0.8)
    ax3.set_ylabel("Laplacian ∇²f (m⁻¹)", fontsize=9)
    ax3.set_xlabel("Distance (km)", fontsize=9)
    ax3.set_title(
        "Terrain Curvature Along Optimal Trail", fontsize=10, fontweight="bold"
    )
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    fig.suptitle("Phase 4 — Trail Profiles", fontsize=13, fontweight="bold")
    out = MAPS_DIR / "phase4_profiles.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"→ {out.name}", 2)


def run_phase4(layers=None) -> dict:
    """
    Execute all Phase 4 steps.

    Parameters
    ----------
    layers : dict, optional
        Accumulated layers dict from Phases 1-3.  If None, inputs are
        loaded from output/ GeoTIFFs.

    Returns
    -------
    Updated layers dict with keys: path_utm, opt_stats, comparison_stats.
    """
    print("=" * 62)
    print("  PHASE 4 — COST GRAPH & DIJKSTRA PATHFINDING")
    print("=" * 62)
    print()

    if layers is None:
        _log("Loading Phase 1-3 outputs from disk ...")
        with rasterio.open(OUTPUT_DIR / "dem_utm.tif") as src:
            dem = src.read(1).astype(np.float64)
            profile = dict(src.profile)
        dem[dem == NODATA] = np.nan

        def _rd(path):
            with rasterio.open(path) as s:
                a = s.read(1).astype(np.float32)
            a[a == NODATA] = np.nan
            return a

        k_factor = _rd(OUTPUT_DIR / "k_factor.tif")
        r_factor = _rd(OUTPUT_DIR / "r_factor.tif")
        excl_mask = _rd(OUTPUT_DIR / "exclusion_mask.tif")
        penalty = _rd(OUTPUT_DIR / "penalty.tif")
        cost_surface = _rd(OUTPUT_DIR / "cost_surface.tif")

        with rasterio.open(OUTPUT_DIR / "calculus_layers.tif") as src:
            fx = src.read(_BAND["fx"]).astype(np.float32)
            fy = src.read(_BAND["fy"]).astype(np.float32)
            laplacian = src.read(_BAND["laplacian"]).astype(np.float32)
        for a in (fx, fy, laplacian):
            a[a == NODATA] = np.nan

        gpx_utm = np.load(OUTPUT_DIR / "gpx_utm.npy")
        gpx_elev = np.load(OUTPUT_DIR / "gpx_elev.npy")

        layers = dict(
            dem=dem,
            profile=profile,
            k_factor=k_factor,
            r_factor=r_factor,
            excl_mask=excl_mask,
            penalty=penalty,
            cost_surface=cost_surface,
            fx=fx,
            fy=fy,
            laplacian=laplacian,
            gpx_utm=gpx_utm,
            gpx_elev=gpx_elev,
        )
    else:
        dem = np.where(
            layers["dem"] == NODATA, np.nan, layers["dem"].astype(np.float64)
        )
        profile = layers["profile"]
        k_factor = layers["k_factor"].astype(np.float32)
        r_factor = layers["r_factor"].astype(np.float32)
        excl_mask = layers["exclusion_mask"].astype(np.float32)
        penalty = layers["penalty"].astype(np.float32)
        cost_surface = layers.get("cost_surface", np.zeros_like(excl_mask)).astype(
            np.float32
        )
        fx = layers["fx"].astype(np.float32)
        fy = layers["fy"].astype(np.float32)
        laplacian = layers["laplacian"].astype(np.float32)
        gpx_utm = layers["gpx_utm"]
        gpx_elev = layers.get("gpx_elev", np.full(len(gpx_utm), np.nan))

    tf = profile["transform"]
    cell_size = float(tf.a)
    H, W = profile["height"], profile["width"]

    _log(f"Grid      : {H} × {W}  |  cell = {cell_size:.2f} m", 1)
    print()

    # Snap start / end to traversable cells
    start_rc = _latlon_to_rc(*START_LATLON, profile)
    end_rc = _latlon_to_rc(*END_LATLON, profile)

    # If the snapped cell is excluded, search outward for nearest traversable
    def _nearest_traversable(rc):
        r, c = rc
        if excl_mask[r, c] < 1:
            return rc
        for radius in range(1, 200):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if abs(dr) != radius and abs(dc) != radius:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and excl_mask[nr, nc] < 1:
                        return (nr, nc)
        raise RuntimeError("No traversable cell found near endpoint")

    start_rc = _nearest_traversable(start_rc)
    end_rc = _nearest_traversable(end_rc)
    _log(f"Start (Castle Rock) snapped → row {start_rc[0]}, col {start_rc[1]}", 1)
    _log(f"End   (Waddell Bch) snapped → row {end_rc[0]},  col {end_rc[1]}", 1)
    print()

    # Step 1: Node map
    node_map, node_cells = build_node_map(excl_mask)

    start_flat = start_rc[0] * W + start_rc[1]
    end_flat = end_rc[0] * W + end_rc[1]
    start_node = int(node_map[start_flat])
    end_node = int(node_map[end_flat])
    _log(f"Start node ID : {start_node}  |  End node ID : {end_node}", 1)
    print()

    # Step 2: Build graph
    # Replace NaN in cost layers with safe defaults
    excl_f = (excl_mask >= 1).astype(np.float32)
    fx_f = np.where(np.isfinite(fx), fx, 0.0).astype(np.float32)
    fy_f = np.where(np.isfinite(fy), fy, 0.0).astype(np.float32)
    lap_f = np.where(np.isfinite(laplacian), laplacian, 0.0).astype(np.float32)
    k_f = np.where(np.isfinite(k_factor), k_factor, 0.30).astype(np.float32)
    r_f = np.where(np.isfinite(r_factor), r_factor, 1.0).astype(np.float32)
    P_f = np.where(
        np.isfinite(penalty), penalty, PARAMS["private_land_penalty"]
    ).astype(np.float32)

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
    print()

    # Step 3: Dijkstra
    dist, pred = run_dijkstra(graph, start_node, end_node)
    print()

    # Step 4: Trace
    path_rc = trace_path(pred, start_node, end_node, node_cells)
    if path_rc is None:
        print("Phase 4 aborted: end node unreachable.")
        return layers
    print()

    # Step 5: Smooth
    path_utm = smooth_path(path_rc, profile, n_out=2000)
    print()

    # Step 6: verify, with stats from the raw grade-constrained Dijkstra path
    dem_f64 = np.where(np.isfinite(dem), dem, np.nan)
    opt_stats = verify_raw_path(path_rc, dem_f64, profile)
    _log(
        "Step 6 — Grade statistics from raw Dijkstra path (grade constraint enforced per edge):",
        0,
    )
    _log(f"  Total length     : {opt_stats['total_length_m'] / 1000:.2f} km", 0)
    _log(
        f"  Max grade        : {opt_stats['max_grade']:.3f}  ({100 * opt_stats['max_grade']:.1f}%)",
        0,
    )
    _log(
        f"  Mean grade       : {opt_stats['mean_grade']:.3f}  ({100 * opt_stats['mean_grade']:.1f}%)",
        0,
    )
    _log(f"  Segments > grade_max : {100 * opt_stats['frac_exceed_grade']:.1f}%", 0)
    _log(
        f"  Elevation gain / loss : +{opt_stats['elev_gain_m']:.0f} m / {opt_stats['elev_loss_m']:.0f} m",
        0,
    )
    print()

    # Step 7: Compare
    comp_stats = compare_trails(
        opt_stats, gpx_utm, gpx_elev, dem_f64, profile, k_f, r_f, P_f, lap_f
    )
    print()

    # Step 8: Save files
    save_trail_files(path_utm, opt_stats)
    print()

    # Step 9: Maps
    cost_disp = np.where(np.isfinite(cost_surface), cost_surface, NODATA)
    plot_route_map(dem_f64, profile, path_utm, gpx_utm, excl_f, cost_disp)
    plot_profiles(
        opt_stats, gpx_utm, gpx_elev, dem_f64, profile, path_utm, lap_f, path_rc
    )
    print()

    layers.update(
        {
            "path_utm": path_utm,
            "path_rc": path_rc,
            "opt_stats": opt_stats,
            "comparison_stats": comp_stats,
            "start_rc": start_rc,
            "end_rc": end_rc,
        }
    )

    L_opt = opt_stats["total_length_m"]
    L_gpx = comp_stats["existing"]["total_length_m"]
    print("=" * 62)
    print("  Phase 4 complete")
    print(
        f"  Optimal trail   : {L_opt / 1000:.2f} km  "
        f"max grade {opt_stats['max_grade'] * 100:.1f}%"
    )
    print(
        f"  Existing trail  : {L_gpx / 1000:.2f} km  "
        f"max grade {comp_stats['existing']['max_grade'] * 100:.1f}%"
    )
    print("  Outputs         : optimal_trail.gpx/geojson, comparison_stats.json")
    print("  Maps            : output/maps/phase4_*.png")
    print("=" * 62)

    return layers


if __name__ == "__main__":
    run_phase4()
