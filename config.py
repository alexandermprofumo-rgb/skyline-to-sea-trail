"""Paths, study-area bounds, data endpoints and model parameters shared by every phase
of the pipeline.

Change a value here to change it for the whole pipeline.
"""

from pathlib import Path

# Directory layout
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "output"
MAPS_DIR = OUTPUT_DIR / "maps"
SENSITIVITY_DIR = OUTPUT_DIR / "sensitivity"

# Input file paths
DEM_PATH = DATA_DIR / "USGS_13_n38w123_20250826.tif"
PRISM_PATH = (
    DATA_DIR / "prism_ppt_us_30s_2020_avg_30y" / "prism_ppt_us_30s_2020_avg_30y.tif"
)
SSURGO_SHP = DATA_DIR / "wss_aoi_2026-04-30_11-41-12" / "spatial" / "soilmu_a_aoi.shp"
SSURGO_TAB = DATA_DIR / "wss_aoi_2026-04-30_11-41-12" / "tabular"
CPAD_SHP = (
    DATA_DIR / "CPAD_Release_2025b" / "CPAD_2025b_Holdings" / "CPAD_2025b_Holdings.shp"
)
NWI_GPKG = DATA_DIR / "CA_geopackage_wetlands.gpkg"
GPX_PATH = DATA_DIR / "existing_trail_osm.gpx"  # scripts/fetch_existing_trail.py

# Coordinate reference systems
UTM_CRS = "EPSG:32610"  # WGS84 UTM Zone 10N, used by all raster outputs
GEO_CRS = "EPSG:4326"  # geographic WGS84, for GPX and bbox definitions

# Study area bounding box (geographic WGS84)
# GPX extent is lat 37.097–37.243, lon −122.280– −122.096
# plus a buffer of about 2 km (0.02°) on all sides
BBOX_GEO = {
    "west": -122.31,
    "east": -122.07,
    "south": 37.07,
    "north": 37.27,
}

# Trail endpoints (will be snapped to the nearest valid grid cell)
START_LATLON = (37.2306, -122.0964)  # Castle Rock SP trailhead
END_LATLON = (37.0953, -122.2773)  # Waddell Beach

# SSURGO tabular column indices (0-based)
# Confirmed by inspection: pipe-delimited, no header row
COMP_COL_COMPPCT = 1  # component percentage (comppct_r)
COMP_COL_MUKEY = (
    -2
)  # map-unit key  ← confirmed by inspection: col[-2] matches shapefile MUKEY
COMP_COL_COKEY = -1  # component key ← col[-1] matches chorizon[-2]

HORIZ_COL_HZDEPT = 4  # top depth of horizon, cm (hzdept_l; use as rank proxy)
HORIZ_COL_KFFACT = 85  # RUSLE K-factor representative value (kffact_r)
HORIZ_COL_COKEY = -2  # component key

# Ownership penalty values
PENALTY_PUBLIC = 1.0
PENALTY_RESTRICTED = 3.0  # intermediate: land trusts, restricted open-space, etc.
PENALTY_PRIVATE = 10.0  # default for any unclassified / no-CPAD coverage

CPAD_ACCESS_PENALTIES = {
    "Open Access": PENALTY_PUBLIC,
    "Restricted Access": PENALTY_RESTRICTED,
    # anything else (No Public Access, Unknown, NaN) gets PENALTY_PRIVATE
}

# RUSLE R-factor conversion (Brown & Foster 1987)
# R ≈ 0.0483 · P^1.61   (P in mm/yr, R in MJ·mm / ha·h·yr)
PRISM_R_COEFF = 0.0483
PRISM_R_EXP = 1.61

# Exponent on grade (or slope) in the RUSLE-style maintenance term, dimensionless
MAINT_GRADE_EXP = 1.3

# Optimisation parameters (all tunable)
PARAMS = {
    # Grade / slope thresholds
    "grade_max": 0.15,  # hard cutoff — edges above this cost = ∞
    "grade_preferred": 0.10,  # grades above this get a soft extra penalty
    "slope_max": 1.0,  # cells steeper than this (>45°) are impassable
    # Hydrology
    "riparian_buffer_m": 30,  # exclusion buffer around streams (m)
    "flow_accum_threshold": 50_000,  # contributing area (m²) that defines a stream
    # Cost functional weights
    "alpha": 2.0,  # Laplacian convergence penalty weight  (α)
    "w_build": 0.5,  # construction cost weight relative to maintenance (w_b)
    "lambda_length": 0.01,  # length regularisation weight  (λ)
    # Land-use penalties (mirrors PENALTY_* above; kept here for sensitivity sweeps)
    "private_land_penalty": 10.0,
    "restricted_land_penalty": 3.0,
    "public_land_penalty": 1.0,
    # Sensitive-habitat proximity penalty
    "sensitive_buffer_m": 50,  # e-folding decay distance (m)
    "sensitive_penalty": 5.0,  # peak multiplier at boundary
    # Graph connectivity
    "n_neighbors": 16,  # 8 or 16 neighbour moves per cell
}

# Nodata sentinel used in all output GeoTIFFs
NODATA = -9999.0
