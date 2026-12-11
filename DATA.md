# Data sources and terms of use

The code is MIT-licensed (see `LICENSE`). The data below is not covered by that
license; each source keeps its own terms.

## Inputs

| Layer | Source | Used for | How to get it | Terms |
|---|---|---|---|---|
| Elevation, 1/3 arc-second (~10 m), tile n38w123 | USGS 3D Elevation Program, file `USGS_13_n38w123_20250826.tif` | terrain calculus, grades | `scripts/fetch_data.py` (MD5-checked) | Public domain; credit USGS |
| Annual precipitation, 1991–2020 normals, 800 m | PRISM Climate Group, Oregon State University, `prism_ppt_us_30s_2020_avg_30y` | RUSLE rainfall factor R | `scripts/fetch_data.py` (MD5-checked) | Free to use; products derived from it must acknowledge the PRISM Climate Group, Oregon State University. Not redistributed here. |
| Soils (SSURGO), survey areas CA087, CA637, CA641 | USDA-NRCS Web Soil Survey, AOI export of 2026-04-30 | RUSLE soil erodibility K (`kffact_r`) | manual: Web Soil Survey AOI download (see `scripts/fetch_data.py`) | Public information; acknowledge USDA-NRCS. Not a regulatory tool. |
| Protected areas | California Protected Areas Database (CPAD) 2025b, GreenInfo Network, calands.org | land-ownership penalty | manual: https://calands.org/get-data/ | Available to any user; users must review the CPAD data disclaimer; credit CPAD (www.calands.org) |
| Wetlands and riparian areas | USFWS National Wetlands Inventory, California geopackage | wetland exclusion | `scripts/fetch_data.py --nwi` (2.3 GB) | Public domain; credit USFWS |
| Existing trail | OpenStreetMap: relation 1855761 (Skyline To The Sea Trail) plus Saratoga Gap and Travertine Springs trails | comparison route | `scripts/fetch_existing_trail.py` | © OpenStreetMap contributors, Open Database License (ODbL) 1.0 |

The NWI geopackage is updated in place (last on 2026-10-02), so a fresh download
can differ from the snapshot used for the results. The wetland mask actually used
is kept in `data/derived/wetland_mask.tif`.

## Included derived data (`data/derived/`, 21 MB)

These are Phase 1 outputs on the project's 9.1 m UTM 10N grid, stored with lossless
DEFLATE compression. They let Phases 2–5 run without any downloads.

| File | Derived from | Credit required |
|---|---|---|
| `dem_utm.tif` | USGS 3DEP | USGS |
| `r_factor.tif` | PRISM normals, R = 0.0483·P^1.61 (Brown & Foster 1987) | PRISM Climate Group, Oregon State University |
| `k_factor.tif` | SSURGO `kffact_r`, component-weighted topmost horizon | USDA-NRCS |
| `ownership.tif` | CPAD 2025b access classes → penalty 1 / 3 / 10 | CPAD (www.calands.org) |
| `wetland_mask.tif` | NWI wetlands and riparian polygons | USFWS |
| `existing_trail_osm.gpx`, `gpx_utm.npy`, `gpx_elev.npy` | OpenStreetMap, fetched 2026-10-09 | © OpenStreetMap contributors, ODbL |

The OSM-derived files are released under the ODbL, as that license requires for
derived databases.

## Not included

- An earlier version of this project compared against a trail trace exported from
  AllTrails. That trace is proprietary and is not part of this repository; the
  comparison now uses OpenStreetMap.
