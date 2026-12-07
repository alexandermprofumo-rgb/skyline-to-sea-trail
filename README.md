# Skyline-to-the-Sea Trail Optimization

I developed a route optimization model to investigate how the Skyline-to-the-Sea Trail could be routed between Castle Rock State Park and Waddell Beach to reduce long-term erosion and construction costs. The model uses terrain derivatives, soil and rainfall data, and environmental constraints to determine a minimum-cost route.

**Interactive map:** [View the route comparison](https://alexandermprofumo-rgb.github.io/research-demos/skyline/)

![Map of the optimized route in blue and the existing trail in orange](docs/screenshot.png)

## Results

The optimized route has a mean grade of 5.4%, compared with 10.3% for the existing trail, and a 64% lower modeled maintenance cost. It is approximately 74% longer.

| Metric | Optimized route | Existing trail |
|---|---:|---:|
| Length | 79.2 km | 45.6 km |
| Mean grade | 5.4% | 10.3% |
| Maximum grade | 41.4% | 69.9% |
| Elevation gain / loss | +1840 / −2757 m | +1493 / −2403 m |
| Modeled maintenance M[γ] | 427,701 | 1,204,686 |

Both routes are evaluated using the same 10 m USGS elevation model. M[γ] is expressed in model units and is intended for comparison between routes, rather than as an estimate of monetary maintenance costs.

Sensitivity runs (`output/sensitivity/`) vary one parameter at a time. Increasing the construction weight, length penalty or convergence penalty changes the route but preserves connectivity. Reducing the maximum edge grade from 15% to 10% eliminates all connected paths to Waddell Beach in the routing graph.

## Method

The terrain is represented as a scalar field f(x, y) on a 10 m grid (UTM 10N).

1. **Preprocessing** (`phase1_preprocess.py`): clip and reproject the elevation model; construct the Revised Universal Soil Loss Equation (RUSLE) soil erodibility (K) and rainfall erosivity (R) rasters, land-ownership penalty and wetland mask.
2. **Terrain calculus** (`phase2_calculus.py`): calculate the gradient ∇f, slope, Laplacian ∇²f, Hessian eigenvalues and D8 flow accumulation; derive a stream network.
3. **Exclusions and penalties** (`phase3_exclusion_penalty.py`): exclude streams with a 30 m buffer, wetlands and slopes steeper than 45°; combine land-ownership and habitat-proximity penalties.
4. **Routing** (`phase4_pathfinding.py`): construct a directed graph with 16 neighbor moves per cell (4.66 million nodes and 24.1 million edges). Edge costs depend on the direction of travel:

   ```text
   J[γ] = ∫_γ [ m + w_b·c ]·P ds + λ·L[γ]
   m = K · |∇f·T|^1.3 · (1 + α·max(0, ∇²f)) · R    (maintenance, RUSLE-style)
   c = |∇f·N|²                                     (cross-slope excavation)
   ```

   T and N are the trail tangent and normal directions. P represents the combined penalty, L[γ] is route length, and w_b and λ weight excavation and length. Edges steeper than 15% grade are removed. Dijkstra's algorithm determines the minimum-cost path.
5. **Analysis** (`phase5_analysis_viz.py`): compare the optimized and existing routes, conduct sensitivity analyses, and generate maps (`output/maps/`) and the interactive visualization.

## Limitations

The optimized route has not been validated through field surveys. After path smoothing, 5.4% of route segments exceed the original 15% edge-grade constraint. The 10 m elevation model cannot resolve tight switchbacks, limiting the accuracy of grade estimates in these sections.

The existing trail is based on OpenStreetMap's alignment, which follows a newer route near Big Basin headquarters than older GPS tracks.

## How to run

Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Quick run using the included data (about one minute).** Phases 2–5 use the Phase 1 layers in `data/derived/`:

```bash
mkdir -p output && cp data/derived/*.tif data/derived/*.npy output/
for p in 2 3 4 5; do python run_pipeline.py --phase $p; done
```

**Full run from the original sources.** Phase 1 requires the inputs listed in `DATA.md`:

```bash
python scripts/fetch_data.py --nwi      # USGS DEM and PRISM (checksum-verified), NWI
python scripts/fetch_existing_trail.py  # existing trail from OpenStreetMap
# CPAD and SSURGO are manual downloads; fetch_data.py prints the steps
python run_pipeline.py
```

Results are saved to `output/`. The interactive map is `output/visualization.html`; `docs/index.html` is the copy used by GitHub Pages.

## Repository layout

| Path | Contents |
|---|---|
| `config.py` | Paths, study area, endpoints and model parameters |
| `phase1_preprocess.py` … `phase5_analysis_viz.py`, `run_pipeline.py` | Pipeline implementation |
| `scripts/` | Data download and OpenStreetMap trail construction |
| `data/derived/` | Phase 1 layers and existing trail data for the quick run |
| `docs/` | GitHub Pages map |
| `DATA.md` | Data sources, licenses and credits |

## AI use disclosure

Anthropic’s Claude was used to audit the code for errors and suggest corrections.

An earlier draft of this README was written with Claude; the current text was written by me.

## License

Code: MIT (`LICENSE`). Data: see `DATA.md`; each source retains its own terms.
