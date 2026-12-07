"""Build the existing Skyline-to-the-Sea route (Castle Rock start) from OpenStreetMap.

The route used for comparison runs from the Castle Rock State Park lot to Waddell
Beach along the mapped trails: Saratoga Gap Trail, Travertine Springs Trail and the
Skyline To The Sea Trail (OSM relation 1855761). It is found as the shortest path
over the OSM footpath network, with ways outside that set costing DETOUR times their
length so the named trails are preferred. Pieces of the network closer than JOIN_M
are joined, because two consecutive ways of the relation do not share a node.

Output: data/existing_trail_osm.gpx. OSM data is (c) OpenStreetMap contributors,
available under the Open Database License (ODbL).
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import gpxpy.gpx
import numpy as np
import requests
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, END_LATLON, GPX_PATH, START_LATLON, UTM_CRS  # noqa: E402

API = "https://api.openstreetmap.org/api/0.6"
USER_AGENT = "skyline-to-sea-trail fetch script"
RELATION_ID = 1855761
# lon_min, lat_min, lon_max, lat_max: the Castle Rock start, and a gap near Big Basin HQ
BBOXES = [(-122.155, 37.222, -122.088, 37.265), (-122.226, 37.183, -122.212, 37.199)]
FOOT_HIGHWAYS = {
    "path",
    "footway",
    "track",
    "bridleway",
    "steps",
    "pedestrian",
    "service",
    "unclassified",
    "residential",
}
PREFERRED_NAMES = {
    "Saratoga Gap Trail",
    "Castle Rock Trail",
    "Travertine Springs Trail",
}
DETOUR = 3.0
JOIN_M = 30.0


def _get(url: str) -> dict:
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=180)
    r.raise_for_status()
    return r.json()


def fetch() -> tuple[dict, dict, set, dict]:
    full = _get(f"{API}/relation/{RELATION_ID}/full.json")
    elements = list(full["elements"])
    for w, s, e, n in BBOXES:
        elements += _get(f"{API}/map.json?bbox={w},{s},{e},{n}")["elements"]
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    ways = {e["id"]: e for e in elements if e["type"] == "way"}
    rel = next(e for e in full["elements"] if e["type"] == "relation")
    main = {
        m["ref"]
        for m in rel["members"]
        if m["type"] == "way" and m.get("role", "") == ""
    }
    return nodes, ways, main, rel


def route(nodes: dict, ways: dict, main: set) -> list[tuple[float, float]]:
    tr = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    use = [
        w
        for w in ways.values()
        if w["id"] in main or w.get("tags", {}).get("highway") in FOOT_HIGHWAYS
    ]
    ids = sorted({n for w in use for n in w["nodes"] if n in nodes})
    ix = {n: i for i, n in enumerate(ids)}
    xy = np.array([tr.transform(*nodes[n]) for n in ids])
    rows, cols, cost = [], [], []

    def add(u, v, factor):
        d = float(np.hypot(*(xy[u] - xy[v])))
        rows.extend([u, v])
        cols.extend([v, u])
        cost.extend([d * factor] * 2)

    for w in use:
        preferred = w["id"] in main or w.get("tags", {}).get("name") in PREFERRED_NAMES
        ns = [n for n in w["nodes"] if n in ix]
        for u, v in zip(ns, ns[1:]):
            add(ix[u], ix[v], 1.0 if preferred else DETOUR)

    n_comp, label = connected_components(
        coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids),) * 2),
        directed=False,
    )
    for a in range(n_comp):
        pa = np.where(label == a)[0]
        for b in range(a + 1, n_comp):
            pb = np.where(label == b)[0]
            d, j = cKDTree(xy[pb]).query(xy[pa])
            i = int(np.argmin(d))
            if d[i] <= JOIN_M:
                add(pa[i], pb[j[i]], 1.0)

    graph = coo_matrix((cost, (rows, cols)), shape=(len(ids),) * 2).tocsr()

    def nearest(lat, lon):
        return int(np.argmin(((xy - np.array(tr.transform(lon, lat))) ** 2).sum(1)))

    s, t = nearest(*START_LATLON), nearest(*END_LATLON)
    dist, pred = dijkstra(graph, indices=s, return_predecessors=True)
    if not np.isfinite(dist[t]):
        raise RuntimeError("start and end are not connected in the fetched OSM network")
    path = [t]
    while path[-1] != s:
        path.append(pred[path[-1]])
    return [nodes[ids[i]] for i in reversed(path)]


def write_gpx(coords: list, rel: dict, path: Path) -> None:
    g = gpxpy.gpx.GPX()
    g.creator = "skyline-to-sea-trail/scripts/fetch_existing_trail.py"
    g.name = "Skyline-to-the-Sea Trail, Castle Rock start (from OpenStreetMap)"
    g.description = (
        f"Built from OSM relation {RELATION_ID} (version {rel.get('version')}, "
        f"edited {rel.get('timestamp')}) and the surrounding footpath network, "
        f"fetched {datetime.now(timezone.utc):%Y-%m-%d}. "
        "Data (c) OpenStreetMap contributors, ODbL 1.0."
    )
    trk = gpxpy.gpx.GPXTrack(name=g.name)
    seg = gpxpy.gpx.GPXTrackSegment(
        [gpxpy.gpx.GPXTrackPoint(lat, lon) for lon, lat in coords]
    )
    trk.segments.append(seg)
    g.tracks.append(trk)
    path.write_text(g.to_xml())


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    nodes, ways, main, rel = fetch()
    coords = route(nodes, ways, main)
    write_gpx(coords, rel, GPX_PATH)
    print(f"wrote {GPX_PATH} ({len(coords)} points)")
