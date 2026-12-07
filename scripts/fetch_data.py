"""Download the public inputs into data/ and list the ones that need a manual step.

Automatic, checksum-verified against the files the published results used:
  - USGS 3DEP 1/3 arc-second DEM, tile n38w123 (223 MB)
  - PRISM 1991-2020 annual precipitation normals, 800 m (63 MB zip)
Optional (--nwi): National Wetlands Inventory California geopackage (2.3 GB). The
file is updated in place, so a new download need not match the wetland mask used
for the published results; data/derived/wetland_mask.tif holds that mask.
Manual: CPAD 2025b (download form) and SSURGO soils (Web Soil Survey export).
See DATA.md for sources and terms of use.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BBOX_GEO, DATA_DIR, DEM_PATH, NWI_GPKG, PRISM_PATH  # noqa: E402

DEM_URL = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/historical/"
    "n38w123/USGS_13_n38w123_20250826.tif"
)
DEM_MD5 = "4fb956f10e4cb1847841f6458326521d"
PRISM_URL = (
    "https://data.prism.oregonstate.edu/normals/us/800m/ppt/monthly/"
    "prism_ppt_us_30s_2020_avg_30y.zip"
)
PRISM_TIF_MD5 = "99361984afedae20befaf252cf227bf7"
NWI_URL = "https://documentst.ecosphere.fws.gov/wetlands/data/State-Downloads/CA_geopackage_wetlands.zip"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def check(path: Path, expected: str) -> None:
    got = md5(path)
    if got != expected:
        raise SystemExit(
            f"{path.name}: MD5 {got} does not match the expected {expected}"
        )
    print(f"  {path.name}: MD5 verified")


def fetch_dem() -> None:
    if not DEM_PATH.exists():
        download(DEM_URL, DEM_PATH)
    check(DEM_PATH, DEM_MD5)


def fetch_prism() -> None:
    if not PRISM_PATH.exists():
        archive = DATA_DIR / "prism_ppt_us_30s_2020_avg_30y.zip"
        download(PRISM_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(PRISM_PATH.parent)
        archive.unlink()
    check(PRISM_PATH, PRISM_TIF_MD5)


def fetch_nwi() -> None:
    if NWI_GPKG.exists():
        return
    archive = DATA_DIR / "CA_geopackage_wetlands.zip"
    download(NWI_URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA_DIR)
    archive.unlink()


MANUAL = f"""
Manual downloads (no stable direct URL):

  CPAD 2025b, California Protected Areas Database (GreenInfo Network)
    https://calands.org/get-data/  -> CPAD 2025b shapefile
    unzip so that data/CPAD_Release_2025b/CPAD_2025b_Holdings/CPAD_2025b_Holdings.shp exists

  SSURGO soils, USDA-NRCS Web Soil Survey
    https://websoilsurvey.nrcs.usda.gov  -> define an AOI covering
    lon {BBOX_GEO["west"]} to {BBOX_GEO["east"]}, lat {BBOX_GEO["south"]} to {BBOX_GEO["north"]},
    then Download Soils Data for the AOI; unzip into data/ and set SSURGO_SHP and
    SSURGO_TAB in config.py to the folder name it creates (wss_aoi_<date>).

Phases 2-5 do not need these: they can start from data/derived/ (see README).
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--nwi", action="store_true", help="also download the 2.3 GB NWI geopackage"
    )
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetch_dem()
    fetch_prism()
    if args.nwi:
        fetch_nwi()
    print(MANUAL)
