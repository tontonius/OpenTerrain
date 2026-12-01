#!/usr/bin/env python3
"""Build OpenTerrain's SatMap library from open satellite imagery.

For each site: the least cloudy Sentinel-2 L2A scene (Copernicus open
licence, AWS Open Data via Element84's Earth Search) is cropped around the
site at 20 m, the Copernicus DEM GLO-30 is resampled onto the same grid,
slopes and sun illumination are worked out from the DEM, and the ground
colour is summarised three ways:

- `ramp`: colour by elevation, 32 equal steps from the site's 1st to 99th
  elevation percentile (median colour per step);
- `brightness`: colour by brightness, 32 quantiles from darkest to lightest,
  for driving with a Texture mask;
- `table`: colour by (elevation, slope), 16 x 8 cells, slope 0..64 degrees;
- `ramp_sampled`, `brightness_sampled`: 256 real pixels in the same two
  orders, unaveraged, so they keep the variety of the ground.

Clouds, cloud shadows, water and no-data are dropped with the scene
classification (SCL); shading from the terrain is removed with a
C-correction against the DEM's illumination, and deep shade is dropped.
Colours are surface reflectance encoded as sRGB, so they are albedos.

Usage (rasterio bundles GDAL):
    uv run --with rasterio --with numpy --with pillow tools/satmap/build_satmaps.py [site ...]

Raw crops are cached in data/satmap-cache/ (gitignored). The library is
written to assets/satmaps/library.json and a contact sheet to
output/satmaps_preview.png.
"""

import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform as warp_transform
import rasterio.crs
import rasterio.transform

from colour_bands import build_bands

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")  # public AWS Open Data buckets

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "satmap-cache"
LIBRARY = ROOT / "assets" / "satmaps" / "library.json"
PREVIEW = ROOT / "output" / "satmaps_preview.png"
STAC = "https://earth-search.aws.element84.com/v1/search"
RES = 20.0  # metres

# key, name, category, lat, lon, months (local summer / dry season), size km
SITES = [
    ("canyonlands", "Canyonlands, Utah", "Desert", 38.33, -109.88, [5, 6, 9, 10], 12),
    ("grand_canyon", "Grand Canyon, Arizona", "Desert", 36.10, -112.10, [5, 6, 9, 10], 12),
    ("painted_desert", "Painted Desert, Arizona", "Desert", 35.07, -109.78, [5, 6, 9, 10], 12),
    ("death_valley", "Death Valley, California", "Desert", 36.36, -116.85, [3, 4, 10, 11], 12),
    ("sossusvlei", "Sossusvlei dunes, Namibia", "Desert", -24.73, 15.33, [5, 6, 7, 8], 12),
    ("hoggar", "Hoggar mountains, Algeria", "Desert", 23.27, 5.63, [10, 11, 12, 1, 2], 12),
    ("atacama", "Valle de la Luna, Chile", "Desert", -22.92, -68.27, [3, 4, 5, 9, 10], 12),
    ("zhangye", "Zhangye Danxia, China", "Desert", 38.93, 100.06, [6, 7, 8, 9], 12),
    ("zermatt", "Matterhorn, Switzerland", "Alpine", 45.98, 7.70, [8, 9], 12),
    ("dolomites", "Dolomites, Italy", "Alpine", 46.55, 11.85, [7, 8, 9], 12),
    ("southern_alps", "Southern Alps, New Zealand", "Alpine", -43.60, 170.20, [1, 2, 3], 12),
    ("everest", "Khumbu, Nepal", "Alpine", 27.95, 86.82, [10, 11, 12], 12),
    ("patagonia", "Torres del Paine, Chile", "Alpine", -50.97, -73.02, [1, 2, 3], 12),
    ("jotunheimen", "Jotunheimen, Norway", "Alpine", 61.60, 8.35, [8, 9], 12),
    ("glencoe", "Glencoe, Scotland", "Temperate", 56.65, -5.00, [5, 6, 7, 8, 9], 12),
    ("simien", "Simien mountains, Ethiopia", "Temperate", 13.23, 38.20, [11, 12, 1, 2], 12),
    ("landmannalaugar", "Landmannalaugar, Iceland", "Volcanic", 63.98, -19.06, [7, 8], 12),
    ("mauna_kea", "Mauna Kea, Hawaii", "Volcanic", 19.82, -155.47, [5, 6, 7, 8, 9], 12),
    ("brooks_range", "Brooks Range, Alaska", "Tundra", 68.10, -150.40, [7, 8], 12),
    ("tibet", "Tibetan plateau", "Tundra", 31.10, 85.30, [7, 8, 9, 10], 12),
    ("wadi_rum", "Wadi Rum, Jordan", "Desert", 29.54, 35.45, [3, 4, 10, 11], 12),
    ("erg_chebbi", "Erg Chebbi, Morocco", "Desert", 31.17, -4.01, [3, 4, 9, 10], 12),
    ("bardenas", "Bardenas Reales, Spain", "Desert", 42.21, -1.49, [5, 6, 9, 10], 12),
    ("badlands", "Badlands, South Dakota", "Desert", 43.76, -102.13, [6, 7, 8, 9], 12),
    ("white_sands", "White Sands, New Mexico", "Desert", 32.80, -106.30, [4, 5, 9, 10], 12),
    ("yoho", "Yoho, Canadian Rockies", "Alpine", 51.47, -116.54, [7, 8, 9], 12),
    ("high_tatras", "High Tatras, Slovakia", "Alpine", 49.17, 20.14, [7, 8, 9], 12),
    ("kazbegi", "Kazbegi, Georgia", "Alpine", 42.66, 44.56, [7, 8, 9], 12),
    ("rainier", "Mount Rainier, Washington", "Alpine", 46.85, -121.76, [7, 8, 9], 12),
    ("hunza", "Hunza, Karakoram", "Alpine", 36.32, 74.67, [7, 8, 9, 10], 12),
    ("fulufjallet", "Fulufjället, Sweden", "Temperate", 61.62, 12.62, [6, 7, 8, 9], 12),
    ("jura", "Jura Mountains, France", "Temperate", 46.38, 6.03, [5, 6, 8, 9], 12),
    ("blue_ridge", "Blue Ridge, North Carolina", "Temperate", 35.72, -82.31, [5, 6, 9, 10], 12),
    ("picos", "Picos de Europa, Spain", "Temperate", 43.20, -4.82, [6, 7, 8, 9], 12),
    ("coromandel", "Coromandel Range, New Zealand", "Temperate", -37.07, 175.58, [1, 2, 3], 12),
    ("fagaras", "Făgăraș foothills, Romania", "Temperate", 45.62, 24.62, [6, 7, 8, 9], 12),
    ("teide", "Teide, Tenerife", "Volcanic", 28.27, -16.62, [5, 6, 7, 8], 12),
    ("etna", "Etna, Sicily", "Volcanic", 37.75, 15.00, [6, 7, 8, 9], 12),
    ("mauna_loa", "Mauna Loa, Hawaiʻi", "Volcanic", 19.48, -155.60, [5, 6, 7, 8, 9], 12),
    ("lanzarote", "Lanzarote, Canary Islands", "Volcanic", 29.07, -13.64, [3, 4, 5, 9], 12),
    ("bromo", "Bromo, Java", "Volcanic", -7.94, 112.95, [6, 7, 8, 9], 12),
    ("dovrefjell", "Dovrefjell, Norway", "Tundra", 62.31, 9.28, [7, 8, 9], 12),
    ("sarek", "Sarek, Sweden", "Tundra", 67.27, 17.70, [7, 8, 9], 12),
    ("kangerlussuaq", "Kangerlussuaq uplands, Greenland", "Tundra", 67.09, -50.46, [6, 7, 8], 12),
    ("wrangell", "Wrangell foothills, Alaska", "Tundra", 61.76, -143.67, [7, 8, 9], 12),
    ("nyungwe", "Nyungwe Forest, Rwanda", "Tropical", -2.47, 29.20, [6, 7, 8], 12),
    ("cameron_highlands", "Cameron Highlands, Malaysia", "Tropical", 4.52, 101.44, [1, 2, 6, 7, 8], 12),
    ("serra_do_mar", "Serra do Mar, Brazil", "Tropical", -23.36, -45.17, [5, 6, 7, 8], 12),
    ("pico_duarte", "Pico Duarte, Dominican Republic", "Tropical", 19.03, -71.00, [1, 2, 3, 4], 12),
    ("atherton", "Atherton Tablelands, Australia", "Tropical", -17.32, 145.53, [6, 7, 8, 9], 12),
    ("munnar", "Munnar, Kerala", "Tropical", 10.11, 77.08, [1, 2, 3], 12),
]

# Surface studies reuse the parent crop and select pixels before making the ramps.
# key, display name, parent site, appearance filter
SURFACE_STUDIES = [
    ("wadi_rum_copper", "Wadi Rum · Copper sandstone", "wadi_rum", "copper"),
    ("erg_chebbi_copper", "Erg Chebbi · Orange dunes", "erg_chebbi", "copper"),
    ("grand_canyon_copper", "Grand Canyon · Terracotta", "grand_canyon", "copper"),
    ("landmannalaugar_ochre", "Landmannalaugar · Golden ochre", "landmannalaugar", "ochre"),
    ("bardenas_ochre", "Bardenas Reales · Honey clay", "bardenas", "ochre"),
    ("sossusvlei_ochre", "Sossusvlei · Gold sand", "sossusvlei", "ochre"),
    ("zhangye_rose", "Zhangye · Dusky rose", "zhangye", "rose"),
    ("atacama_rose", "Atacama · Pink-grey rock", "atacama", "rose"),
    ("painted_desert_rose", "Painted Desert · Rose bands", "painted_desert", "rose"),
    ("white_sands_chalk", "White Sands · Porcelain dunes", "white_sands", "chalk"),
    ("death_valley_chalk", "Death Valley · Ivory flats", "death_valley", "chalk"),
    ("dolomites_chalk", "Dolomites · Pale stone", "dolomites", "chalk"),
    ("etna_charcoal", "Etna · Charcoal slopes", "etna", "charcoal"),
    ("bromo_charcoal", "Bromo · Smoky ash", "bromo", "charcoal"),
    ("mauna_loa_charcoal", "Mauna Loa · Black lava", "mauna_loa", "charcoal"),
    ("lanzarote_charcoal", "Lanzarote · Brown-black rock", "lanzarote", "charcoal"),
    ("southern_alps_slate", "Southern Alps · Blue-grey cliffs", "southern_alps", "slate"),
    ("wrangell_slate", "Wrangell · Glacier slate", "wrangell", "slate"),
    ("high_tatras_slate", "High Tatras · Deep teal stone", "high_tatras", "slate"),
    ("kangerlussuaq_slate", "Kangerlussuaq · Steel blue", "kangerlussuaq", "slate"),
    ("munnar_moss", "Munnar · Emerald slopes", "munnar", "moss"),
    ("cameron_highlands_moss", "Cameron Highlands · Forest green", "cameron_highlands", "moss"),
    ("glencoe_moss", "Glencoe · Olive heather", "glencoe", "moss"),
    ("landmannalaugar_moss", "Landmannalaugar · Moss green", "landmannalaugar", "moss"),
    ("southern_alps_snow", "Southern Alps · Cold snow", "southern_alps", "snow"),
    ("kazbegi_snow", "Kazbegi · Dusty snow", "kazbegi", "snow"),
    ("picos_rock_mix", "Picos de Europa · Blue and tan rock", "picos", "rock_mix"),
    ("hunza_rock_mix", "Hunza · Copper and slate", "hunza", "rock_mix"),
    ("rainier_alpine_mix", "Mount Rainier · Treeline to snow", "rainier", "alpine_mix"),
    ("sarek_alpine_mix", "Sarek · Moss and snow", "sarek", "alpine_mix"),
]

# key, display name, parent site, number of bands, optional grading targets in low-to-high order
BAND_STUDIES = [
    ("picos_colour_bands", "Picos de Europa · 4 colour bands", "picos", 4, ()),
    ("hunza_colour_bands", "Hunza · 5 colour bands", "hunza", 5, ()),
    ("zhangye_colour_bands", "Zhangye · 5 colour bands", "zhangye", 5, ()),
    ("sarek_colour_bands", "Sarek · 3 colour bands", "sarek", 3, ()),
    ("landmannalaugar_colour_bands", "Landmannalaugar · 4 colour bands", "landmannalaugar", 4, ()),
    ("zhangye_violet_bands", "Zhangye · Copper and violet", "zhangye", 5,
     ("#454350", "#ad5b38", "#d0a774", "#76598e", "#c5aebc")),
    ("sarek_lime_bands", "Sarek · Lime and ice", "sarek", 3,
     ("#435c40", "#abc740", "#cddfdc")),
    ("landmannalaugar_chroma_bands", "Landmannalaugar · Sulphur and plum", "landmannalaugar", 4,
     ("#405960", "#a9b747", "#c28449", "#70557f")),
]

GOOD_SCL = {2, 4, 5, 7, 11}  # dark areas, vegetation, bare soil, unclassified, snow


def stac_search(body):
    req = urllib.request.Request(
        STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["features"]


def site_grid(lat, lon, size_km):
    """A square grid at RES in the site's UTM zone, centred on the site."""
    zone = int((lon + 180) // 6) + 1
    crs = rasterio.crs.CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
    xs, ys = warp_transform("EPSG:4326", crs, [lon], [lat])
    h = size_km * 500.0
    x0, y0 = math.floor((xs[0] - h) / RES) * RES, math.floor((ys[0] - h) / RES) * RES
    n = int(size_km * 1000 / RES)
    return crs, (x0, y0, x0 + n * RES, y0 + n * RES), n


def read_band(href, grid, scale=1.0, offset=0.0, nearest=False):
    """Read one band onto the site grid (any tile CRS); 0 / NaN where off-tile."""
    crs, bounds, n = grid
    out = np.zeros((n, n), np.uint16)
    with rasterio.open(href) as ds:
        reproject(
            rasterio.band(ds, 1),
            out,
            dst_transform=rasterio.transform.from_origin(bounds[0], bounds[3], RES, RES),
            dst_crs=crs,
            src_nodata=0,
            dst_nodata=0,
            resampling=Resampling.nearest if nearest else Resampling.average,
        )
    if nearest:
        return out.astype(np.uint8)
    valid = out > 0
    f = out.astype(np.float32) * scale + offset
    f[~valid] = np.nan
    return f


def _in_ring(x, y, ring):
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def footprint_covers(items, lat, lon, size_km):
    """Whether the union of the items' footprints holds the site's corners and edges."""
    dlat = size_km / 2 / 111.0
    dlon = dlat / max(math.cos(math.radians(lat)), 0.1)
    pts = [(lon + fx * dlon, lat + fy * dlat) for fx in (-1, 0, 1) for fy in (-1, 0, 1)]
    rings = []
    for it in items:
        g = it["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        rings += [[tuple(c) for c in poly[0]] for poly in polys]
    return all(any(_in_ring(x, y, r) for r in rings) for x, y in pts)


def candidates(lat, lon, months, size_km):
    # Every tile overlapping the site, so one that covers all of it turns up.
    dlat = size_km / 2 / 111.0
    dlon = dlat / max(math.cos(math.radians(lat)), 0.1)
    box = [lon - dlon, lat - dlat, lon + dlon, lat + dlat]
    found = []
    for year in range(2019, 2027):
        for m in months:
            start = f"{year}-{m:02d}-01"
            end = f"{year + (m == 12)}-{(m % 12) + 1:02d}-01"
            found += stac_search(
                {
                    "collections": ["sentinel-2-c1-l2a"],
                    "bbox": box,
                    "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z",
                    "query": {"eo:cloud_cover": {"lt": 8}},
                    "limit": 20,
                }
            )
    found.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100))
    return found


def fetch_dem(crs, bounds, n):
    lo, la = warp_transform(crs, "EPSG:4326", [bounds[0], bounds[2]], [bounds[1], bounds[3]])
    bbox = [min(lo), min(la), max(lo), max(la)]
    items = stac_search({"collections": ["cop-dem-glo-30"], "bbox": bbox, "limit": 10})
    dem = np.full((n, n), np.nan, np.float32)
    dst_transform = rasterio.transform.from_origin(bounds[0], bounds[3], RES, RES)
    for it in items:
        with rasterio.open(it["assets"]["data"]["href"]) as ds:
            part = np.full((n, n), np.nan, np.float32)
            reproject(
                rasterio.band(ds, 1),
                part,
                dst_transform=dst_transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            dem = np.where(np.isnan(dem), part, dem)
    return dem


def fetch(site):
    key, _name, _cat, lat, lon, months, size_km = site
    path = CACHE / f"{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files} | {"meta": json.loads(str(z["meta"]))}
    CACHE.mkdir(parents=True, exist_ok=True)
    grid = site_grid(lat, lon, size_km)
    # Group tiles by acquisition (same day and orbit) and mosaic each group.
    groups = {}
    for item in candidates(lat, lon, months, size_km):
        p = item["properties"]
        k = (p["datetime"][:10], p.get("sat:relative_orbit"))
        groups.setdefault(k, []).append(item)
    covering = [g for g in groups.values() if footprint_covers(g, lat, lon, size_km)]
    print(f"  {len(covering)} of {len(groups)} acquisitions cover the site", flush=True)
    ranked = sorted(covering, key=lambda g: min(i["properties"].get("eo:cloud_cover", 100) for i in g))
    for group in ranked[:12]:
        scl = np.zeros((grid[2], grid[2]), np.uint8)
        for item in group:
            part = read_band(item["assets"]["scl"]["href"], grid, nearest=True)
            scl = np.where(scl == 0, part, scl)
        nodata = (scl == 0).mean()
        good = np.isin(scl, list(GOOD_SCL))
        ids = ",".join(i["id"] for i in group)
        print(f"  {ids}: {nodata:.0%} off-tile, {good.mean():.0%} usable", flush=True)
        if nodata > 0.02 or good.mean() < 0.85:
            continue
        bands = []
        for b in ("red", "green", "blue"):
            band = np.full((grid[2], grid[2]), np.nan, np.float32)
            for item in group:
                a = item["assets"][b]
                rb = a["raster:bands"][0]
                part = read_band(a["href"], grid, rb.get("scale", 1e-4), rb.get("offset", 0.0))
                band = np.where(np.isnan(band), part, band)
            bands.append(band)
        rgb = np.stack(bands, -1)
        dem = fetch_dem(*grid)
        p = group[0]["properties"]
        meta = {
            "scene": ids,
            "date": p["datetime"][:10],
            "sun_azimuth": p.get("view:sun_azimuth"),
            "sun_elevation": p.get("view:sun_elevation"),
            "cloud_cover": p.get("eo:cloud_cover"),
        }
        np.savez_compressed(path, rgb=rgb, scl=scl, dem=dem, meta=json.dumps(meta))
        return {"rgb": rgb, "scl": scl, "dem": dem, "meta": meta}
    raise RuntimeError(f"no usable scene for {key}")


def srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def to_hex(c):
    r, g, b = (int(round(float(v) * 255)) for v in np.clip(c, 0, 1))
    return f"#{r:02x}{g:02x}{b:02x}"


def fill_1d(vals):
    """Fill NaN rows by linear interpolation (edges held)."""
    idx = np.arange(len(vals))
    ok = ~np.isnan(vals[:, 0])
    out = vals.copy()
    for c in range(vals.shape[1]):
        out[:, c] = np.interp(idx, idx[ok], vals[ok, c])
    return out


def smooth_1d(vals, sigma=0.8):
    k = np.exp(-0.5 * (np.arange(-3, 4) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(vals, ((3, 3), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(vals.shape[1])], -1)


def focus_pixels(colors, classes, surface):
    """Select a surface by appearance or scene class, within one real crop."""
    red, green, blue = colors.T
    light = colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    span = colors.max(axis=1) - colors.min(axis=1)
    bare = classes != 4
    match surface:
        case "copper":
            return bare & (red - green > 0.065) & (red - blue > 0.09)
        case "ochre":
            return bare & (green - blue > 0.06) & (red - green < 0.095)
        case "rose":
            return bare & (red - green > 0.045) & (blue > green - 0.04)
        case "chalk":
            return bare & (span < 0.12) & (light >= np.quantile(light, 0.72))
        case "charcoal":
            return bare & (span < 0.09) & (light <= np.quantile(light, 0.36))
        case "slate":
            return bare & (blue - red > 0.012) & (light < 0.65)
        case "moss":
            return (classes == 4) & (green - blue > 0.065)
        case "snow":
            return classes == 11
        case "rock_mix":
            warm = (red - green > 0.045) & (red - blue > 0.075)
            cool = (blue - red > 0.008) & (light < 0.65)
            return bare & (warm | cool)
        case "alpine_mix":
            return (classes == 11) | ((classes == 4) & (green - blue > 0.06))
        case _:
            raise ValueError(f"unknown surface: {surface}")


def grade_surface(colors):
    """Modest contrast and chroma lift in sRGB for the focused candidates."""
    light = colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    pivot = np.median(light)
    graded = np.clip(
        pivot + (light - pivot)[:, None] * 1.18 + (colors - light[:, None]) * 1.2,
        0.0, 1.0,
    )
    return np.where(graded <= 0.04045, graded / 12.92, ((graded + 0.055) / 1.055) ** 2.4)


def extract(data, surface=None, bands=None, anchors=()):
    rgb, scl, dem, meta = data["rgb"], data["scl"], data["dem"], data["meta"]
    gy, gx = np.gradient(dem, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # Illumination: cos of the angle between the sun and the ground normal.
    zen = math.radians(90.0 - meta["sun_elevation"])
    az = math.radians(meta["sun_azimuth"])
    aspect = np.arctan2(-gx, gy)  # downslope direction, clockwise from north (rows run south)
    s = np.radians(slope)
    cos_i = math.cos(zen) * np.cos(s) + math.sin(zen) * np.sin(s) * np.cos(az - aspect)

    valid = np.isin(scl, list(GOOD_SCL)) & ~np.isnan(dem) & ~np.isnan(rgb).any(-1) & (cos_i > 0.25)
    rgb = rgb.copy()
    # C-correction per band: fit rho = a + b cos_i, then rho * (cos z + c) / (cos i + c).
    ci = cos_i[valid]
    for c in range(3):
        y = rgb[..., c][valid]
        b, a = np.polyfit(ci, y, 1)
        cc = a / b if b > 1e-6 else 10.0
        cc = max(cc, 0.2)
        rgb[..., c] = rgb[..., c] * (math.cos(zen) + cc) / (cos_i + cc)

    if surface is not None:
        colors = srgb(rgb[valid])
        selected = focus_pixels(colors, scl[valid], surface)
        if selected.sum() < 1024:
            raise ValueError(f"too few {surface} pixels ({selected.sum()})")
        valid[valid] = selected
        rgb[valid] = grade_surface(colors[selected])

    e_lo, e_hi = np.nanpercentile(dem[valid], [1, 99])
    e = np.clip((dem - e_lo) / max(e_hi - e_lo, 1.0), 0, 1)
    px, pe, ps = rgb[valid], e[valid], slope[valid]

    if bands is not None:
        result = build_bands(px, pe, ps, bands, anchors)
        rows, cols, slope_max, table = result["table"]
        return {
            "elevation_m": [round(float(e_lo)), round(float(e_hi))],
            **{key: [to_hex(srgb(v)) for v in result[key]]
               for key in ("ramp", "brightness", "ramp_sampled", "brightness_sampled")},
            "table": {
                "rows": rows, "cols": cols, "slope_max_deg": slope_max,
                "colours": [[to_hex(srgb(v)) for v in row] for row in table],
            },
            "band_centres": [to_hex(srgb(v)) for v in result["centers"]],
            "_preview": srgb(rgb),
            "_usable": float(valid.mean()),
        }

    def median_bins(t, n, min_count=30):
        b = np.minimum((t * n).astype(int), n - 1)
        out = np.full((n, 3), np.nan)
        for k in range(n):
            sel = px[b == k]
            if len(sel) >= min_count:
                out[k] = np.median(sel, 0)
        return out

    ramp = smooth_1d(fill_1d(median_bins(pe, 32)))

    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    order = np.argsort(lum)
    chunks = np.array_split(px[order], 32)
    bright = smooth_1d(np.stack([np.median(c, 0) for c in chunks]), 0.6)

    # Sampled strips: one real pixel per slot, not a median, so a strip keeps
    # the speckle and odd colours of real ground.
    # Elevation slots are equal elevation steps (so position still means
    # height); brightness slots are quantiles. A fixed seed keeps rebuilds
    # identical.
    rng = np.random.default_rng(20261129)
    n_s = 256
    # Leave out the extremes (shadow remnants, glints) so no slot is black.
    l_lo, l_hi = np.percentile(lum, [1.0, 99.5])
    keep = np.flatnonzero((lum >= l_lo) & (lum <= l_hi))
    by_e = keep[np.argsort(pe[keep], kind="stable")]
    pe_sorted = pe[by_e]
    ramp_s = []
    for k in range(n_s):
        a, b = np.searchsorted(pe_sorted, [k / n_s, (k + 1) / n_s])
        if b - a < 1:  # an empty step: the pixels nearest it in elevation
            j = np.searchsorted(pe_sorted, (k + 0.5) / n_s)
            a, b = max(j - 15, 0), min(j + 15, len(pe_sorted))
        ramp_s.append(px[by_e[rng.integers(a, b)]])
    order_kept = order[(lum[order] >= l_lo) & (lum[order] <= l_hi)]
    bright_s = [c[rng.integers(len(c))] for c in np.array_split(px[order_kept], n_s)]

    rows, cols, smax = 16, 8, 64.0
    br = np.minimum((pe * rows).astype(int), rows - 1)
    bc = np.minimum((ps / smax * cols).astype(int), cols - 1)
    table = np.full((rows, cols, 3), np.nan)
    for r in range(rows):
        for c in range(cols):
            sel = px[(br == r) & (bc == c)]
            if len(sel) >= 20:
                table[r, c] = np.median(sel, 0)
    # Fill empty cells along slope within a row, then along elevation.
    for r in range(rows):
        if (~np.isnan(table[r, :, 0])).any():
            table[r] = fill_1d(table[r])
    for c in range(cols):
        table[:, c] = fill_1d(table[:, c])

    return {
        "elevation_m": [round(float(e_lo)), round(float(e_hi))],
        "ramp": [to_hex(srgb(v)) for v in ramp],
        "brightness": [to_hex(srgb(v)) for v in bright],
        "ramp_sampled": [to_hex(srgb(v)) for v in ramp_s],
        "brightness_sampled": [to_hex(srgb(v)) for v in bright_s],
        "table": {
            "rows": rows,
            "cols": cols,
            "slope_max_deg": smax,
            "colours": [[to_hex(srgb(v)) for v in row] for row in table],
        },
        "_preview": srgb(rgb),
        "_usable": float(valid.mean()),
    }


def contact_sheet(entries):
    from PIL import Image, ImageDraw

    w, th = 1100, 210
    sheet = Image.new("RGB", (w, th * len(entries)), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    hexrgb = lambda h: tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))
    for i, (entry, img) in enumerate(entries):
        y = i * th
        im = Image.fromarray((np.nan_to_num(np.clip(img, 0, 1)) * 255).astype(np.uint8)).resize((200, 200))
        sheet.paste(im, (5, y + 5))
        d.text((215, y + 8), f"{entry['name']}  [{entry['category']}]  {entry['date']}  "
               f"{entry['elevation_m'][0]}-{entry['elevation_m'][1]} m", fill=(230, 230, 230))
        for label, key, yy in (
            ("elevation", "ramp", 26),
            ("  sampled", "ramp_sampled", 50),
            ("brightness", "brightness", 78),
            ("  sampled", "brightness_sampled", 102),
        ):
            d.text((215, y + yy), label, fill=(160, 160, 160))
            strip = entry[key]
            wk = 512 / len(strip)
            for k, h in enumerate(strip):
                x0 = 300 + k * wk
                d.rectangle([x0, y + yy - 4, x0 + wk, y + yy + 18], fill=hexrgb(h))
        t = entry["table"]
        d.text((215, y + 130), "elev x slope", fill=(160, 160, 160))
        for r, row in enumerate(t["colours"]):
            for c, h in enumerate(row):
                x0 = 300 + c * 22
                y0 = y + 200 - (r + 1) * 5
                d.rectangle([x0, y0, x0 + 21, y0 + 4], fill=hexrgb(h))
    PREVIEW.parent.mkdir(exist_ok=True)
    sheet.save(PREVIEW)


def main():
    only = set(sys.argv[1:])
    lib = json.loads(LIBRARY.read_text()) if LIBRARY.exists() else {"maps": []}
    existing = {m["key"]: m for m in lib["maps"]}
    entries = []
    sources = {site[0]: site for site in SITES}
    recipes = [(site[0], site[1], site[2], site, {}) for site in SITES]
    recipes.extend(
        (key, name, "Surface Studies", sources[parent], {"surface": surface})
        for key, name, parent, surface in SURFACE_STUDIES
    )
    recipes.extend(
        (key, name, "Graded Bands" if anchors else "Colour Bands", sources[parent],
         {"bands": count, "anchors": anchors})
        for key, name, parent, count, anchors in BAND_STUDIES
    )
    for key, name, cat, site, options in recipes:
        if only and key not in only:
            continue
        parent, _, _, lat, lon, _, size_km = site
        print(key, flush=True)
        try:
            data = fetch(site)
            ex = extract(data, **options)
        except Exception as e:  # keep going; report at the end
            print(f"  FAILED: {e}", flush=True)
            continue
        coverage = "selected" if "surface" in options else "usable"
        print(f"  {coverage} {ex['_usable']:.1%}, {ex['elevation_m']}", flush=True)
        entry = {
            "key": key,
            "name": name,
            "category": cat,
            "lat": lat,
            "lon": lon,
            "size_km": size_km,
            "scene": data["meta"]["scene"],
            "date": data["meta"]["date"],
        } | {k: v for k, v in ex.items() if not k.startswith("_")}
        if options:
            entry["source_site"] = parent
        if "surface" in options:
            entry["surface_focus"] = options["surface"]
        if options.get("anchors"):
            entry["grade_targets"] = options["anchors"]
        existing[key] = entry
        entries.append((entry, ex["_preview"]))
    order = {recipe[0]: i for i, recipe in enumerate(recipes)}
    lib = {
        "version": 1,
        "attribution": (
            "Contains modified Copernicus Sentinel data (Sentinel-2 L2A, via Earth Search on AWS "
            "Open Data) and Copernicus DEM GLO-30 (© DLR e.V. 2010-2014 and © Airbus Defence and "
            "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA)."
        ),
        "maps": sorted(existing.values(), key=lambda m: order.get(m["key"], len(order))),
    }
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    LIBRARY.write_text(json.dumps(lib, indent=1) + "\n")
    if entries:
        contact_sheet(entries)
    print(f"wrote {LIBRARY} ({len(lib['maps'])} maps)")


if __name__ == "__main__":
    main()
