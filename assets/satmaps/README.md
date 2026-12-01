# SatMaps

`library.json` holds OpenTerrain's SatMaps: ground colours of real places,
sampled from satellite imagery, for the `colour.satmap` node. It is built
by [`tools/satmap/build_satmaps.py`](../../tools/satmap/build_satmaps.py)
and embedded in `terrain-nodes` at compile time.

Each map summarises a 12 × 12 km site five ways:

| Field | What it is |
|---|---|
| `ramp` | 32 colours by elevation, from the site's 1st to 99th elevation percentile (`elevation_m`) |
| `brightness` | 32 colours by brightness, darkest to lightest ground (quantiles) |
| `table` | 16 × 8 colours by elevation (rows, low to high) and slope (columns, 0 to `slope_max_deg`) |
| `ramp_sampled` | 256 real pixels by elevation, one picked at random from each equal elevation step |
| `brightness_sampled` | 256 real pixels by brightness, one from each quantile |

The smooth summaries (`ramp`, `brightness`, `table`) take the median colour
per bin. The sampled strips keep single, unaveraged pixels, so they carry
the speckle and odd colours of real ground.
The darkest 1% and lightest 0.5% of pixels are left out of the samples.
A fixed seed keeps rebuilds identical.

Colours are hex sRGB. They are Sentinel-2 L2A surface reflectance (an albedo)
encoded as sRGB, with these steps applied:
- clouds, shadows, water and no-data removed using the scene classification;
- terrain shading removed with a C-correction against the DEM;
- the median taken per bin (smooth summaries) or single pixels kept
  (sampled strips).

## Sources and licences

- **Imagery:** Copernicus Sentinel-2 Level-2A, used under the
  [Copernicus data licence](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice),
  read from [Earth Search](https://element84.com/earth-search/) on AWS Open
  Data. The licence is free and open, with attribution.
- **Elevation:** Copernicus DEM GLO-30 (© DLR e.V. 2010-2014 and © Airbus
  Defence and Space GmbH 2014-2018, provided under COPERNICUS by the
  European Union and ESA), from AWS Open Data.

Contains modified Copernicus Sentinel data and Copernicus DEM data. The
scene ids and dates for each map are in `library.json`.

## Surface studies

The **Surface Studies** category has candidate palettes drawn from selected
pixels within existing SatMap crops. Each study uses a colour or scene-class
filter to bring forward a particular look, such as copper rock, blue-grey
stone, or snow and vegetation. The selected colours get a small contrast and
chroma lift before ramp extraction. Elevation and slope still come from the
source DEM, and each study records its parent site and filter in the library.

## Colour bands

The **Colour Bands** experiments group a single crop's pixels into three to
five perceptual colour clusters and give each cluster an equal-width band.
Elevation orders the bands by their median source height, then orders pixels
within each band by height. Brightness does the same using luminance. These
widths represent the chosen colours rather than equal intervals in metres.
The elevation-and-slope lookup still uses measured source slopes within each
group, using the nearest available slopes where coverage is sparse.

**Graded Bands** move each group toward an authored colour in OKLab and retain
part of its original pixel variation. Each graded entry stores the target
colours alongside the source scene and group centres.

## Rebuilding

The command is

```bash
uv run --with rasterio --with numpy --with pillow tools/satmap/build_satmaps.py [site ...]
```

It works as follows:
- Raw crops are cached in `data/satmap-cache/`, which is gitignored.
- Named sites are rebuilt and the others are kept.
- A contact sheet is written to `output/satmaps_preview.png`.
- Sites are added in `SITES`, focused palettes in `SURFACE_STUDIES`, and
  grouped palettes in `BAND_STUDIES`. Rebuild any one by its key.
