# nightlights-hd

Reproducible pipeline for generating **photorealistic, high-resolution (`z0–z12`, ~30 m) global nighttime lights (`60°S–75°N`)** as a single **PMTiles v3** WebP archive suitable for MapLibre, Mapbox, QGIS, and public distribution on [Source Cooperative](https://source.coop/).

![nightlights-hd hero comparison: 500 m Black Marble to ~30 m photorealistic nighttime lights vs. NASA ISS-73](docs/figures/01-hero-las-vegas-vs-iss.png)

## Methodology

Standard global nighttime lights from NASA/NOAA **VIIRS Day/Night Band** (`VNP46A4` Black Marble) have a native resolution of ~500 m (`~z8`), which blurs across coastlines, bays, airports, and parks at flight altitude. Simple land-cover polygon masking looks like painted rectangles rather than real light sources.

`nightlights-hd` defaults to **physically-based discrete point-emitter synthesis (`--mode emitters`)**, calibrated directly against real airplane night photography (10,000–38,000 ft) and NASA ISS astronaut imagery:

1. **Discrete linear-HDR light emitters (from Overture Maps on public AWS S3):**
   - **Streetlamps & intersections:** jittered discrete lamps spaced along surface road segments (`motorway` through `residential`, filtering out `is_tunnel` and `is_under_construction` segments so underwater/underground tunnels never glow across bays or runways) with correlated corridor lighting, camera-balanced unit-luminance lamp families (2300K HPS, 2900K warm gold, 3900K neutral LED, 5200K cool LED) selected by local urban density and road hierarchy, and order-invariant top-2 weighted intersection clusters.
   - **Commercial POIs (`places`):** exact category matching with 25 m colocated-tenant deduplication so dense multi-tenant skyscrapers don't blow out into white blobs.
   - **Buildings (`buildings`):** commercial/transit towers (`>18 m`) and tall residential high-rises (`>32 m`) emit saturating upward facade glow while 5–6 story residential roofs (such as Haussmann Paris), airport runways, parks, and golf courses stay dark from nadir.
   - **Ports, rail yards & industrial hubs (`base/land_use`):** world-anchored Mercator floodlight mast grids (seam-free across tile boundaries) with VIIRS-adaptive high-mast density so 24/7 container terminals and refineries shine cool-white while quiet suburban warehouses stay restrained.
   - **Airports, piers & parking (`base/infrastructure`):** world-anchored floodlights on airport aprons/gates, piers/quays, storage tanks, and VIIRS-gated surface parking lots—lighting terminals and container docks while keeping unlit runways and rural trailhead parking pitch dark.
2. **Bounded local radiance conservation (`VNP46A4` linear `nW/cm²/sr`):** Every emitter's linear flux is conserved against real `float32` NASA Black Marble `VNP46A4` Collection 2.0 annual radiance via 2 damped VIIRS-scale iterations (`σ ≈ 220 m`, density-adaptive gain limits, support-weighted amplification, and hard dark-terrain gating guaranteeing `0.00%` dark-terrain leak). Isolated high-prominence unmapped VIIRS peaks (such as Permian/Bakken gas flares or offshore platforms) render as crisp 1900K pinpoint emitters.
3. **Tight flight-altitude optical PSF, native `VNP46A4` low-zoom pyramid & single-pass WebP:** Linear HDR RGB is convolved with a sharp pointillist PSF (`91%` core, `7.5%` halation, `1.5%` bright-hub skyglow), mapped through an urban-density-adaptive logarithmic curve with exact straight-alpha compositing, and reduced across `z12 → z9` in flux-conserving linear light (`γ = 2.2`). For continental and global scale (`z0–z6`), native ~460 m `VNP46A4` granules are stitched seamlessly across `10°` boundaries and aggregated with exact `cos²(lat)` spherical-area weights (preserving metro-to-town hierarchy with zero recursive blowout), then smoothly blended in perceptual display space across `z9 → z7`. All overviews stage as lossless PNG and encode to WebP once on PMTiles export.
4. **Regional Overture chunking & concurrent S3 prefetch (`--overture-chunk-deg`, `--prefetch-chunks`):** Pending lit tile blocks are batched into geographic chunks (default `2°×2°`), skipping dark ocean/wilderness chunks on the native VIIRS grid before touching S3, prefetching multiple chunks concurrently over thread-local memory-capped DuckDB connections (`--prefetch-chunks 2`), and writing `xmin/ymin/xmax/ymax` columns for fast local DuckDB predicate pushdown across parallel worker processes (`--cleanup-chunk-cache` keeps disk usage bounded on CONUS/global builds).

An alternative `--mode dasymetric` (pure `VNP46A4` × ESA WorldCover 10 m, **CC-BY-4.0**) is also included for workflows that require avoiding ODbL road/building features.

## Global Validation

Verified against **11 projective-homography-georeferenced NASA ISS astronaut photographs** (`6` calibration + `5` unseen holdout cities across North America, Europe, East Asia, South America, and the Nile Delta), **6 independently human-GCP-georeferenced Cities at Night (`CC-BY-4.0`) ISS scenes** (Las Vegas, Madrid, Prague, Fargo, SF Bay, Paris), and 30,000 ft airplane window photography (`0.00%` dark-terrain leak on Evanston WY and zero block seams across padded `z12` WebP PMTiles):

![Global validation across homography-locked and human-GCP-georeferenced ISS photography](docs/figures/02-global-iss-validation.png)

*Astronaut reference imagery courtesy of the [Earth Science and Remote Sensing Unit, NASA Johnson Space Center](https://eol.jsc.nasa.gov/) (`ISS030`, `ISS034`, `ISS040`, `ISS063`, `ISS064`, `ISS065`, `ISS066`, `ISS067`, `ISS068`, `ISS069`, `ISS070`, `ISS072`, `ISS073`, Public Domain), with human ground-control points from [Cities at Night](https://zenodo.org/records/7686421) (`CC-BY-4.0`).*

### Known limitations

- **Synthetic lamp color temperature:** NASA Black Marble (`VNP46A4`) is a single panchromatic band (`500–900 nm`) with no RGB channels. Lamp hues (warm sodium vs. neutral/cool LED) are synthesized from road/building classes and a spatial LED-conversion field rather than measured spectrally—so cities with strongly distinctive lighting chemistry (e.g., cool-white fluorescent villages in Egypt's Nile Delta or sodium-orange highways in Belgium) will match real spatial geometry and radiance falloff closely, but not exact regional color temperature.
- **Unmapped or untagged infrastructure:** Regions where Overture/Open Buildings footprints lack commercial subtypes or POI tags rely on a heavy-tailed pinpoint sparkle for dense villages and local-prominence VIIRS peak detection for isolated unmapped sources (such as gas flares or remote mines).

## Quick Start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

### 1. Run tests

```bash
uv run --extra dev pytest
```

### 2. Zero-auth local Proof-of-Concept (San Francisco Bay Area, `z0–z12`)

Uses public NASA GIBS NOAA-21 + public Overture Maps S3 GeoParquet (no login required):

```bash
uv run nightlights-hd build \
  --bbox=-122.54,37.50,-122.06,37.90 \
  --mode emitters \
  --min-zoom 0 --max-zoom 12 \
  --viirs-source gibs \
  --workers 4 \
  -o dist/sf-bay-emitters-z12.pmtiles
```

### 3. Production annual build using NASA Black Marble `VNP46A4`

Set a free NASA Earthdata bearer token from <https://urs.earthdata.nasa.gov/>:

```bash
export EARTHDATA_TOKEN="your-earthdata-bearer-token"

uv run nightlights-hd build \
  --global \
  --mode emitters \
  --min-zoom 0 --max-zoom 12 \
  --viirs-source vnp46a4 \
  --year 2025 \
  --overture-chunk-deg 4.0 \
  --prefetch-chunks 2 \
  --cleanup-chunk-cache \
  --workers 8 \
  --resume \
  -o dist/nightlights-hd-2025-z12.pmtiles
```

After an interruption, repeat the command with `--resume` and the same rendering settings. A mismatched or unversioned stage with existing data is rejected. Omitting `--resume` resets the stage. Before generating overviews and exporting, the build checks free space for SQLite growth and for both the temporary and final PMTiles data.

### 4. Interactive demo & local viewer

Launch the built-in MapLibre GL JS viewer (OpenFreeMap Dark, zero API key) to inspect any local `.pmtiles` archive across `z0–z12`, toggle live against **NASA GIBS NOAA-21 (latest daily BRDF-corrected Black Marble)** and **NASA GIBS 2016**, and **compare directly against 22 georeferenced NASA ISS astronaut photos across all 6 inhabited continents** (Las Vegas, SF Bay, Los Angeles, Denver, Chicago, New York, São Paulo, Buenos Aires, London, Paris, Madrid, Berlin, Rome, Istanbul, Cairo, Johannesburg, Mumbai, Singapore, Hong Kong, Seoul, Tokyo, and Melbourne, bundled in [`demo/iss/`](demo/iss/) courtesy of the [Earth Science and Remote Sensing Unit, NASA Johnson Space Center](https://eol.jsc.nasa.gov/)):

```bash
uv run nightlights-hd serve dist/nightlights-hd-2025-z12.pmtiles --port 8787
# Open http://127.0.0.1:8787/ (hold Space or "Hold to Blink ISS Photo" to verify alignment live!)
```

For static hosting (GitHub Pages, Source Cooperative, or Cloudflare R2) with no tile server, open [`demo/index.html`](demo/index.html) and pass your hosted archive URL:

```text
demo/index.html?url=https://data.source.coop/<account>/<repo>/nightlights-hd-2025-z12.pmtiles
```

### 5. Inspect or render a QA crop

```bash
uv run nightlights-hd inspect dist/sf-bay-emitters-z12.pmtiles
uv run nightlights-hd render-preview dist/sf-bay-emitters-z12.pmtiles \
  --bbox=-122.54,37.50,-122.06,37.90 --zoom 12 -o preview.png
```

## Publishing to Source Cooperative

Upload the finished single-file `.pmtiles` archive directly to your Source Cooperative repository:

```bash
aws s3 cp dist/nightlights-hd-2025-z12.pmtiles \
  s3://us-west-2.opendata.source.coop/<account>/<repo>/nightlights-hd-2025-z12.pmtiles \
  --content-type application/vnd.pmtiles
```

## Data Sources & Licensing

| Mode | Inputs | Output License |
| --- | --- | --- |
| `--mode emitters` (default) | NASA Black Marble `VNP46A4` (Public Domain) + Overture Maps (`buildings`, `places`, `transportation`, `land_use`, `infrastructure`) | **ODbL-1.0** (contains OSM-derived Overture features) |
| `--mode dasymetric` | NASA Black Marble `VNP46A4` (Public Domain) + ESA WorldCover 2021 10 m (`CC-BY-4.0`) | **CC-BY-4.0** |

Code in this repository is licensed under the **MIT License**.
