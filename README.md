# nightlights-hd

Reproducible pipeline for generating **photorealistic, high-resolution (`z0–z12`, ~30 m) global nighttime lights** as a single **PMTiles v3** WebP archive suitable for MapLibre, Mapbox, QGIS, and public distribution on [Source Cooperative](https://source.coop/).

![nightlights-hd hero comparison: 500 m Black Marble to ~30 m photorealistic nighttime lights vs. NASA ISS-73](docs/figures/01-hero-las-vegas-vs-iss.png)

## Methodology

Standard global nighttime lights from NASA/NOAA **VIIRS Day/Night Band** (`VNP46A4` Black Marble) have a native resolution of ~500 m (`~z8`), which blurs across coastlines, bays, airports, and parks at flight altitude. Simple land-cover polygon masking looks like painted rectangles rather than real light sources.

`nightlights-hd` defaults to **physically-based discrete point-emitter synthesis (`--mode emitters`)**, calibrated directly against real airplane night photography (10,000–38,000 ft) and NASA ISS astronaut imagery:

1. **Discrete linear-HDR light emitters (from Overture Maps on public AWS S3):**
   - **Streetlamps & intersections:** jittered discrete lamps spaced along road segments (`motorway` through `residential`) with natural tree-canopy dropout, spatially coherent modern LED (3500K–5200K) vs. HPS sodium (2200K–2800K) neighborhoods, and brighter intersection clusters where segments meet.
   - **Commercial POIs (`places`):** storefronts, gas stations, restaurants, plazas, hotels, and transit hubs emitting crisp warm/cool-white LED sparkles.
   - **Buildings (`buildings`):** tall towers and airport terminals blaze bright white (while airport runways, parks, and golf courses stay pitch-black); residential roofs stay dark with sparse porch/yard pinpoints.
   - **Ports & rail yards (`base/land_use`):** jittered floodlight mast grids inside ports/rail yards, with sparser perimeter yard lights on generic industrial warehouses.
2. **VIIRS radiance gating & unmapped flare detection (~500 m):** Every emitter's linear flux is gated by real `float32` NASA Black Marble `VNP46A4` Collection 2.0 annual radiance (`log_knee=5.0, saturation_cap=400.0`, or zero-auth GIBS NOAA-21 for quick testing). Isolated high-prominence unmapped VIIRS peaks (such as Permian/Bakken gas flares or offshore platforms) are rendered as crisp 2000K pinpoint emitters without leaking city skyglow onto adjacent mountains or farmland.
3. **Flight-altitude optical PSF & black-floor tone curve:** Linear HDR RGB is convolved with a tight scale-invariant PSF (`14 m` core, `38 m` halation, plus `115 m` atmospheric bloom gated strictly to intense bright hubs) and finished with per-channel Reinhard highlight rolloff and a clean black-floor alpha toe.
4. **Regional Overture chunking (`--overture-chunk-deg`):** Pending lit tile blocks are batched into geographic chunks (default `2°×2°`), skipping dark ocean/wilderness chunks before touching S3 and writing `xmin/ymin/xmax/ymax` columns for fast local DuckDB predicate pushdown across parallel worker processes.

An alternative `--mode dasymetric` (pure `VNP46A4` × ESA WorldCover 10 m, **CC-BY-4.0**) is also included for workflows that require avoiding ODbL road/building features.

## Calibration & Stress Testing

### Iterative calibration against real imagery

Each rendering change was benchmarked directly against real NASA ISS-73 astronaut photography and 10,000–38,000 ft airplane window photos—removing VIIRS spillover onto mountain walls, tightening the PSF to keep residential yards and golf courses dark, introducing realistic LED vs. sodium neighborhood variation, and switching from 8-bit clipped GIBS tiles to `float32` annual `VNP46A4` radiance (`64 → 350+ nW/cm²/sr`):

![Iterative calibration progression across four passes](docs/figures/02-calibration-progression.png)

### Global stress tests

Verified across desert basins, oilfields, steep snow-covered Alpine valleys, and dense non-US agricultural deltas (zero block seams across padded `z12` WebP PMTiles):

![Global stress tests across Las Vegas, Permian Basin, Innsbruck, and the Nile Delta](docs/figures/03-global-stress-tests.png)

*Astronaut reference imagery courtesy of Earth Science and Remote Sensing Unit, NASA Johnson Space Center (`ISS073`, Public Domain).*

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
  --workers 8 \
  --resume \
  -o dist/nightlights-hd-2025-z12.pmtiles
```

### 4. Inspect or render a QA crop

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
| `--mode emitters` (default) | NASA Black Marble `VNP46A4` (Public Domain) + Overture Maps (`buildings`, `places`, `transportation`, `land_use`) | **ODbL-1.0** (contains OSM-derived Overture features) |
| `--mode dasymetric` | NASA Black Marble `VNP46A4` (Public Domain) + ESA WorldCover 2021 10 m (`CC-BY-4.0`) | **CC-BY-4.0** |

Code in this repository is licensed under the **MIT License**.
