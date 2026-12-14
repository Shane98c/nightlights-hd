# nightlights-hd

Pipeline for building global (`60°S–75°N`, `z0–z12`, ~30 m) nighttime light tiles from NASA Black Marble (`VNP46A4`) and Overture Maps into a single WebP **PMTiles v3** archive.

**[Explore the live global demo](https://nightlights-hd.shane98c.workers.dev)** (compare `z0–z12` tiles against daily NASA NOAA-21, GIBS 2016, and 22 georeferenced NASA ISS photographs; hold `Space` to blink between layers).

![Las Vegas: 500 m NASA Black Marble vs. nightlights-hd v2 (~30 m) vs. NASA ISS-73](docs/figures/01-hero-las-vegas-vs-iss.png)

## Why

NASA Black Marble (`VNP46A4`) is ~500 m per pixel (`~z8`). Zoomed in to flight altitude or city scale, coastlines, bays, runways, and parks blur into bright halos. Masking VIIRS with land-cover polygons sharpens edges but produces flat painted blocks.

`nightlights-hd` synthesizes discrete point light sources from Overture Maps features and constrains their total linear flux against native `float32` `VNP46A4` radiance (`nW/cm²/sr`). The current global `z0–z12` build (`v2`) is **3.38 GiB** across **740,853** WebP tiles.

## How it works

The default `--mode emitters` pipeline runs in four stages:

1. **Discrete emitters from Overture Maps (`buildings`, `places`, `transportation`, `base/land_use`, `base/infrastructure`, `base/land`):**
   - **Roads:** streetlamps placed along surface roads (`motorway` through `residential`, excluding tunnels and under-construction segments), with correlated corridor lighting and clustered intersections.
   - **Buildings and POIs:** facade glow on tall commercial/transit structures and deduplicated commercial POIs, leaving low residential roofs, runways, and parks dark from above.
   - **Ports, airports, and rail yards:** floodlight masts split into a ground pool (`σ = 42 m`) and lamp core on world-anchored grids, with exact Overture `base/land` coastline carving so harbor shipping channels stay dark water and inland industrial polygons don't turn into bright carpets.
2. **Local VIIRS radiance conservation:** linear HDR emitter flux is conserved against native `VNP46A4` radiance through damped local iterations, with hard dark-terrain gating and latitude-aware auroral noise floors (`>52°N` and `<-48°S`).
3. **Optical PSF and tone mapping:** HDR RGB is convolved with a sharp flight-altitude PSF, tone-mapped with highlight desaturation, and composited as straight-alpha RGBA.
4. **Native `VNP46A4` low zooms (`z0–z9`):** `z12 → z10` overviews downsample in linear light (`γ = 2.2`). `z0–z6` are aggregated directly from stitched native `VNP46A4` granules using spherical area weights (`cos²(lat)`) and blended with the emitter pyramid across `z9 → z7`, avoiding recursive brightness blow-out at continental scale.

An alternative `--mode dasymetric` mode uses `VNP46A4` + ESA WorldCover 10 m (`CC-BY-4.0`) if you need to avoid ODbL inputs.

## Validation

![Global validation: nightlights-hd v2 PMTiles vs. NASA ISS photography](docs/figures/02-global-iss-validation.png)

Checked against 22 georeferenced NASA ISS photographs across 6 continents bundled in [`demo/iss/`](demo/iss/). Across the 12 cities registered independently against Overture roads and `VNP46A4` (Singapore, Hong Kong, Tokyo, Istanbul, Mumbai, Berlin, Madrid, Paris, London, Johannesburg, Melbourne, Buenos Aires), median blurred log-luminance correlation is `0.884`.

*Astronaut photography courtesy of the [Earth Science and Remote Sensing Unit, NASA Johnson Space Center](https://eol.jsc.nasa.gov/) (`ISS030`, `ISS034`, `ISS040`, `ISS063`, `ISS064`, `ISS065`, `ISS066`, `ISS067`, `ISS068`, `ISS069`, `ISS070`, `ISS072`, `ISS073`, Public Domain), with human ground-control points on legacy scenes from [Cities at Night](https://zenodo.org/records/7686421) (`CC-BY-4.0`).*

### Known limitations

- **Lamp color temperature:** `VNP46A4` is a single panchromatic band (`500–900 nm`) with no color information. Sodium-heavy cities (e.g., Madrid, Hong Kong, Paris, East Berlin) read warmer in ISS photos than in our neutral-warm synthesized palette.
- **Unmapped remote sources:** isolated gas flares, oil fields, and remote mines render accurately at `z0–z9` from native VIIRS, but appear dimmer at `z10–z12` where Overture geometry is absent.
- **Thinly tagged industrial zones and aprons:** some international air-cargo aprons (e.g., Singapore Changi) and refineries where Overture tags are sparse render dimmer than in ISS imagery.

## Quick Start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv run --extra dev pytest
```

### Local zero-auth test build (San Francisco Bay Area, `z0–z12`)

Uses public NASA GIBS NOAA-21 and public Overture Maps GeoParquet on AWS S3:

```bash
uv run nightlights-hd build \
  --bbox=-122.54,37.50,-122.06,37.90 \
  --mode emitters \
  --min-zoom 0 --max-zoom 12 \
  --viirs-source gibs \
  --workers 4 \
  -o dist/sf-bay-emitters-z12.pmtiles
```

### Full global build (`VNP46A4` annual composite)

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
  --prefetch-chunks 4 \
  --cleanup-chunk-cache \
  --workers 8 \
  --resume \
  -o dist/nightlights-hd-2025-v2-z12.pmtiles
```

Builds stage tiles in SQLite and support `--resume` with build-fingerprint validation. Omitting `--resume` resets an existing stage.

### Local viewer & inspection

```bash
uv run nightlights-hd serve dist/nightlights-hd-2025-v2-z12.pmtiles --port 8787
# Optional A/B archive toggle:
uv run nightlights-hd serve primary.pmtiles --alt-pmtiles alt.pmtiles --alt-label "Alt"

uv run nightlights-hd inspect dist/nightlights-hd-2025-v2-z12.pmtiles
uv run nightlights-hd render-preview dist/nightlights-hd-2025-v2-z12.pmtiles \
  --bbox=-122.54,37.50,-122.06,37.90 --zoom 12 -o preview.png
```

Static hosting uses [`demo/index.html`](demo/index.html) (loads the public `v2` tiles by default, or pass `?url=https://.../archive.pmtiles` for any Range-capable PMTiles URL).

## Publishing to Source Cooperative

Create a repository on [Source Cooperative](https://source.coop/), copy temporary S3 Data Proxy credentials from the repo settings, and upload:

```bash
aws s3 cp dist/nightlights-hd-2025-v2-z12.pmtiles \
  s3://<account>/<repo>/nightlights-hd-2025-v2-z12.pmtiles \
  --endpoint-url=https://data.source.coop \
  --content-type application/vnd.pmtiles
```

## Data Sources & Licensing

| Mode | Inputs | Output License |
| --- | --- | --- |
| `--mode emitters` (default) | NASA Black Marble `VNP46A4` (Public Domain) + Overture Maps (`buildings`, `places`, `transportation`, `land_use`, `infrastructure`, `land`) | **ODbL-1.0** (contains OSM-derived Overture features) |
| `--mode dasymetric` | NASA Black Marble `VNP46A4` (Public Domain) + ESA WorldCover 2021 10 m (`CC-BY-4.0`) | **CC-BY-4.0** |

Code in this repository is licensed under the **MIT License**.
