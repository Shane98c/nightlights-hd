# nightlights-hd

Build global (`60°S–75°N`, `z0–z12`, ~30 m) nighttime light tiles from NASA Black Marble (`VNP46A4`) and Overture Maps as a single WebP **PMTiles v3** archive. **Designed for cartographic visualization only**, not scientific measurement.

**[Live interactive map](https://nightlights-hd.shane98c.workers.dev)** · **[PMTiles archive](https://open.flyovercountry.app/nightlights-hd/nightlights-hd-2025-z12.pmtiles)** (`3.38 GiB`, `z0–z12`) — compare against daily NASA NOAA-21, GIBS 2016, and 22 georeferenced NASA ISS photographs (hold `Space` to blink between layers).

![Las Vegas: 500 m NASA Black Marble vs. nightlights-hd (~30 m) vs. NASA ISS-73](docs/figures/01-hero-las-vegas-vs-iss.png)

## Why

NASA Black Marble (`VNP46A4`) is ~500 m per pixel (`~z8`). At city or flight-altitude zoom, coastlines, bays, runways, and parks blur into wide halos. Masking VIIRS by land-cover polygons sharpens boundaries but looks like flat painted rectangles.

`nightlights-hd` places discrete light emitters along Overture Maps features and conserves their local linear radiance against native `float32` `VNP46A4` (`nW/cm²/sr`). The full global `z0–z12` archive is **3.38 GiB** across **740,853** WebP tiles.

## How it works

1. **Discrete emitters (Overture Maps):**
   - **Roads:** streetlamps spaced along surface roads (`motorway` through `residential`, skipping tunnels and under-construction segments), with correlated corridor lighting and intersection clusters.
   - **Buildings & POIs:** facade glow on tall commercial/transit structures and deduplicated commercial POIs; low residential roofs, runways, and parks stay dark from above.
   - **Ports, airports & rail yards:** floodlight masts split into a ground pool (`σ = 42 m`) and lamp core on world-anchored grids, masked against exact Overture `base/land` coastlines so harbor channels stay dark water and inland industrial zones don't turn into bright slabs.
2. **Local VIIRS radiance conservation:** linear HDR emitter flux is conserved against native `VNP46A4` radiance via damped local iterations, with hard dark-terrain gating and latitude-aware auroral floors (`>52°N`, `<-48°S`).
3. **Optics & low-zoom pyramid (`z0–z9`):** HDR RGB is convolved with a sharp flight-altitude PSF and tone-mapped to straight-alpha RGBA. `z12 → z10` overviews downsample in linear light (`γ = 2.2`). `z0–z6` are aggregated directly from stitched `VNP46A4` granules using spherical area weights (`cos²(lat)`) and blended across `z9 → z7`.

## Validation

![Global validation: nightlights-hd PMTiles vs. NASA ISS photography](docs/figures/02-global-iss-validation.png)

Evaluated against 22 georeferenced NASA ISS photographs across 6 continents bundled in [`demo/iss/`](demo/iss/). Across 12 cities registered independently to Overture roads and `VNP46A4` (Singapore, Hong Kong, Tokyo, Istanbul, Mumbai, Berlin, Madrid, Paris, London, Johannesburg, Melbourne, Buenos Aires), median blurred log-luminance correlation is `0.884`.

*Astronaut photography courtesy of the [Earth Science and Remote Sensing Unit, NASA Johnson Space Center](https://eol.jsc.nasa.gov/) (`ISS030`, `ISS034`, `ISS040`, `ISS063`, `ISS064`, `ISS065`, `ISS066`, `ISS067`, `ISS068`, `ISS069`, `ISS070`, `ISS072`, `ISS073`, Public Domain), with ground-control points on legacy scenes from [Cities at Night](https://zenodo.org/records/7686421) (`CC-BY-4.0`).*

### Known limitations

- **Visualization only:** fine (~30 m) detail is synthesized from Overture geometry constrained by ~500 m VIIRS radiance. Do not use these tiles for photometry, light-pollution studies, or sub-500 m socioeconomic analysis; use native `VNP46A4` for scientific work.
- **Lamp color temperature:** `VNP46A4` is panchromatic (`500–900 nm`), so sodium-heavy cities (Madrid, Hong Kong, Paris, East Berlin) appear warmer in ISS photography than in the synthesized neutral-warm palette.
- **Unmapped remote sources:** isolated gas flares, oil fields, and remote mines render accurately at `z0–z9` from native VIIRS, but appear dimmer at `z10–z12` where Overture geometry is absent.
- **Sparse tagging:** some international airport aprons (e.g., Singapore Changi) and refineries with sparse Overture tags render dimmer than in ISS frames.

## Use on a map

The global archive is hosted as a single HTTP Range-capable WebP **PMTiles v3** file:

```text
https://open.flyovercountry.app/nightlights-hd/nightlights-hd-2025-z12.pmtiles
```

### MapLibre GL JS

```js
import maplibregl from "maplibre-gl";
import { Protocol } from "pmtiles";

const protocol = new Protocol();
maplibregl.addProtocol("pmtiles", protocol.tile);

map.on("load", () => {
  map.addSource("nightlights", {
    type: "raster",
    url: "pmtiles://https://open.flyovercountry.app/nightlights-hd/nightlights-hd-2025-z12.pmtiles",
    tileSize: 256,
    bounds: [-180, -60, 180, 75],
    attribution: "NASA Black Marble VNP46A4 (2025) · Overture Maps / OSM",
  });

  map.addLayer({
    id: "nightlights",
    type: "raster",
    source: "nightlights",
    paint: { "raster-resampling": "linear", "raster-fade-duration": 100 },
  });
});
```

### QGIS

In **Layer → Add Layer → Add Raster Layer** (QGIS 3.34+ with GDAL PMTiles support), select **Protocol: HTTP(S)** and paste:

```text
/vsicurl/https://open.flyovercountry.app/nightlights-hd/nightlights-hd-2025-z12.pmtiles
```

## Quick Start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv run --extra dev pytest
```

### Zero-auth test build (San Francisco Bay Area, `z0–z12`)

Uses public NASA GIBS NOAA-21 and Overture Maps GeoParquet on AWS S3:

```bash
uv run nightlights-hd build \
  --bbox=-122.54,37.50,-122.06,37.90 \
  --min-zoom 0 --max-zoom 12 \
  --viirs-source gibs \
  --workers 4 \
  -o dist/sf-bay-emitters-z12.pmtiles
```

### Global build (`VNP46A4` annual composite)

Set a free NASA Earthdata bearer token from <https://urs.earthdata.nasa.gov/>:

```bash
export EARTHDATA_TOKEN="your-earthdata-bearer-token"

uv run nightlights-hd build \
  --global \
  --min-zoom 0 --max-zoom 12 \
  --viirs-source vnp46a4 \
  --year 2025 \
  --overture-chunk-deg 4.0 \
  --prefetch-chunks 4 \
  --cleanup-chunk-cache \
  --workers 8 \
  --resume \
  -o dist/nightlights-hd-2025-z12.pmtiles
```

### Local viewer & CLI inspection

```bash
uv run nightlights-hd serve dist/nightlights-hd-2025-z12.pmtiles --port 8787
uv run nightlights-hd inspect dist/nightlights-hd-2025-z12.pmtiles
uv run nightlights-hd render-preview dist/nightlights-hd-2025-z12.pmtiles \
  --bbox=-122.54,37.50,-122.06,37.90 --zoom 12 -o preview.png
```

## Data Sources & Licensing

- **NASA Black Marble (`VNP46A4`):** Public Domain
- **Overture Maps (`buildings`, `places`, `transportation`, `land_use`, `infrastructure`, `land`):** `CDLA-Permissive-2.0` and `ODbL-1.0`
- **Generated tiles:** `ODbL-1.0` (contains OSM-derived Overture features)
- **Code:** MIT License
