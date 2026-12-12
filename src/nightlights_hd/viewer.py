"""Interactive MapLibre GL JS local viewer for inspecting nightlights-hd PMTiles archives."""

from __future__ import annotations

import html
import json
import re
import sys
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pmtiles.reader import MmapSource, Reader

TILE_RE = re.compile(r"^/(?:nightlights/)?(\d+)/(\d+)/(\d+)\.webp$")

# Global showcase waypoints; filtered automatically to the archive's geographic bounds.
SHOWCASE_PLACES: list[tuple[str, list[float], float]] = [
    ("SF Bay", [-122.30, 37.72], 10.6),
    ("LA Basin", [-118.25, 33.95], 10.2),
    ("Las Vegas", [-115.16, 36.13], 11.0),
    ("New York", [-73.98, 40.73], 10.6),
    ("London", [-0.12, 51.51], 10.4),
    ("Paris", [2.35, 48.86], 10.6),
    ("Rome", [12.49, 41.90], 10.6),
    ("Cairo / Nile", [31.23, 30.05], 9.8),
    ("Dubai", [55.27, 25.20], 10.8),
    ("Tokyo", [139.75, 35.68], 10.2),
    ("São Paulo", [-46.63, -23.55], 10.4),
    ("Sydney", [151.21, -33.87], 10.6),
]


def _build_viewer_html(
    archive_name: str,
    header: dict,
    nasa_latest_date: str,
) -> bytes:
    west = header["min_lon_e7"] / 1e7
    south = header["min_lat_e7"] / 1e7
    east = header["max_lon_e7"] / 1e7
    north = header["max_lat_e7"] / 1e7
    center_lon = (west + east) / 2.0
    center_lat = (south + north) / 2.0
    span_deg = max(east - west, north - south)
    init_zoom = 2.6 if span_deg > 120 else (4.2 if span_deg > 35 else (6.1 if span_deg > 6 else 9.8))
    min_zoom = int(header.get("min_zoom", 0))
    max_zoom = int(header.get("max_zoom", 12))

    places: list[list] = [["Overview", [round(center_lon, 3), round(center_lat, 3)], init_zoom]]
    for label, (lon, lat), zoom in SHOWCASE_PLACES:
        if west <= lon <= east and south <= lat <= north:
            places.append([label, [lon, lat], zoom])

    safe_name = html.escape(archive_name)
    places_json = json.dumps(places)
    latest_year = nasa_latest_date[:4]

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>nightlights-hd — Interactive Viewer ({safe_name})</title>
<link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet" />
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<style>
  html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #05070c; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; color: #f3f4f6; }}
  .hud {{
    position: absolute; top: 14px; left: 14px; z-index: 10;
    background: rgba(10, 13, 20, 0.86); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 12px;
    padding: 12px 14px; width: 332px; box-shadow: 0 10px 30px rgba(0,0,0,0.45);
  }}
  .title {{ font-size: 14px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }}
  .badge {{ font-size: 10px; font-family: ui-monospace, monospace; background: rgba(52,211,153,0.16); color: #34d399; border: 1px solid rgba(52,211,153,0.4); border-radius: 999px; padding: 2px 7px; }}
  .sub {{ font-size: 11px; color: #9ca3af; margin-top: 2px; font-family: ui-monospace, monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .row {{ margin-top: 10px; display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; }}
  .seg {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: 8px; }}
  .seg button, .chips button {{
    background: rgba(255,255,255,0.06); color: #e5e7eb; border: 1px solid rgba(255,255,255,0.12);
    border-radius: 7px; padding: 5px 6px; font-size: 11px; cursor: pointer; font-weight: 500;
  }}
  .seg button.active {{ background: rgba(52,211,153,0.22); border-color: rgba(52,211,153,0.7); color: #fff; }}
  .seg button:hover, .chips button:hover {{ background: rgba(255,255,255,0.14); }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }}
  input[type=range] {{ flex: 1; accent-color: #34d399; }}
  .coords {{
    position: absolute; bottom: 14px; left: 14px; z-index: 10;
    background: rgba(10, 13, 20, 0.82); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 8px; padding: 5px 9px; font-size: 11px; font-family: ui-monospace, monospace; color: #cbd5e1;
  }}
</style>
</head>
<body>
<div id="map"></div>
<div class="hud">
  <div class="title">
    <span>nightlights-hd</span>
    <span class="badge">z{min_zoom}–z{max_zoom} · 30m</span>
  </div>
  <div class="sub">{safe_name}</div>
  <div class="seg" id="modeSeg">
    <button data-mode="hd" class="active">HD 2025</button>
    <button data-mode="nasa">NASA {latest_year}</button>
    <button data-mode="gibs">GIBS 2016</button>
    <button data-mode="off">Off</button>
  </div>
  <div class="row">
    <span>Opacity</span>
    <input id="opacity" type="range" min="0" max="1" step="0.02" value="1" />
    <span id="opVal" style="font-family:ui-monospace,monospace;width:32px;text-align:right">100%</span>
  </div>
  <div class="row">
    <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
      <input id="labels" type="checkbox" checked /> Show city &amp; road labels
    </label>
  </div>
  <div class="chips" id="jumps"></div>
</div>
<div class="coords" id="coords">z{init_zoom:.2f} · {center_lat:.3f}, {center_lon:.3f}</div>

<script>
const PLACES = {places_json};

const map = new maplibregl.Map({{
  container: "map",
  center: [{center_lon:.4f}, {center_lat:.4f}],
  zoom: {init_zoom:.2f},
  maxZoom: 16,
  style: "https://tiles.openfreemap.org/styles/dark",
}});

map.addControl(new maplibregl.NavigationControl({{ showCompass: true }}), "top-right");

const jumpsEl = document.getElementById("jumps");
PLACES.forEach(([label, center, zoom]) => {{
  const b = document.createElement("button");
  b.textContent = label;
  b.onclick = () => map.flyTo({{ center, zoom, speed: 1.6 }});
  jumpsEl.appendChild(b);
}});

let currentMode = "hd";
let currentOpacity = 1.0;

map.on("load", () => {{
  const layers = map.getStyle().layers || [];
  let lastNonSymbol = -1;
  for (let i = 0; i < layers.length; i++) {{
    if (layers[i].type !== "symbol") lastNonSymbol = i;
  }}
  const beforeId = lastNonSymbol + 1 < layers.length ? layers[lastNonSymbol + 1].id : undefined;

  if (map.getLayer("background")) {{
    map.setPaintProperty("background", "background-color", "#06080e");
  }}

  map.addSource("nightlightsHd", {{
    type: "raster",
    tiles: [window.location.origin + "/nightlights/{{z}}/{{x}}/{{y}}.webp"],
    tileSize: 256,
    minzoom: {min_zoom},
    maxzoom: {max_zoom},
    attribution: "NASA Black Marble VNP46A4 (2025) · Overture Maps / OSM"
  }});
  map.addSource("nightlightsGibs", {{
    type: "raster",
    tiles: ["https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_Night_Lights/default/2016-01-01/GoogleMapsCompatible_Level8/{{z}}/{{y}}/{{x}}.png"],
    tileSize: 256,
    minzoom: 0,
    maxzoom: 8,
    attribution: "NASA GIBS VIIRS Night Lights (2016)"
  }});
  map.addSource("nightlightsNasaLatest", {{
    type: "raster",
    tiles: ["https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance/default/{nasa_latest_date}/GoogleMapsCompatible_Level8/{{z}}/{{y}}/{{x}}.png"],
    tileSize: 256,
    minzoom: 0,
    maxzoom: 8,
    attribution: "NASA GIBS NOAA-21 Gap-Filled BRDF Black Marble ({nasa_latest_date})"
  }});

  map.addLayer(
    {{ id: "nl-gibs", type: "raster", source: "nightlightsGibs", layout: {{ visibility: "none" }}, paint: {{ "raster-opacity": 0.85, "raster-fade-duration": 200 }} }},
    beforeId
  );
  map.addLayer(
    {{ id: "nl-nasa", type: "raster", source: "nightlightsNasaLatest", layout: {{ visibility: "none" }}, paint: {{ "raster-opacity": 0.90, "raster-fade-duration": 200 }} }},
    beforeId
  );
  map.addLayer(
    {{ id: "nl-hd", type: "raster", source: "nightlightsHd", paint: {{ "raster-opacity": currentOpacity, "raster-fade-duration": 200 }} }},
    beforeId
  );
  updateHud();
}});

document.querySelectorAll("#modeSeg button").forEach((btn) => {{
  btn.onclick = () => {{
    document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
    if (map.getLayer("nl-hd")) map.setLayoutProperty("nl-hd", "visibility", currentMode === "hd" ? "visible" : "none");
    if (map.getLayer("nl-nasa")) map.setLayoutProperty("nl-nasa", "visibility", currentMode === "nasa" ? "visible" : "none");
    if (map.getLayer("nl-gibs")) map.setLayoutProperty("nl-gibs", "visibility", currentMode === "gibs" ? "visible" : "none");
  }};
}});

const opInput = document.getElementById("opacity");
const opVal = document.getElementById("opVal");
opInput.oninput = () => {{
  currentOpacity = parseFloat(opInput.value);
  opVal.textContent = Math.round(currentOpacity * 100) + "%";
  if (map.getLayer("nl-hd")) map.setPaintProperty("nl-hd", "raster-opacity", currentOpacity);
  if (map.getLayer("nl-nasa")) map.setPaintProperty("nl-nasa", "raster-opacity", currentOpacity);
  if (map.getLayer("nl-gibs")) map.setPaintProperty("nl-gibs", "raster-opacity", currentOpacity);
}};

document.getElementById("labels").onchange = (e) => {{
  const vis = e.target.checked ? "visible" : "none";
  for (const l of map.getStyle().layers || []) {{
    if (l.type === "symbol") map.setLayoutProperty(l.id, "visibility", vis);
  }}
}};

const coordsEl = document.getElementById("coords");
const updateHud = () => {{
  const c = map.getCenter();
  coordsEl.textContent = `z${{map.getZoom().toFixed(2)}} · ${{c.lat.toFixed(3)}}, ${{c.lng.toFixed(3)}}`;
}};
map.on("move", updateHud);
</script>
</body>
</html>
"""
    return doc.encode("utf-8")


def serve_pmtiles(
    archive_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    nasa_latest_date: str | None = None,
) -> None:
    """Serve an interactive MapLibre viewer + WebP tile endpoint for a local PMTiles archive."""
    if not archive_path.exists():
        raise FileNotFoundError(f"PMTiles archive not found: {archive_path}")

    latest_date = nasa_latest_date or (date.today() - timedelta(days=2)).isoformat()
    fh = archive_path.open("rb")
    reader = Reader(MmapSource(fh))
    viewer_html = _build_viewer_html(archive_path.name, reader.header(), latest_date)

    class Handler(BaseHTTPRequestHandler):
        def _serve(self, head_only: bool) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(viewer_html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head_only:
                    self.wfile.write(viewer_html)
                return
            match = TILE_RE.match(path)
            if not match:
                self.send_response(404)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return
            z, x, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
            data = reader.get(z, x, y)
            if not data:
                self.send_response(404)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(data)

        def do_GET(self) -> None:
            self._serve(head_only=False)

        def do_HEAD(self) -> None:
            self._serve(head_only=True)

        def log_message(self, fmt: str, *args: object) -> None:
            sys.stdout.write(f"[nightlights-hd] {fmt % args}\n")
            sys.stdout.flush()

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving {archive_path} on http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        fh.close()
