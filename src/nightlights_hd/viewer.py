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
ISS_RE = re.compile(r"^/iss/([a-z0-9_]+\.webp)$")

# Global showcase waypoints; filtered automatically to the archive's geographic bounds.
SHOWCASE_PLACES: list[tuple[str, list[float], float]] = [
    ("New York", [-73.98, 40.73], 10.6),
    ("LA Basin", [-118.25, 33.95], 10.2),
    ("London", [-0.12, 51.51], 10.4),
    ("Rome", [12.49, 41.90], 10.6),
    ("Cairo / Nile", [31.23, 30.05], 9.8),
    ("Dubai", [55.27, 25.20], 10.8),
    ("Tokyo", [139.75, 35.68], 10.2),
    ("São Paulo", [-46.63, -23.55], 10.4),
    ("Sydney", [151.21, -33.87], 10.6),
]


def _default_iss_dir() -> Path | None:
    """Locate bundled demo/iss georeferenced ISS overlays if present."""
    candidates = [
        Path(__file__).resolve().parents[2] / "demo" / "iss",
        Path.cwd() / "demo" / "iss",
    ]
    for cand in candidates:
        if (cand / "manifest.json").exists():
            return cand
    return None


def _load_iss_overlays(
    iss_dir: Path | None,
    bounds: tuple[float, float, float, float],
) -> list[dict]:
    if iss_dir is None:
        return []
    manifest_path = iss_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    west, south, east, north = bounds
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    matched: list[dict] = []
    for item in raw:
        lon, lat = item["center"]
        if west <= lon <= east and south <= lat <= north and (iss_dir / item["file"]).exists():
            matched.append(item)
    return matched


def _build_viewer_html(
    archive_name: str,
    header: dict,
    nasa_latest_date: str,
    iss_overlays: list[dict] | None = None,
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

    iss_list = iss_overlays or []
    safe_name = html.escape(archive_name)
    places_json = json.dumps(places)
    iss_json = json.dumps(iss_list)
    latest_year = nasa_latest_date[:4]

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no" />
<title>nightlights-hd — Interactive Viewer ({safe_name})</title>
<link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet" />
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<style>
  html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #05070c; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; color: #f3f4f6; }}
  .hud {{
    position: absolute; top: 12px; left: 12px; z-index: 10;
    background: rgba(10, 13, 20, 0.88); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 12px;
    padding: 11px 13px; width: min(336px, calc(100vw - 24px)); box-sizing: border-box;
    box-shadow: 0 10px 30px rgba(0,0,0,0.45); max-height: calc(100vh - 56px); overflow-y: auto;
  }}
  .hud.collapsed .hud-body {{ display: none; }}
  .title {{ font-size: 14px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .title-right {{ display: flex; align-items: center; gap: 6px; }}
  .badge {{ font-size: 10px; font-family: ui-monospace, monospace; background: rgba(52,211,153,0.16); color: #34d399; border: 1px solid rgba(52,211,153,0.4); border-radius: 999px; padding: 2px 7px; }}
  .minbtn {{ background: rgba(255,255,255,0.08); color: #cbd5e1; border: 1px solid rgba(255,255,255,0.14); border-radius: 6px; width: 22px; height: 22px; line-height: 18px; text-align: center; cursor: pointer; font-size: 13px; padding: 0; }}
  .sub {{ font-size: 11px; color: #9ca3af; margin-top: 2px; font-family: ui-monospace, monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .sec {{ margin-top: 10px; padding-top: 9px; border-top: 1px solid rgba(255,255,255,0.09); }}
  .sec-hdr {{ display: flex; justify-content: space-between; align-items: center; font-size: 11px; font-weight: 600; color: #cbd5e1; letter-spacing: 0.02em; }}
  .sec-tag {{ font-size: 10px; font-family: ui-monospace, monospace; color: #f59e0b; }}
  .row {{ margin-top: 8px; display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; }}
  .seg {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: 8px; }}
  .seg3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; margin-top: 6px; }}
  .seg button, .seg3 button, .chips button, .blink-btn {{
    background: rgba(255,255,255,0.06); color: #e5e7eb; border: 1px solid rgba(255,255,255,0.12);
    border-radius: 7px; padding: 5px 6px; font-size: 11px; cursor: pointer; font-weight: 500;
    user-select: none; -webkit-user-select: none; touch-action: manipulation;
  }}
  .seg button.active {{ background: rgba(52,211,153,0.22); border-color: rgba(52,211,153,0.7); color: #fff; }}
  .seg3 button.active, .chips button.iss-active {{ background: rgba(245,158,11,0.24); border-color: rgba(245,158,11,0.75); color: #fff; }}
  .seg button:hover, .seg3 button:hover, .chips button:hover {{ background: rgba(255,255,255,0.14); }}
  .blink-btn {{ width: 100%; margin-top: 7px; padding: 7px 10px; background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.45); color: #fde68a; font-weight: 600; }}
  .blink-btn.blinking {{ background: rgba(245,158,11,0.45); border-color: #fbbf24; color: #fff; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }}
  input[type=range] {{ flex: 1; accent-color: #34d399; }}
  .iss-range {{ accent-color: #f59e0b !important; }}
  .iss-meta {{ font-size: 10px; color: #9ca3af; margin-top: 5px; font-family: ui-monospace, monospace; }}
  .coords {{
    position: absolute; bottom: 12px; left: 12px; z-index: 10;
    background: rgba(10, 13, 20, 0.84); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 8px; padding: 5px 9px; font-size: 11px; font-family: ui-monospace, monospace; color: #cbd5e1;
  }}
</style>
</head>
<body>
<div id="map"></div>
<div class="hud" id="hud">
  <div class="title">
    <span>nightlights-hd</span>
    <div class="title-right">
      <span class="badge">z{min_zoom}–z{max_zoom} · 30m</span>
      <button class="minbtn" id="toggleHud" title="Collapse panel">−</button>
    </div>
  </div>
  <div class="sub">{safe_name}</div>
  <div class="hud-body">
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

    <div class="sec" id="issSection" style="display:none">
      <div class="sec-hdr">
        <span>Live ISS Photo Alignment</span>
        <span class="sec-tag" id="issActiveTag">Cities at Night</span>
      </div>
      <div class="chips" id="issJumps"></div>
      <div class="seg3" id="issModeSeg">
        <button data-issmode="off" class="active">ISS Off</button>
        <button data-issmode="blend">Crossfade</button>
        <button data-issmode="only">ISS Only</button>
      </div>
      <div class="row" id="issOpRow">
        <span>ISS Blend</span>
        <input id="issOpacity" class="iss-range" type="range" min="0" max="1" step="0.02" value="0.65" />
        <span id="issOpVal" style="font-family:ui-monospace,monospace;width:32px;text-align:right">65%</span>
      </div>
      <button class="blink-btn" id="blinkIss">Hold to Blink ISS Photo (or Space)</button>
      <div class="iss-meta" id="issMeta">Click a city above to fly to a georeferenced NASA ISS photo.</div>
    </div>

    <div class="sec">
      <div class="sec-hdr"><span>Jump to Region</span></div>
      <div class="chips" id="jumps"></div>
    </div>
  </div>
</div>
<div class="coords" id="coords">z{init_zoom:.2f} · {center_lat:.3f}, {center_lon:.3f}</div>

<script>
const PLACES = {places_json};
const ISS_SCENES = {iss_json};

const map = new maplibregl.Map({{
  container: "map",
  center: [{center_lon:.4f}, {center_lat:.4f}],
  zoom: {init_zoom:.2f},
  maxZoom: 16,
  style: "https://tiles.openfreemap.org/styles/dark",
}});

map.addControl(new maplibregl.NavigationControl({{ showCompass: true }}), "top-right");

document.getElementById("toggleHud").onclick = () => {{
  const hud = document.getElementById("hud");
  const collapsed = hud.classList.toggle("collapsed");
  document.getElementById("toggleHud").textContent = collapsed ? "+" : "−";
}};

const jumpsEl = document.getElementById("jumps");
PLACES.forEach(([label, center, zoom]) => {{
  const b = document.createElement("button");
  b.textContent = label;
  b.onclick = () => map.flyTo({{ center, zoom, speed: 1.6 }});
  jumpsEl.appendChild(b);
}});

let currentMode = "hd";
let currentOpacity = 1.0;
let issMode = "off";
let issOpacity = 0.65;
let isBlinking = false;
let activeIssId = ISS_SCENES.length ? ISS_SCENES[0].id : null;

function applyLayerState() {{
  const showBaseHd = currentMode === "hd" && !(issMode === "only" || isBlinking);
  const showBaseNasa = currentMode === "nasa" && !(issMode === "only" || isBlinking);
  const showBaseGibs = currentMode === "gibs" && !(issMode === "only" || isBlinking);
  if (map.getLayer("nl-hd")) {{
    map.setLayoutProperty("nl-hd", "visibility", showBaseHd ? "visible" : "none");
    map.setPaintProperty("nl-hd", "raster-opacity", currentOpacity);
  }}
  if (map.getLayer("nl-nasa")) {{
    map.setLayoutProperty("nl-nasa", "visibility", showBaseNasa ? "visible" : "none");
    map.setPaintProperty("nl-nasa", "raster-opacity", currentOpacity);
  }}
  if (map.getLayer("nl-gibs")) {{
    map.setLayoutProperty("nl-gibs", "visibility", showBaseGibs ? "visible" : "none");
    map.setPaintProperty("nl-gibs", "raster-opacity", currentOpacity);
  }}

  const showIss = isBlinking || issMode === "blend" || issMode === "only";
  const effIssOp = (isBlinking || issMode === "only") ? 1.0 : issOpacity;
  ISS_SCENES.forEach((sc) => {{
    const lid = "iss-" + sc.id;
    if (!map.getLayer(lid)) return;
    map.setLayoutProperty(lid, "visibility", showIss ? "visible" : "none");
    map.setPaintProperty(lid, "raster-opacity", effIssOp);
  }});
}}

function setIssMode(mode) {{
  issMode = mode;
  document.querySelectorAll("#issModeSeg button").forEach((b) => {{
    b.classList.toggle("active", b.dataset.issmode === mode);
  }});
  applyLayerState();
}}

if (ISS_SCENES.length > 0) {{
  document.getElementById("issSection").style.display = "block";
  const issJumps = document.getElementById("issJumps");
  ISS_SCENES.forEach((sc) => {{
    const b = document.createElement("button");
    b.textContent = sc.name;
    b.dataset.issid = sc.id;
    b.onclick = () => {{
      activeIssId = sc.id;
      document.querySelectorAll("#issJumps button").forEach((x) => x.classList.toggle("iss-active", x.dataset.issid === sc.id));
      document.getElementById("issActiveTag").textContent = sc.iss_id;
      document.getElementById("issMeta").textContent = `${{sc.name}} · NASA ${{sc.iss_id}} (Cities at Night human-GCP georeferenced)`;
      if (issMode === "off") setIssMode("blend");
      map.flyTo({{ center: sc.center, zoom: sc.zoom, speed: 1.5 }});
    }};
    issJumps.appendChild(b);
  }});
}}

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

  // Georeferenced NASA ISS astronaut photos (Cities at Night human GCPs, EPSG:3857 WebP)
  ISS_SCENES.forEach((sc) => {{
    const sid = "iss-src-" + sc.id;
    map.addSource(sid, {{
      type: "image",
      url: window.location.origin + "/iss/" + sc.file,
      coordinates: sc.coordinates,
    }});
    map.addLayer(
      {{
        id: "iss-" + sc.id,
        type: "raster",
        source: sid,
        layout: {{ visibility: "none" }},
        paint: {{ "raster-opacity": issOpacity, "raster-fade-duration": 0 }},
      }},
      beforeId
    );
  }});

  applyLayerState();
  updateHud();
}});

document.querySelectorAll("#modeSeg button").forEach((btn) => {{
  btn.onclick = () => {{
    document.querySelectorAll("#modeSeg button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
    applyLayerState();
  }};
}});

document.querySelectorAll("#issModeSeg button").forEach((btn) => {{
  btn.onclick = () => setIssMode(btn.dataset.issmode);
}});

const opInput = document.getElementById("opacity");
const opVal = document.getElementById("opVal");
opInput.oninput = () => {{
  currentOpacity = parseFloat(opInput.value);
  opVal.textContent = Math.round(currentOpacity * 100) + "%";
  applyLayerState();
}};

const issOpInput = document.getElementById("issOpacity");
const issOpVal = document.getElementById("issOpVal");
if (issOpInput) {{
  issOpInput.oninput = () => {{
    issOpacity = parseFloat(issOpInput.value);
    issOpVal.textContent = Math.round(issOpacity * 100) + "%";
    if (issMode === "off") setIssMode("blend");
    else applyLayerState();
  }};
}}

const blinkBtn = document.getElementById("blinkIss");
const startBlink = (e) => {{
  if (e) e.preventDefault();
  if (!ISS_SCENES.length) return;
  isBlinking = true;
  blinkBtn.classList.add("blinking");
  blinkBtn.textContent = "Showing Real NASA ISS Photo…";
  applyLayerState();
}};
const endBlink = () => {{
  if (!isBlinking) return;
  isBlinking = false;
  blinkBtn.classList.remove("blinking");
  blinkBtn.textContent = "Hold to Blink ISS Photo (or Space)";
  applyLayerState();
}};
if (blinkBtn) {{
  blinkBtn.addEventListener("pointerdown", startBlink);
  window.addEventListener("pointerup", endBlink);
  window.addEventListener("pointercancel", endBlink);
  window.addEventListener("keydown", (e) => {{
    if (e.code === "Space" && !e.repeat && document.activeElement?.tagName !== "INPUT") startBlink(e);
  }});
  window.addEventListener("keyup", (e) => {{
    if (e.code === "Space") endBlink();
  }});
}}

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
    iss_dir: Path | None = None,
) -> None:
    """Serve an interactive MapLibre viewer + WebP tile endpoint + ISS overlays for a PMTiles archive."""
    if not archive_path.exists():
        raise FileNotFoundError(f"PMTiles archive not found: {archive_path}")

    latest_date = nasa_latest_date or (date.today() - timedelta(days=2)).isoformat()
    fh = archive_path.open("rb")
    reader = Reader(MmapSource(fh))
    header = reader.header()
    bounds = (
        header["min_lon_e7"] / 1e7,
        header["min_lat_e7"] / 1e7,
        header["max_lon_e7"] / 1e7,
        header["max_lat_e7"] / 1e7,
    )
    resolved_iss_dir = iss_dir if iss_dir is not None else _default_iss_dir()
    iss_overlays = _load_iss_overlays(resolved_iss_dir, bounds)
    viewer_html = _build_viewer_html(archive_path.name, header, latest_date, iss_overlays)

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

            iss_match = ISS_RE.match(path)
            if iss_match and resolved_iss_dir is not None:
                iss_file = (resolved_iss_dir / iss_match.group(1)).resolve()
                if iss_file.parent == resolved_iss_dir.resolve() and iss_file.exists():
                    blob = iss_file.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/webp")
                    self.send_header("Content-Length", str(len(blob)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    if not head_only:
                        self.wfile.write(blob)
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
    iss_note = f" + {len(iss_overlays)} ISS photo overlay(s)" if iss_overlays else ""
    print(f"Serving {archive_path}{iss_note} on http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        fh.close()
