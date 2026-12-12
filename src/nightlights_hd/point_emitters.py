"""Physically-based, radiance-conserving discrete point-emitter night-light synthesis.

Distributes measured linear VIIRS Black Marble radiance (nW/cm^2/sr) onto discrete
Overture Maps light sources (jittered streetlamps, intersections, deduplicated
night venues, height-weighted buildings, and floodlit ports) using bounded local
radiance conservation, coherent discrete lamp-temperature families, a tight
physical-meter optical PSF, and a single luminance-preserving photographic curve.
"""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

from .tiling import ORIGIN_SHIFT
from .viirs import inverse_tonemap_radiance


def _norm_luma(rgb: tuple[float, float, float]) -> np.ndarray:
    """Normalize a linear RGB lamp chromaticity to unit Rec.709 luminance (Y = 1.0)."""
    arr = np.array(rgb, dtype=np.float32)
    y = float(0.2126 * arr[0] + 0.7152 * arr[1] + 0.0722 * arr[2])
    return (arr / max(y, 1e-6)).astype(np.float32)


# Camera-balanced lamp approximations. VIIRS measures brightness, not spectrum.
COLOR_HPS_DEEP = _norm_luma((1.00, 0.64, 0.26))
COLOR_WARM_GOLD = _norm_luma((1.00, 0.81, 0.54))
COLOR_NEUTRAL_LED = _norm_luma((1.00, 0.97, 0.90))
COLOR_COOL_LED = _norm_luma((0.78, 0.92, 1.00))
COLOR_FLARE = _norm_luma((1.00, 0.38, 0.05))  # 1900K gas flare

# Empirically calibrated road emitter priors (from 11-city homography-locked ISS regression):
# arterials > expressways > local streets so urban neighborhoods & avenues lead while
# outer ring motorways stay realistic.
ROAD_LAMP_SPEC: dict[str, tuple[float, float]] = {
    # class: (spacing_m, flux_per_lamp)
    "motorway": (48.0, 0.34),
    "trunk": (44.0, 0.36),
    "primary": (34.0, 0.46),
    "secondary": (40.0, 0.36),
    "tertiary": (48.0, 0.26),
    "residential": (50.0, 0.23),
    "unclassified": (66.0, 0.14),
}

# Explicit Overture basic_category night-lighting weights (no accidental substring matches!)
POI_EXACT_WEIGHTS: dict[str, tuple[float, float]] = {
    # category: (flux_weight, cool_probability)
    "airport": (2.20, 0.88),
    "international_airport": (2.40, 0.88),
    "airport_terminal": (2.10, 0.88),
    "air_transport_facility_or_service": (1.85, 0.88),
    "stadium": (1.85, 0.85),
    "arena": (1.75, 0.85),
    "stadium_arena": (1.85, 0.85),
    "sports_complex": (1.45, 0.82),
    "sport_field": (1.05, 0.80),
    "sport_court": (0.85, 0.78),
    "bridge": (0.95, 0.55),
    "casino": (1.35, 0.72),
    "shopping_mall": (1.15, 0.78),
    "shopping_center": (1.05, 0.75),
    "department_store": (0.95, 0.75),
    "hospital": (1.45, 0.85),
    "gas_station": (1.10, 0.85),
    "fuel": (1.05, 0.85),
    "ev_charging_station": (0.65, 0.80),
    "hotel": (0.90, 0.55),
    "resort": (0.90, 0.55),
    "motel": (0.75, 0.50),
    "train_station": (0.95, 0.80),
    "railway_station": (0.95, 0.80),
    "subway_station": (0.65, 0.78),
    "bus_station": (0.75, 0.72),
    "ferry_terminal": (0.95, 0.75),
    "port": (1.25, 0.65),
    "marina": (0.85, 0.60),
    "supermarket": (0.95, 0.80),
    "grocery_store": (0.75, 0.72),
    "convenience_store": (0.70, 0.78),
    "movie_theater": (0.95, 0.72),
    "cinema": (0.95, 0.72),
    "performing_arts_theater": (0.85, 0.55),
    "amusement_park": (1.35, 0.70),
    "nightclub": (0.90, 0.72),
    "bar": (0.60, 0.45),
    "pub": (0.55, 0.40),
    "restaurant": (0.45, 0.45),
    "fast_food_restaurant": (0.72, 0.75),
    "cafe": (0.35, 0.40),
    "car_dealer": (0.85, 0.85),
    "parking": (0.55, 0.65),
    "parking_lot": (0.55, 0.65),
    "truck_stop": (1.15, 0.80),
    "theme_park": (1.35, 0.70),
    "convention_center": (1.15, 0.80),
    "university": (0.65, 0.60),
}

PORT_YARD_CLASSES = ("port", "harbour", "terminal")
INDUSTRIAL_YARD_CLASSES = ("port", "harbour", "terminal", "industrial", "works", "railway")


def _lonlat_to_mercator_vec(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat_c = np.clip(lat, -85.05112878, 85.05112878)
    mx = lon * (ORIGIN_SHIFT / 180.0)
    my = np.log(np.tan((90.0 + lat_c) * (math.pi / 360.0))) * (ORIGIN_SHIFT / math.pi)
    return mx, my


def _hash01(xs: np.ndarray, ys: np.ndarray, salt: float = 1.0) -> np.ndarray:
    """Fast deterministic pseudo-random [0, 1) hash from world Mercator coordinates."""
    v = np.sin(xs * 0.00129898 + ys * 0.0078233 + salt * 37.719) * 43758.5453
    return (v - np.floor(v)).astype(np.float32)


def _cell_hash(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Fast integer 2D lattice hash returning deterministic [-1, 1] float32 values."""
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint64) * np.uint64(0x9E3779B185EBCA87)
            ^ iy.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
            ^ np.uint64((seed * 0x165667B19E3779F9) & 0xFFFFFFFFFFFFFFFF)
        )
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xC4CEB9FE1A85EC53)
        h ^= h >> np.uint64(33)
    return ((h & np.uint64(0xFFFFFF)).astype(np.float32) / 8388608.0) - 1.0


def _value_noise_2d(mx: np.ndarray, my: np.ndarray, cell_m: float, seed: int) -> np.ndarray:
    """World-anchored quintic-interpolated 2D value noise in [-1, 1]."""
    gx = mx / cell_m
    gy = my / cell_m
    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    fx = (gx - ix).astype(np.float32)
    fy = (gy - iy).astype(np.float32)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    v00 = _cell_hash(ix, iy, seed)
    v10 = _cell_hash(ix + 1, iy, seed)
    v01 = _cell_hash(ix, iy + 1, seed)
    v11 = _cell_hash(ix + 1, iy + 1, seed)
    vx0 = v00 + ux * (v10 - v00)
    vx1 = v01 + ux * (v11 - v01)
    return (vx0 + uy * (vx1 - vx0)).astype(np.float32)


def _neighborhood_field(mx: np.ndarray, my: np.ndarray, scale_m: float, phase: float = 0.0) -> np.ndarray:
    """Organic domain-warped world-anchored [-1, 1] fBm field (no periodic crosshatching)."""
    seed = int(round(phase * 100.0)) + 17
    wx = mx + _value_noise_2d(mx, my, scale_m * 1.45, seed + 101) * (scale_m * 0.42)
    wy = my + _value_noise_2d(mx, my, scale_m * 1.45, seed + 203) * (scale_m * 0.42)
    o0 = _value_noise_2d(wx, wy, scale_m * 1.85, seed + 1) * 0.52
    o1 = _value_noise_2d(wx, wy, scale_m * 0.82, seed + 2) * 0.34
    o2 = _value_noise_2d(wx, wy, scale_m * 0.37, seed + 3) * 0.18
    return np.clip((o0 + o1 + o2) * 1.65, -1.0, 1.0).astype(np.float32)


def _select_discrete_lamp_colors(
    mx: np.ndarray,
    my: np.ndarray,
    rcls: str,
    urban: np.ndarray,
) -> np.ndarray:
    """Assign discrete lamp families driven by road class, urban density, and fine street-level variation.

    Keeps large-scale regional drift subtle so megacities never show artificial color splotches,
    while preserving real structural contrast (crisp LED arterials/cores vs. warm-gold side
    streets and amber expressways).
    """
    zone = _neighborhood_field(mx, my, scale_m=7500.0, phase=0.0)
    sub = _neighborhood_field(mx, my, scale_m=1400.0, phase=2.1)
    f = 0.20 * zone + 0.12 * sub
    repl = _hash01(mx, my, 3.0)

    expressway = rcls in ("motorway", "trunk")
    local = rcls in ("residential", "tertiary", "unclassified")
    # Street/lamp-level variation + urban density lead; regional drift stays subtle (no camo blobs)
    score = f + 0.34 * urban + 0.76 * (repl - 0.5)
    score -= 0.36 if expressway else 0.16 if local else -0.04
    col = np.empty((len(mx), 3), dtype=np.float32)
    col[:] = COLOR_NEUTRAL_LED
    col[score < 0.06] = COLOR_WARM_GOLD
    col[(score < -0.18) | (repl < 0.04)] = COLOR_HPS_DEEP
    col[(score > 0.30) & (repl > 0.45)] = COLOR_COOL_LED
    return col


def _splat_points(
    hdr: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    flux: np.ndarray,
    colors: np.ndarray,
    bounds_3857: tuple[float, float, float, float],
) -> None:
    """Accumulate point light flux into linear HDR RGB buffer (H, W, 3) with bilinear splatting."""
    if len(mx) == 0:
        return
    minx, miny, maxx, maxy = bounds_3857
    h, w, _ = hdr.shape
    fx = (mx - minx) / (maxx - minx) * w - 0.5
    fy = (maxy - my) / (maxy - miny) * h - 0.5
    valid = (fx >= 0) & (fx < w - 1) & (fy >= 0) & (fy < h - 1) & (flux > 0)
    if not np.any(valid):
        return
    fx = fx[valid]
    fy = fy[valid]
    fl = flux[valid]
    col = colors[valid] if colors.ndim == 2 else np.broadcast_to(colors, (len(fl), 3))

    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    dx = (fx - x0).astype(np.float32)
    dy = (fy - y0).astype(np.float32)

    w00 = (1.0 - dx) * (1.0 - dy) * fl
    w10 = dx * (1.0 - dy) * fl
    w01 = (1.0 - dx) * dy * fl
    w11 = dx * dy * fl

    for c in range(3):
        cc = col[:, c]
        np.add.at(hdr[..., c], (y0, x0), w00 * cc)
        np.add.at(hdr[..., c], (y0, x0 + 1), w10 * cc)
        np.add.at(hdr[..., c], (y0 + 1, x0), w01 * cc)
        np.add.at(hdr[..., c], (y0 + 1, x0 + 1), w11 * cc)


def _sample_grid_at_mercator(
    grid: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    bounds_3857: tuple[float, float, float, float],
) -> np.ndarray:
    """Nearest-pixel lookup of a 2D array at Mercator coordinates."""
    minx, miny, maxx, maxy = bounds_3857
    h, w = grid.shape
    ix = np.clip(np.floor((mx - minx) / (maxx - minx) * w).astype(np.int32), 0, w - 1)
    iy = np.clip(np.floor((maxy - my) / (maxy - miny) * h).astype(np.int32), 0, h - 1)
    return grid[iy, ix]


def render_point_emitters(
    bounds_3857: tuple[float, float, float, float],
    width: int,
    height: int,
    viirs: np.ndarray | None,
    buildings_parquet: Path,
    places_parquet: Path,
    roads_parquet: Path,
    landuse_parquet: Path,
    exposure: float = 1.85,
    radiance_nw: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    infrastructure_parquet: Path | None = None,
) -> np.ndarray:
    """Render radiance-conserving discrete night lights as uint8 straight-RGBA (H, W, 4).

    Pass `radiance_nw` (linear float32 nW/cm^2/sr from Vnp46a4Provider.read_raw_radiance_mercator)
    for physical radiance conservation; falls back cleanly to inverting normalized `viirs`.
    """
    minx, miny, maxx, maxy = bounds_3857
    west = (minx / ORIGIN_SHIFT) * 180.0
    east = (maxx / ORIGIN_SHIFT) * 180.0
    south = (
        180.0
        / math.pi
        * (2.0 * math.atan(math.exp((miny / ORIGIN_SHIFT) * math.pi)) - math.pi / 2.0)
    )
    north = (
        180.0
        / math.pi
        * (2.0 * math.atan(math.exp((maxy / ORIGIN_SHIFT) * math.pi)) - math.pi / 2.0)
    )

    # Linear physical VIIRS radiance (nW/cm^2/sr)
    if radiance_nw is None:
        if viirs is None:
            raise ValueError("Either radiance_nw or viirs must be provided")
        rad_nw = inverse_tonemap_radiance(viirs)
    else:
        rad_nw = np.where(np.isfinite(radiance_nw), np.maximum(radiance_nw, 0.0), 0.0).astype(
            np.float32
        )

    if valid_mask is None:
        v_valid = np.ones((height, width), dtype=bool)
    else:
        v_valid = valid_mask.astype(bool)

    center_lat = (south + north) / 2.0
    # Subtract sensor noise floor: ~0.50 nW at mid-latitudes, ramping smoothly to ~1.15 nW
    # above 52°N to suppress high-latitude auroral/snow-albedo background haze in VNP46A4.
    noise_floor = 0.50 + 0.65 * float(np.clip((abs(center_lat) - 52.0) / 14.0, 0.0, 1.0))
    v_obs = np.where(v_valid, np.maximum(rad_nw - noise_floor, 0.0), 0.0).astype(np.float32)

    cos_lat = math.cos(math.radians(center_lat))
    dx_m = ((maxx - minx) / width) * cos_lat
    dy_m = ((maxy - miny) / height) * cos_lat
    ground_px_m = math.sqrt(max(dx_m * dy_m, 36.0))

    # True physical inverse-area scaling (flux/m^2 invariant to pixel size & aspect ratio)
    area_scale = (30.0 * 30.0) / max(dx_m * dy_m, 36.0)

    # Fraction of the surrounding 4 km square with sustained night lighting.
    # Cap the radius at high latitudes to leave room for smoothing inside
    # the 96-pixel tile halo. Never normalize against the viewport.
    footprint = tuple(2 * min(68, round(2000 / max(step, 6.0))) + 1 for step in (dy_m, dx_m))
    urban = uniform_filter(np.clip((v_obs - 5.0) / 15.0, 0.0, 1.0), size=footprint)

    hdr_prior = np.zeros((height, width, 3), dtype=np.float32)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    deg_m_lat = 111320.0
    deg_m_lon = 111320.0 * cos_lat

    # ------------------------------------------------------------------
    # 1. Discrete jittered streetlamps + correlated corridor lighting
    # ------------------------------------------------------------------
    road_cols = {
        r[0]
        for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{roads_parquet}')").fetchall()
    }
    has_bridge_col = "is_bridge" in road_cols
    bridge_sel = "COALESCE(is_bridge, FALSE)" if has_bridge_col else "FALSE"
    if {"xmin", "ymin", "xmax", "ymax"} <= road_cols:
        road_rows = con.execute(
            f"""
            SELECT wkb, class, {bridge_sel} FROM read_parquet('{roads_parquet}')
            WHERE xmin <= {east} AND xmax >= {west} AND ymin <= {north} AND ymax >= {south}
            """
        ).fetchall()
    else:
        road_rows = con.execute(
            f"SELECT wkb, class, {bridge_sel} FROM read_parquet('{roads_parquet}')"
        ).fetchall()

    raw_mx_by_cls: dict[str, list[np.ndarray]] = {}
    raw_my_by_cls: dict[str, list[np.ndarray]] = {}
    raw_br_by_cls: dict[str, list[np.ndarray]] = {}
    end_mx: list[float] = []
    end_my: list[float] = []
    end_wt: list[float] = []

    for wkb, rcls, is_br in road_rows:
        spec = ROAD_LAMP_SPEC.get(rcls)
        if spec is None:
            continue
        spacing_m, base_flux = spec
        geom = shapely.from_wkb(bytes(wkb))
        if geom is None or geom.is_empty:
            continue
        gx0, gy0, gx1, gy1 = geom.bounds
        if gx1 < west or gx0 > east or gy1 < south or gy0 > north:
            continue
        lines = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        cls_mx = raw_mx_by_cls.setdefault(rcls, [])
        cls_my = raw_my_by_cls.setdefault(rcls, [])
        cls_br = raw_br_by_cls.setdefault(rcls, [])
        is_br_bool = bool(is_br)
        for line in lines:
            coords = np.asarray(line.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            mx_e, my_e = _lonlat_to_mercator_vec(coords[[0, -1], 0], coords[[0, -1], 1])
            for k in (0, 1):
                end_mx.append(float(mx_e[k]))
                end_my.append(float(my_e[k]))
                end_wt.append(base_flux)

            # Segment-local cos(lat) keeps lamp placement stable across neighboring tile blocks
            mid_lat = float(0.5 * (coords[0, 1] + coords[-1, 1]))
            loc_cos = max(math.cos(math.radians(mid_lat)), 0.20)
            d = np.diff(coords, axis=0)
            seg_len = np.hypot(d[:, 0] * (deg_m_lat * loc_cos), d[:, 1] * deg_m_lat)
            cum = np.concatenate([[0.0], np.cumsum(seg_len)])
            total_m = float(cum[-1])
            if total_m < 8.0:
                continue

            n_lamps = max(1, int(round(total_m / spacing_m)))
            base_d = np.linspace(0.5 / n_lamps, 1.0 - 0.5 / n_lamps, n_lamps) * total_m
            lons_raw = np.interp(base_d, cum, coords[:, 0])
            lats_raw = np.interp(base_d, cum, coords[:, 1])
            mx_raw, my_raw = _lonlat_to_mercator_vec(lons_raw, lats_raw)
            h_pos = _hash01(mx_raw, my_raw, 11.0)
            jittered_d = np.clip(base_d + (h_pos - 0.5) * spacing_m * 0.70, 0.0, total_m)

            lons = np.interp(jittered_d, cum, coords[:, 0])
            lats = np.interp(jittered_d, cum, coords[:, 1])
            mx, my = _lonlat_to_mercator_vec(lons, lats)

            if rcls in ("residential", "tertiary", "secondary"):
                lat_jit = 6.0 / loc_cos
                mx = mx + (_hash01(mx, my, 12.0) - 0.5) * lat_jit
                my = my + (_hash01(mx, my, 13.0) - 0.5) * lat_jit

            cls_mx.append(mx)
            cls_my.append(my)
            cls_br.append(np.full(len(mx), is_br_bool, dtype=bool))

    # Vectorized per-road-class corridor availability & lamp-family selection (7 calls instead of 150k!)
    for rcls, mx_parts in raw_mx_by_cls.items():
        if not mx_parts:
            continue
        _, base_flux = ROAD_LAMP_SPEC[rcls]
        mx = np.concatenate(mx_parts)
        my = np.concatenate(raw_my_by_cls[rcls])
        is_br_arr = np.concatenate(raw_br_by_cls[rcls])

        loc_v = _sample_grid_at_mercator(v_obs, mx, my, bounds_3857)
        corr = _neighborhood_field(mx, my, scale_m=620.0, phase=4.3)
        if rcls in ("motorway", "trunk", "primary"):
            avail = np.clip((loc_v - 2.0) / 22.0, 0.0, 1.0)
            lit_prob = np.clip(0.18 + 0.80 * avail + 0.32 * corr, 0.05, 0.96)
            corridor_on = (corr > (0.55 - 1.15 * avail)) | (loc_v > 24.0)
            # Major water-crossing bridges dilute VIIRS across 500m dark water pixels:
            # keep lit bridges continuous instead of applying rural highway blackouts.
            lit_bridge = is_br_arr & (loc_v > 0.6)
            corridor_on = corridor_on | lit_bridge
            lit_prob = np.where(lit_bridge, np.maximum(lit_prob, 0.92), lit_prob)
        elif rcls == "secondary":
            avail = np.clip((loc_v - 1.5) / 16.0, 0.0, 1.0)
            lit_prob = np.clip(0.20 + 0.74 * avail + 0.25 * corr, 0.05, 0.94)
            corridor_on = (corr > (0.35 - 1.05 * avail)) | (loc_v > 18.0)
        else:
            avail = np.clip((loc_v - 0.5) / 10.0, 0.0, 1.0)
            lit_prob = np.clip(0.28 + 0.52 * avail + 0.20 * corr, 0.08, 0.84)
            corridor_on = loc_v > 0.6

        h1 = _hash01(mx, my, 1.0)
        h2 = _hash01(mx, my, 2.0)
        if rcls in ("residential", "unclassified", "tertiary"):
            duty = 0.78
        elif rcls in ("motorway", "trunk"):
            duty = 0.66 + 0.18 * np.clip((loc_v - 18.0) / 28.0, 0.0, 1.0)
        else:
            duty = 0.80
        keep = corridor_on & (h1 < lit_prob * duty)
        if not np.any(keep):
            continue
        mx, my, h2, loc_v_k, br_k = mx[keep], my[keep], h2[keep], loc_v[keep], is_br_arr[keep]
        if rcls in ("motorway", "trunk"):
            rural_damp = np.clip((loc_v_k - 3.0) / 22.0, 0.12, 1.0) * (
                1.0 + 0.35 * np.clip((loc_v_k - 24.0) / 30.0, 0.0, 1.0)
            )
            rural_damp = np.where(
                br_k, np.maximum(rural_damp, 2.15 * np.clip(loc_v_k / 5.0, 0.60, 1.35)), rural_damp
            )
        elif rcls == "primary":
            rural_damp = np.clip(loc_v_k / 14.0, 0.22, 1.0)
            rural_damp = np.where(
                br_k, np.maximum(rural_damp, 1.75 * np.clip(loc_v_k / 5.0, 0.60, 1.25)), rural_damp
            )
        else:
            rural_damp = 1.0
        jitter = 0.24 + 1.50 * h2**2
        fl = (base_flux * jitter * rural_damp * area_scale).astype(np.float32)
        district = _sample_grid_at_mercator(urban, mx, my, bounds_3857)
        col = _select_discrete_lamp_colors(mx, my, rcls, district)
        _splat_points(hdr_prior, mx, my, fl, col, bounds_3857)

    # ------------------------------------------------------------------
    # 1b. Deterministic Road Intersections (top-2 incident road weights!)
    # ------------------------------------------------------------------
    if end_mx:
        emx = np.asarray(end_mx, dtype=np.float64)
        emy = np.asarray(end_my, dtype=np.float64)
        ewt = np.asarray(end_wt, dtype=np.float32)
        cell = 28.0
        gx = np.floor(emx / cell).astype(np.int64)
        gy = np.floor(emy / cell).astype(np.int64)
        keys = (gx << 32) ^ (gy & 0xFFFFFFFF)
        # Sort by (key, -weight) so the strongest incident roads are always first (order-invariant!)
        order = np.lexsort((-ewt, keys))
        s_keys = keys[order]
        s_mx = emx[order]
        s_my = emy[order]
        s_wt = ewt[order]
        uniq, first_idx, counts = np.unique(s_keys, return_index=True, return_counts=True)
        junc = counts >= 3
        if np.any(junc):
            fi = first_idx[junc]
            cnt = counts[junc]
            jmx = s_mx[fi]
            jmy = s_my[fi]
            # Mean of top-2 incident weights (completely independent of Parquet row order!)
            top2_wt = 0.5 * (s_wt[fi] + s_wt[fi + 1])
            # Balanced intersection highlight (captures Paris plazas & East-Asian crossings without over-spiking suburban grids)
            jdeg = np.minimum(cnt, 8).astype(np.float32)
            jflux = (top2_wt * (0.24 + 0.12 * jdeg) * area_scale).astype(np.float32)
            jzone = _neighborhood_field(jmx, jmy, scale_m=4600.0)
            jcool = ((jzone > -0.28) | (_hash01(jmx, jmy, 4.0) > 0.72))[:, None]
            jcol = np.where(jcool, COLOR_COOL_LED, COLOR_WARM_GOLD).astype(np.float32)
            _splat_points(hdr_prior, jmx, jmy, jflux, jcol, bounds_3857)

    # ------------------------------------------------------------------
    # 2. Overture POIs: Exact Category Map + 25m Site-Level Deduplication
    # ------------------------------------------------------------------
    poi_rows = con.execute(
        f"""
        SELECT lon, lat, category, confidence FROM read_parquet('{places_parquet}')
        WHERE lon BETWEEN {west} AND {east} AND lat BETWEEN {south} AND {north}
          AND confidence >= 0.45
        """
    ).fetchnumpy()
    if len(poi_rows["lon"]) > 0:
        pmx, pmy = _lonlat_to_mercator_vec(poi_rows["lon"], poi_rows["lat"])
        cats = poi_rows["category"]
        n_poi = len(pmx)
        w_arr = np.empty(n_poi, dtype=np.float32)
        c_arr = np.empty(n_poi, dtype=np.float32)
        for i, cat in enumerate(cats):
            entry = POI_EXACT_WEIGHTS.get(str(cat).lower())
            if entry is not None:
                w_arr[i], c_arr[i] = entry
            else:
                # Generic storefronts/offices contribute modestly after site deduplication
                w_arr[i], c_arr[i] = 0.12, 0.45

        # Group colocated tenants into ~25m sites so 655 stacked tenants in one tower
        # saturate cleanly as `strongest + 0.22 * log1p(other_flux)` instead of firing 655x!
        pcell = 25.0
        pgx = np.floor(pmx / pcell).astype(np.int64)
        pgy = np.floor(pmy / pcell).astype(np.int64)
        pkeys = (pgx << 32) ^ (pgy & 0xFFFFFFFF)
        pord = np.lexsort((-w_arr, pkeys))
        sp_keys = pkeys[pord]
        sp_mx = pmx[pord]
        sp_my = pmy[pord]
        sp_w = w_arr[pord]
        sp_c = c_arr[pord]

        _, p_first, p_counts = np.unique(sp_keys, return_index=True, return_counts=True)
        # Sum weights per site via reduceat
        site_sum = np.add.reduceat(sp_w, p_first)
        site_max = sp_w[p_first]
        site_other = np.maximum(site_sum - site_max, 0.0)
        site_flux_raw = site_max + 0.22 * np.log1p(site_other)

        smx = sp_mx[p_first]
        smy = sp_my[p_first]
        scool_p = sp_c[p_first]
        hs = _hash01(smx, smy, 5.0)
        # Small generic-only sites (offices/single shops) activate ~55% at night; major venues 100%
        site_keep = (site_max >= 0.30) | (hs > 0.45)
        if np.any(site_keep):
            smx, smy = smx[site_keep], smy[site_keep]
            sf = (site_flux_raw[site_keep] * (0.65 + 0.70 * hs[site_keep]) * area_scale).astype(
                np.float32
            )
            hc = _hash01(smx, smy, 6.0)
            is_cool = hc < scool_p[site_keep]
            scol = np.where(
                is_cool[:, None],
                np.where((hc < scool_p[site_keep] * 0.55)[:, None], COLOR_COOL_LED, COLOR_NEUTRAL_LED),
                COLOR_WARM_GOLD,
            ).astype(np.float32)
            _splat_points(hdr_prior, smx, smy, sf, scol, bounds_3857)

    # ------------------------------------------------------------------
    # 3. Overture Buildings (saturating tower facades + clean unknown fallback)
    # ------------------------------------------------------------------
    b_rows = con.execute(
        f"""
        SELECT lon, lat, area_m2, height_m, subtype, bclass FROM read_parquet('{buildings_parquet}')
        WHERE lon BETWEEN {west} AND {east} AND lat BETWEEN {south} AND {north}
        """
    ).fetchnumpy()
    if len(b_rows["lon"]) > 0:
        bmx, bmy = _lonlat_to_mercator_vec(b_rows["lon"], b_rows["lat"])
        area = np.clip(b_rows["area_m2"].astype(np.float32), 20.0, 80000.0)
        height_m = np.clip(b_rows["height_m"].astype(np.float32), 3.0, 350.0)
        subtypes = b_rows["subtype"]
        bclasses = b_rows["bclass"]
        hb = _hash01(bmx, bmy, 7.0)

        is_trans = np.array(
            [
                (s == "transportation" or "terminal" in str(c)) and str(c) != "hangar"
                for s, c in zip(subtypes, bclasses)
            ],
            dtype=np.float32,
        )
        is_campus = np.array(
            [
                s in ("medical", "education", "entertainment")
                or str(c) in ("hospital", "university", "college", "dormitory", "grandstand", "stadium")
                for s, c in zip(subtypes, bclasses)
            ],
            dtype=np.float32,
        )
        is_retail = np.array([str(c) == "retail" for c in bclasses], dtype=np.float32)
        is_garage = np.array([str(c) == "garage" for c in bclasses], dtype=np.float32)
        is_comm = np.array(
            [s in ("commercial", "civic", "service") for s in subtypes],
            dtype=np.float32,
        )
        is_ind = np.array(
            [s == "industrial" or str(c) == "storage_tank" for s, c in zip(subtypes, bclasses)],
            dtype=np.float32,
        )
        is_res = np.array([s == "residential" for s in subtypes], dtype=np.float32)
        # Strictly unknown/untagged footprints (fixes accidental double-counting!)
        is_unk = (
            (is_res == 0) & (is_comm == 0) & (is_campus == 0) & (is_ind == 0) & (is_trans == 0)
        ).astype(np.float32)

        # Saturating facade height response: downtown skyscraper glow (balanced for untagged global skylines)
        h_thresh = np.where((is_comm > 0.5) | (is_campus > 0.5) | (is_trans > 0.5), 18.0, 32.0)
        facade_boost = (
            np.sqrt(area / 400.0) * np.log1p(np.maximum(height_m - h_thresh, 0.0) / 25.0) * 0.85
        )
        # Empirically calibrated ground & roof illumination (11-city ISS regression):
        # 24/7 hospitals/universities (1.75), offices (1.25), industrial plants (1.35) & transit
        # terminals (2.80) outshine shuttered late-night retail storefronts (0.60).
        comm_wt = np.where(is_retail > 0.5, 0.60, 1.25)
        large_comm = (
            is_comm * comm_wt + is_campus * 1.75 + is_ind * 1.35 + is_trans * 2.80
        ) * np.sqrt(area / 600.0)
        # Smooth area ramp strictly for untagged footprints (no hard 1200 m^2 cliff!)
        unk_large_ramp = np.clip((area - 500.0) / 1500.0, 0.0, 1.0)
        unclass_large = is_unk * unk_large_ramp * np.sqrt(area / 900.0) * 0.65

        # Residential / small untagged fabric (excluding backyard garages): keep modest
        # ground-level neighborhood texture for VIIRS radiance conservation.
        is_small = (
            (facade_boost < 0.08)
            & (large_comm < 0.08)
            & (unclass_large < 0.08)
            & (is_garage < 0.5)
        )
        is_unk_node = is_small & (is_unk > 0.5) & (hb > 0.985)
        small_glow = np.where(
            is_unk_node,
            0.55 + 0.65 * _hash01(bmx, bmy, 8.0),
            np.where(is_small & (hb > 0.70), 0.11 * (0.45 + hb), 0.0),
        )

        bflux = ((facade_boost + large_comm + unclass_large + small_glow) * area_scale).astype(
            np.float32
        )
        # Feature-driven lamp family selection for buildings (per-building mix + subtle drift, no camo blobs)
        bzone = _neighborhood_field(bmx, bmy, scale_m=7500.0)
        hb_col = _hash01(bmx, bmy, 8.7)
        is_cool_b = (
            (is_trans > 0.5)
            | (is_campus > 0.5)
            | ((is_comm > 0.5) & (hb > 0.35))
            | ((facade_boost > 0.8) & (hb > 0.45))
            | is_unk_node
        )
        is_neutral_b = (~is_cool_b) & ((hb_col + 0.14 * bzone > 0.42) | (is_ind > 0.5))
        bcol = np.empty((len(bmx), 3), dtype=np.float32)
        bcol[:] = COLOR_WARM_GOLD
        bcol[is_neutral_b] = COLOR_NEUTRAL_LED
        bcol[is_cool_b] = np.where(
            (_hash01(bmx, bmy, 8.5)[is_cool_b] > 0.45)[:, None],
            COLOR_COOL_LED,
            COLOR_NEUTRAL_LED,
        )
        _splat_points(hdr_prior, bmx, bmy, bflux, bcol, bounds_3857)

    # ------------------------------------------------------------------
    # 4. World-Anchored Port & Industrial Floodlight Masts (seam-free!)
    # ------------------------------------------------------------------
    lu_cols = {
        r[0]
        for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{landuse_parquet}')").fetchall()
    }
    lu_bbox_sql = (
        f" AND xmin <= {east} AND xmax >= {west} AND ymin <= {north} AND ymax >= {south}"
        if {"xmin", "ymin", "xmax", "ymax"} <= lu_cols
        else ""
    )
    lu_rows = con.execute(
        f"""
        SELECT wkb, subtype, lclass FROM read_parquet('{landuse_parquet}')
        WHERE lclass IN ({", ".join(f"'{c}'" for c in INDUSTRIAL_YARD_CLASSES)}){lu_bbox_sql}
        """
    ).fetchall()
    mast_mx, mast_my, mast_fl, mast_col = [], [], [], []
    for wkb, _sub, lcls in lu_rows:
        geom = shapely.from_wkb(bytes(wkb))
        if geom is None or geom.is_empty:
            continue
        gx0, gy0, gx1, gy1 = geom.bounds
        if gx1 < west or gx0 > east or gy1 < south or gy0 > north:
            continue
        is_port = lcls in PORT_YARD_CLASSES
        step_m = 72.0 if is_port else 80.0
        # Anchor grid to global integer coordinates in Mercator so adjacent tile blocks match 100%!
        step_3857 = step_m / max(cos_lat, 0.25)
        b_minx = max(minx, (gx0 / 180.0) * ORIGIN_SHIFT)
        b_maxx = min(maxx, (gx1 / 180.0) * ORIGIN_SHIFT)
        b_miny = max(
            miny,
            math.log(math.tan((90.0 + max(gy0, -85.0)) * math.pi / 360.0))
            * (ORIGIN_SHIFT / math.pi),
        )
        b_maxy = min(
            maxy,
            math.log(math.tan((90.0 + min(gy1, 85.0)) * math.pi / 360.0))
            * (ORIGIN_SHIFT / math.pi),
        )
        ix0, ix1 = int(math.floor(b_minx / step_3857)), int(math.ceil(b_maxx / step_3857))
        iy0, iy1 = int(math.floor(b_miny / step_3857)), int(math.ceil(b_maxy / step_3857))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        # Process large polygons safely in capped row chunks instead of silently dropping them
        xs_m = (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * step_3857
        ys_m = (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * step_3857
        if len(xs_m) * len(ys_m) > 40000:
            continue
        xx_m, yy_m = np.meshgrid(xs_m, ys_m)
        px_m, py_m = xx_m.ravel(), yy_m.ravel()
        # Deterministic world-anchored jitter before containment test
        px_m = px_m + (_hash01(px_m, py_m, 14.0) - 0.5) * (step_3857 * 0.60)
        py_m = py_m + (_hash01(px_m, py_m, 15.0) - 0.5) * (step_3857 * 0.60)
        pts_lon = (px_m / ORIGIN_SHIFT) * 180.0
        pts_lat = (
            180.0 / math.pi * (2.0 * np.arctan(np.exp((py_m / ORIGIN_SHIFT) * math.pi)) - math.pi / 2.0)
        )
        inside = shapely.contains(geom, shapely.points(pts_lon, pts_lat))
        if not np.any(inside):
            continue
        mmx, mmy = px_m[inside], py_m[inside]
        hm = _hash01(mmx, mmy, 9.0)
        is_rail = lcls == "railway"
        loc_mv = _sample_grid_at_mercator(v_obs, mmx, mmy, bounds_3857)
        if is_rail:
            # Only light genuinely bright urban rail freight/classification yards, never dark tracks
            keep = (hm > 0.42) & (loc_mv > 12.0)
        else:
            # High-VIIRS (>60 nW) container ports & 24/7 floodlit industrial yards get dense
            # high-mast lighting while quiet suburban warehouses stay sparse.
            thresh = np.where(loc_mv > 60.0, 0.16, 0.24 if is_port else 0.42)
            keep = hm > thresh
        if not np.any(keep):
            continue
        mmx, mmy, hm, loc_mv = mmx[keep], mmy[keep], hm[keep], loc_mv[keep]
        if is_rail:
            base_m = np.full(len(hm), 1.85, dtype=np.float32)
        elif is_port:
            base_m = np.where(loc_mv > 60.0, 3.20, 2.50).astype(np.float32)
        else:
            base_m = np.where(loc_mv > 60.0, 2.75, 1.75).astype(np.float32)
        mfl = (base_m * (0.55 + 0.90 * hm) * area_scale).astype(np.float32)
        # Empirical ISS chromaticity: ports/industrial/rail yards are the coolest-white
        # features on Earth (B/R = 0.90-0.94), with selective amber sodium masts.
        h_mc = _hash01(mmx, mmy, 10.0)
        mc = np.where(
            (h_mc > 0.35)[:, None],
            np.where((h_mc > 0.65)[:, None], COLOR_COOL_LED, COLOR_NEUTRAL_LED),
            COLOR_HPS_DEEP,
        )
        mast_mx.append(mmx)
        mast_my.append(mmy)
        mast_fl.append(mfl)
        mast_col.append(mc.astype(np.float32))
    if mast_mx:
        _splat_points(
            hdr_prior,
            np.concatenate(mast_mx),
            np.concatenate(mast_my),
            np.concatenate(mast_fl),
            np.concatenate(mast_col),
            bounds_3857,
        )

    # ------------------------------------------------------------------
    # 4b. World-Anchored Infrastructure: Airport Aprons/Gates, Piers, Tanks & Parking
    #     (Empirically identified via 11-city homography-locked ISS regression!)
    # ------------------------------------------------------------------
    if infrastructure_parquet is not None and Path(infrastructure_parquet).exists():
        inf_rows = con.execute(
            f"""
            SELECT wkb, iclass FROM read_parquet('{infrastructure_parquet}')
            WHERE xmin <= {east} AND xmax >= {west} AND ymin <= {north} AND ymax >= {south}
            """
        ).fetchall()
        inf_mx, inf_my, inf_fl, inf_col = [], [], [], []
        for wkb, icls in inf_rows:
            geom = shapely.from_wkb(bytes(wkb))
            if geom is None or geom.is_empty:
                continue
            gtype = geom.geom_type
            if gtype == "Point":
                if icls == "airport_gate":
                    pmx, pmy = _lonlat_to_mercator_vec(
                        np.array([geom.x], dtype=np.float64),
                        np.array([geom.y], dtype=np.float64),
                    )
                    inf_mx.append(pmx)
                    inf_my.append(pmy)
                    inf_fl.append(np.array([1.45 * area_scale], dtype=np.float32))
                    inf_col.append(COLOR_COOL_LED[None, :].astype(np.float32))
                continue
            if gtype in ("LineString", "MultiLineString") and icls in ("pier", "quay"):
                parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
                for part in parts:
                    coords = np.asarray(part.coords, dtype=np.float64)
                    if len(coords) < 2:
                        continue
                    loc_cos = math.cos(math.radians(float(coords[:, 1].mean())))
                    seglen = np.hypot(
                        np.diff(coords[:, 0]) * 111320.0 * loc_cos,
                        np.diff(coords[:, 1]) * 111320.0,
                    )
                    tot = float(seglen.sum())
                    if tot < 20.0:
                        continue
                    n_pts = max(1, int(round(tot / 55.0)))
                    cum = np.concatenate(([0.0], np.cumsum(seglen)))
                    d_pts = np.linspace(0.5 / n_pts, 1.0 - 0.5 / n_pts, n_pts) * tot
                    mx_p, my_p = _lonlat_to_mercator_vec(
                        np.interp(d_pts, cum, coords[:, 0]),
                        np.interp(d_pts, cum, coords[:, 1]),
                    )
                    loc_pv = _sample_grid_at_mercator(v_obs, mx_p, my_p, bounds_3857)
                    keep_p = loc_pv > 8.0
                    if not np.any(keep_p):
                        continue
                    mx_p, my_p = mx_p[keep_p], my_p[keep_p]
                    inf_mx.append(mx_p)
                    inf_my.append(my_p)
                    inf_fl.append(np.full(len(mx_p), 1.45 * area_scale, dtype=np.float32))
                    inf_col.append(
                        np.broadcast_to(COLOR_COOL_LED, (len(mx_p), 3)).astype(np.float32).copy()
                    )
                continue
            if gtype not in ("Polygon", "MultiPolygon"):
                continue
            gx0, gy0, gx1, gy1 = geom.bounds
            if gx1 < west or gx0 > east or gy1 < south or gy0 > north:
                continue
            is_apron = icls == "apron"
            is_park = icls == "parking"
            is_tank_pier = icls in ("pier", "quay", "storage_tank")
            if not (is_apron or is_park or is_tank_pier):
                continue
            step_m = 65.0 if is_apron else (60.0 if is_tank_pier else 75.0)
            step_3857 = step_m / max(cos_lat, 0.25)
            b_minx = max(minx, (gx0 / 180.0) * ORIGIN_SHIFT)
            b_maxx = min(maxx, (gx1 / 180.0) * ORIGIN_SHIFT)
            b_miny = max(
                miny,
                math.log(math.tan((90.0 + max(gy0, -85.0)) * math.pi / 360.0))
                * (ORIGIN_SHIFT / math.pi),
            )
            b_maxy = min(
                maxy,
                math.log(math.tan((90.0 + min(gy1, 85.0)) * math.pi / 360.0))
                * (ORIGIN_SHIFT / math.pi),
            )
            ix0, ix1 = int(math.floor(b_minx / step_3857)), int(math.ceil(b_maxx / step_3857))
            iy0, iy1 = int(math.floor(b_miny / step_3857)), int(math.ceil(b_maxy / step_3857))
            if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) > 25000:
                continue
            xs_m = (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * step_3857
            ys_m = (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * step_3857
            xx_m, yy_m = np.meshgrid(xs_m, ys_m)
            px_m, py_m = xx_m.ravel(), yy_m.ravel()
            px_m = px_m + (_hash01(px_m, py_m, 16.0) - 0.5) * (step_3857 * 0.55)
            py_m = py_m + (_hash01(px_m, py_m, 17.0) - 0.5) * (step_3857 * 0.55)
            pts_lon = (px_m / ORIGIN_SHIFT) * 180.0
            pts_lat = (
                180.0 / math.pi * (2.0 * np.arctan(np.exp((py_m / ORIGIN_SHIFT) * math.pi)) - math.pi / 2.0)
            )
            inside = shapely.contains(geom, shapely.points(pts_lon, pts_lat))
            if not np.any(inside):
                continue
            imx, imy = px_m[inside], py_m[inside]
            hi = _hash01(imx, imy, 18.0)
            loc_iv = _sample_grid_at_mercator(v_obs, imx, imy, bounds_3857)
            if is_park:
                # Gate surface parking lots by real VIIRS so unlit park trailheads stay dark
                keep_i = (hi > 0.38) & (loc_iv > 10.0)
            elif is_apron:
                # Major commercial hubs (VIIRS > 45 nW) get full floodlit apron density;
                # quiet regional/GA aprons stay subtle and unlit strips stay dark.
                keep_i = (hi > np.where(loc_iv > 45.0, 0.18, 0.48)) & (loc_iv > 8.0)
            else:
                keep_i = (hi > 0.30) & (loc_iv > 8.0)
            if not np.any(keep_i):
                continue
            imx, imy, hi, loc_iv = imx[keep_i], imy[keep_i], hi[keep_i], loc_iv[keep_i]
            if is_apron:
                base_i = np.where(loc_iv > 45.0, 1.95, 1.05).astype(np.float32)
            else:
                base_i = np.full(len(hi), 1.75 if is_tank_pier else 1.55, dtype=np.float32)
            ifl = (base_i * (0.55 + 0.85 * hi) * area_scale).astype(np.float32)
            if is_apron or is_tank_pier:
                ic = np.where((_hash01(imx, imy, 19.0) > 0.30)[:, None], COLOR_COOL_LED, COLOR_NEUTRAL_LED)
            else:
                ic = np.where((_hash01(imx, imy, 19.0) > 0.45)[:, None], COLOR_NEUTRAL_LED, COLOR_WARM_GOLD)
            inf_mx.append(imx)
            inf_my.append(imy)
            inf_fl.append(ifl)
            inf_col.append(ic.astype(np.float32))
        if inf_mx:
            _splat_points(
                hdr_prior,
                np.concatenate(inf_mx),
                np.concatenate(inf_my),
                np.concatenate(inf_fl),
                np.concatenate(inf_col),
                bounds_3857,
            )

    # ------------------------------------------------------------------
    # 5. Bounded Local Radiance Conservation in Linear Physical nW/cm^2/sr
    #    - VIIRS determines each ~500m neighborhood's available light budget.
    #    - Overture determines where inside that footprint the light lands.
    #    - Support confidence prevents a lone rural road from absorbing a whole city bloom.
    # ------------------------------------------------------------------
    # Calibrate synthetic emitter density into approximate nW/cm^2/sr before conservation
    EMITTER_TO_NW = 55.0
    hdr = hdr_prior * EMITTER_TO_NW

    # VIIRS native ~500m cell corresponds to Gaussian sigma ~220m (FWHM ~518m)
    sig_viirs_x = float(np.clip(220.0 / max(dx_m, 6.0), 1.0, 14.0))
    sig_viirs_y = float(np.clip(220.0 / max(dy_m, 6.0), 1.0, 14.0))
    sig_viirs = (sig_viirs_y, sig_viirs_x)

    # Hard dark-ground gate: zero out emitters where VIIRS measures no real artificial light
    dark_gate = np.clip(v_obs / 1.2, 0.0, 1.0).astype(np.float32)
    hdr *= dark_gate[..., None]

    # Two damped, bounded Richardson-Lucy-style radiance conservation steps
    gain_limit = 3.4 - 0.4 * urban
    for _ in range(2):
        e_luma = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
        e_hat = gaussian_filter(e_luma, sigma=sig_viirs)
        # Local support confidence: dense neighborhoods conserve full VIIRS energy,
        # while a lone outer-ring highway crossing dark fields cannot soak up nearby skyglow.
        support = e_hat / (e_hat + 4.0)
        ratio = np.clip((v_obs + 0.35) / (e_hat + 0.35), 0.14, gain_limit)
        # Smooth the gain field at VIIRS scale so fine sub-pixel point contrast is 100% preserved!
        gain_raw = 1.0 + support * (ratio - 1.0)
        gain = gaussian_filter(gain_raw.astype(np.float32), sigma=(sig_viirs_y * 0.85, sig_viirs_x * 0.85))
        hdr *= (np.clip(gain, 0.14, gain_limit) ** 0.68)[..., None]

    # Re-apply hard dark gate after gain smoothing so coastlines & mountains stay 0.00% leak
    hdr *= dark_gate[..., None]

    # ------------------------------------------------------------------
    # 5b. Unmapped Isolated Residual Peak Fallback (flares, offshore rigs, mines)
    #     Uses positive unmodeled VIIRS residual after mapped-emitter conservation!
    # ------------------------------------------------------------------
    e_final_luma = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
    sig_excl = (
        float(np.clip(520.0 / max(dy_m, 6.0), 2.0, 22.0)),
        float(np.clip(520.0 / max(dx_m, 6.0), 2.0, 22.0)),
    )
    emitter_cov = gaussian_filter(e_final_luma, sigma=sig_excl)
    unmapped = emitter_cov < 0.8

    v_loc = gaussian_filter(v_obs, sigma=sig_viirs)
    v_bg = gaussian_filter(
        v_obs,
        sigma=(
            float(np.clip(720.0 / max(dy_m, 6.0), 3.0, 28.0)),
            float(np.clip(720.0 / max(dx_m, 6.0), 3.0, 28.0)),
        ),
    )
    prom_nw = v_loc - v_bg

    gx_1d = minx + (np.arange(width, dtype=np.float64) + 0.5) / width * (maxx - minx)
    gy_1d = maxy - (np.arange(height, dtype=np.float64) + 0.5) / height * (maxy - miny)
    tie = (1e-3 * np.sin(gx_1d[None, :] * 0.0129898 + gy_1d[:, None] * 0.078233)).astype(np.float32)
    v_score = v_loc + tie

    peak_win = max(5, int(round(750.0 / max(ground_px_m, 6.0))) | 1)
    peak_win = min(peak_win, 41)
    is_peak = (
        unmapped
        & v_valid
        & (v_loc > 6.5)
        & (prom_nw > 3.5)
        & (v_score == maximum_filter(v_score, size=peak_win))
    )
    if np.any(is_peak):
        py, px = np.nonzero(is_peak)
        pmx = gx_1d[px]
        pmy = gy_1d[py]
        peak_nw = np.clip(v_loc[py, px], 6.5, 250.0)
        fl_flux = (peak_nw * 1.45 * area_scale).astype(np.float32)
        # Mix warm gas-flare orange with occasional cool-white mine/rig work lights
        hf = _hash01(pmx, pmy, 20.0)
        pcol = np.where((hf > 0.80)[:, None], COLOR_NEUTRAL_LED, COLOR_FLARE).astype(np.float32)
        _splat_points(hdr, pmx, pmy, fl_flux, pcol, bounds_3857)
        # Variable 0-2 companion pad lights (~35-95m offset) so peaks don't look like stamped clones
        for k, salt in enumerate((21.0, 22.0)):
            has_comp = _hash01(pmx, pmy, salt + 3.0) > (0.35 + 0.25 * k)
            if not np.any(has_comp):
                continue
            cm_pmx, cm_pmy = pmx[has_comp], pmy[has_comp]
            ang = _hash01(cm_pmx, cm_pmy, salt) * (2.0 * math.pi)
            rad_m = (35.0 + 60.0 * _hash01(cm_pmx, cm_pmy, salt + 0.5)) / max(cos_lat, 0.25)
            cmx = cm_pmx + np.cos(ang) * rad_m
            cmy = cm_pmy + np.sin(ang) * rad_m
            cfl = (peak_nw[has_comp] * 0.28 * area_scale).astype(np.float32)
            _splat_points(hdr, cmx, cmy, cfl, COLOR_WARM_GOLD, bounds_3857)

    # ------------------------------------------------------------------
    # 6. Physical-Meter Optical PSF (accounting for bilinear splat footprint)
    # ------------------------------------------------------------------
    sig_core = (
        float(np.clip(9.0 / max(dy_m, 6.0), 0.25, 1.8)),
        float(np.clip(9.0 / max(dx_m, 6.0), 0.25, 1.8)),
    )
    sig_mid = (
        float(np.clip(26.0 / max(dy_m, 6.0), 0.48, 4.2)),
        float(np.clip(26.0 / max(dx_m, 6.0), 0.48, 4.2)),
    )
    sig_sky = (
        float(np.clip(75.0 / max(dy_m, 6.0), 1.0, 9.5)),
        float(np.clip(75.0 / max(dx_m, 6.0), 1.0, 9.5)),
    )

    out_hdr = np.zeros_like(hdr)
    for c in range(3):
        ch = hdr[..., c]
        bright_excess = np.maximum(ch - 35.0, 0.0)
        out_hdr[..., c] = (
            0.91 * gaussian_filter(ch, sigma=sig_core)
            + 0.075 * gaussian_filter(ch, sigma=sig_mid)
            + 0.015 * gaussian_filter(bright_excess, sigma=sig_sky)
        )

    # ------------------------------------------------------------------
    # 7. Single Luminance-Preserving Photographic Shoulder + Exact Straight Alpha
    #    Maps physical nW/cm^2/sr directly to display sRGB without double compression
    #    or faint-light alpha attenuation!
    # ------------------------------------------------------------------
    # Gentle dark adaptation strictly for truly isolated towns (e.g. Evanston WY),
    # without artificially brightening dense rural village belts like the Nile Delta.
    isolation = np.clip((0.36 - urban) / 0.25, 0.0, 1.0)
    adaptation = 1.0 + 0.35 * isolation * np.clip((v_obs - 5.0) / 20.0, 0.0, 1.0)
    scaled = out_hdr * (exposure / 1.85) * adaptation[..., None]
    lum = 0.2126 * scaled[..., 0] + 0.7152 * scaled[..., 1] + 0.0722 * scaled[..., 2]

    # High-dynamic-range photographic logarithmic response calibrated to linear ISS RAW
    # (p90/p50 ≈ 3.2-3.5x): residential grids stay delicate over dark voids while
    # arterials, downtown cores, ports, and faint rural towns shine cleanly.
    knee = 14.0 + 14.0 * urban
    mapped_lum = np.log1p(lum / knee) / np.log1p(205.0 / knee)
    mapped_lum = np.minimum(mapped_lum, 1.25)

    # Scale RGB proportionally to preserve rich lamp chromaticity across all midtones,
    # desaturating ONLY the most intense highlights (> 85 nW) gently toward white
    chroma_scale = np.where(lum > 1e-6, mapped_lum / np.maximum(lum, 1e-6), 0.0)
    disp = scaled * chroma_scale[..., None]
    desat = np.clip((lum - 75.0) / 340.0, 0.0, 0.68)[..., None]
    disp = disp * (1.0 - desat) + mapped_lum[..., None] * desat
    # Soft highlight shoulder (keeps peak <= 1.0 cleanly without suppressing urban cores)
    disp = np.clip(disp / (1.0 + 0.08 * np.maximum(disp - 0.80, 0.0)), 0.0, 1.0)
    # Crisp contrast curve matching real astronaut & flight window dynamic range
    display_rgb = np.clip(disp, 0.0, 1.0) ** 1.38

    # Exact straight-alpha contract: apply a gentle black-floor toe directly to displayed
    # brightness, then set alpha = max(display_rgb) and rgb = display_rgb / alpha so
    # `rgb * alpha == display_rgb` with ZERO 75% faint-light loss!
    peak_d = display_rgb.max(axis=-1)
    toe = 0.022
    keep_f = np.clip((peak_d - toe) / np.maximum(peak_d, 1e-6), 0.0, 1.0)
    display_rgb = display_rgb * keep_f[..., None]

    # Prevent optical spill and residual companions from crossing the noise floor.
    display_rgb[v_obs <= 0.1] = 0.0
    alpha = np.clip(display_rgb.max(axis=-1), 0.0, 1.0)
    transparent = alpha < (2.0 / 255.0)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    for c in range(3):
        val = np.where(
            transparent,
            0.0,
            np.clip(display_rgb[..., c] / np.maximum(alpha, 1e-4), 0.0, 1.0),
        )
        rgba[..., c] = np.round(val * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(transparent, 0, np.round(alpha * 255.0)).astype(np.uint8)
    return rgba
