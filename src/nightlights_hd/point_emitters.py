"""Physically-based discrete point-emitter night-light synthesis.

Renders cities as discrete light sources in linear HDR RGB with realistic lamp
color temperatures (2200K sodium, 3000K warm LED/commercial, 5000K cool LED /
metal halide), modulated by VIIRS Black Marble radiance, convolved with a
scale-invariant 3-scale optical/atmospheric PSF, and finished with filmic
per-channel highlight rolloff.
"""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, maximum_filter

from .tiling import ORIGIN_SHIFT, ground_resolution_m

# Linear RGB lamp color temperatures (calibrated against 2018-2025 airplane night photos & ISS-73)
COLOR_SODIUM = np.array([1.00, 0.44, 0.08], dtype=np.float32)  # 2200K HPS orange-amber
COLOR_WARM_GOLD = np.array([1.00, 0.66, 0.24], dtype=np.float32)  # 2800K warm gold / LED
COLOR_NEUTRAL_WHITE = np.array([1.00, 0.85, 0.64], dtype=np.float32)  # 3500K warm-neutral LED
COLOR_COOL_LED = np.array([0.86, 0.95, 1.00], dtype=np.float32)  # 5200K cool LED / commercial

ROAD_LAMP_SPEC: dict[str, tuple[float, float, np.ndarray]] = {
    # class: (spacing_m, flux, base_color) — high arterial-to-residential contrast ratio
    # matches real 10k-38k ft airplane imagery where residential interiors stay 70-85% dark.
    "motorway": (34.0, 1.15, COLOR_WARM_GOLD),
    "trunk": (32.0, 1.10, COLOR_WARM_GOLD),
    "primary": (28.0, 1.05, COLOR_NEUTRAL_WHITE),
    "secondary": (38.0, 0.56, COLOR_WARM_GOLD),
    "tertiary": (52.0, 0.25, COLOR_SODIUM * 0.65 + COLOR_WARM_GOLD * 0.35),
    "residential": (64.0, 0.13, COLOR_SODIUM * 0.85 + COLOR_WARM_GOLD * 0.15),
    "unclassified": (80.0, 0.08, COLOR_SODIUM),
}

INDUSTRIAL_YARD_CLASSES = ("port", "harbour", "terminal", "industrial", "works", "railway")


def _led_zone(mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Smooth spatial [0, 1] field (~2.5 km scale) modeling real-world LED vs. HPS neighborhoods."""
    s1 = np.sin(mx * (2.0 * math.pi / 4800.0) + 0.7) * np.cos(my * (2.0 * math.pi / 4300.0) - 0.4)
    s2 = np.sin((mx + my) * (2.0 * math.pi / 2600.0) + 1.9) * 0.5
    return np.clip(0.50 + 0.45 * s1 + 0.25 * s2, 0.0, 1.0).astype(np.float32)


def _lonlat_to_mercator_vec(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat_c = np.clip(lat, -85.05112878, 85.05112878)
    mx = lon * (ORIGIN_SHIFT / 180.0)
    my = np.log(np.tan((90.0 + lat_c) * (math.pi / 360.0))) * (ORIGIN_SHIFT / math.pi)
    return mx, my


def _hash01(xs: np.ndarray, ys: np.ndarray, salt: float = 1.0) -> np.ndarray:
    """Fast deterministic pseudo-random [0, 1) hash from Mercator coordinates."""
    v = np.sin(xs * 0.00129898 + ys * 0.0078233 + salt * 37.719) * 43758.5453
    return (v - np.floor(v)).astype(np.float32)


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


def render_point_emitters(
    bounds_3857: tuple[float, float, float, float],
    width: int,
    height: int,
    viirs: np.ndarray,
    buildings_parquet: Path,
    places_parquet: Path,
    roads_parquet: Path,
    landuse_parquet: Path,
    exposure: float = 1.85,
) -> np.ndarray:
    """Render physically-based discrete night lights as uint8 RGBA (height, width, 4)."""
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

    center_lat = (south + north) / 2.0
    cos_lat = math.cos(math.radians(center_lat))
    px_m_3857 = (maxx - minx) / width
    ground_px_m = px_m_3857 * cos_lat

    # Physical flux scaling inversely proportional to pixel area (calibrated at ~30m / z12)
    area_scale = (30.0 / max(ground_px_m, 6.0)) ** 1.55

    hdr = np.zeros((height, width, 3), dtype=np.float32)
    road_hdr = np.zeros((height, width, 3), dtype=np.float32)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    deg_m_lat = 111320.0
    deg_m_lon = 111320.0 * cos_lat

    # 1. Discrete jittered streetlamps + intersections along Overture roads
    road_cols = {
        r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{roads_parquet}')").fetchall()
    }
    if {"xmin", "ymin", "xmax", "ymax"} <= road_cols:
        road_rows = con.execute(
            f"""
            SELECT wkb, class FROM read_parquet('{roads_parquet}')
            WHERE xmin <= {east} AND xmax >= {west} AND ymin <= {north} AND ymax >= {south}
            """
        ).fetchall()
    else:
        road_rows = con.execute(f"SELECT wkb, class FROM read_parquet('{roads_parquet}')").fetchall()

    lamp_mx_list: list[np.ndarray] = []
    lamp_my_list: list[np.ndarray] = []
    lamp_fl_list: list[np.ndarray] = []
    lamp_col_list: list[np.ndarray] = []
    end_mx: list[float] = []
    end_my: list[float] = []
    end_wt: list[float] = []

    for wkb, rcls in road_rows:
        spec = ROAD_LAMP_SPEC.get(rcls)
        if spec is None:
            continue
        spacing_m, base_flux, base_col = spec
        geom = shapely.from_wkb(bytes(wkb))
        if geom is None or geom.is_empty:
            continue
        gx0, gy0, gx1, gy1 = geom.bounds
        if gx1 < west or gx0 > east or gy1 < south or gy0 > north:
            continue
        lines = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        for line in lines:
            coords = np.asarray(line.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            mx_e, my_e = _lonlat_to_mercator_vec(coords[[0, -1], 0], coords[[0, -1], 1])
            for k in (0, 1):
                end_mx.append(float(mx_e[k]))
                end_my.append(float(my_e[k]))
                end_wt.append(base_flux)

            d = np.diff(coords, axis=0)
            seg_len = np.hypot(d[:, 0] * deg_m_lon, d[:, 1] * deg_m_lat)
            cum = np.concatenate([[0.0], np.cumsum(seg_len)])
            total_m = float(cum[-1])
            if total_m < 8.0:
                continue

            n_lamps = max(1, int(round(total_m / spacing_m)))
            base_d = np.linspace(0.5 / n_lamps, 1.0 - 0.5 / n_lamps, n_lamps) * total_m
            # Deterministic along-segment positional jitter (±36% of spacing) eliminates
            # robotic dashed-line cadence when zoomed in to 10 km!
            lons_raw = np.interp(base_d, cum, coords[:, 0])
            lats_raw = np.interp(base_d, cum, coords[:, 1])
            mx_raw, my_raw = _lonlat_to_mercator_vec(lons_raw, lats_raw)
            h_pos = _hash01(mx_raw, my_raw, 11.0)
            jittered_d = np.clip(base_d + (h_pos - 0.5) * spacing_m * 0.72, 0.0, total_m)

            lons = np.interp(jittered_d, cum, coords[:, 0])
            lats = np.interp(jittered_d, cum, coords[:, 1])
            mx, my = _lonlat_to_mercator_vec(lons, lats)

            # Subtle lateral scatter (±5m on local streets, simulating alternating pole sides & porch lights)
            if rcls in ("residential", "tertiary", "secondary"):
                lat_jit = 6.0 / max(cos_lat, 0.25)
                mx = mx + (_hash01(mx, my, 12.0) - 0.5) * lat_jit
                my = my + (_hash01(mx, my, 13.0) - 0.5) * lat_jit

            h1 = _hash01(mx, my, 1.0)
            h2 = _hash01(mx, my, 2.0)
            dropout = 0.36 if rcls == "residential" else (0.20 if rcls == "tertiary" else 0.08)
            keep = h1 >= dropout
            if not np.any(keep):
                continue
            mx, my, h2 = mx[keep], my[keep], h2[keep]
            jitter = 0.42 + 1.15 * h2
            fl = (base_flux * jitter * area_scale).astype(np.float32)

            # Spatially coherent LED vs. sodium neighborhoods (matches real airplane & ISS-73 shots)
            lz = _led_zone(mx, my)[:, None]
            if rcls in ("primary", "trunk", "motorway"):
                led_w = np.clip(0.22 + 0.52 * lz, 0.0, 1.0)
                col = (1.0 - led_w) * COLOR_WARM_GOLD + led_w * COLOR_NEUTRAL_WHITE
                cool_mask = _hash01(mx, my, 3.0) > 0.78
                col[cool_mask] = COLOR_COOL_LED * 0.70 + COLOR_NEUTRAL_WHITE * 0.30
            elif rcls == "secondary":
                led_w = np.clip(0.15 + 0.65 * lz, 0.0, 1.0)
                col = (1.0 - led_w) * COLOR_SODIUM + led_w * COLOR_NEUTRAL_WHITE
            else:
                # Subtle neighborhood-level LED conversion while keeping classic amber-gold streets
                led_w = np.clip((lz - 0.52) / 0.45, 0.0, 0.68)
                col = (1.0 - led_w) * base_col + led_w * COLOR_NEUTRAL_WHITE

            lamp_mx_list.append(mx)
            lamp_my_list.append(my)
            lamp_fl_list.append(fl)
            lamp_col_list.append(col)

    if lamp_mx_list:
        _splat_points(
            road_hdr,
            np.concatenate(lamp_mx_list),
            np.concatenate(lamp_my_list),
            np.concatenate(lamp_fl_list),
            np.concatenate(lamp_col_list),
            bounds_3857,
        )

    # 1b. Road Intersections (traffic signals, crosswalk floods, corner plazas)
    if end_mx:
        emx = np.asarray(end_mx, dtype=np.float64)
        emy = np.asarray(end_my, dtype=np.float64)
        ewt = np.asarray(end_wt, dtype=np.float32)
        cell = 28.0
        gx = np.floor(emx / cell).astype(np.int64)
        gy = np.floor(emy / cell).astype(np.int64)
        keys = (gx << 32) ^ (gy & 0xFFFFFFFF)
        _, idx, counts = np.unique(keys, return_index=True, return_counts=True)
        junc = counts >= 3
        if np.any(junc):
            jmx = emx[idx[junc]]
            jmy = emy[idx[junc]]
            jdeg = np.minimum(counts[junc], 8).astype(np.float32)
            jflux = (ewt[idx[junc]] * (0.45 + 0.22 * jdeg) * area_scale).astype(np.float32)
            jcool = (_hash01(jmx, jmy, 4.0) > 0.65).astype(np.float32)[:, None]
            jcol = (1.0 - jcool) * COLOR_WARM_GOLD + jcool * (
                COLOR_COOL_LED * 0.75 + COLOR_WARM_GOLD * 0.25
            )
            _splat_points(hdr, jmx, jmy, jflux, jcol, bounds_3857)

    # 2. Overture Commercial POIs (storefronts, gas stations, plazas, hotels, terminals)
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
        h_poi = _hash01(pmx, pmy, 5.0)
        bright_kw = (
            "gas",
            "fuel",
            "airport",
            "terminal",
            "hotel",
            "hospital",
            "mall",
            "shopping",
            "stadium",
            "supermarket",
            "restaurant",
            "bar",
            "theater",
            "port",
            "marina",
        )
        is_bright = np.array(
            [any(k in str(c).lower() for k in bright_kw) for c in cats], dtype=np.float32
        )
        pflux = ((0.22 + 0.95 * is_bright) * (0.6 + 0.8 * h_poi) * area_scale).astype(np.float32)
        cool_mix = np.clip(0.18 + 0.58 * is_bright + 0.18 * _hash01(pmx, pmy, 6.0), 0.0, 1.0)[
            :, None
        ]
        pcol = (1.0 - cool_mix) * COLOR_WARM_GOLD + cool_mix * COLOR_COOL_LED
        _splat_points(hdr, pmx, pmy, pflux, pcol, bounds_3857)

    # 3. Overture Buildings (skyscrapers, airport terminals, commercial/industrial vs dim homes)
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
                s == "transportation" or "terminal" in str(c) or "hangar" in str(c)
                for s, c in zip(subtypes, bclasses)
            ],
            dtype=np.float32,
        )
        is_comm = np.array(
            [s in ("commercial", "civic", "entertainment", "service") for s in subtypes],
            dtype=np.float32,
        )
        is_ind = np.array([s == "industrial" for s in subtypes], dtype=np.float32)
        is_res = np.array([s == "residential" for s in subtypes], dtype=np.float32)

        tall_boost = np.clip((height_m - 16.0) / 35.0, 0.0, 6.0) ** 1.35 * np.sqrt(area / 400.0)
        large_comm = (is_comm * 1.65 + is_ind * 1.15 + is_trans * 4.8) * np.sqrt(area / 600.0)
        unclass_large = (
            ((is_res == 0) & (area > 1200.0)).astype(np.float32) * np.sqrt(area / 1000.0) * 0.75
        )
        # Residential roofs are dark from aircraft; only ~14% of homes show a faint yard/porch dot.
        # In developing regions where Open Buildings footprints lack subtype/POI tags ('unknown'),
        # a heavy-tailed 1.2% sparkle models real corner shops, mosques, plazas, and market stalls
        # so dense villages read as crisp pinpoint clusters without snowing over megacities.
        is_small = (tall_boost < 0.1) & (large_comm < 0.1) & (unclass_large < 0.1)
        is_unclass_spark = is_small & (is_res == 0) & (hb > 0.988)
        res_glow = np.where(
            is_unclass_spark,
            0.70 + 0.85 * _hash01(bmx, bmy, 8.0),
            np.where(is_small & (hb > 0.86), 0.045 * (0.5 + hb), 0.0),
        )

        bflux = ((tall_boost * 2.4 + large_comm + unclass_large + res_glow) * area_scale).astype(
            np.float32
        )
        cool_w = np.clip(
            0.20
            + 0.60 * is_trans
            + 0.45 * np.clip(tall_boost / 2.0, 0, 1)
            + 0.40 * is_comm
            + 0.34 * is_unclass_spark.astype(np.float32),
            0.0,
            0.94,
        )[:, None]
        bcol = (1.0 - cool_w) * COLOR_WARM_GOLD + cool_w * (
            COLOR_COOL_LED * 0.75 + COLOR_NEUTRAL_WHITE * 0.25
        )
        _splat_points(hdr, bmx, bmy, bflux, bcol, bounds_3857)

    # 4. Floodlit Ports, Container Yards & Industrial Complexes (e.g., Port of Oakland)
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
        # Jittered floodlight tower grid (~95m spacing inside ports/industrial yards)
        step_m = 85.0 if lcls in ("port", "harbour", "terminal") else 105.0
        step_lon = step_m / deg_m_lon
        step_lat = step_m / deg_m_lat
        xs = np.arange(max(gx0, west), min(gx1, east), step_lon)
        ys = np.arange(max(gy0, south), min(gy1, north), step_lat)
        if len(xs) == 0 or len(ys) == 0 or len(xs) * len(ys) > 12000:
            continue
        xx, yy = np.meshgrid(xs, ys)
        pts_lon, pts_lat = xx.ravel(), yy.ravel()
        inside = shapely.contains(geom, shapely.points(pts_lon, pts_lat))
        if not np.any(inside):
            continue
        mmx, mmy = _lonlat_to_mercator_vec(pts_lon[inside], pts_lat[inside])
        # Jitter mast positions so floodlights look like organic port/yard clusters
        mmx = mmx + (_hash01(mmx, mmy, 14.0) - 0.5) * (step_m * 0.65 / max(cos_lat, 0.25))
        mmy = mmy + (_hash01(mmx, mmy, 15.0) - 0.5) * (step_m * 0.65 / max(cos_lat, 0.25))
        hm = _hash01(mmx, mmy, 9.0)
        is_port = lcls in ("port", "harbour", "terminal", "railway")
        keep = hm > (0.18 if is_port else 0.72)
        if not np.any(keep):
            continue
        mmx, mmy, hm = mmx[keep], mmy[keep], hm[keep]
        # Ports/rail yards have dense mast floodlights; generic industrial warehouses have dark
        # roofs with sparser loading-dock / yard security lights.
        mfl = ((3.4 if is_port else 1.25) * (0.55 + 0.90 * hm) * area_scale).astype(np.float32)
        mc = np.where(
            (_hash01(mmx, mmy, 10.0) > 0.55)[:, None],
            COLOR_COOL_LED * 0.75 + COLOR_NEUTRAL_WHITE * 0.25,
            COLOR_SODIUM * 0.55 + COLOR_WARM_GOLD * 0.45,
        )
        mast_mx.append(mmx)
        mast_my.append(mmy)
        mast_fl.append(mfl)
        mast_col.append(mc.astype(np.float32))
    if mast_mx:
        _splat_points(
            hdr,
            np.concatenate(mast_mx),
            np.concatenate(mast_my),
            np.concatenate(mast_fl),
            np.concatenate(mast_col),
            bounds_3857,
        )

    # 5. Modulate by measured VIIRS radiance:
    #    - Hubs (buildings, POIs, intersections, ports) keep full visibility down into small towns
    #      and villages (viirs ** 0.90).
    #    - Road segments attenuate more steeply in dim rural/agricultural corridors (viirs ** 1.45)
    #      so inter-village highways read as delicate beaded threads instead of solid glowing ribbons.
    v_clip = np.clip(viirs, 0.0, 1.0)
    hdr = hdr * (v_clip**0.90)[..., None] + road_hdr * (v_clip**1.45)[..., None]

    # 5b. Unmapped isolated VIIRS peaks (e.g. Permian/Bakken oil flares, offshore platforms,
    #     remote mines, or unmapped hamlets):
    #     Only fire on genuine compact local VIIRS peaks (positive local prominence) well
    #     away from mapped Overture emitters, rendering them as crisp warm-orange point
    #     sources rather than broad VIIRS smudges (prevents skyglow spillover onto dark
    #     mountains, snow slopes, or rural farmland adjacent to cities).
    sig_excl = float(np.clip(520.0 / max(ground_px_m, 6.0), 2.0, 22.0))
    emitter_cov = gaussian_filter(hdr.max(axis=-1), sigma=sig_excl)
    unmapped = emitter_cov < 0.02

    sig_vloc = float(np.clip(220.0 / max(ground_px_m, 6.0), 1.0, 12.0))
    sig_vbg = float(np.clip(720.0 / max(ground_px_m, 6.0), 3.0, 28.0))
    v_loc = gaussian_filter(viirs.astype(np.float32), sigma=sig_vloc)
    v_bg = gaussian_filter(viirs.astype(np.float32), sigma=sig_vbg)
    prom = v_loc - v_bg

    # World-coordinate micro tie-breaker makes peak detection tile-boundary deterministic
    gx_1d = minx + (np.arange(width, dtype=np.float64) + 0.5) / width * (maxx - minx)
    gy_1d = maxy - (np.arange(height, dtype=np.float64) + 0.5) / height * (maxy - miny)
    tie = (1e-4 * np.sin(gx_1d[None, :] * 0.0129898 + gy_1d[:, None] * 0.078233)).astype(np.float32)
    v_score = v_loc + tie

    peak_win = max(5, int(round(750.0 / max(ground_px_m, 6.0))) | 1)
    peak_win = min(peak_win, 41)
    is_peak = (
        unmapped
        & (v_loc > 0.28)
        & (prom > 0.11)
        & (v_score == maximum_filter(v_score, size=peak_win))
    )
    if np.any(is_peak):
        py, px = np.nonzero(is_peak)
        pmx = gx_1d[px]
        pmy = gy_1d[py]
        peak_strength = np.clip((v_loc[py, px] - 0.18) * (prom[py, px] / 0.18), 0.35, 2.5)
        flare_color = np.array([1.00, 0.42, 0.06], dtype=np.float32)  # 2000K gas flare / HPS
        fl_flux = (6.8 * peak_strength * area_scale).astype(np.float32)
        _splat_points(hdr, pmx, pmy, fl_flux, flare_color, bounds_3857)
        # Subtle dimmer companion lights (~35-100m offset) for well-pad / mine yard realism
        for salt in (21.0, 22.0):
            ang = _hash01(pmx, pmy, salt) * (2.0 * math.pi)
            rad_m = (35.0 + 65.0 * _hash01(pmx, pmy, salt + 0.5)) / max(cos_lat, 0.25)
            cmx = pmx + np.cos(ang) * rad_m
            cmy = pmy + np.sin(ang) * rad_m
            cfl = (1.15 * peak_strength * area_scale).astype(np.float32)
            _splat_points(hdr, cmx, cmy, cfl, COLOR_SODIUM, bounds_3857)

    # 5c. Physical vertical-occlusion compression: dense urban blocks (Paris, Tokyo, Rome,
    #     Sao Paulo) can stack 30-50 Overture POIs & buildings into a single 30m pixel.
    #     Upper floors/roofs self-occlude, so upward flux saturates sub-linearly instead of
    #     blowing out entire historic cores into solid white snowstorms.
    px_lum = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
    occ_knee = 1.55
    occ_scale = np.where(
        px_lum > 1e-6,
        (occ_knee * np.log1p(px_lum / occ_knee)) / np.maximum(px_lum, 1e-6),
        1.0,
    )
    hdr *= occ_scale[..., None]

    # 6. Flight-altitude optical PSF (tight core preserves pitch-black yards, parks, and
    #    golf courses; wide atmospheric skyglow bloom applies only to intense bright hubs!)
    sig_core = float(np.clip(14.0 / max(ground_px_m, 6.0), 0.55, 2.4))
    sig_mid = float(np.clip(38.0 / max(ground_px_m, 6.0), 1.2, 5.5))
    sig_sky = float(np.clip(115.0 / max(ground_px_m, 6.0), 3.0, 13.0))

    out_hdr = np.zeros_like(hdr)
    for c in range(3):
        ch = hdr[..., c]
        bright_excess = np.maximum(ch - 0.35, 0.0)
        out_hdr[..., c] = (
            0.72 * gaussian_filter(ch, sigma=sig_core)
            + 0.22 * gaussian_filter(ch, sigma=sig_mid)
            + 0.08 * gaussian_filter(bright_excess, sigma=sig_sky)
        )

    # 7. Filmic per-channel highlight rolloff with crisp night-photography black floor
    scaled = out_hdr * (exposure * 1.15)
    lum = 0.2126 * scaled[..., 0] + 0.7152 * scaled[..., 1] + 0.0722 * scaled[..., 2]
    desat = np.clip((lum - 1.55) / 4.8, 0.0, 0.76)[..., None]
    scaled = scaled * (1.0 - desat) + lum[..., None] * desat
    ldr = scaled / (1.0 + scaled)
    srgb = np.clip(ldr, 0.0, 1.0) ** 0.88

    # Soft black-toe suppresses faint PSF haze tails so rooftops, golf courses, and parks stay dark
    lum_s = srgb.max(axis=-1)
    alpha = np.clip((lum_s - 0.042) / 0.82, 0.0, 1.0) ** 1.08
    transparent = alpha < 0.02
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    for c in range(3):
        val = np.where(transparent, 0.0, np.clip(srgb[..., c] / np.maximum(alpha, 0.14), 0.0, 1.0))
        rgba[..., c] = np.round(val * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(transparent, 0, np.round(alpha * 255.0)).astype(np.uint8)
    return rgba
