"""Native area-weighted VNP46A4 overview pyramid (z0-z9) with seamless z8-z9 handoff.

Shrinking sparse 30 m (z12) street-level RGB tiles 6-12 times cannot recover true
continental radiance: naive averaging is diluted by dark inter-lamp gaps, while
recursive peak/gain boosting compounds across levels and blows out tiny towns by z0-z4.

Instead, we compute exact spherical-area-weighted (cos^2(lat)) excess radiance from
native ~460 m VNP46A4 granules at z8 and aggregate strictly linearly down to z0.
A single non-recursive photographic curve is evaluated ONCE per zoom so metro-to-town
hierarchy is physically conserved from globe scale (z0) to regional scale (z7), then
smoothly blended in linear light across z8-z9 into the calibrated z10-z12 street grid.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject

from nightlights_hd.tiling import (
    ground_resolution_m,
    mercator_to_lonlat,
    tile_bounds_mercator,
    tile_range_for_bbox,
)
from nightlights_hd.viirs import Vnp46a4Provider, viirs_noise_floor_nw

if TYPE_CHECKING:
    from nightlights_hd.archive import TileStageDB

TILE_SIZE = 256
EARTH_RADIUS_M = 6378137.0
VIIRS_GRID_PX_PER_DEG = 240.0  # 15 arcsec native VNP46A4 grid (2400 px per 10 deg)
VIIRS_NATIVE_PIXEL_M = 463.0

# Perceptual display-space native VIIRS blend weights and per-pixel noise toes across the
# z9 -> z6 handoff (z <= 6 is 100% native area-weighted VNP46A4, z >= 10 is 100% crisp
# emitter pyramid). Blending in display space (matching MapLibre/Mapbox GL tile crossfades)
# spreads the transition evenly (~30-40 brightness/zoom) instead of front-loading >60% of
# the jump onto a single zoom step, while higher per-pixel toes at z9-z8 suppress VIIRS
# PSF ocean/hill skyglow without any cross-tile blur or seams.
VIIRS_BLEND_WEIGHTS: dict[int, float] = {
    9: 0.22,
    8: 0.50,
    7: 0.78,
}
VIIRS_BLEND_TOES_NW: dict[int, float] = {
    9: 2.5,
    8: 0.6,
    7: 0.02,
}

# Single constant physical radiance-to-display curve evaluated ONCE per zoom on conserved
# area-weighted excess radiance (nW/cm^2/sr). Calibrated against NASA GIBS & NOAA-21
# across z0-z6 so metros and small rural towns both stay legible with zero exposure jump.
DEFAULT_VIIRS_KNEE_NW = 0.45
DEFAULT_VIIRS_SAT_NW = 105.0
DEFAULT_VIIRS_GAMMA = 1.05
DEFAULT_VIIRS_TOE_NW = 0.015
NATIVE_NOISE_MARGIN_NW = 0.10


def mercator_cos2_weights(z: int, y: int, size: int = TILE_SIZE) -> np.ndarray:
    """Exact spherical surface-area weights cos^2(lat) for each row of Web Mercator tile (z, *, y).

    In Web Mercator, dA_sphere = cos^2(lat) * dx * dy, so weighting tile rows by cos^2(lat)
    produces exact spherical-area-weighted mean radiance under 2x2 pyramid summation.
    """
    _, miny, _, maxy = tile_bounds_mercator(z, 0, y)
    ys = maxy - (np.arange(size, dtype=np.float64) + 0.5) * ((maxy - miny) / size)
    lats = np.arctan(np.sinh(ys / EARTH_RADIUS_M))
    return (np.cos(lats) ** 2).astype(np.float32)[:, None]


def read_stitched_excess_radiance(
    provider: Vnp46a4Provider,
    west: float,
    south: float,
    east: float,
    north: float,
    pad_px: int = 2,
    noise_margin_nw: float = NATIVE_NOISE_MARGIN_NW,
) -> tuple[np.ndarray, Affine]:
    """Read native 15-arcsec above-floor excess radiance stitched seamlessly across 10-deg granules.

    Applies the latitude-aware VIIRS noise floor at native resolution before any resampling
    so dark desert, ocean, and Arctic snow/aurora backgrounds are strictly zeroed.
    """
    west_c = max(-180.0, min(180.0, west))
    east_c = max(-180.0, min(180.0, east))
    south_c = max(-90.0, min(90.0, south))
    north_c = max(-90.0, min(90.0, north))

    max_cols = int(360 * VIIRS_GRID_PX_PER_DEG)
    max_rows = int(180 * VIIRS_GRID_PX_PER_DEG)
    gc0 = max(0, int(math.floor((west_c + 180.0) * VIIRS_GRID_PX_PER_DEG)) - pad_px)
    gc1 = min(max_cols, int(math.ceil((east_c + 180.0) * VIIRS_GRID_PX_PER_DEG)) + pad_px)
    gr0 = max(0, int(math.floor((90.0 - north_c) * VIIRS_GRID_PX_PER_DEG)) - pad_px)
    gr1 = min(max_rows, int(math.ceil((90.0 - south_c) * VIIRS_GRID_PX_PER_DEG)) + pad_px)

    if gr1 <= gr0 or gc1 <= gc0:
        return np.zeros((1, 1), dtype=np.float32), Affine(
            1.0 / VIIRS_GRID_PX_PER_DEG, 0.0, west_c, 0.0, -1.0 / VIIRS_GRID_PX_PER_DEG, north_c
        )

    out = np.zeros((gr1 - gr0, gc1 - gc0), dtype=np.float32)
    h0, h1 = gc0 // 2400, (gc1 - 1) // 2400
    v0, v1 = gr0 // 2400, (gr1 - 1) // 2400

    for v in range(v0, v1 + 1):
        for h in range(h0, h1 + 1):
            loaded = provider._load_hv_tile(h, v)
            if loaded is None:
                continue
            arr, valid = loaded
            g_r0, g_c0 = v * 2400, h * 2400
            r0 = max(gr0, g_r0)
            r1 = min(gr1, g_r0 + 2400)
            c0 = max(gc0, g_c0)
            c1 = min(gc1, g_c0 + 2400)
            if r1 <= r0 or c1 <= c0:
                continue
            sub_arr = arr[r0 - g_r0 : r1 - g_r0, c0 - g_c0 : c1 - g_c0]
            sub_val = valid[r0 - g_r0 : r1 - g_r0, c0 - g_c0 : c1 - g_c0]
            lats = 90.0 - (np.arange(r0, r1, dtype=np.float32) + 0.5) / VIIRS_GRID_PX_PER_DEG
            floors = np.array(
                [viirs_noise_floor_nw(float(la)) + noise_margin_nw for la in lats],
                dtype=np.float32,
            )[:, None]
            out[r0 - gr0 : r1 - gr0, c0 - gc0 : c1 - gc0] = np.where(
                sub_val, np.maximum(sub_arr - floors, 0.0), 0.0
            )

    w_lon = gc0 / VIIRS_GRID_PX_PER_DEG - 180.0
    n_lat = 90.0 - gr0 / VIIRS_GRID_PX_PER_DEG
    src_transform = Affine(
        1.0 / VIIRS_GRID_PX_PER_DEG, 0.0, w_lon, 0.0, -1.0 / VIIRS_GRID_PX_PER_DEG, n_lat
    )
    return out, src_transform


def render_viirs_radiance_tile(
    provider: Vnp46a4Provider,
    z: int,
    tx: int,
    ty: int,
    bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Reproject stitched native excess radiance onto Web Mercator tile (z, tx, ty).

    Uses Resampling.average whenever the output pixel is at or coarser than native 463 m
    VIIRS resolution, and Resampling.bilinear when finer (z9 or high-latitude z8) to
    avoid blocky nearest-neighbor upsampling artifacts.
    """
    minx, miny, maxx, maxy = tile_bounds_mercator(z, tx, ty)
    w, s = mercator_to_lonlat(minx, miny)
    e, n = mercator_to_lonlat(maxx, maxy)
    exc_src, src_tf = read_stitched_excess_radiance(provider, w, s, e, n)

    if float(exc_src.max()) <= 0.0:
        return np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32)

    mid_lat = 0.5 * (s + n)
    px_m = ground_resolution_m(mid_lat, z)
    resampling = Resampling.average if px_m >= VIIRS_NATIVE_PIXEL_M else Resampling.bilinear

    dst = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32)
    reproject(
        source=exc_src,
        destination=dst,
        src_transform=src_tf,
        src_crs=CRS.from_epsg(4326),
        dst_transform=from_bounds(minx, miny, maxx, maxy, TILE_SIZE, TILE_SIZE),
        dst_crs=CRS.from_epsg(3857),
        resampling=resampling,
        dst_nodata=0.0,
    )
    dst = np.maximum(dst, 0.0)

    if bounds is not None:
        bw, bs, be, bn = bounds
        if w < bw or e > be or s < bs or n > bn:
            xs = minx + (np.arange(TILE_SIZE, dtype=np.float64) + 0.5) * ((maxx - minx) / TILE_SIZE)
            lons = xs / EARTH_RADIUS_M * (180.0 / math.pi)
            ys = maxy - (np.arange(TILE_SIZE, dtype=np.float64) + 0.5) * ((maxy - miny) / TILE_SIZE)
            lats = np.degrees(np.arctan(np.sinh(ys / EARTH_RADIUS_M)))
            in_bbox = ((lons >= bw) & (lons <= be))[None, :] & ((lats >= bs) & (lats <= bn))[:, None]
            dst = np.where(in_bbox, dst, 0.0)

    return dst


def reduce_radiance_quad(
    child_z: int,
    px: int,
    py: int,
    children: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    """Aggregate up to four (child_z) radiance tiles into one (child_z - 1) tile using exact cos^2(lat) area weights.

    Missing children (unlit ocean/desert or out-of-bounds areas) contribute zero radiance
    and their full spherical pixel area so coastal or edge pixels are never artificially inflated.
    """
    cx, cy = px * 2, py * 2
    num_canvas = np.zeros((TILE_SIZE * 2, TILE_SIZE * 2), dtype=np.float32)
    den_canvas = np.zeros((TILE_SIZE * 2, TILE_SIZE * 2), dtype=np.float32)

    for dy in (0, 1):
        cos2_row = mercator_cos2_weights(child_z, cy + dy)
        y0, y1 = dy * TILE_SIZE, (dy + 1) * TILE_SIZE
        for dx in (0, 1):
            x0, x1 = dx * TILE_SIZE, (dx + 1) * TILE_SIZE
            den_canvas[y0:y1, x0:x1] = cos2_row
            tile = children.get((cx + dx, cy + dy))
            if tile is not None:
                num_canvas[y0:y1, x0:x1] = tile * cos2_row

    num_parent = num_canvas.reshape(TILE_SIZE, 2, TILE_SIZE, 2).sum(axis=(1, 3))
    den_parent = den_canvas.reshape(TILE_SIZE, 2, TILE_SIZE, 2).sum(axis=(1, 3))
    return (num_parent / np.maximum(den_parent, 1e-12)).astype(np.float32)


def radiance_to_rgba(
    rad_nw: np.ndarray,
    *,
    palette: str = "warm",
    knee: float = DEFAULT_VIIRS_KNEE_NW,
    sat: float = DEFAULT_VIIRS_SAT_NW,
    gamma_power: float = DEFAULT_VIIRS_GAMMA,
    toe_nw: float = DEFAULT_VIIRS_TOE_NW,
) -> np.ndarray:
    """Map conserved excess radiance (nW/cm^2/sr) to straight-alpha RGBA with a single non-recursive curve."""
    r = np.maximum(rad_nw.astype(np.float32) - toe_nw, 0.0)
    v = np.log1p(r / knee) / math.log1p(sat / knee)
    v = np.power(np.clip(v, 0.0, 1.0), gamma_power)

    out = np.zeros((rad_nw.shape[0], rad_nw.shape[1], 4), dtype=np.uint8)
    transparent = v < (2.0 / 255.0)
    alpha_u8 = np.where(transparent, 0, np.round(v * 255.0)).astype(np.uint8)

    if palette == "gray":
        white = np.where(transparent, 0, 255).astype(np.uint8)
        out[..., 0] = white
        out[..., 1] = white
        out[..., 2] = white
        out[..., 3] = alpha_u8
        return out

    # Warm palette matched empirically to z12 city chromaticity:
    # outskirts/small towns (warm amber-gold) -> mid urban (warm ivory) -> bright core (warm cream-white).
    # Smooth piecewise interpolation on display intensity v in [0, 1]:
    #   v=0.0 -> (1.00, 0.84, 0.56)
    #   v=0.5 -> (1.00, 0.92, 0.75)
    #   v=1.0 -> (1.00, 0.96, 0.86)
    t_lo = np.clip(v / 0.5, 0.0, 1.0)
    t_hi = np.clip((v - 0.5) / 0.5, 0.0, 1.0)
    g_ch = np.where(v <= 0.5, 0.84 + 0.08 * t_lo, 0.92 + 0.04 * t_hi)
    b_ch = np.where(v <= 0.5, 0.56 + 0.19 * t_lo, 0.75 + 0.11 * t_hi)

    out[..., 0] = np.where(transparent, 0, 255).astype(np.uint8)
    out[..., 1] = np.where(transparent, 0, np.round(g_ch * 255.0)).astype(np.uint8)
    out[..., 2] = np.where(transparent, 0, np.round(b_ch * 255.0)).astype(np.uint8)
    out[..., 3] = alpha_u8
    return out


def blend_emitter_and_viirs(
    emitter_rgba: np.ndarray | None,
    viirs_rgba: np.ndarray | None,
    viirs_weight: float,
) -> np.ndarray:
    """Blend an emitter-derived overview tile and a native VIIRS tile in perceptual display space.

    Matches MapLibre/Mapbox GL display-space tile fading so brightness steps evenly across
    zoom levels (avoiding the gamma-2.2 front-loading jump) while preserving exact straight-alpha
    chroma, zero-support transparency, and strict grayscale neutrality.
    """
    w = float(np.clip(viirs_weight, 0.0, 1.0))
    if emitter_rgba is None and viirs_rgba is None:
        return np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    if w <= 0.0:
        return emitter_rgba.copy() if emitter_rgba is not None else np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    if w >= 1.0:
        return viirs_rgba.copy() if viirs_rgba is not None else np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)

    if emitter_rgba is not None:
        e_arr = emitter_rgba.astype(np.float32) / 255.0
        disp_e = np.clip(e_arr[..., :3] * e_arr[..., 3:4], 0.0, 1.0)
    else:
        disp_e = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.float32)

    if viirs_rgba is not None:
        v_arr = viirs_rgba.astype(np.float32) / 255.0
        disp_v = np.clip(v_arr[..., :3] * v_arr[..., 3:4], 0.0, 1.0)
    else:
        disp_v = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.float32)

    disp_out = np.clip((1.0 - w) * disp_e + w * disp_v, 0.0, 1.0)

    a_out = np.clip(disp_out.max(axis=-1, keepdims=True), 0.0, 1.0)
    rgb_out = np.where(a_out > 1e-4, disp_out / np.maximum(a_out, 1e-4), 0.0)
    rgb_out = np.clip(rgb_out, 0.0, 1.0)

    out = np.empty((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    transparent = a_out[..., 0] < (2.0 / 255.0)
    out[..., 0] = np.where(transparent, 0, np.round(rgb_out[..., 0] * 255.0)).astype(np.uint8)
    out[..., 1] = np.where(transparent, 0, np.round(rgb_out[..., 1] * 255.0)).astype(np.uint8)
    out[..., 2] = np.where(transparent, 0, np.round(rgb_out[..., 2] * 255.0)).astype(np.uint8)
    out[..., 3] = np.where(transparent, 0, np.round(a_out[..., 0] * 255.0)).astype(np.uint8)
    return out


def build_viirs_low_zoom_overviews(
    db: TileStageDB,
    viirs_provider: Vnp46a4Provider,
    bounds: tuple[float, float, float, float],
    max_zoom: int,
    min_zoom: int = 0,
    palette: str = "warm",
) -> dict[int, int]:
    """Populate z9-z0 in TileStageDB using native area-weighted VNP46A4 radiance.

    Assumes clean unblended emitter overviews down to max(min_zoom, 7) are already staged
    in `db`. Blends z9 (22%), z8 (50%), and z7 (78%) in perceptual display space, and
    streams z8->z6 grouped by z6 parent to keep peak RAM under ~300 MB globally.
    """
    from nightlights_hd.archive import decode_tile_rgba, encode_tile_png

    counts: dict[int, int] = {}
    if min_zoom > 9:
        return counts

    # 1. Discover lit z8 tiles inside bounds using hierarchical z6 -> z8 screening so global
    # builds skip open oceans quickly and preserve 2D locality in the 16-granule HDF5 LRU cache.
    z8_xmin, z8_xmax, z8_ymin, z8_ymax = tile_range_for_bbox(bounds, 8)
    z6_xmin, z6_xmax, z6_ymin, z6_ymax = tile_range_for_bbox(bounds, 6)
    staged_z8: set[tuple[int, int]] = set(
        db.con.execute("SELECT x, y FROM tiles WHERE z = 8").fetchall()
    )
    lit_z8: set[tuple[int, int]] = set(staged_z8)

    for tx6 in range(z6_xmin, z6_xmax + 1):
        for ty6 in range(z6_ymin, z6_ymax + 1):
            _, miny6, _, maxy6 = tile_bounds_mercator(6, tx6, ty6)
            _, s_lat6 = mercator_to_lonlat(0.0, miny6)
            _, n_lat6 = mercator_to_lonlat(0.0, maxy6)
            # Conservative min latitude floor inside the z6 cell so no equatorward edge town is missed.
            min_floor6 = (
                0.50
                if (s_lat6 <= 0.0 <= n_lat6)
                else min(viirs_noise_floor_nw(s_lat6), viirs_noise_floor_nw(n_lat6))
            )
            min_rad6 = min_floor6 + NATIVE_NOISE_MARGIN_NW + 0.02
            if not viirs_provider.has_lit_pixels(tile_bounds_mercator(6, tx6, ty6), min_radiance_nw=min_rad6):
                continue
            for dy in range(4):
                ty = ty6 * 4 + dy
                if ty < z8_ymin or ty > z8_ymax:
                    continue
                _, miny, _, maxy = tile_bounds_mercator(8, 0, ty)
                _, s_lat = mercator_to_lonlat(0.0, miny)
                _, n_lat = mercator_to_lonlat(0.0, maxy)
                min_rad = viirs_noise_floor_nw(0.5 * (s_lat + n_lat)) + NATIVE_NOISE_MARGIN_NW + 0.02
                for dx in range(4):
                    tx = tx6 * 4 + dx
                    if tx < z8_xmin or tx > z8_xmax or (tx, ty) in lit_z8:
                        continue
                    if viirs_provider.has_lit_pixels(tile_bounds_mercator(8, tx, ty), min_radiance_nw=min_rad):
                        lit_z8.add((tx, ty))

    # 2. Smooth z9 transition (22% display VIIRS with 2.5 nW PSF-haze toe, zero ocean halo).
    if min_zoom <= 9 < max_zoom:
        w9 = VIIRS_BLEND_WEIGHTS[9]
        toe9 = VIIRS_BLEND_TOES_NW[9]
        staged_z9_rows = db.con.execute("SELECT x, y, data FROM tiles WHERE z = 9").fetchall()
        staged_z9 = {(x, y): data for x, y, data in staged_z9_rows}
        z9_xmin, z9_xmax, z9_ymin, z9_ymax = tile_range_for_bbox(bounds, 9)
        target_z9: set[tuple[int, int]] = set(staged_z9.keys())
        for x8, y8 in lit_z8:
            for dy in (0, 1):
                for dx in (0, 1):
                    x9, y9 = x8 * 2 + dx, y8 * 2 + dy
                    if z9_xmin <= x9 <= z9_xmax and z9_ymin <= y9 <= z9_ymax:
                        target_z9.add((x9, y9))

        batch9: list[tuple[int, int, int, bytes]] = []
        for x9, y9 in sorted(target_z9):
            emit_rgba = decode_tile_rgba(staged_z9[(x9, y9)]) if (x9, y9) in staged_z9 else None
            rad9 = render_viirs_radiance_tile(viirs_provider, 9, x9, y9, bounds=bounds)
            viirs_rgba = (
                radiance_to_rgba(rad9, palette=palette, toe_nw=toe9)
                if float(rad9.max()) > toe9
                else None
            )
            blended = blend_emitter_and_viirs(emit_rgba, viirs_rgba, w9)
            if blended[..., 3].max() >= 2:
                batch9.append((9, x9, y9, encode_tile_png(blended)))
                if len(batch9) >= 500:
                    db.put_tiles(batch9)
                    batch9.clear()
        if batch9:
            db.put_tiles(batch9)
        counts[9] = int(db.con.execute("SELECT COUNT(*) FROM tiles WHERE z = 9").fetchone()[0])

    if min_zoom > 8:
        return counts

    # 3. Stream z8 -> z7 -> z6 grouped by z6 parent to bound peak memory globally.
    z6_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x8, y8 in lit_z8:
        z6_groups.setdefault((x8 >> 2, y8 >> 2), []).append((x8, y8))

    pyr_z6: dict[tuple[int, int], np.ndarray] = {}
    batch8: list[tuple[int, int, int, bytes]] = []
    batch7: list[tuple[int, int, int, bytes]] = []
    batch6: list[tuple[int, int, int, bytes]] = []

    w8 = VIIRS_BLEND_WEIGHTS[8]
    toe8 = VIIRS_BLEND_TOES_NW[8]
    w7 = VIIRS_BLEND_WEIGHTS[7]
    toe7 = VIIRS_BLEND_TOES_NW[7]
    for (x6, y6), group_z8 in sorted(z6_groups.items()):
        rad_z8_map: dict[tuple[int, int], np.ndarray] = {}
        for x8, y8 in group_z8:
            rad8 = render_viirs_radiance_tile(viirs_provider, 8, x8, y8, bounds=bounds)
            if float(rad8.max()) > 0.0:
                rad_z8_map[(x8, y8)] = rad8

            if min_zoom <= 8 < max_zoom:
                row = db.con.execute(
                    "SELECT data FROM tiles WHERE z = 8 AND x = ? AND y = ?", (x8, y8)
                ).fetchone()
                emit_rgba = decode_tile_rgba(row[0]) if row is not None else None
                viirs_rgba = (
                    radiance_to_rgba(rad8, palette=palette, toe_nw=toe8)
                    if float(rad8.max()) > toe8
                    else None
                )
                blended = blend_emitter_and_viirs(emit_rgba, viirs_rgba, w8)
                if blended[..., 3].max() >= 2:
                    batch8.append((8, x8, y8, encode_tile_png(blended)))

        if len(batch8) >= 500:
            db.put_tiles(batch8)
            batch8.clear()

        if not rad_z8_map or min_zoom > 7:
            continue

        # Aggregate 4x4 z8 -> 2x2 z7 -> 1 z6 with exact cos^2(lat) spherical weights.
        rad_z7_map: dict[tuple[int, int], np.ndarray] = {}
        for dy in (0, 1):
            for dx in (0, 1):
                x7, y7 = x6 * 2 + dx, y6 * 2 + dy
                if not any(
                    (x7 * 2 + gx, y7 * 2 + gy) in rad_z8_map
                    for gy in (0, 1)
                    for gx in (0, 1)
                ):
                    continue
                rad7 = reduce_radiance_quad(8, x7, y7, rad_z8_map)
                if float(rad7.max()) > 0.0:
                    rad_z7_map[(x7, y7)] = rad7
                    if min_zoom <= 7 < max_zoom:
                        row7 = db.con.execute(
                            "SELECT data FROM tiles WHERE z = 7 AND x = ? AND y = ?", (x7, y7)
                        ).fetchone()
                        emit7 = decode_tile_rgba(row7[0]) if row7 is not None else None
                        viirs7 = radiance_to_rgba(rad7, palette=palette, toe_nw=toe7)
                        rgba7 = blend_emitter_and_viirs(emit7, viirs7, w7)
                        if rgba7[..., 3].max() >= 2:
                            batch7.append((7, x7, y7, encode_tile_png(rgba7)))

        if len(batch7) >= 500:
            db.put_tiles(batch7)
            batch7.clear()

        if rad_z7_map and min_zoom <= 6:
            rad6 = reduce_radiance_quad(7, x6, y6, rad_z7_map)
            if float(rad6.max()) > 0.0:
                pyr_z6[(x6, y6)] = rad6
                if min_zoom <= 6 < max_zoom:
                    rgba6 = radiance_to_rgba(rad6, palette=palette)
                    if rgba6[..., 3].max() >= 2:
                        batch6.append((6, x6, y6, encode_tile_png(rgba6)))

        if len(batch6) >= 500:
            db.put_tiles(batch6)
            batch6.clear()

    if batch8:
        db.put_tiles(batch8)
    if batch7:
        db.put_tiles(batch7)
    if batch6:
        db.put_tiles(batch6)

    for z in (8, 7, 6):
        if min_zoom <= z < max_zoom:
            counts[z] = int(db.con.execute("SELECT COUNT(*) FROM tiles WHERE z = ?", (z,)).fetchone()[0])

    # 4. Aggregate z6 -> z5 -> z4 -> z3 -> z2 -> z1 -> z0 with exact cos^2(lat) area weighting.
    cur_rad = pyr_z6
    for z in range(5, min_zoom - 1, -1):
        if z >= max_zoom:
            continue
        parents = sorted({(x >> 1, y >> 1) for (x, y) in cur_rad})
        nxt_rad: dict[tuple[int, int], np.ndarray] = {}
        batch: list[tuple[int, int, int, bytes]] = []
        for px, py in parents:
            rad = reduce_radiance_quad(z + 1, px, py, cur_rad)
            if float(rad.max()) > 0.0:
                nxt_rad[(px, py)] = rad
                rgba = radiance_to_rgba(rad, palette=palette)
                if rgba[..., 3].max() >= 2:
                    batch.append((z, px, py, encode_tile_png(rgba)))
        if batch:
            db.put_tiles(batch)
        cur_rad = nxt_rad
        counts[z] = int(db.con.execute("SELECT COUNT(*) FROM tiles WHERE z = ?", (z,)).fetchone()[0])

    return counts
