"""Web Mercator (EPSG:3857) and geographic tiling helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

ORIGIN_SHIFT = 20037508.342789244
MAX_LAT = 85.05112877980659


@dataclass(frozen=True)
class TileCoord:
    z: int
    x: int
    y: int


def clamp_lat(lat: float) -> float:
    return max(-MAX_LAT, min(MAX_LAT, lat))


def lonlat_to_mercator(lon: float, lat: float) -> tuple[float, float]:
    lat = clamp_lat(lat)
    mx = lon * ORIGIN_SHIFT / 180.0
    my = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) / (math.pi / 180.0)
    my = my * ORIGIN_SHIFT / 180.0
    return mx, my


def mercator_to_lonlat(mx: float, my: float) -> tuple[float, float]:
    lon = (mx / ORIGIN_SHIFT) * 180.0
    lat = (my / ORIGIN_SHIFT) * 180.0
    lat = 180.0 / math.pi * (2.0 * math.atan(math.exp(lat * math.pi / 180.0)) - math.pi / 2.0)
    return lon, lat


def lonlat_to_tile_float(lon: float, lat: float, z: int) -> tuple[float, float]:
    lat = clamp_lat(lat)
    n = 2**z
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_bounds_mercator(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return (minx, miny, maxx, maxy) in EPSG:3857 meters."""
    n = 2**z
    tile_span = (2.0 * ORIGIN_SHIFT) / n
    minx = -ORIGIN_SHIFT + x * tile_span
    maxx = minx + tile_span
    maxy = ORIGIN_SHIFT - y * tile_span
    miny = maxy - tile_span
    return minx, miny, maxx, maxy


def tile_bounds_wgs84(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return (west, south, east, north) in EPSG:4326 degrees."""
    minx, miny, maxx, maxy = tile_bounds_mercator(z, x, y)
    west, south = mercator_to_lonlat(minx, miny)
    east, north = mercator_to_lonlat(maxx, maxy)
    return west, south, east, north


def tile_range_for_bbox(
    bbox: tuple[float, float, float, float], z: int
) -> tuple[int, int, int, int]:
    """Return inclusive (x_min, x_max, y_min, y_max) tile indices covering bbox=(W,S,E,N)."""
    west, south, east, north = bbox
    n = 2**z
    x0, y0 = lonlat_to_tile_float(west, north, z)
    x1, y1 = lonlat_to_tile_float(east, south, z)
    xmin = max(0, min(n - 1, int(math.floor(x0))))
    xmax = max(0, min(n - 1, int(math.floor(x1 - 1e-12))))
    ymin = max(0, min(n - 1, int(math.floor(y0))))
    ymax = max(0, min(n - 1, int(math.floor(y1 - 1e-12))))
    return xmin, xmax, ymin, ymax


def mercator_pixel_size_m(z: int, tile_size: int = 256) -> float:
    """Web Mercator meters per pixel at zoom z."""
    return (2.0 * ORIGIN_SHIFT) / ((2**z) * tile_size)


def ground_resolution_m(lat_deg: float, z: int, tile_size: int = 256) -> float:
    """Approximate real ground meters per pixel at latitude lat_deg and zoom z."""
    return mercator_pixel_size_m(z, tile_size) * math.cos(math.radians(clamp_lat(lat_deg)))


def worldcover_tile_ids_for_bbox(bbox: tuple[float, float, float, float]) -> list[str]:
    """Return ESA WorldCover 3x3-degree tile identifiers (e.g. 'N36W123') overlapping bbox."""
    west, south, east, north = bbox
    lat_start = int(math.floor(south / 3.0) * 3)
    lat_end = int(math.floor((north - 1e-9) / 3.0) * 3)
    lon_start = int(math.floor(west / 3.0) * 3)
    lon_end = int(math.floor((east - 1e-9) / 3.0) * 3)
    tiles: list[str] = []
    for lat in range(lat_start, lat_end + 1, 3):
        if lat < -60 or lat > 81:
            continue
        ns = f"N{lat:02d}" if lat >= 0 else f"S{abs(lat):02d}"
        for lon in range(lon_start, lon_end + 1, 3):
            if lon < -180 or lon >= 180:
                continue
            ew = f"E{lon:03d}" if lon >= 0 else f"W{abs(lon):03d}"
            tiles.append(f"{ns}{ew}")
    return tiles
