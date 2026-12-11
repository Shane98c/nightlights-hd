"""ESA WorldCover 2021 10m COG streaming reader and light-emission surface prior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from .tiling import mercator_to_lonlat, worldcover_tile_ids_for_bbox

WORLDCOVER_BASE_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)

# Physical surface prior weights for anthropogenic light emission by ESA WorldCover class:
#   50 = Built-up (buildings, streets, parking, industrial/airport aprons)
#   60 = Bare / sparse vegetation (construction, ports, desert urban fringe)
#   40 = Cropland, 30 = Grassland, 20 = Shrubland (soft rural/suburban edge halo)
#   10 = Tree cover (urban parks, forests, mountains remain dark)
#   70/80/90/95/100 = Snow, Permanent water, Wetlands, Mangroves, Moss (zero bloom)
DEFAULT_CLASS_WEIGHTS: dict[int, float] = {
    50: 1.00,
    60: 0.14,
    40: 0.06,
    30: 0.05,
    20: 0.05,
    10: 0.025,
    70: 0.00,
    80: 0.00,
    90: 0.00,
    95: 0.00,
    100: 0.00,
}

# Build fast 256-entry LUT for vectorized class -> weight lookup
_WEIGHT_LUT = np.zeros(256, dtype=np.float32)
for _cls, _w in DEFAULT_CLASS_WEIGHTS.items():
    _WEIGHT_LUT[_cls] = _w


class WorldCoverProvider:
    """Streams ESA WorldCover 2021 10m COGs (CC-BY-4.0) onto Web Mercator grids.

    Reads oversampled 10m pixels and averages surface weights into the target pixel
    grid so each 30m-60m output pixel carries fractional built-up density instead of
    a harsh binary mask.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        download_full_tiles: bool = False,
        oversample: int = 2,
    ) -> None:
        self.cache_dir = (cache_dir / "worldcover") if cache_dir else None
        if self.cache_dir and download_full_tiles:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.download_full_tiles = download_full_tiles
        self.oversample = max(1, oversample)
        self._missing_tiles: set[str] = set()
        self._session = requests.Session()

    def attribution(self) -> str:
        return "ESA WorldCover 2021 10m (CC-BY-4.0)"

    def _tile_uri(self, tile_id: str) -> str | None:
        if tile_id in self._missing_tiles:
            return None
        url = WORLDCOVER_BASE_URL.format(tile=tile_id)
        if self.download_full_tiles and self.cache_dir:
            local = self.cache_dir / f"ESA_WorldCover_10m_2021_v200_{tile_id}_Map.tif"
            if local.exists():
                return str(local)
            resp = self._session.get(url, stream=True, timeout=60)
            if resp.status_code == 404:
                self._missing_tiles.add(tile_id)
                return None
            resp.raise_for_status()
            tmp = local.with_suffix(".tif.part")
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
            tmp.replace(local)
            return str(local)
        return f"/vsicurl/{url}"

    def read_prior_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (surface_prior, water_mask) float32 arrays of shape (height, width).

        - surface_prior: fractional emission weight in [0, 1]
        - water_mask: fractional water/wetland coverage in [0, 1]
        """
        minx, miny, maxx, maxy = bounds_3857
        west, south = mercator_to_lonlat(minx, miny)
        east, north = mercator_to_lonlat(maxx, maxy)
        tile_ids = worldcover_tile_ids_for_bbox((west, south, east, north))

        ov = self.oversample
        ow, oh = width * ov, height * ov
        cls_grid = np.zeros((oh, ow), dtype=np.uint8)
        dst_transform = from_bounds(minx, miny, maxx, maxy, ow, oh)

        for tile_id in tile_ids:
            uri = self._tile_uri(tile_id)
            if not uri:
                continue
            try:
                with rasterio.open(uri) as src:
                    tmp = np.zeros((oh, ow), dtype=np.uint8)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=tmp,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs=CRS.from_epsg(3857),
                        resampling=Resampling.nearest,
                        dst_nodata=0,
                    )
                    cls_grid = np.where(tmp > 0, tmp, cls_grid)
            except rasterio.errors.RasterioIOError:
                # Ocean tiles do not exist in WorldCover
                self._missing_tiles.add(tile_id)

        weights_hi = _WEIGHT_LUT[cls_grid]
        water_hi = ((cls_grid == 0) | (cls_grid == 80) | (cls_grid == 90) | (cls_grid == 95)).astype(
            np.float32
        )

        if ov > 1:
            prior = weights_hi.reshape(height, ov, width, ov).mean(axis=(1, 3))
            water = water_hi.reshape(height, ov, width, ov).mean(axis=(1, 3))
        else:
            prior = weights_hi
            water = water_hi
        return prior.astype(np.float32), water.astype(np.float32)
