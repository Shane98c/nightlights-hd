"""VIIRS nighttime lights readers (NASA VNP46A4 HDF5, GeoTIFF, and zero-auth GIBS NOAA-21)."""

from __future__ import annotations

import fcntl
import io
import math
import os
import random
import tempfile
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import TypeVar
from urllib.parse import urljoin, urlsplit

import h5py
import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject

from .tiling import lonlat_to_tile_float, mercator_to_lonlat

DEFAULT_GIBS_DATE = "2026-12-09"
GIBS_NOAA21_TMPL = (
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
    "VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance/default/"
    "{date}/GoogleMapsCompatible_Level8/{z}/{y}/{x}.png"
)
CMR_SEARCH_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"


_T = TypeVar("_T")
_Granule = tuple[np.ndarray, np.ndarray]


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    delay = 2**attempt + random.uniform(0, 1)
    if retry_after:
        try:
            seconds = int(retry_after)
        except ValueError:
            try:
                seconds = parsedate_to_datetime(retry_after).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                seconds = 0
        delay = max(delay, seconds)
    return min(delay, 120.0)


def viirs_noise_floor_nw(center_lat: float) -> float:
    """Latitude-aware VIIRS sensor/aurora noise floor in nW/cm^2/sr.

    ~0.50 nW across mid-latitudes, ramping smoothly to ~1.15 nW above 66 deg N (aurora
    borealis / snow albedo) and starting earlier below -48 deg S (up to ~1.35 nW at
    -58 deg S) to suppress the equatorward-offset Southern Ocean aurora australis oval.
    """
    if center_lat < -48.0:
        return 0.50 + 0.85 * float(np.clip((-center_lat - 48.0) / 10.0, 0.0, 1.0))
    return 0.50 + 0.65 * float(np.clip((abs(center_lat) - 52.0) / 14.0, 0.0, 1.0))


def tonemap_radiance(
    radiance: np.ndarray,
    noise_floor: float = 0.5,
    log_knee: float = 5.0,
    saturation_cap: float = 400.0,
) -> np.ndarray:
    """Map physical VIIRS radiance (nW/cm^2/sr) to perceptual intensity in [0, 1].

    Uses a logarithmic compression curve so faint towns (~1-5 nW/cm^2/sr) remain
    visible while dense urban cores (~100-350+ nW/cm^2/sr) keep internal contrast
    instead of clipping to flat white.
    """
    clean = np.where(np.isfinite(radiance), radiance, 0.0)
    above = np.maximum(0.0, clean - noise_floor)
    denom = math.log1p((saturation_cap - noise_floor) / log_knee)
    mapped = np.log1p(above / log_knee) / denom
    return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def inverse_tonemap_radiance(
    norm: np.ndarray,
    noise_floor: float = 0.5,
    log_knee: float = 5.0,
    saturation_cap: float = 400.0,
) -> np.ndarray:
    """Invert `tonemap_radiance` back to approximate linear radiance (nW/cm^2/sr)."""
    n = np.clip(norm.astype(np.float32), 0.0, 1.0)
    denom = math.log1p((saturation_cap - noise_floor) / log_knee)
    rad = noise_floor + log_knee * np.expm1(n * denom)
    return np.where(n > 1e-4, rad, 0.0).astype(np.float32)


class ViirsProvider(ABC):
    """Abstract base for sampling VIIRS intensity on an EPSG:3857 grid."""

    @abstractmethod
    def read_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Return perceptual normalized float32 array (height, width) in [0, 1]."""

    def read_raw_radiance_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return linear physical radiance (nW/cm^2/sr) and boolean validity mask."""
        norm = self.read_mercator(bounds_3857, width, height)
        rad = inverse_tonemap_radiance(norm)
        return rad, np.ones_like(rad, dtype=bool)

    def has_lit_pixels(
        self,
        bounds_3857: tuple[float, float, float, float],
        min_radiance_nw: float | None = None,
    ) -> bool:
        """Fast conservative check for whether any lit VIIRS pixel exists inside bounds_3857."""
        if min_radiance_nw is None:
            minx, miny, maxx, maxy = bounds_3857
            _, south = mercator_to_lonlat(minx, miny)
            _, north = mercator_to_lonlat(maxx, maxy)
            min_radiance_nw = viirs_noise_floor_nw(0.5 * (south + north)) + 0.30
        rad, _ = self.read_raw_radiance_mercator(bounds_3857, 256, 256)
        return float(rad.max()) >= min_radiance_nw

    @abstractmethod
    def attribution(self) -> str:
        """Human-readable source attribution string."""


class GibsNoaa21Provider(ViirsProvider):
    """Zero-auth NASA GIBS NOAA-21 Gap-Filled BRDF-Corrected Day/Night Band reader (z8)."""

    def __init__(
        self,
        date: str = DEFAULT_GIBS_DATE,
        cache_dir: Path | None = None,
        floor: float = 0.16,
    ) -> None:
        self.date = date
        self.floor = floor
        self.cache_dir = (cache_dir / "gibs" / date) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        self._mem_cache: dict[tuple[int, int], Image.Image] = {}

    def attribution(self) -> str:
        return f"NASA GIBS / NOAA-21 VIIRS Gap-Filled BRDF Radiance ({self.date})"

    def _get_tile(self, tx: int, ty: int) -> Image.Image:
        key = (tx, ty)
        if key in self._mem_cache:
            return self._mem_cache[key]
        disk_path = (self.cache_dir / f"8_{ty}_{tx}.png") if self.cache_dir else None
        if disk_path and disk_path.exists():
            im = Image.open(disk_path).convert("RGBA").convert("L")
            self._mem_cache[key] = im
            return im

        url = GIBS_NOAA21_TMPL.format(date=self.date, z=8, y=ty, x=tx)
        resp = self._session.get(url, timeout=20)
        if resp.status_code == 404:
            im = Image.new("L", (256, 256), 0)
        else:
            resp.raise_for_status()
            if disk_path:
                disk_path.write_bytes(resp.content)
            im = Image.open(io.BytesIO(resp.content)).convert("RGBA").convert("L")
        self._mem_cache[key] = im
        return im

    def read_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> np.ndarray:
        minx, miny, maxx, maxy = bounds_3857
        west, south = mercator_to_lonlat(minx, miny)
        east, north = mercator_to_lonlat(maxx, maxy)
        x0, y0 = lonlat_to_tile_float(west, north, 8)
        x1, y1 = lonlat_to_tile_float(east, south, 8)

        n = 2**8
        tx0 = max(0, min(n - 1, int(math.floor(x0))))
        tx1 = max(0, min(n - 1, int(math.floor(x1))))
        ty0 = max(0, min(n - 1, int(math.floor(y0))))
        ty1 = max(0, min(n - 1, int(math.floor(y1))))

        canvas_w = (tx1 - tx0 + 1) * 256
        canvas_h = (ty1 - ty0 + 1) * 256
        canvas = Image.new("L", (canvas_w, canvas_h), 0)
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                canvas.paste(self._get_tile(tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))

        px0 = (x0 - tx0) * 256.0
        py0 = (y0 - ty0) * 256.0
        px1 = (x1 - tx0) * 256.0
        py1 = (y1 - ty0) * 256.0
        cropped = canvas.crop((px0, py0, px1, py1)).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        lum = np.asarray(cropped, dtype=np.float32) / 255.0
        # Remove opaque ocean/background offset (~0.07-0.16) cleanly
        norm = np.clip((lum - self.floor) / (1.0 - self.floor), 0.0, 1.0)
        # Gentle power curve to restore midtone separation on the 8-bit GIBS stretch
        return (norm**1.15).astype(np.float32)


class GeoTiffViirsProvider(ViirsProvider):
    """Annual VIIRS float32 radiance GeoTIFF reader (e.g., EOG VNL v2.2 or mosaicked VNP46A4)."""

    def __init__(
        self,
        path: str | Path,
        noise_floor: float = 0.5,
        log_knee: float = 5.0,
        saturation_cap: float = 400.0,
        label: str | None = None,
    ) -> None:
        self.path = str(path)
        self.noise_floor = noise_floor
        self.log_knee = log_knee
        self.saturation_cap = saturation_cap
        self._label = label or f"VIIRS Annual Radiance ({Path(self.path).name})"

    def attribution(self) -> str:
        return self._label

    def read_raw_radiance_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        minx, miny, maxx, maxy = bounds_3857
        dst = np.zeros((height, width), dtype=np.float32)
        dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)
        with rasterio.open(self.path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=CRS.from_epsg(3857),
                resampling=Resampling.bilinear,
                dst_nodata=-999.0,
            )
        valid = np.isfinite(dst) & (dst > -500.0)
        rad = np.where(valid, np.maximum(dst, 0.0), 0.0).astype(np.float32)
        return rad, valid

    def read_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> np.ndarray:
        rad, _ = self.read_raw_radiance_mercator(bounds_3857, width, height)
        return tonemap_radiance(rad, self.noise_floor, self.log_knee, self.saturation_cap)


class Vnp46a4Provider(ViirsProvider):
    """NASA Black Marble VNP46A4 Collection 2.0 annual HDF5 provider (requires EARTHDATA_TOKEN)."""

    DATASET_MAP = {
        "all_angle": "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/AllAngle_Composite_Snow_Free",
        "near_nadir": "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/NearNadir_Composite_Snow_Free",
    }
    DATASET_PATH = DATASET_MAP["all_angle"]

    def __init__(
        self,
        year: int = 2025,
        cache_dir: Path | None = None,
        token: str | None = None,
        noise_floor: float = 0.5,
        log_knee: float = 5.0,
        saturation_cap: float = 400.0,
        composite: str = "all_angle",
        max_cached_tiles: int = 16,
    ) -> None:
        self.year = year
        self.token = token or os.environ.get("EARTHDATA_TOKEN")
        self.noise_floor = noise_floor
        self.log_knee = log_knee
        self.saturation_cap = saturation_cap
        if composite not in self.DATASET_MAP:
            raise ValueError(f"Unknown VNP46A4 composite: {composite}")
        self.composite = composite
        self.dataset_path = self.DATASET_MAP[composite]
        self.cache_dir = (cache_dir or Path("cache")) / "vnp46a4" / str(year)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        self._session.auth = self._authorize
        if max_cached_tiles < 0:
            raise ValueError("max_cached_tiles must be nonnegative")
        self.max_cached_tiles = max_cached_tiles
        self._tile_url_cache: dict[tuple[int, int], str | None] = {}
        self._tile_array_cache: OrderedDict[tuple[int, int], _Granule | None] = OrderedDict()

    def _authorize(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        """Apply auth to the parsed destination of each hop, including CMR."""
        url = urlsplit(request.url)
        host = url.hostname or ""
        request.headers.pop("Authorization", None)
        if self.token and url.scheme == "https" and (
            host.endswith(".nasa.gov") or host == "n5eil01u.ecs.nsidc.org"
        ):
            request.headers["Authorization"] = f"Bearer {self.token}"
        return request

    def _get(
        self, url: str, consume: Callable[[requests.Response], _T], *,
        params: dict | None = None, timeout: int = 60,
    ) -> _T:
        # Retry the whole transfer, including failures while reading a streamed body.
        attempt = 0
        while True:
            cur = url
            retry_after = None
            try:
                for hop in range(8):
                    with self._session.get(
                        cur, params=params if hop == 0 else None, allow_redirects=False,
                        stream=True, timeout=timeout,
                    ) as response:
                        if response.is_redirect:
                            cur = urljoin(response.url, response.headers["Location"])
                            continue
                        response.raise_for_status()
                        return consume(response)
                raise requests.TooManyRedirects("Too many Earthdata redirects")
            except requests.HTTPError as exc:
                status = exc.response.status_code
                if attempt == 3 or not (status == 429 or 500 <= status < 600):
                    raise
                retry_after = exc.response.headers.get("Retry-After")
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                if attempt == 3:
                    raise
            time.sleep(_retry_delay(attempt, retry_after))
            attempt += 1

    def attribution(self) -> str:
        return f"NASA Black Marble VNP46A4 Collection 2.0 ({self.year})"

    @staticmethod
    def _hv_bounds(h: int, v: int) -> tuple[float, float, float, float]:
        west = -180.0 + h * 10.0
        east = west + 10.0
        north = 90.0 - v * 10.0
        south = north - 10.0
        return west, south, east, north

    def _find_granule_url(self, h: int, v: int) -> str | None:
        key = (h, v)
        if key in self._tile_url_cache:
            return self._tile_url_cache[key]
        west, south, east, north = self._hv_bounds(h, v)
        cx, cy = (west + east) / 2.0, (south + north) / 2.0
        params = {
            "short_name": "VNP46A4",
            "temporal": f"{self.year}-01-02T00:00:00Z,{self.year}-12-30T23:59:59Z",
            "point": f"{cx},{cy}",
            "page_size": 20,
        }
        result = self._get(CMR_SEARCH_URL, lambda r: r.json(), params=params, timeout=20)
        entries = result.get("feed", {}).get("entry", [])
        tag = f"h{h:02d}v{v:02d}"
        year_tag = f".A{self.year}001.{tag}."
        url: str | None = None
        for entry in entries:
            for link in entry.get("links", []):
                href = link.get("href", "")
                if href.endswith(".h5") and year_tag in href:
                    url = href
                    break
            if url:
                break
        if url is None:
            for entry in entries:
                for link in entry.get("links", []):
                    href = link.get("href", "")
                    if href.endswith(".h5") and tag in href:
                        url = href
                        break
                if url:
                    break
        self._tile_url_cache[key] = url
        return url

    def _download_with_earthdata_auth(self, url: str, dest: Path) -> _Granule:
        """Publish only after the selected composite has been read successfully."""

        def download(response: requests.Response) -> _Granule:
            stream = tempfile.NamedTemporaryFile(
                dir=dest.parent, prefix=f"{dest.name}.part.{os.getpid()}.", delete=False
            )
            tmp = Path(stream.name)
            try:
                with stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        stream.write(chunk)
                decoded = self._read_granule(tmp)
                tmp.replace(dest)
                return decoded
            finally:
                tmp.unlink(missing_ok=True)

        return self._get(url, download)

    def _load_hv_tile(self, h: int, v: int) -> _Granule | None:
        key = (h, v)
        cache = self._tile_array_cache
        if key in cache:
            cache.move_to_end(key)
            return cache[key]

        local = self.cache_dir / f"VNP46A4_{self.year}_h{h:02d}v{v:02d}.h5"
        if local.exists():
            tile = self._read_granule(local)
        else:
            # Keep the lock inode stable. Another process may have published while we waited.
            with local.with_suffix(".h5.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if local.exists():
                    tile = self._read_granule(local)
                elif url := self._find_granule_url(h, v):
                    if not self.token:
                        raise RuntimeError(
                            "VNP46A4 download requires EARTHDATA_TOKEN environment variable "
                            "(free bearer token from https://urs.earthdata.nasa.gov/). "
                            "For zero-auth testing, pass --viirs-source gibs."
                        )
                    tile = self._download_with_earthdata_auth(url, local)
                else:
                    tile = None

        cache[key] = tile
        if len(cache) > self.max_cached_tiles:
            cache.popitem(last=False)
        return tile

    def _read_granule(self, local: Path) -> _Granule:
        with h5py.File(local, "r") as hf:
            ds = hf[self.dataset_path]
            if not isinstance(ds, h5py.Dataset) or ds.ndim != 2 or not ds.size:
                raise ValueError(f"Invalid VNP46A4 dataset {self.dataset_path} in {local}")
            raw = ds[:].astype(np.float32)
            fill = ds.attrs.get("_FillValue", 65535.0)
            if isinstance(fill, np.ndarray):
                fill = float(fill.flat[0])
            scale = ds.attrs.get("scale_factor", 1.0)
            if isinstance(scale, np.ndarray):
                scale = float(scale.flat[0])
            offset = ds.attrs.get("add_offset", 0.0)
            if isinstance(offset, np.ndarray):
                offset = float(offset.flat[0])
            valid = (raw != fill) & np.isfinite(raw) & (raw >= 0) & (raw < 60000.0)
            arr = np.where(valid, raw * scale + offset, 0.0).astype(np.float32)
        return arr, valid

    def has_lit_pixels(
        self,
        bounds_3857: tuple[float, float, float, float],
        min_radiance_nw: float | None = None,
    ) -> bool:
        """Exact native-grid maximum check (no lossy coarse cubic downsampling!)."""
        minx, miny, maxx, maxy = bounds_3857
        west, south = mercator_to_lonlat(minx, miny)
        east, north = mercator_to_lonlat(maxx, maxy)
        if min_radiance_nw is None:
            # Conservative minimum noise floor across [south, north] so a coarse chunk
            # screen never skips a lower-latitude lit block inside the chunk.
            min_floor = (
                0.50
                if (south <= 0.0 <= north)
                else min(viirs_noise_floor_nw(south), viirs_noise_floor_nw(north))
            )
            min_radiance_nw = min_floor + 0.30
        h0 = max(0, min(35, int(math.floor((west + 180.0) / 10.0))))
        h1 = max(0, min(35, int(math.floor((east - 1e-9 + 180.0) / 10.0))))
        v0 = max(0, min(17, int(math.floor((90.0 - north) / 10.0))))
        v1 = max(0, min(17, int(math.floor((90.0 - (south + 1e-9)) / 10.0))))
        for v in range(v0, v1 + 1):
            for h in range(h0, h1 + 1):
                loaded = self._load_hv_tile(h, v)
                if loaded is None:
                    continue
                arr, valid = loaded
                tw, ts, te, tn = self._hv_bounds(h, v)
                nrows, ncols = arr.shape
                c0 = max(0, min(ncols - 1, int(math.floor((west - tw) / 10.0 * ncols))))
                c1 = max(0, min(ncols, int(math.ceil((east - tw) / 10.0 * ncols))))
                r0 = max(0, min(nrows - 1, int(math.floor((tn - north) / 10.0 * nrows))))
                r1 = max(0, min(nrows, int(math.ceil((tn - south) / 10.0 * nrows))))
                if r1 > r0 and c1 > c0:
                    sub = arr[r0:r1, c0:c1]
                    sub_v = valid[r0:r1, c0:c1]
                    if float(sub.max(where=sub_v, initial=-np.inf)) >= min_radiance_nw:
                        return True
        return False

    def read_raw_radiance_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        minx, miny, maxx, maxy = bounds_3857
        west, south = mercator_to_lonlat(minx, miny)
        east, north = mercator_to_lonlat(maxx, maxy)

        h0 = max(0, min(35, int(math.floor((west + 180.0) / 10.0))))
        h1 = max(0, min(35, int(math.floor((east - 1e-9 + 180.0) / 10.0))))
        v0 = max(0, min(17, int(math.floor((90.0 - north) / 10.0))))
        v1 = max(0, min(17, int(math.floor((90.0 - (south + 1e-9)) / 10.0))))

        dst = np.zeros((height, width), dtype=np.float32)
        dst_valid = np.zeros((height, width), dtype=bool)
        dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)

        for v in range(v0, v1 + 1):
            for h in range(h0, h1 + 1):
                loaded = self._load_hv_tile(h, v)
                if loaded is None:
                    continue
                arr, valid = loaded
                tw, ts, te, tn = self._hv_bounds(h, v)
                src_transform = Affine(
                    (te - tw) / arr.shape[1], 0.0, tw, 0.0, -(tn - ts) / arr.shape[0], tn
                )
                tmp = np.zeros((height, width), dtype=np.float32)
                reproject(
                    source=arr,
                    destination=tmp,
                    src_transform=src_transform,
                    src_crs=CRS.from_epsg(4326),
                    dst_transform=dst_transform,
                    dst_crs=CRS.from_epsg(3857),
                    resampling=Resampling.bilinear,
                    dst_nodata=0.0,
                )
                tmp_v = np.zeros((height, width), dtype=np.uint8)
                reproject(
                    source=valid.astype(np.uint8),
                    destination=tmp_v,
                    src_transform=src_transform,
                    src_crs=CRS.from_epsg(4326),
                    dst_transform=dst_transform,
                    dst_crs=CRS.from_epsg(3857),
                    resampling=Resampling.nearest,
                    dst_nodata=0,
                )
                m = tmp_v > 0
                dst = np.where(m, np.maximum(dst, np.maximum(tmp, 0.0)), dst)
                dst_valid |= m

        return dst, dst_valid

    def read_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> np.ndarray:
        rad, _ = self.read_raw_radiance_mercator(bounds_3857, width, height)
        return tonemap_radiance(rad, self.noise_floor, self.log_knee, self.saturation_cap)
