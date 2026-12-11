"""Optional Overture Maps road/bridge fetcher & rasterizer (DuckDB -> rasterio)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb
import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.ops import transform as shapely_transform

from .tiling import lonlat_to_mercator, mercator_to_lonlat

DEFAULT_OVERTURE_RELEASE = "2026-11-18.0"

ROAD_CLASS_WEIGHTS: dict[str, float] = {
    "motorway": 1.00,
    "trunk": 0.90,
    "primary": 0.78,
    "secondary": 0.58,
    "tertiary": 0.36,
    "residential": 0.18,
    "unclassified": 0.12,
}


def _geom_wgs84_to_mercator(geom):
    def _proj(xs, ys, zs=None):
        out_x = []
        out_y = []
        for x, y in zip(xs, ys):
            mx, my = lonlat_to_mercator(x, y)
            out_x.append(mx)
            out_y.append(my)
        return (out_x, out_y) if zs is None else (out_x, out_y, zs)

    return shapely_transform(_proj, geom)


class OvertureRoadsProvider:
    """Queries Overture Maps Transportation segments from public S3 via DuckDB.

    Highlights lit highways, arterials, and bridges (which cross dark water
    otherwise masked out by WorldCover). Note: Overture Transportation derives
    from OpenStreetMap and carries ODbL share-alike attribution.
    """

    def __init__(
        self,
        release: str = DEFAULT_OVERTURE_RELEASE,
        cache_dir: Path | None = None,
    ) -> None:
        self.release = release
        self.cache_dir = (cache_dir / "overture" / release) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect()
        self._con.execute("INSTALL spatial; LOAD spatial;")
        self._con.execute("INSTALL httpfs; LOAD httpfs;")
        self._con.execute("SET s3_region='us-west-2';")

    def attribution(self) -> str:
        return f"Overture Maps Transportation ({self.release}, ODbL / OSM contributors)"

    def _query_bbox_wgs84(
        self, bbox: tuple[float, float, float, float]
    ) -> list[tuple[bytes, str]]:
        west, south, east, north = bbox
        cache_file: Path | None = None
        if self.cache_dir:
            key = hashlib.sha1(
                f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}".encode()
            ).hexdigest()[:16]
            cache_file = self.cache_dir / f"roads_{key}.parquet"
            if cache_file.exists():
                rows = self._con.execute(
                    f"SELECT wkb, class FROM read_parquet('{cache_file}')"
                ).fetchall()
                return [(bytes(wkb), cls) for wkb, cls in rows]

        classes = ", ".join(f"'{c}'" for c in ROAD_CLASS_WEIGHTS)
        s3_glob = (
            f"s3://overturemaps-us-west-2/release/{self.release}/"
            "theme=transportation/type=segment/*"
        )
        sql = f"""
            SELECT ST_AsWKB(geometry) AS wkb, class
            FROM read_parquet('{s3_glob}', hive_partitioning=1)
            WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
              AND bbox.ymin <= {north} AND bbox.ymax >= {south}
              AND subtype = 'road'
              AND class IN ({classes})
        """
        if cache_file:
            self._con.execute(f"COPY ({sql}) TO '{cache_file}' (FORMAT PARQUET)")
            rows = self._con.execute(
                f"SELECT wkb, class FROM read_parquet('{cache_file}')"
            ).fetchall()
        else:
            rows = self._con.execute(sql).fetchall()
        return [(bytes(wkb), cls) for wkb, cls in rows]

    def read_prior_mercator(
        self,
        bounds_3857: tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Rasterize road network onto an EPSG:3857 grid with class weights in [0, 1]."""
        minx, miny, maxx, maxy = bounds_3857
        west, south = mercator_to_lonlat(minx, miny)
        east, north = mercator_to_lonlat(maxx, maxy)
        rows = self._query_bbox_wgs84((west, south, east, north))
        if not rows:
            return np.zeros((height, width), dtype=np.float32)

        # Sort ascending by weight so higher-class roads overwrite lower-class roads
        rows.sort(key=lambda r: ROAD_CLASS_WEIGHTS.get(r[1], 0.0))
        shapes = []
        for wkb, cls in rows:
            w = ROAD_CLASS_WEIGHTS.get(cls, 0.0)
            if w <= 0:
                continue
            geom = shapely.from_wkb(wkb)
            if geom is None or geom.is_empty:
                continue
            shapes.append((_geom_wgs84_to_mercator(geom), w))

        if not shapes:
            return np.zeros((height, width), dtype=np.float32)

        transform = from_bounds(minx, miny, maxx, maxy, width, height)
        out = rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0.0,
            all_touched=True,
            dtype=np.float32,
        )
        return out
