"""Overture Maps public S3 fetcher & per-block parquet cache (DuckDB spatial)."""

from __future__ import annotations

import hashlib
import random
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import duckdb

_EXTENSION_LOCK = threading.Lock()
_EXTENSIONS_INSTALLED = False

DEFAULT_OVERTURE_RELEASE = "2026-11-18.0"

ROAD_CLASSES = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "unclassified",
)


INFRASTRUCTURE_CLASSES = (
    "apron",
    "airport_gate",
    "pier",
    "quay",
    "storage_tank",
    "parking",
    "platform",
)


@dataclass(frozen=True)
class OvertureBlockCache:
    buildings: Path
    places: Path
    roads: Path
    landuse: Path
    infrastructure: Path | None = None


def _copy_parquet(con: duckdb.DuckDBPyConnection, path: Path, query: str) -> None:
    """Retry only the failed S3 theme, keeping previously published files."""
    for attempt in range(4):
        tmp = path.with_suffix(f".parquet.part.{uuid.uuid4().hex}")
        try:
            con.execute(f"COPY ({query}) TO '{tmp}' (FORMAT PARQUET)")
            tmp.replace(path)
            return
        except (duckdb.IOException, ConnectionError, TimeoutError):
            if attempt == 3:
                raise
        finally:
            tmp.unlink(missing_ok=True)
        time.sleep(2**attempt + random.uniform(0, 1))


class OvertureFetcher:
    """Queries and caches Overture Maps themes for any WGS84 bounding box.

    Streams directly from public AWS S3 (`s3://overturemaps-us-west-2`, no auth)
    using DuckDB bbox predicate pushdown and stores compact local Parquet files
    keyed by bbox so retries and zoom/tuning iterations are instantaneous.
    """

    def __init__(
        self,
        release: str = DEFAULT_OVERTURE_RELEASE,
        cache_dir: Path | None = None,
        prebuilt_prefix: Path | None = None,
        duckdb_memory_limit: str = "3GB",
        duckdb_threads: int = 2,
    ) -> None:
        self.release = release
        self.cache_dir = (cache_dir or Path("cache")) / "overture" / release
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prebuilt_prefix = prebuilt_prefix
        self.duckdb_memory_limit = duckdb_memory_limit
        self.duckdb_threads = max(1, int(duckdb_threads))
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._conns: list[duckdb.DuckDBPyConnection] = []

    def attribution(self) -> str:
        return f"Overture Maps ({self.release}, ODbL / OSM contributors)"

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con: duckdb.DuckDBPyConnection | None = getattr(self._local, "con", None)
        if con is None:
            global _EXTENSIONS_INSTALLED
            con = duckdb.connect()
            con.execute(f"SET memory_limit = '{self.duckdb_memory_limit}';")
            con.execute(f"SET threads = {self.duckdb_threads};")
            con.execute("SET preserve_insertion_order = false;")
            with _EXTENSION_LOCK:
                if not _EXTENSIONS_INSTALLED:
                    con.execute("INSTALL spatial;")
                    con.execute("INSTALL httpfs;")
                    _EXTENSIONS_INSTALLED = True
            con.execute("LOAD spatial;")
            con.execute("LOAD httpfs;")
            con.execute("SET s3_region='us-west-2';")
            con.execute("SET geometry_always_xy = true;")
            self._local.con = con
            with self._conns_lock:
                self._conns.append(con)
        return con

    def close(self) -> None:
        """Close all thread-local DuckDB connections opened by this fetcher."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for con in conns:
            try:
                con.close()
            except Exception:
                pass
        self._local = threading.local()

    def fetch_bbox(self, bbox: tuple[float, float, float, float]) -> OvertureBlockCache:
        """Ensure buildings, places, roads, and landuse parquets exist for bbox=(W,S,E,N)."""
        if self.prebuilt_prefix is not None:
            p = self.prebuilt_prefix
            r_v2 = Path(f"{p}_roads_v2.parquet")
            r_path = r_v2 if r_v2.exists() else Path(f"{p}_roads.parquet")
            i_path = Path(f"{p}_infrastructure.parquet")
            return OvertureBlockCache(
                buildings=Path(f"{p}_buildings.parquet"),
                places=Path(f"{p}_places.parquet"),
                roads=r_path,
                landuse=Path(f"{p}_landuse.parquet"),
                infrastructure=i_path if i_path.exists() else None,
            )

        west, south, east, north = bbox
        key = hashlib.sha1(
            f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}".encode()
        ).hexdigest()[:16]
        b_path = self.cache_dir / f"{key}_buildings.parquet"
        p_path = self.cache_dir / f"{key}_places.parquet"
        r_path = self.cache_dir / f"{key}_roads_v2.parquet"
        l_path = self.cache_dir / f"{key}_landuse.parquet"
        i_path = self.cache_dir / f"{key}_infrastructure.parquet"

        if (
            b_path.exists()
            and p_path.exists()
            and r_path.exists()
            and l_path.exists()
            and i_path.exists()
        ):
            return OvertureBlockCache(b_path, p_path, r_path, l_path, i_path)

        con = self._connect()
        s3 = f"s3://overturemaps-us-west-2/release/{self.release}"

        if not b_path.exists():
            _copy_parquet(
                con, b_path,
                f"""
                  SELECT
                    ST_X(ST_Centroid(geometry)) AS lon,
                    ST_Y(ST_Centroid(geometry)) AS lat,
                    ST_Area_Spheroid(geometry) AS area_m2,
                    COALESCE(height, num_floors * 3.5, 6.0) AS height_m,
                    COALESCE(subtype, 'unknown') AS subtype,
                    COALESCE(class, 'unknown') AS bclass
                  FROM read_parquet('{s3}/theme=buildings/type=building/*', hive_partitioning=1)
                  WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
                    AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                """
            )

        if not p_path.exists():
            _copy_parquet(
                con, p_path,
                f"""
                  SELECT
                    ST_X(geometry) AS lon,
                    ST_Y(geometry) AS lat,
                    COALESCE(basic_category, 'unknown') AS category,
                    COALESCE(confidence, 0.5) AS confidence
                  FROM read_parquet('{s3}/theme=places/type=place/*', hive_partitioning=1)
                  WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
                    AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                    AND COALESCE(confidence, 0.5) >= 0.45
                """
            )

        if not r_path.exists():
            cls_sql = ", ".join(f"'{c}'" for c in ROAD_CLASSES)
            _copy_parquet(
                con, r_path,
                f"""
                  WITH box AS MATERIALIZED (
                    SELECT
                      geometry,
                      class,
                      road_flags,
                      bbox.xmin AS xmin,
                      bbox.ymin AS ymin,
                      bbox.xmax AS xmax,
                      bbox.ymax AS ymax
                    FROM read_parquet('{s3}/theme=transportation/type=segment/*', hive_partitioning=1)
                    WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
                      AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                      AND subtype = 'road'
                      AND class IN ({cls_sql})
                  )
                  SELECT
                    ST_AsWKB(geometry) AS wkb,
                    class,
                    COALESCE(
                      list_bool_or(
                        list_transform(
                          COALESCE(road_flags, []),
                          lambda f: list_contains(COALESCE(f."values", []), 'is_bridge')
                        )
                      ),
                      FALSE
                    ) AS is_bridge,
                    xmin,
                    ymin,
                    xmax,
                    ymax
                  FROM box
                  WHERE NOT COALESCE(
                    list_bool_or(
                      list_transform(
                        COALESCE(road_flags, []),
                        lambda f: (
                          list_contains(COALESCE(f."values", []), 'is_tunnel')
                          OR list_contains(COALESCE(f."values", []), 'is_under_construction')
                        )
                        AND (
                          f."between" IS NULL
                          OR (f."between"[2] - f."between"[1]) >= 0.45
                        )
                      )
                    ),
                    FALSE
                  )
                """
            )

        if not l_path.exists():
            _copy_parquet(
                con, l_path,
                f"""
                  SELECT
                    ST_AsWKB(geometry) AS wkb,
                    COALESCE(subtype, 'unknown') AS subtype,
                    COALESCE(class, 'unknown') AS lclass,
                    bbox.xmin AS xmin,
                    bbox.ymin AS ymin,
                    bbox.xmax AS xmax,
                    bbox.ymax AS ymax
                  FROM read_parquet('{s3}/theme=base/type=land_use/*', hive_partitioning=1)
                  WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
                    AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                    AND subtype IN ('commercial', 'industrial', 'transportation', 'developed')
                """
            )

        if not i_path.exists():
            inf_sql = ", ".join(f"'{c}'" for c in INFRASTRUCTURE_CLASSES)
            _copy_parquet(
                con, i_path,
                f"""
                  SELECT
                    ST_AsWKB(geometry) AS wkb,
                    COALESCE(subtype, 'unknown') AS subtype,
                    COALESCE(class, 'unknown') AS iclass,
                    ST_GeometryType(geometry) AS gtype,
                    bbox.xmin AS xmin,
                    bbox.ymin AS ymin,
                    bbox.xmax AS xmax,
                    bbox.ymax AS ymax
                  FROM read_parquet('{s3}/theme=base/type=infrastructure/*', hive_partitioning=1)
                  WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
                    AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                    AND class IN ({inf_sql})
                """
            )

        return OvertureBlockCache(b_path, p_path, r_path, l_path, i_path)
