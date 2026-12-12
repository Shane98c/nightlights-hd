"""Overture Maps public S3 fetcher & per-block parquet cache (DuckDB spatial)."""

from __future__ import annotations

import hashlib
import random
import sys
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
)

LANDUSE_CLASSES = (
    "port",
    "harbour",
    "terminal",
    "industrial",
    "works",
    "railway",
)


@dataclass(frozen=True)
class OvertureBlockCache:
    buildings: Path
    places: Path
    roads: Path
    landuse: Path
    infrastructure: Path | None = None
    land: Path | None = None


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
            l_v2 = Path(f"{p}_landuse_v2.parquet")
            l_path = l_v2 if l_v2.exists() else Path(f"{p}_landuse.parquet")
            i_v2 = Path(f"{p}_infrastructure_v2.parquet")
            i_path = i_v2 if i_v2.exists() else Path(f"{p}_infrastructure.parquet")
            land_path = Path(f"{p}_land.parquet")
            return OvertureBlockCache(
                buildings=Path(f"{p}_buildings.parquet"),
                places=Path(f"{p}_places.parquet"),
                roads=r_path,
                landuse=l_path,
                infrastructure=i_path if i_path.exists() else None,
                land=land_path if land_path.exists() else None,
            )

        west, south, east, north = bbox
        key = hashlib.sha1(
            f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}".encode()
        ).hexdigest()[:16]
        b_path = self.cache_dir / f"{key}_buildings.parquet"
        p_path = self.cache_dir / f"{key}_places.parquet"
        r_path = self.cache_dir / f"{key}_roads_v2.parquet"
        l_path = self.cache_dir / f"{key}_landuse_v2.parquet"
        i_path = self.cache_dir / f"{key}_infrastructure_v2.parquet"
        land_path = self.cache_dir / f"{key}_land.parquet"

        if (
            b_path.exists()
            and p_path.exists()
            and r_path.exists()
            and l_path.exists()
            and i_path.exists()
            and land_path.exists()
        ):
            return OvertureBlockCache(b_path, p_path, r_path, l_path, i_path, land_path)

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
            lu_cls_sql = ", ".join(f"'{c}'" for c in LANDUSE_CLASSES)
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
                    AND class IN ({lu_cls_sql})
                """
            )

        if not i_path.exists():
            # Extend pier/quay fetch to the union envelope of industrial/works polygons
            # already cached in l_path (+0.006 deg, capped at 0.5 deg outside bbox) so
            # large waterfront ports straddling chunk boundaries see identical piers in
            # every chunk (zero cross-chunk seams).
            pwest, psouth, peast, pnorth = west, south, east, north
            try:
                res = con.execute(
                    f"""
                    SELECT MIN(xmin), MIN(ymin), MAX(xmax), MAX(ymax)
                    FROM read_parquet('{l_path}')
                    WHERE lclass IN ('industrial', 'works')
                    """
                )
                row = res.fetchone() if hasattr(res, "fetchone") else None
                if row and all(v is not None for v in row):
                    pad = 0.006
                    pwest = max(west - 0.5, min(west, float(row[0]) - pad))
                    psouth = max(south - 0.5, min(south, float(row[1]) - pad))
                    peast = min(east + 0.5, max(east, float(row[2]) + pad))
                    pnorth = min(north + 0.5, max(north, float(row[3]) + pad))
            except Exception as exc:
                if l_path.exists() and l_path.stat().st_size > 128:
                    print(
                        f"  [overture] pier-envelope read failed for bbox={bbox}: {exc}",
                        file=sys.stderr,
                    )

            inf_sql = ", ".join(f"'{c}'" for c in INFRASTRUCTURE_CLASSES)
            if (pwest, psouth, peast, pnorth) != (west, south, east, north):
                # Keep a single top-level AND bounding-box predicate so DuckDB pushes down
                # Parquet file/row-group min-max pruning cleanly on S3!
                where_sql = f"""
                  bbox.xmin <= {peast} AND bbox.xmax >= {pwest}
                  AND bbox.ymin <= {pnorth} AND bbox.ymax >= {psouth}
                  AND class IN ({inf_sql})
                  AND (
                    class IN ('pier', 'quay')
                    OR (
                      bbox.xmin <= {east} AND bbox.xmax >= {west}
                      AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                    )
                  )
                """
            else:
                where_sql = f"""
                  bbox.xmin <= {east} AND bbox.xmax >= {west}
                  AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                  AND class IN ({inf_sql})
                """
            _copy_parquet(
                con, i_path,
                f"""
                  SELECT
                    ST_AsWKB(geometry) AS wkb,
                    COALESCE(class, 'unknown') AS iclass,
                    bbox.xmin AS xmin,
                    bbox.ymin AS ymin,
                    bbox.xmax AS xmax,
                    bbox.ymax AS ymax
                  FROM read_parquet('{s3}/theme=base/type=infrastructure/*', hive_partitioning=1)
                  WHERE {where_sql}
                """
            )

        if not land_path.exists():
            # Only fetch Overture coastline land polygons from S3 if this chunk actually
            # contains an explicit port/harbour/terminal/railway yard or an industrial/works
            # polygon near a pier/quay; otherwise write an empty 0-row schema-valid file.
            needs_land = True
            try:
                res = con.execute(
                    f"""
                    SELECT
                      EXISTS (
                        SELECT 1 FROM read_parquet('{l_path}')
                        WHERE lclass IN ('port', 'harbour', 'terminal', 'railway')
                      )
                      OR EXISTS (
                        SELECT 1
                        FROM read_parquet('{l_path}') AS lu
                        JOIN read_parquet('{i_path}') AS inf
                          ON inf.iclass IN ('pier', 'quay')
                         AND lu.xmin <= inf.xmax + 0.006 AND lu.xmax >= inf.xmin - 0.006
                         AND lu.ymin <= inf.ymax + 0.006 AND lu.ymax >= inf.ymin - 0.006
                        WHERE lu.lclass IN ('industrial', 'works')
                      )
                    """
                )
                row = res.fetchone() if hasattr(res, "fetchone") else None
                if row is not None and row[0] is not None:
                    needs_land = bool(row[0])
            except Exception:
                needs_land = True

            if needs_land:
                _copy_parquet(
                    con, land_path,
                    f"""
                      SELECT
                        ST_AsWKB(geometry) AS wkb,
                        bbox.xmin AS xmin,
                        bbox.ymin AS ymin,
                        bbox.xmax AS xmax,
                        bbox.ymax AS ymax
                      FROM read_parquet('{s3}/theme=base/type=land/*', hive_partitioning=1)
                      WHERE bbox.xmin <= {east} AND bbox.xmax >= {west}
                        AND bbox.ymin <= {north} AND bbox.ymax >= {south}
                        AND subtype = 'land'
                        AND ST_GeometryType(geometry) IN ('POLYGON', 'MULTIPOLYGON')
                    """
                )
            else:
                _copy_parquet(
                    con, land_path,
                    """
                      SELECT
                        ''::BLOB AS wkb,
                        0.0::DOUBLE AS xmin,
                        0.0::DOUBLE AS ymin,
                        0.0::DOUBLE AS xmax,
                        0.0::DOUBLE AS ymax
                      WHERE FALSE
                    """
                )

        return OvertureBlockCache(b_path, p_path, r_path, l_path, i_path, land_path)
