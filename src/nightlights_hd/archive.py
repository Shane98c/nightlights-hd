"""Tile pyramid generation, SQLite staging store, and PMTiles v3 packing & verification."""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pmtiles.reader import MmapSource, Reader
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer

TILE_SIZE = 256


def encode_tile_webp(rgba: np.ndarray, quality: int = 86) -> bytes:
    """Encode an RGBA uint8 (256, 256, 4) array to WebP bytes."""
    im = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def encode_tile_png(rgba: np.ndarray) -> bytes:
    """Encode an RGBA uint8 (256, 256, 4) array to fast lossless PNG for staging/overviews."""
    im = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def decode_tile_rgba(data: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(data)).convert("RGBA")
    return np.asarray(im, dtype=np.uint8)


def downsample_quad(
    tl: np.ndarray | None,
    tr: np.ndarray | None,
    bl: np.ndarray | None,
    br: np.ndarray | None,
    target_z: int | None = None,
) -> np.ndarray:
    """Downsample up to four 256x256 RGBA child tiles into one 256x256 parent tile.

    Uses pure flux-conserving linear-light (gamma 2.2) 2x2 averaging so high-zoom city
    detail stays crisp and warm-chromatic without ever amplifying isolated pixels, shifting
    grayscale neutrality, or compounding exposure across zoom levels.
    """
    _ = target_z  # Retained for signature compatibility; exposure is never compounded recursively.
    canvas = np.zeros((TILE_SIZE * 2, TILE_SIZE * 2, 4), dtype=np.uint8)
    if tl is not None:
        canvas[:TILE_SIZE, :TILE_SIZE] = tl
    if tr is not None:
        canvas[:TILE_SIZE, TILE_SIZE:] = tr
    if bl is not None:
        canvas[TILE_SIZE:, :TILE_SIZE] = bl
    if br is not None:
        canvas[TILE_SIZE:, TILE_SIZE:] = br

    arr = canvas.astype(np.float32) / 255.0
    a = arr[..., 3:4]
    disp = arr[..., :3] * a

    gamma = 2.2
    lin = np.power(np.clip(disp, 0.0, 1.0), gamma)
    lin_out = np.clip(lin.reshape(TILE_SIZE, 2, TILE_SIZE, 2, 3).mean(axis=(1, 3)), 0.0, 1.0)
    disp_out = np.power(lin_out, 1.0 / gamma)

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


class StageError(RuntimeError):
    """A build cannot safely proceed with the current stage or available disk."""


def _check_space(phase: str, *allocations: tuple[Path, int]) -> None:
    """Combine additional allocations on the same volume, leaving 1 GB for WAL and overhead."""
    volumes: dict[int, tuple[Path, int]] = {}
    for path, size in allocations:
        device = path.stat().st_dev
        directory, total = volumes.get(device, (path, 1_000_000_000))
        volumes[device] = directory, total + size
    for directory, required in volumes.values():
        free = shutil.disk_usage(directory).free
        if free < required:
            raise StageError(
                f"Insufficient disk space for {phase} on {directory.resolve()}: "
                f"{free / 1e9:.2f} GB available, estimated {required / 1e9:.2f} GB required. "
                "Free space or move the build to a larger volume, then retry with --resume."
            )


class TileStageDB:
    """Resumable SQLite staging database for raster tiles before PMTiles packing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path))
        self.con.execute("PRAGMA journal_mode=WAL;")
        self.con.execute("PRAGMA synchronous=NORMAL;")
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS tiles (
                z INTEGER NOT NULL,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                data BLOB NOT NULL,
                PRIMARY KEY (z, x, y)
            ) WITHOUT ROWID
            """
        )
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS completed_blocks (
                block_id TEXT PRIMARY KEY
            ) WITHOUT ROWID
            """
        )
        self.con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.con.commit()

    def prepare_build(self, fingerprint: dict[str, Any], *, resume: bool) -> None:
        """Initialize a new stage or verify that all existing blocks are reusable."""
        encoded = json.dumps(fingerprint, sort_keys=True, allow_nan=False)
        with self.con:
            if resume:
                row = self.con.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
                if row:
                    if row[0] != encoded:
                        old, new = json.loads(row[0]), json.loads(encoded)
                        changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
                        raise StageError(
                            f"Cannot --resume {self.path}: build fingerprint mismatch "
                            f"({', '.join(changed)}). Restore the original options or start "
                            "a fresh build without --resume."
                        )
                    return
                if self.con.execute(
                    "SELECT EXISTS(SELECT 1 FROM tiles) OR EXISTS(SELECT 1 FROM completed_blocks)"
                ).fetchone()[0]:
                    raise StageError(
                        f"Cannot --resume {self.path}: missing build fingerprint. "
                        "Start a fresh build without --resume."
                    )
            else:
                self.con.execute("DELETE FROM tiles")
                self.con.execute("DELETE FROM completed_blocks")
                self.con.execute("DELETE FROM meta")
            self.con.execute("INSERT INTO meta VALUES ('fingerprint', ?)", (encoded,))

    def close(self) -> None:
        self.con.close()

    def is_block_done(self, block_id: str) -> bool:
        row = self.con.execute(
            "SELECT 1 FROM completed_blocks WHERE block_id = ?", (block_id,)
        ).fetchone()
        return row is not None

    def commit_block(self, block_id: str, tiles: list[tuple[int, int, int, bytes]]) -> None:
        """Publish a block and its completion marker in one transaction, even for dark blocks."""
        with self.con:
            self._insert_tiles(tiles)
            self.con.execute(
                "INSERT OR IGNORE INTO completed_blocks (block_id) VALUES (?)", (block_id,)
            )

    def mark_block_done(self, block_id: str) -> None:
        self.commit_block(block_id, [])

    def _insert_tiles(self, tiles: list[tuple[int, int, int, bytes]]) -> None:
        self.con.executemany(
            "INSERT OR REPLACE INTO tiles (z, x, y, data) VALUES (?, ?, ?, ?)", tiles
        )

    def put_tiles(self, tiles: list[tuple[int, int, int, bytes]]) -> None:
        with self.con:
            self._insert_tiles(tiles)

    def build_overviews(
        self, max_zoom: int, min_zoom: int = 0, webp_quality: int = 86, *,
        output_path: Path | None = None,
        viirs_provider: Any = None,
        bounds: tuple[float, float, float, float] | None = None,
        palette: str = "warm",
        workers: int | None = None,
    ) -> dict[int, int]:
        """Build overview pyramid from max_zoom down to min_zoom.

        When a Vnp46a4Provider and build bounds are supplied, uses pure linear-light
        downsampling for z11-z10, blends with native VNP46A4 radiance across z9-z8, and
        renders z7-z0 directly from spherical-area-weighted native VNP46A4 radiance.
        """
        from nightlights_hd.viirs import Vnp46a4Provider
        from nightlights_hd.viirs_overviews import build_viirs_low_zoom_overviews

        count, payload = self.con.execute(
            "SELECT COUNT(*), COALESCE(SUM(length(data) + 64), 0) FROM tiles WHERE z = ?",
            (max_zoom,),
        ).fetchone()
        # Existing stage pages are already paid for. Allow half again for the
        # overview pyramid (~1/3 for dense tiles, more for sparse regions).
        pages = self.con.execute("PRAGMA page_count").fetchone()[0]
        unused = self.con.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = self.con.execute("PRAGMA page_size").fetchone()[0]
        growth = max(0, (pages - unused) // 2 - unused) * page_size if min_zoom < max_zoom else 0
        allocations = [(self.path.parent, growth)]
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            estimate = payload + (payload // 2 if min_zoom < max_zoom else 0)
            allocations.extend([(output_path.parent, estimate), (Path(tempfile.gettempdir()), estimate)])
        _check_space("SQLite overviews and export" if output_path else "SQLite overviews", *allocations)
        with self.con:
            self.con.execute("DELETE FROM tiles WHERE z < ?", (max_zoom,))
        counts = {max_zoom: count}

        use_native_viirs = (
            isinstance(viirs_provider, Vnp46a4Provider)
            and bounds is not None
            and min_zoom <= 9
            and max_zoom > min_zoom
        )
        emitter_min_zoom = max(min_zoom, 7) if use_native_viirs else min_zoom

        n_threads = max(1, min(workers or (os.cpu_count() or 4), 16))

        def _downsample_parent(
            item: tuple[int, int, list[tuple[int, int, bytes]], int],
        ) -> tuple[int, int, int, bytes] | None:
            px, py, raw_kids, target_z = item
            cx, cy = px * 2, py * 2
            kids: dict[tuple[int, int], np.ndarray] = {
                (x - cx, y - cy): decode_tile_rgba(data) for x, y, data in raw_kids
            }
            parent_rgba = downsample_quad(
                kids.get((0, 0)),
                kids.get((1, 0)),
                kids.get((0, 1)),
                kids.get((1, 1)),
                target_z=target_z,
            )
            if parent_rgba[..., 3].max() < 2:
                return None
            # Stage overviews as lossless PNG so repeated downsampling never desaturates
            # isolated warm/amber lights; WebP encoding happens once in export_pmtiles().
            return (target_z, px, py, encode_tile_png(parent_rgba))

        batch_size = 256
        for z in range(max_zoom - 1, emitter_min_zoom - 1, -1):
            child_z = z + 1
            parents = self.con.execute(
                "SELECT DISTINCT x >> 1 AS px, y >> 1 AS py FROM tiles WHERE z = ?",
                (child_z,),
            ).fetchall()
            if not parents:
                counts[z] = 0
                continue
            if n_threads > 1 and len(parents) > 8:
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    for start in range(0, len(parents), batch_size):
                        chunk_parents = parents[start : start + batch_size]
                        work = []
                        for px, py in chunk_parents:
                            cx, cy = px * 2, py * 2
                            rows = self.con.execute(
                                """
                                SELECT x, y, data FROM tiles
                                WHERE z = ? AND x IN (?, ?) AND y IN (?, ?)
                                """,
                                (child_z, cx, cx + 1, cy, cy + 1),
                            ).fetchall()
                            work.append((px, py, rows, z))
                        out_batch = [
                            res for res in pool.map(_downsample_parent, work) if res is not None
                        ]
                        if out_batch:
                            self.put_tiles(out_batch)
            else:
                batch: list[tuple[int, int, int, bytes]] = []
                for px, py in parents:
                    cx, cy = px * 2, py * 2
                    rows = self.con.execute(
                        """
                        SELECT x, y, data FROM tiles
                        WHERE z = ? AND x IN (?, ?) AND y IN (?, ?)
                        """,
                        (child_z, cx, cx + 1, cy, cy + 1),
                    ).fetchall()
                    res = _downsample_parent((px, py, rows, z))
                    if res is not None:
                        batch.append(res)
                    if len(batch) >= 500:
                        self.put_tiles(batch)
                        batch.clear()
                if batch:
                    self.put_tiles(batch)
            cur = self.con.execute("SELECT COUNT(*) FROM tiles WHERE z = ?", (z,)).fetchone()
            counts[z] = int(cur[0]) if cur else 0

        if use_native_viirs:
            assert bounds is not None
            viirs_counts = build_viirs_low_zoom_overviews(
                self,
                viirs_provider,
                bounds=bounds,
                max_zoom=max_zoom,
                min_zoom=min_zoom,
                palette=palette,
            )
            counts.update(viirs_counts)

        return counts

    def export_pmtiles(
        self,
        output_path: Path,
        bounds: tuple[float, float, float, float],
        min_zoom: int,
        max_zoom: int,
        metadata: dict[str, Any],
        webp_quality: int = 86,
        workers: int | None = None,
    ) -> dict[str, Any]:
        """Pack staged tiles in Hilbert order into a PMTiles v3 WebP archive.

        Any lossless PNG tiles staged during build/overviews are encoded to WebP once here.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Writer spools tile data in the system temp directory while writing
        # the output .part. Use staged payload sizes as a conservative WebP estimate.
        estimate = self.con.execute(
            "SELECT COALESCE(SUM(length(data) + 64), 0) FROM tiles"
        ).fetchone()[0]
        _check_space(
            "PMTiles export", (output_path.parent, estimate), (Path(tempfile.gettempdir()), estimate)
        )
        if not estimate:
            raise StageError("No lit tiles to export. Check the build bounds and VIIRS source.")
        # Collect (tile_id, z, x, y) sorted by Hilbert tile_id as required by PMTiles v3
        rows = self.con.execute("SELECT z, x, y FROM tiles")
        ordered = sorted((zxy_to_tileid(z, x, y), z, x, y) for z, x, y in rows)

        west, south, east, north = bounds
        center_lon = (west + east) / 2.0
        center_lat = (south + north) / 2.0
        center_zoom = min(max_zoom, max(min_zoom, min_zoom + (max_zoom - min_zoom) // 2))

        header = {
            "tile_type": TileType.WEBP,
            "tile_compression": Compression.NONE,
            "min_zoom": min_zoom,
            "max_zoom": max_zoom,
            "min_lon_e7": int(round(west * 1e7)),
            "min_lat_e7": int(round(south * 1e7)),
            "max_lon_e7": int(round(east * 1e7)),
            "max_lat_e7": int(round(north * 1e7)),
            "center_zoom": center_zoom,
            "center_lon_e7": int(round(center_lon * 1e7)),
            "center_lat_e7": int(round(center_lat * 1e7)),
        }

        n_threads = max(1, min(workers or (os.cpu_count() or 4), 16))

        def _ensure_webp(raw: bytes) -> bytes:
            if raw[:4] == b"RIFF":
                return raw
            return encode_tile_webp(decode_tile_rgba(raw), quality=webp_quality)

        tmp = output_path.with_suffix(".pmtiles.part")
        try:
            with tmp.open("wb") as f:
                writer = Writer(f)
                if n_threads > 1 and len(ordered) > 16:
                    batch_size = 256
                    with ThreadPoolExecutor(max_workers=n_threads) as pool:
                        for start in range(0, len(ordered), batch_size):
                            chunk = ordered[start : start + batch_size]
                            raw_blobs = [
                                self.con.execute(
                                    "SELECT data FROM tiles WHERE z = ? AND x = ? AND y = ?",
                                    (z, x, y),
                                ).fetchone()[0]
                                for _tid, z, x, y in chunk
                            ]
                            for (tile_id, _z, _x, _y), webp_bytes in zip(
                                chunk, pool.map(_ensure_webp, raw_blobs)
                            ):
                                writer.write_tile(tile_id, webp_bytes)
                else:
                    for tile_id, z, x, y in ordered:
                        data = self.con.execute(
                            "SELECT data FROM tiles WHERE z = ? AND x = ? AND y = ?", (z, x, y)
                        ).fetchone()[0]
                        writer.write_tile(tile_id, _ensure_webp(data))
                writer.finalize(header, metadata)
            tmp.replace(output_path)
        finally:
            tmp.unlink(missing_ok=True)
        return inspect_pmtiles(output_path)


def inspect_pmtiles(path: Path) -> dict[str, Any]:
    """Read back a PMTiles v3 archive and return header, metadata, and size summary."""
    with path.open("rb") as f:
        reader = Reader(MmapSource(f))
        hdr = reader.header()
        meta = reader.metadata()
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "tile_type": str(hdr["tile_type"]),
        "tile_compression": str(hdr["tile_compression"]),
        "min_zoom": hdr["min_zoom"],
        "max_zoom": hdr["max_zoom"],
        "addressed_tiles": hdr["addressed_tiles_count"],
        "tile_entries": hdr["tile_entries_count"],
        "tile_contents": hdr["tile_contents_count"],
        "bounds": [
            hdr["min_lon_e7"] / 1e7,
            hdr["min_lat_e7"] / 1e7,
            hdr["max_lon_e7"] / 1e7,
            hdr["max_lat_e7"] / 1e7,
        ],
        "metadata": meta,
    }


def read_pmtiles_tile(path: Path, z: int, x: int, y: int) -> bytes | None:
    with path.open("rb") as f:
        reader = Reader(MmapSource(f))
        return reader.get(z, x, y)
