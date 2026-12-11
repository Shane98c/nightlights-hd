"""Tile pyramid generation, SQLite staging store, and PMTiles v3 packing & verification."""

from __future__ import annotations

import io
import json
import sqlite3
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
) -> np.ndarray:
    """Downsample up to four 256x256 RGBA child tiles into one 256x256 parent tile.

    Uses premultiplied-alpha compositing plus a subtle peak-preserving blend on
    alpha so thin illuminated highways, bridges, and small towns remain legible
    at lower zoom levels instead of fading away.
    """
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
    premul = arr[..., :3] * a

    # 2x2 block average in premultiplied space
    premul_avg = premul.reshape(TILE_SIZE, 2, TILE_SIZE, 2, 3).mean(axis=(1, 3))
    a_blocks = a.reshape(TILE_SIZE, 2, TILE_SIZE, 2, 1)
    a_avg = a_blocks.mean(axis=(1, 3))
    a_max = a_blocks.max(axis=(1, 3))

    # Energy-conserving premultiplied downsampling with a gentle bounded visibility lift
    # (avoids the ~8.75x 4-level opacity compounding of heavier max-blending)
    a_out = np.clip(0.92 * a_avg + 0.08 * a_max, 0.0, 1.0)
    rgb_out = np.where(a_avg > 1e-4, premul_avg / np.maximum(a_avg, 1e-4), 0.0)
    rgb_out = np.clip(rgb_out, 0.0, 1.0)

    out = np.empty((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    transparent = a_out[..., 0] < (2.0 / 255.0)
    out[..., 0] = np.where(transparent, 0, np.round(rgb_out[..., 0] * 255.0)).astype(np.uint8)
    out[..., 1] = np.where(transparent, 0, np.round(rgb_out[..., 1] * 255.0)).astype(np.uint8)
    out[..., 2] = np.where(transparent, 0, np.round(rgb_out[..., 2] * 255.0)).astype(np.uint8)
    out[..., 3] = np.where(transparent, 0, np.round(a_out[..., 0] * 255.0)).astype(np.uint8)
    return out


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
        self.con.commit()

    def close(self) -> None:
        self.con.close()

    def is_block_done(self, block_id: str) -> bool:
        row = self.con.execute(
            "SELECT 1 FROM completed_blocks WHERE block_id = ?", (block_id,)
        ).fetchone()
        return row is not None

    def mark_block_done(self, block_id: str) -> None:
        self.con.execute(
            "INSERT OR IGNORE INTO completed_blocks (block_id) VALUES (?)", (block_id,)
        )
        self.con.commit()

    def put_tiles(self, tiles: list[tuple[int, int, int, bytes]]) -> None:
        if not tiles:
            return
        self.con.executemany(
            "INSERT OR REPLACE INTO tiles (z, x, y, data) VALUES (?, ?, ?, ?)", tiles
        )
        self.con.commit()

    def build_overviews(self, max_zoom: int, min_zoom: int = 0, webp_quality: int = 86) -> dict[int, int]:
        """Recursively downsample tiles from max_zoom down to min_zoom."""
        counts: dict[int, int] = {}
        cur = self.con.execute("SELECT COUNT(*) FROM tiles WHERE z = ?", (max_zoom,)).fetchone()
        counts[max_zoom] = int(cur[0]) if cur else 0

        for z in range(max_zoom - 1, min_zoom - 1, -1):
            child_z = z + 1
            parents = self.con.execute(
                "SELECT DISTINCT x >> 1 AS px, y >> 1 AS py FROM tiles WHERE z = ?",
                (child_z,),
            ).fetchall()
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
                kids: dict[tuple[int, int], np.ndarray] = {
                    (x - cx, y - cy): decode_tile_rgba(data) for x, y, data in rows
                }
                parent_rgba = downsample_quad(
                    kids.get((0, 0)),
                    kids.get((1, 0)),
                    kids.get((0, 1)),
                    kids.get((1, 1)),
                )
                if parent_rgba[..., 3].max() < 2:
                    continue
                # Stage overviews as lossless PNG so repeated downsampling never desaturates
                # isolated warm/amber lights; WebP encoding happens once in export_pmtiles().
                batch.append((z, px, py, encode_tile_png(parent_rgba)))
                if len(batch) >= 500:
                    self.put_tiles(batch)
                    batch.clear()
            self.put_tiles(batch)
            cur = self.con.execute("SELECT COUNT(*) FROM tiles WHERE z = ?", (z,)).fetchone()
            counts[z] = int(cur[0]) if cur else 0
        return counts

    def export_pmtiles(
        self,
        output_path: Path,
        bounds: tuple[float, float, float, float],
        min_zoom: int,
        max_zoom: int,
        metadata: dict[str, Any],
        webp_quality: int = 86,
    ) -> dict[str, Any]:
        """Pack staged tiles in Hilbert order into a PMTiles v3 WebP archive.

        Any lossless PNG tiles staged during build/overviews are encoded to WebP once here.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Collect (tile_id, z, x, y) sorted by Hilbert tile_id as required by PMTiles v3
        rows = self.con.execute("SELECT z, x, y FROM tiles").fetchall()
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

        tmp = output_path.with_suffix(".pmtiles.part")
        with tmp.open("wb") as f:
            writer = Writer(f)
            for tile_id, z, x, y in ordered:
                data = self.con.execute(
                    "SELECT data FROM tiles WHERE z = ? AND x = ? AND y = ?", (z, x, y)
                ).fetchone()[0]
                if data[:4] != b"RIFF":
                    data = encode_tile_webp(decode_tile_rgba(data), quality=webp_quality)
                writer.write_tile(tile_id, data)
            writer.finalize(header, metadata)
        tmp.replace(output_path)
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
