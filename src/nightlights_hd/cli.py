"""Command-line interface for building, inspecting, and previewing nightlights-hd PMTiles."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import (
    TILE_SIZE,
    TileStageDB,
    decode_tile_rgba,
    encode_tile_png,
    encode_tile_webp,
    inspect_pmtiles,
    read_pmtiles_tile,
)
from .fusion import encode_rgba, fuse_nightlights
from .overture import DEFAULT_OVERTURE_RELEASE, OvertureFetcher
from .point_emitters import render_point_emitters
from .roads import OvertureRoadsProvider
from .tiling import (
    ground_resolution_m,
    lonlat_to_tile_float,
    mercator_to_lonlat,
    tile_bounds_mercator,
    tile_range_for_bbox,
)
from .viirs import (
    DEFAULT_GIBS_DATE,
    GeoTiffViirsProvider,
    GibsNoaa21Provider,
    ViirsProvider,
    Vnp46a4Provider,
    viirs_noise_floor_nw,
)
from .worldcover import WorldCoverProvider


def parse_bbox(raw: str) -> tuple[float, float, float, float]:
    parts = [float(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox must be 'west,south,east,north'")
    w, s, e, n = parts
    if not (-180 <= w < e <= 180 and -85.05 <= s < n <= 85.05):
        raise argparse.ArgumentTypeError(f"invalid bbox bounds: {raw}")
    return w, s, e, n


def build_viirs_provider(args: argparse.Namespace, cache_dir: Path | None) -> ViirsProvider:
    if args.viirs_source == "gibs":
        return GibsNoaa21Provider(date=args.gibs_date, cache_dir=cache_dir)
    if args.viirs_source == "vnp46a4":
        return Vnp46a4Provider(year=args.year, cache_dir=cache_dir)
    if args.viirs_source == "geotiff":
        if not args.viirs_geotiff:
            raise ValueError("--viirs-geotiff is required when --viirs-source=geotiff")
        return GeoTiffViirsProvider(path=args.viirs_geotiff)
    raise ValueError(f"Unknown viirs-source: {args.viirs_source}")


def process_emitters_block(
    z: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    viirs_provider: ViirsProvider,
    overture_fetcher: OvertureFetcher,
    exposure: float,
    webp_quality: int,
    margin_px: int = 96,
) -> list[tuple[int, int, int, bytes]]:
    """Render a seamless block of tiles using radiance-conserving discrete point emitters."""
    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    core_w = cols * TILE_SIZE
    core_h = rows * TILE_SIZE

    minx, _, _, maxy = tile_bounds_mercator(z, x0, y0)
    _, miny, maxx, _ = tile_bounds_mercator(z, x1, y1)

    px_m_3857 = (maxx - minx) / core_w
    pad_m = margin_px * px_m_3857
    padded_bounds = (minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)
    full_w = core_w + 2 * margin_px
    full_h = core_h + 2 * margin_px

    # 1. Sample raw linear VIIRS radiance (nW/cm^2/sr) first so unlit ocean/wilderness skips Overture
    pw, ps = mercator_to_lonlat(padded_bounds[0], padded_bounds[1])
    pe, pn = mercator_to_lonlat(padded_bounds[2], padded_bounds[3])
    rad_nw, valid_mask = viirs_provider.read_raw_radiance_mercator(padded_bounds, full_w, full_h)
    if float(rad_nw.max()) < viirs_noise_floor_nw(0.5 * (ps + pn)) + 0.30:
        return []

    # 2. Fetch/reuse Overture buildings, places, roads & industrial/port landuse for padded bbox
    ov = overture_fetcher.fetch_bbox((pw, ps, pe, pn))

    # 3. Render radiance-conserving linear HDR discrete emitters -> PSF -> straight RGBA
    rgba_full = render_point_emitters(
        bounds_3857=padded_bounds,
        width=full_w,
        height=full_h,
        viirs=None,
        buildings_parquet=ov.buildings,
        places_parquet=ov.places,
        roads_parquet=ov.roads,
        landuse_parquet=ov.landuse,
        exposure=exposure,
        radiance_nw=rad_nw,
        valid_mask=valid_mask,
        infrastructure_parquet=ov.infrastructure,
    )
    rgba = rgba_full[margin_px : margin_px + core_h, margin_px : margin_px + core_w]

    out_tiles: list[tuple[int, int, int, bytes]] = []
    for row in range(rows):
        for col in range(cols):
            ty = y0 + row
            tx = x0 + col
            patch = rgba[
                row * TILE_SIZE : (row + 1) * TILE_SIZE,
                col * TILE_SIZE : (col + 1) * TILE_SIZE,
            ]
            if int(patch[..., 3].max()) < 2:
                continue
            # Stage lossless PNG so overviews downsample cleanly before single-pass WebP export
            out_tiles.append((z, tx, ty, encode_tile_png(patch)))
    return out_tiles


def process_dasymetric_block(
    z: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    viirs_provider: ViirsProvider,
    wc_provider: WorldCoverProvider,
    roads_provider: OvertureRoadsProvider | None,
    palette: str,
    webp_quality: int,
    margin_px: int = 24,
) -> list[tuple[int, int, int, bytes]]:
    """Fuse a contiguous block of tiles (x0..x1, y0..y1) via WorldCover dasymetric mode."""
    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    core_w = cols * TILE_SIZE
    core_h = rows * TILE_SIZE

    minx, _, _, maxy = tile_bounds_mercator(z, x0, y0)
    _, miny, maxx, _ = tile_bounds_mercator(z, x1, y1)

    px_m_3857 = (maxx - minx) / core_w
    pad_m = margin_px * px_m_3857
    padded_bounds = (minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)
    full_w = core_w + 2 * margin_px
    full_h = core_h + 2 * margin_px

    viirs = viirs_provider.read_mercator(padded_bounds, full_w, full_h)
    if float(viirs.max()) < 0.02:
        return []

    surface_prior, water_mask = wc_provider.read_prior_mercator(padded_bounds, full_w, full_h)
    road_prior = (
        roads_provider.read_prior_mercator(padded_bounds, full_w, full_h)
        if roads_provider is not None
        else None
    )

    _, center_lat = mercator_to_lonlat((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    ground_px_m = ground_resolution_m(center_lat, z, TILE_SIZE)
    fused_full = fuse_nightlights(
        viirs=viirs,
        surface_prior=surface_prior,
        water_mask=water_mask,
        pixel_size_m=ground_px_m,
        road_prior=road_prior,
    )

    fused = fused_full[margin_px : margin_px + core_h, margin_px : margin_px + core_w]
    rgba = encode_rgba(fused, palette=palette)

    out_tiles: list[tuple[int, int, int, bytes]] = []
    for row in range(rows):
        for col in range(cols):
            ty = y0 + row
            tx = x0 + col
            patch = rgba[
                row * TILE_SIZE : (row + 1) * TILE_SIZE,
                col * TILE_SIZE : (col + 1) * TILE_SIZE,
            ]
            if int(patch[..., 3].max()) < 3:
                continue
            out_tiles.append((z, tx, ty, encode_tile_webp(patch, quality=webp_quality)))
    return out_tiles


def _worker_run_block(job: dict) -> tuple[str, list[tuple[int, int, int, bytes]]]:
    """Process-pool entrypoint for parallel tile-block rendering."""
    args = argparse.Namespace(**job["args"])
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    viirs_provider = build_viirs_provider(args, cache_dir)
    z, bx0, bx1, by0, by1 = job["block"]
    block_id = f"{z}/{bx0}-{bx1}/{by0}-{by1}"

    if args.mode == "emitters":
        chunk_prefix = job.get("overture_prefix") or args.overture_prefix
        prebuilt = Path(chunk_prefix) if chunk_prefix else None
        ov = OvertureFetcher(
            release=args.overture_release,
            cache_dir=cache_dir,
            prebuilt_prefix=prebuilt,
        )
        tiles = process_emitters_block(
            z=z,
            x0=bx0,
            x1=bx1,
            y0=by0,
            y1=by1,
            viirs_provider=viirs_provider,
            overture_fetcher=ov,
            exposure=args.exposure,
            webp_quality=args.webp_quality,
        )
    else:
        wc = WorldCoverProvider(
            cache_dir=cache_dir,
            download_full_tiles=args.cache_worldcover,
            oversample=args.oversample,
        )
        roads = (
            OvertureRoadsProvider(release=args.overture_release, cache_dir=cache_dir)
            if args.roads
            else None
        )
        tiles = process_dasymetric_block(
            z=z,
            x0=bx0,
            x1=bx1,
            y0=by0,
            y1=by1,
            viirs_provider=viirs_provider,
            wc_provider=wc,
            roads_provider=roads,
            palette=args.palette,
            webp_quality=args.webp_quality,
        )
    return block_id, tiles


def cmd_build(args: argparse.Namespace) -> int:
    t0 = time.time()
    bbox = (-180.0, -60.0, 180.0, 75.0) if args.global_build else parse_bbox(args.bbox)
    max_zoom = args.max_zoom
    min_zoom = args.min_zoom
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    output_path = Path(args.output)
    stage_path = Path(args.stage_db) if args.stage_db else output_path.with_suffix(".stage.sqlite")

    viirs_provider = build_viirs_provider(args, cache_dir)
    xmin, xmax, ymin, ymax = tile_range_for_bbox(bbox, max_zoom)
    block_size = args.block_tiles
    blocks: list[tuple[int, int, int, int]] = []
    for by in range(ymin, ymax + 1, block_size):
        for bx in range(xmin, xmax + 1, block_size):
            blocks.append(
                (bx, min(xmax, bx + block_size - 1), by, min(ymax, by + block_size - 1))
            )

    print(
        f"[nightlights-hd] Building mode={args.mode} z{min_zoom}..z{max_zoom} over bbox={bbox} "
        f"({len(blocks)} block(s) of up to {block_size}x{block_size} tiles, workers={args.workers})"
    )
    print(f"  VIIRS:  {viirs_provider.attribution()}")
    if args.mode == "emitters":
        print(f"  Engine: Discrete HDR point emitters (Overture {args.overture_release})")
    else:
        print("  Engine: ESA WorldCover 10m dasymetric disaggregation")

    db = TileStageDB(stage_path)
    try:
        pending_blocks = []
        resumed = 0
        for bx0, bx1, by0, by1 in blocks:
            block_id = f"{max_zoom}/{bx0}-{bx1}/{by0}-{by1}"
            if args.resume and db.is_block_done(block_id):
                resumed += 1
                continue
            pending_blocks.append((bx0, bx1, by0, by1))

        written = 0
        # In emitters mode with regional chunking (and no manual --overture-prefix), group
        # pending blocks into chunk_deg x chunk_deg geographic cells so Overture S3 is queried
        # ONCE per region (skipping dark ocean/wilderness chunks entirely!) and every worker
        # reads locally from SSD.
        use_chunks = (
            args.mode == "emitters"
            and not args.overture_prefix
            and args.overture_chunk_deg > 0
            and len(pending_blocks) > 0
        )

        if use_chunks:
            chunk_deg = float(args.overture_chunk_deg)
            chunk_groups: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
            for blk in pending_blocks:
                bx0, bx1, by0, by1 = blk
                minx, _, _, maxy = tile_bounds_mercator(max_zoom, bx0, by0)
                _, miny, maxx, _ = tile_bounds_mercator(max_zoom, bx1, by1)
                cx_lon, cy_lat = mercator_to_lonlat((minx + maxx) / 2.0, (miny + maxy) / 2.0)
                ck = (int(math.floor(cx_lon / chunk_deg)), int(math.floor(cy_lat / chunk_deg)))
                chunk_groups.setdefault(ck, []).append(blk)

            ov_master = OvertureFetcher(release=args.overture_release, cache_dir=cache_dir)
            print(
                f"  Regional chunking: {len(pending_blocks)} pending block(s) grouped into "
                f"{len(chunk_groups)} chunk(s) (~{chunk_deg:g}x{chunk_deg:g} deg)"
            )
            serial_args = {k: v for k, v in vars(args).items() if k != "func"}
            done_blocks = 0
            total_pending = len(pending_blocks)
            pad_m = 6500.0

            # Pre-filter dark ocean/desert/Arctic-tundra chunks via exact native VIIRS grid
            # so background Overture S3 prefetch only ever touches genuinely lit chunks.
            lit_chunks: list[tuple[tuple[float, float, float, float], list[tuple[int, int, int, int]]]] = []
            dark_chunks = 0
            for _ck, c_blocks in sorted(chunk_groups.items()):
                c_minx = min(tile_bounds_mercator(max_zoom, b[0], b[2])[0] for b in c_blocks)
                c_maxy = max(tile_bounds_mercator(max_zoom, b[0], b[2])[3] for b in c_blocks)
                c_maxx = max(tile_bounds_mercator(max_zoom, b[1], b[3])[2] for b in c_blocks)
                c_miny = min(tile_bounds_mercator(max_zoom, b[1], b[3])[1] for b in c_blocks)
                c_bounds_3857 = (c_minx - pad_m, c_miny - pad_m, c_maxx + pad_m, c_maxy + pad_m)
                if not viirs_provider.has_lit_pixels(c_bounds_3857):
                    for bx0, bx1, by0, by1 in c_blocks:
                        db.mark_block_done(f"{max_zoom}/{bx0}-{bx1}/{by0}-{by1}")
                    done_blocks += len(c_blocks)
                    dark_chunks += 1
                    continue
                cw, cs = mercator_to_lonlat(c_bounds_3857[0], c_bounds_3857[1])
                ce, cn = mercator_to_lonlat(c_bounds_3857[2], c_bounds_3857[3])
                lit_chunks.append(((cw, cs, ce, cn), c_blocks))

            if dark_chunks:
                print(
                    f"  VIIRS pre-check: skipped {dark_chunks} dark chunk(s); "
                    f"{len(lit_chunks)} lit chunk(s) to fetch & render"
                )

            def _fetch_chunk(c_bbox: tuple[float, float, float, float]):
                t_start = time.time()
                cache = ov_master.fetch_bbox(c_bbox)
                return cache, time.time() - t_start

            use_pool = args.workers > 1
            render_pool = ProcessPoolExecutor(max_workers=args.workers) if use_pool else None
            try:
                with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                    next_fut: Future | None = (
                        prefetch_pool.submit(_fetch_chunk, lit_chunks[0][0])
                        if lit_chunks
                        else None
                    )
                    for c_idx, (c_bbox, c_blocks) in enumerate(lit_chunks, 1):
                        assert next_fut is not None
                        ov_cache, fetch_s = next_fut.result()
                        # Immediately start prefetching chunk N+1 from S3 while workers render chunk N!
                        if c_idx < len(lit_chunks):
                            next_fut = prefetch_pool.submit(_fetch_chunk, lit_chunks[c_idx][0])
                        else:
                            next_fut = None

                        prefix_str = str(ov_cache.buildings).removesuffix("_buildings.parquet")
                        cw, cs, ce, cn = c_bbox
                        print(
                            f"  chunk {c_idx}/{len(lit_chunks)} ({len(c_blocks)} blocks, "
                            f"bbox={cw:.2f},{cs:.2f},{ce:.2f},{cn:.2f}): Overture ready in {fetch_s:.1f}s"
                        )

                        if render_pool is not None and len(c_blocks) > 1:
                            jobs = [
                                {
                                    "args": serial_args,
                                    "block": (max_zoom, bx0, bx1, by0, by1),
                                    "overture_prefix": prefix_str,
                                }
                                for bx0, bx1, by0, by1 in c_blocks
                            ]
                            futures = [render_pool.submit(_worker_run_block, job) for job in jobs]
                            for fut in as_completed(futures):
                                block_id, tiles = fut.result()
                                db.put_tiles(tiles)
                                db.mark_block_done(block_id)
                                written += len(tiles)
                                done_blocks += 1
                                if done_blocks == total_pending or done_blocks % 5 == 0:
                                    print(
                                        f"  block {done_blocks}/{total_pending} ({block_id}): "
                                        f"+{len(tiles)} lit tiles (total z{max_zoom}={written}, resumed={resumed})"
                                    )
                        else:
                            ov_local = OvertureFetcher(
                                release=args.overture_release,
                                cache_dir=cache_dir,
                                prebuilt_prefix=Path(prefix_str),
                            )
                            for bx0, bx1, by0, by1 in c_blocks:
                                block_id = f"{max_zoom}/{bx0}-{bx1}/{by0}-{by1}"
                                tiles = process_emitters_block(
                                    z=max_zoom,
                                    x0=bx0,
                                    x1=bx1,
                                    y0=by0,
                                    y1=by1,
                                    viirs_provider=viirs_provider,
                                    overture_fetcher=ov_local,
                                    exposure=args.exposure,
                                    webp_quality=args.webp_quality,
                                )
                                db.put_tiles(tiles)
                                db.mark_block_done(block_id)
                                written += len(tiles)
                                done_blocks += 1
                                if done_blocks == total_pending or done_blocks % 5 == 0:
                                    print(
                                        f"  block {done_blocks}/{total_pending} ({block_id}): "
                                        f"+{len(tiles)} lit tiles (total z{max_zoom}={written}, resumed={resumed})"
                                    )

                        if getattr(args, "cleanup_chunk_cache", False):
                            for p in (
                                ov_cache.buildings,
                                ov_cache.places,
                                ov_cache.roads,
                                ov_cache.landuse,
                                ov_cache.infrastructure,
                            ):
                                if p is not None and p.exists():
                                    p.unlink()
            finally:
                if render_pool is not None:
                    render_pool.shutdown(wait=True)
        elif args.workers > 1 and len(pending_blocks) > 1:
            serial_args = {k: v for k, v in vars(args).items() if k != "func"}
            jobs = [
                {"args": serial_args, "block": (max_zoom, bx0, bx1, by0, by1)}
                for bx0, bx1, by0, by1 in pending_blocks
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_worker_run_block, job) for job in jobs]
                for idx, fut in enumerate(as_completed(futures), 1):
                    block_id, tiles = fut.result()
                    db.put_tiles(tiles)
                    db.mark_block_done(block_id)
                    written += len(tiles)
                    if idx == len(futures) or idx % 5 == 0:
                        print(
                            f"  block {idx}/{len(futures)} ({block_id}): +{len(tiles)} lit tiles "
                            f"(total z{max_zoom}={written}, resumed={resumed})"
                        )
        else:
            prebuilt = Path(args.overture_prefix) if args.overture_prefix else None
            ov = (
                OvertureFetcher(
                    release=args.overture_release,
                    cache_dir=cache_dir,
                    prebuilt_prefix=prebuilt,
                )
                if args.mode == "emitters"
                else None
            )
            wc = (
                WorldCoverProvider(
                    cache_dir=cache_dir,
                    download_full_tiles=args.cache_worldcover,
                    oversample=args.oversample,
                )
                if args.mode == "dasymetric"
                else None
            )
            roads = (
                OvertureRoadsProvider(release=args.overture_release, cache_dir=cache_dir)
                if (args.mode == "dasymetric" and args.roads)
                else None
            )
            for idx, (bx0, bx1, by0, by1) in enumerate(pending_blocks, 1):
                block_id = f"{max_zoom}/{bx0}-{bx1}/{by0}-{by1}"
                if args.mode == "emitters":
                    assert ov is not None
                    tiles = process_emitters_block(
                        z=max_zoom,
                        x0=bx0,
                        x1=bx1,
                        y0=by0,
                        y1=by1,
                        viirs_provider=viirs_provider,
                        overture_fetcher=ov,
                        exposure=args.exposure,
                        webp_quality=args.webp_quality,
                    )
                else:
                    assert wc is not None
                    tiles = process_dasymetric_block(
                        z=max_zoom,
                        x0=bx0,
                        x1=bx1,
                        y0=by0,
                        y1=by1,
                        viirs_provider=viirs_provider,
                        wc_provider=wc,
                        roads_provider=roads,
                        palette=args.palette,
                        webp_quality=args.webp_quality,
                    )
                db.put_tiles(tiles)
                db.mark_block_done(block_id)
                written += len(tiles)
                if idx == len(pending_blocks) or idx % 5 == 0:
                    print(
                        f"  block {idx}/{len(pending_blocks)} ({block_id}): +{len(tiles)} lit tiles "
                        f"(total z{max_zoom}={written}, resumed={resumed})"
                    )

        print(f"[nightlights-hd] Building pyramid overviews z{max_zoom - 1}..z{min_zoom}...")
        zoom_counts = db.build_overviews(max_zoom, min_zoom, webp_quality=args.webp_quality)
        print("  Tile counts by zoom:", zoom_counts)

        if args.mode == "emitters":
            sources = [
                viirs_provider.attribution(),
                f"Overture Maps ({args.overture_release}, ODbL / OSM contributors)",
            ]
            license_id = "ODbL-1.0 (contains Overture Maps / OpenStreetMap features)"
            desc = (
                "Physically-based discrete point-emitter nighttime lights constrained by "
                "VIIRS Black Marble radiance using Overture buildings, POIs, roads, and ports."
            )
            method = "discrete HDR point-emitter synthesis with VIIRS radiance gating"
        else:
            sources = [viirs_provider.attribution(), "ESA WorldCover 2021 10m (CC-BY-4.0)"]
            license_id = "CC-BY-4.0"
            if args.roads:
                sources.append(
                    f"Overture Maps Transportation ({args.overture_release}, ODbL / OSM contributors)"
                )
                license_id = "ODbL-1.0 (contains Overture Maps / OpenStreetMap road geometry)"
            desc = (
                "Dasymetrically downscaled nighttime lights redistributing ~500m VIIRS "
                "Black Marble radiance onto 10m ESA WorldCover urban/water geometry."
            )
            method = "radiance-conserving dasymetric disaggregation"

        metadata = {
            "name": f"Nightlights HD ({args.mode}, z{min_zoom}-z{max_zoom})",
            "description": desc,
            "version": "1.0.0",
            "type": "overlay",
            "format": "webp",
            "license": license_id,
            "attribution": " · ".join(sources),
            "methodology": method,
            "mode": args.mode,
            "zoom_counts": {str(k): v for k, v in sorted(zoom_counts.items())},
        }
        summary = db.export_pmtiles(
            output_path, bbox, min_zoom, max_zoom, metadata, webp_quality=args.webp_quality
        )
        elapsed = time.time() - t0
        print(
            f"[nightlights-hd] Wrote {output_path} ({summary['bytes'] / 1024 / 1024:.2f} MB, "
            f"{summary['addressed_tiles']} tiles) in {elapsed:.1f}s"
        )
        if not args.keep_stage and stage_path.exists():
            stage_path.unlink()
            for suffix in ("-wal", "-shm"):
                p = Path(str(stage_path) + suffix)
                if p.exists():
                    p.unlink()
    finally:
        db.close()
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_pmtiles(Path(args.pmtiles))
    print(json.dumps(info, indent=2))
    return 0


def cmd_render_preview(args: argparse.Namespace) -> int:
    bbox = parse_bbox(args.bbox)
    west, south, east, north = bbox
    z = args.zoom
    pm_path = Path(args.pmtiles)
    x0, y0 = lonlat_to_tile_float(west, north, z)
    x1, y1 = lonlat_to_tile_float(east, south, z)
    tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
    ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))

    w = (tx1 - tx0 + 1) * TILE_SIZE
    h = (ty1 - ty0 + 1) * TILE_SIZE
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            raw = read_pmtiles_tile(pm_path, z, tx, ty)
            if raw is None:
                continue
            patch = decode_tile_rgba(raw)
            oy = (ty - ty0) * TILE_SIZE
            ox = (tx - tx0) * TILE_SIZE
            canvas[oy : oy + TILE_SIZE, ox : ox + TILE_SIZE] = patch

    im = Image.fromarray(canvas, mode="RGBA")
    px0 = (x0 - tx0) * TILE_SIZE
    py0 = (y0 - ty0) * TILE_SIZE
    px1 = (x1 - tx0) * TILE_SIZE
    py1 = (y1 - ty0) * TILE_SIZE
    cropped = im.crop((px0, py0, px1, py1)).resize(
        (args.width, args.height), Image.Resampling.BILINEAR
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(out)
    print(f"Saved preview to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nightlights-hd",
        description="Build global high-resolution nighttime lights as PMTiles.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build a PMTiles archive for a bbox or the globe.")
    g_area = p_build.add_mutually_exclusive_group(required=True)
    g_area.add_argument("--bbox", help="Bounding box 'west,south,east,north' (WGS84).")
    g_area.add_argument(
        "--global",
        dest="global_build",
        action="store_true",
        help="Build globally (-180,-60,180,75).",
    )
    p_build.add_argument(
        "--mode",
        choices=["emitters", "dasymetric"],
        default="emitters",
        help="Rendering engine: 'emitters' (discrete HDR point lights, default) or 'dasymetric' (WorldCover).",
    )
    p_build.add_argument("--min-zoom", type=int, default=0)
    p_build.add_argument("--max-zoom", type=int, default=12)
    p_build.add_argument(
        "--viirs-source",
        choices=["gibs", "vnp46a4", "geotiff"],
        default="vnp46a4",
        help="VIIRS input source (default: vnp46a4; use gibs for zero-auth PoC).",
    )
    p_build.add_argument("--year", type=int, default=2025, help="VNP46A4 annual composite year.")
    p_build.add_argument("--gibs-date", default=DEFAULT_GIBS_DATE, help="GIBS NOAA-21 date.")
    p_build.add_argument("--viirs-geotiff", help="Local/remote GeoTIFF path when source=geotiff.")
    p_build.add_argument("--exposure", type=float, default=1.85, help="HDR exposure for emitters mode.")
    p_build.add_argument("--overture-release", default=DEFAULT_OVERTURE_RELEASE)
    p_build.add_argument(
        "--overture-prefix",
        help="Optional pre-cached local Overture parquet prefix (e.g. cache/overture/.../sf).",
    )
    p_build.add_argument(
        "--overture-chunk-deg",
        type=float,
        default=2.0,
        help="Geographic chunk size in degrees for batching Overture S3 queries (0 = per block).",
    )
    p_build.add_argument(
        "--cleanup-chunk-cache",
        action="store_true",
        help="Delete each regional Overture chunk parquet after its blocks are staged (keeps disk bounded on CONUS/global builds).",
    )
    p_build.add_argument(
        "--roads",
        action="store_true",
        help="(dasymetric mode only) Also burn in Overture Maps roads & bridges.",
    )
    p_build.add_argument("--palette", choices=["warm", "grayscale"], default="warm")
    p_build.add_argument("--webp-quality", type=int, default=86)
    p_build.add_argument("--oversample", type=int, default=5, help="WorldCover oversample factor.")
    p_build.add_argument("--block-tiles", type=int, default=4, help="Tiles per processing block.")
    p_build.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    p_build.add_argument("--cache-dir", default="cache", help="Cache directory for downloaded tiles.")
    p_build.add_argument(
        "--cache-worldcover",
        action="store_true",
        help="Download full 3x3-deg WorldCover COGs into cache-dir.",
    )
    p_build.add_argument("--stage-db", help="Optional path for resumable SQLite staging DB.")
    p_build.add_argument("--resume", action="store_true", help="Skip completed blocks in stage DB.")
    p_build.add_argument("--keep-stage", action="store_true", help="Keep staging SQLite after export.")
    p_build.add_argument("-o", "--output", required=True, help="Output .pmtiles path.")
    p_build.set_defaults(func=cmd_build)

    p_insp = sub.add_parser("inspect", help="Inspect a PMTiles archive.")
    p_insp.add_argument("pmtiles")
    p_insp.set_defaults(func=cmd_inspect)

    p_prev = sub.add_parser("render-preview", help="Render a PNG crop from a PMTiles archive.")
    p_prev.add_argument("pmtiles")
    p_prev.add_argument("--bbox", required=True)
    p_prev.add_argument("--zoom", type=int, required=True)
    p_prev.add_argument("--width", type=int, default=640)
    p_prev.add_argument("--height", type=int, default=560)
    p_prev.add_argument("-o", "--out", required=True)
    p_prev.set_defaults(func=cmd_render_preview)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
