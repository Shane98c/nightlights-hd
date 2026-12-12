"""Unit tests for tiling, point-emitter physics, dasymetric fusion, and PMTiles round-trip."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import shapely

from nightlights_hd.archive import (
    TileStageDB,
    decode_tile_rgba,
    downsample_quad,
    encode_tile_png,
    encode_tile_webp,
    inspect_pmtiles,
    read_pmtiles_tile,
)
from nightlights_hd.fusion import encode_rgba, fuse_nightlights
from nightlights_hd.point_emitters import POI_EXACT_WEIGHTS, render_point_emitters
from nightlights_hd.tiling import (
    ground_resolution_m,
    lonlat_to_mercator,
    tile_bounds_wgs84,
    tile_range_for_bbox,
    worldcover_tile_ids_for_bbox,
)
from nightlights_hd.viirs import tonemap_radiance


def test_tiling_math_san_francisco() -> None:
    bbox = (-122.54, 37.50, -122.06, 37.90)
    xmin, xmax, ymin, ymax = tile_range_for_bbox(bbox, 11)
    assert xmin <= xmax and ymin <= ymax
    w, s, e, n = tile_bounds_wgs84(11, xmin, ymin)
    assert w <= bbox[0] <= e
    assert s <= bbox[3] <= n
    assert 50.0 < ground_resolution_m(37.7, 11) < 70.0
    assert worldcover_tile_ids_for_bbox(bbox) == ["N36W123"]


def test_tonemap_radiance_monotonic_and_bounded() -> None:
    vals = np.array([0.0, 0.4, 2.0, 20.0, 100.0, 500.0], dtype=np.float32)
    mapped = tonemap_radiance(vals)
    assert mapped[0] == 0.0
    assert mapped[1] == 0.0
    assert 0.0 < mapped[2] < mapped[3] < mapped[4] < mapped[5] <= 1.0


def test_fusion_concentrates_light_on_urban_and_clears_water() -> None:
    h, w = 128, 128
    viirs = np.full((h, w), 0.7, dtype=np.float32)
    prior = np.zeros((h, w), dtype=np.float32)
    water = np.ones((h, w), dtype=np.float32)
    prior[:, 64:] = 1.0
    water[:, 64:] = 0.0
    roads = np.zeros((h, w), dtype=np.float32)
    roads[62:66, :] = 1.0

    fused = fuse_nightlights(viirs, prior, water, pixel_size_m=60.0, road_prior=roads)
    assert float(fused[10:40, 10:40].mean()) < 0.01
    assert float(fused[10:40, 80:115].mean()) > 0.45
    assert float(fused[63:65, 10:50].mean()) > 0.20


def test_point_emitters_lights_terminal_and_keeps_runway_and_dark_viirs_clear(
    tmp_path: Path,
) -> None:
    b_path = tmp_path / "b.parquet"
    p_path = tmp_path / "p.parquet"
    r_path = tmp_path / "r.parquet"
    l_path = tmp_path / "l.parquet"

    con = duckdb.connect()
    # One bright airport terminal at (-122.39, 37.62) and one quiet rural building at (-122.45, 37.62)
    con.execute(
        f"""
        COPY (
          SELECT * FROM (VALUES
            (-122.39, 37.62, 18000.0, 22.0, 'transportation', 'terminal'),
            (-122.45, 37.62, 180.0, 6.0, 'residential', 'house')
          ) AS t(lon, lat, area_m2, height_m, subtype, bclass)
        ) TO '{b_path}' (FORMAT PARQUET);
        COPY (
          SELECT * FROM (VALUES
            (-122.39, 37.62, 'airport_terminal', 0.95)
          ) AS t(lon, lat, category, confidence)
        ) TO '{p_path}' (FORMAT PARQUET);
        """
    )
    road_wkb = shapely.to_wkb(shapely.LineString([(-122.41, 37.60), (-122.41, 37.64)]))
    con.execute(
        f"COPY (SELECT ?::BLOB AS wkb, 'motorway' AS class) TO '{r_path}' (FORMAT PARQUET)",
        [road_wkb],
    )
    port_wkb = shapely.to_wkb(
        shapely.box(-122.38, 37.63, -122.37, 37.64)
    )
    con.execute(
        f"COPY (SELECT ?::BLOB AS wkb, 'developed' AS subtype, 'port' AS lclass) TO '{l_path}' (FORMAT PARQUET)",
        [port_wkb],
    )

    minx, miny = lonlat_to_mercator(-122.46, 37.59)
    maxx, maxy = lonlat_to_mercator(-122.36, 37.65)
    # Left 30% has VIIRS = 0 (unlit hills); right 70% has VIIRS = 0.9
    viirs = np.zeros((160, 200), dtype=np.float32)
    viirs[:, 60:] = 0.9

    rgba = render_point_emitters((minx, miny, maxx, maxy), 200, 160, viirs, b_path, p_path, r_path, l_path)
    assert rgba.shape == (160, 200, 4)
    # Unlit VIIRS=0 zone stays 100% transparent even with a building inside it
    assert int(rgba[:, :50, 3].max()) == 0
    # Lit terminal / port / motorway zone shines brightly
    assert int(rgba[:, 80:, 3].max()) > 200

    # Put a dark pixel directly under the terminal's optical footprint.
    peak = np.unravel_index(rgba[..., 3].argmax(), rgba.shape[:2])
    radiance = np.full(viirs.shape, 100.0, dtype=np.float32)
    radiance[peak] = 0.59
    gated = render_point_emitters(
        (minx, miny, maxx, maxy), 200, 160, None, b_path, p_path, r_path, l_path,
        radiance_nw=radiance,
    )
    assert not gated[peak].any()
    assert gated[..., 3].max() > 200


def test_pmtiles_roundtrip_and_overviews(tmp_path: Path) -> None:
    stage = tmp_path / "stage.sqlite"
    out_pm = tmp_path / "out.pmtiles"
    db = TileStageDB(stage)
    try:
        intensity = np.zeros((256, 256), dtype=np.float32)
        intensity[64:192, 64:192] = 0.85
        rgba = encode_rgba(intensity, palette="warm")
        webp = encode_tile_webp(rgba)
        db.put_tiles([(11, 328, 791, webp), (11, 329, 791, webp)])
        counts = db.build_overviews(max_zoom=11, min_zoom=8)
        assert counts[11] == 2
        assert counts[10] == 1
        assert counts[8] == 1

        summary = db.export_pmtiles(
            out_pm,
            bounds=(-122.6, 37.4, -122.0, 38.0),
            min_zoom=8,
            max_zoom=11,
            metadata={"name": "test"},
        )
        assert summary["addressed_tiles"] >= 4
        assert summary["min_zoom"] == 8
        assert summary["max_zoom"] == 11
    finally:
        db.close()

    tile_bytes = read_pmtiles_tile(out_pm, 11, 328, 791)
    assert tile_bytes is not None
    decoded = decode_tile_rgba(tile_bytes)
    assert decoded.shape == (256, 256, 4)
    assert int(decoded[128, 128, 3]) > 180
    assert int(decoded[4, 4, 3]) == 0
    assert inspect_pmtiles(out_pm)["bytes"] > 100

    parent = downsample_quad(decoded, None, None, None)
    assert parent.shape == (256, 256, 4)
    assert int(parent[64, 64, 3]) > 100
    assert int(parent[200, 200, 3]) == 0


def test_lossless_overview_preserves_orange_chroma(tmp_path: Path) -> None:
    """Verify isolated saturated orange lights stay orange (not gray) across 3 overview zooms."""
    stage = tmp_path / "chroma.sqlite"
    out_pm = tmp_path / "chroma.pmtiles"
    db = TileStageDB(stage)
    try:
        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        # 2x2 saturated orange lamp block at z12
        rgba[128:130, 128:130] = (255, 115, 16, 255)
        db.put_tiles([(12, 656, 1582, encode_tile_png(rgba))])
        db.build_overviews(max_zoom=12, min_zoom=9)
        db.export_pmtiles(
            out_pm,
            bounds=(-122.6, 37.4, -122.0, 38.0),
            min_zoom=9,
            max_zoom=12,
            metadata={"name": "chroma-test"},
        )
    finally:
        db.close()

    z9_bytes = read_pmtiles_tile(out_pm, 9, 656 >> 3, 1582 >> 3)
    assert z9_bytes is not None
    z9 = decode_tile_rgba(z9_bytes)
    lit = z9[z9[..., 3] > 0]
    assert len(lit) > 0
    # Must remain strongly warm orange (R - B > 110), never washed to flat gray!
    max_warmth = int((lit[:, 0].astype(int) - lit[:, 2].astype(int)).max())
    assert max_warmth > 110


def test_exact_poi_categories_avoid_substring_collisions() -> None:
    assert "sporting_goods_store" not in POI_EXACT_WEIGHTS
    assert "sport_or_fitness_facility" not in POI_EXACT_WEIGHTS
    assert "train_station" in POI_EXACT_WEIGHTS
    assert "port" in POI_EXACT_WEIGHTS


def test_lamp_families_preserve_flux_and_vary_with_district_and_road() -> None:
    from nightlights_hd.point_emitters import _select_discrete_lamp_colors

    x = np.arange(0, 100_000, 37, dtype=np.float64)
    y = x * 0.42
    dense = np.ones_like(x)
    city = _select_discrete_lamp_colors(x, y, "primary", dense)
    town = _select_discrete_lamp_colors(x, y, "primary", 1 - dense)
    freeway = _select_discrete_lamp_colors(x, y, "motorway", dense)
    for lamps in (city, town, freeway):
        np.testing.assert_allclose(lamps @ [0.2126, 0.7152, 0.0722], 1, atol=1e-6)
    # Blue relative to red distinguishes LED districts from sodium corridors.
    assert city[:, 2].mean() > max(town[:, 2].mean(), freeway[:, 2].mean())
    assert np.any(city[:, 2] > city[:, 0])
    assert np.any(city[:, 2] < 0.4 * city[:, 0])
    np.testing.assert_array_equal(
        city[200:500], _select_discrete_lamp_colors(x[200:500], y[200:500], "primary", dense[200:500])
    )


def test_infrastructure_lights_apron_and_gates_but_gates_rural_parking(tmp_path: Path) -> None:
    """Airport aprons/gates light up brightly while low-VIIRS trailhead parking & runways stay dark."""
    b_path = tmp_path / "b.parquet"
    p_path = tmp_path / "p.parquet"
    r_path = tmp_path / "r.parquet"
    l_path = tmp_path / "l.parquet"
    i_path = tmp_path / "i.parquet"

    con = duckdb.connect()
    con.execute(
        f"""
        COPY (SELECT 0.0 AS lon, 0.0 AS lat, 1.0 AS area_m2, 1.0 AS height_m, '' AS subtype, '' AS bclass WHERE FALSE) TO '{b_path}' (FORMAT PARQUET);
        COPY (SELECT 0.0 AS lon, 0.0 AS lat, '' AS category, 0.0 AS confidence WHERE FALSE) TO '{p_path}' (FORMAT PARQUET);
        COPY (SELECT NULL::BLOB AS wkb, '' AS class WHERE FALSE) TO '{r_path}' (FORMAT PARQUET);
        COPY (SELECT NULL::BLOB AS wkb, '' AS subtype, '' AS lclass WHERE FALSE) TO '{l_path}' (FORMAT PARQUET);
        """
    )
    apron = shapely.box(-122.390, 37.615, -122.380, 37.625)
    gate = shapely.Point(-122.385, 37.620)
    rural_park = shapely.box(-122.450, 37.615, -122.440, 37.625)
    rows = [
        (shapely.to_wkb(apron), "airport", "apron", "Polygon", *apron.bounds),
        (shapely.to_wkb(gate), "airport", "airport_gate", "Point", *gate.bounds),
        (shapely.to_wkb(rural_park), "transit", "parking", "Polygon", *rural_park.bounds),
    ]
    con.execute(
        "CREATE TABLE inf (wkb BLOB, subtype VARCHAR, iclass VARCHAR, gtype VARCHAR, xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE)"
    )
    con.executemany("INSERT INTO inf VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(f"COPY inf TO '{i_path}' (FORMAT PARQUET)")

    minx, miny = lonlat_to_mercator(-122.46, 37.59)
    maxx, maxy = lonlat_to_mercator(-122.36, 37.65)
    # Left half: dim rural VIIRS (3 nW, below 10 nW parking gate); right half: bright airport (120 nW)
    rad = np.full((160, 200), 3.0, dtype=np.float32)
    rad[:, 100:] = 120.0

    rgba = render_point_emitters(
        (minx, miny, maxx, maxy),
        200,
        160,
        None,
        b_path,
        p_path,
        r_path,
        l_path,
        radiance_nw=rad,
        infrastructure_parquet=i_path,
    )
    # Dim rural parking lot on the left stays unlit (0 alpha); bright airport apron/gate on the right shines!
    assert int(rgba[:, :60, 3].max()) == 0
    assert int(rgba[:, 130:, 3].max()) > 200


def test_neighborhood_field_is_organic_and_aperiodic() -> None:
    """Ensure district lamp-color field has no periodic sine-wave crosshatch spikes."""
    from nightlights_hd.point_emitters import _neighborhood_field

    xs = np.linspace(-5_200_000.0, -5_140_000.0, 128)
    ys = np.linspace(-2_720_000.0, -2_660_000.0, 128)
    xx, yy = np.meshgrid(xs, ys)
    f = _neighborhood_field(xx.ravel(), yy.ravel(), scale_m=4600.0).reshape(128, 128)
    # Must span a healthy organic range without saturating or forming a periodic lattice
    assert f.std() > 0.25
    spec = np.abs(np.fft.rfft2(f - f.mean())) ** 2
    ky = np.fft.fftfreq(128)[:, None] * 128
    kx = np.fft.rfftfreq(128)[None, :] * 128
    kr = np.hypot(kx, ky)
    # Old sin(x)*cos(y) checkerboard put >25% of total spectral energy in a single mid-frequency bin!
    mid_peak_frac = float(spec[kr >= 4.0].max() / (spec.sum() + 1e-9))
    assert mid_peak_frac < 0.08


def test_arctic_noise_floor_suppresses_aurora_haze_and_bridge_stays_lit(tmp_path: Path) -> None:
    """High-latitude 0.85 nW aurora/snow haze renders transparent; lit motorway bridges stay bright."""
    b_path = tmp_path / "b.parquet"
    p_path = tmp_path / "p.parquet"
    r_path = tmp_path / "r.parquet"
    l_path = tmp_path / "l.parquet"

    con = duckdb.connect()
    con.execute(
        f"""
        COPY (SELECT 0.0 AS lon, 0.0 AS lat, 1.0 AS area_m2, 1.0 AS height_m, '' AS subtype, '' AS bclass WHERE FALSE) TO '{b_path}' (FORMAT PARQUET);
        COPY (SELECT 0.0 AS lon, 0.0 AS lat, '' AS category, 0.0 AS confidence WHERE FALSE) TO '{p_path}' (FORMAT PARQUET);
        COPY (SELECT NULL::BLOB AS wkb, '' AS subtype, '' AS lclass WHERE FALSE) TO '{l_path}' (FORMAT PARQUET);
        """
    )
    # 1) Arctic wilderness at 65°N with 0.85 nW snow/aurora floor -> must stay 0 alpha!
    ak_road = shapely.to_wkb(shapely.LineString([(-149.90, 65.00), (-149.80, 65.05)]))
    con.execute(
        f"COPY (SELECT ?::BLOB AS wkb, 'residential' AS class, FALSE AS is_bridge) TO '{r_path}' (FORMAT PARQUET)",
        [ak_road],
    )
    b3857_ak = (*lonlat_to_mercator(-149.95, 64.98), *lonlat_to_mercator(-149.75, 65.08))
    rad_ak = np.full((128, 128), 0.85, dtype=np.float32)
    rgba_ak = render_point_emitters(b3857_ak, 128, 128, None, b_path, p_path, r_path, l_path, radiance_nw=rad_ak)
    assert int(rgba_ak[..., 3].max()) == 0

    # 2) Mid-latitude water-crossing motorway bridge at diluted 7 nW VIIRS -> stays brightly lit!
    br_road = shapely.to_wkb(shapely.LineString([(-122.24, 37.59), (-122.16, 37.61)]))
    con.execute(
        f"COPY (SELECT ?::BLOB AS wkb, 'motorway' AS class, TRUE AS is_bridge) TO '{r_path}' (FORMAT PARQUET)",
        [br_road],
    )
    b3857_br = (*lonlat_to_mercator(-122.26, 37.57), *lonlat_to_mercator(-122.14, 37.63))
    rad_br = np.full((128, 128), 7.0, dtype=np.float32)
    rgba_br = render_point_emitters(b3857_br, 128, 128, None, b_path, p_path, r_path, l_path, radiance_nw=rad_br)
    assert int(rgba_br[..., 3].max()) > 90


def test_viirs_noise_floor_and_has_lit_pixels_arctic_skip() -> None:
    """Shared latitude-aware noise floor skips Arctic 1.0 nW haze in has_lit_pixels."""
    from nightlights_hd.viirs import ViirsProvider, viirs_noise_floor_nw

    assert viirs_noise_floor_nw(0.0) == 0.50
    assert viirs_noise_floor_nw(52.0) == 0.50
    assert 0.85 < viirs_noise_floor_nw(61.2) < 0.96
    assert viirs_noise_floor_nw(70.0) == 1.15

    class _ConstViirs(ViirsProvider):
        def __init__(self, val: float) -> None:
            self.val = val

        def read_mercator(self, bounds_3857, width, height):
            return np.full((height, width), 0.1, dtype=np.float32)

        def read_raw_radiance_mercator(self, bounds_3857, width, height):
            return np.full((height, width), self.val, dtype=np.float32), np.ones((height, width), dtype=bool)

        def attribution(self) -> str:
            return "const"

    vp = _ConstViirs(1.0)
    mid_lat = (*lonlat_to_mercator(-111.0, 40.0), *lonlat_to_mercator(-110.5, 40.5))
    arctic = (*lonlat_to_mercator(-149.9, 65.0), *lonlat_to_mercator(-149.0, 65.5))
    assert vp.has_lit_pixels(mid_lat) is True
    assert vp.has_lit_pixels(arctic) is False




