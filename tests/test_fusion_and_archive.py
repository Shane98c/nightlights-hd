"""Unit tests for tiling, point-emitter physics, dasymetric fusion, and PMTiles round-trip."""

from __future__ import annotations

import io
import multiprocessing
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import duckdb
import h5py
import numpy as np
import pytest
import requests
import shapely

from nightlights_hd import cli
from nightlights_hd.archive import (
    StageError,
    TileStageDB,
    decode_tile_rgba,
    downsample_quad,
    encode_tile_png,
    encode_tile_webp,
    inspect_pmtiles,
    read_pmtiles_tile,
)
from nightlights_hd.fusion import encode_rgba, fuse_nightlights
from nightlights_hd.overture import OvertureFetcher
from nightlights_hd.point_emitters import (
    POI_EXACT_WEIGHTS,
    _floodlight_strips,
    _render_connection,
    render_point_emitters,
)
from nightlights_hd.tiling import (
    ground_resolution_m,
    lonlat_to_mercator,
    tile_bounds_wgs84,
    tile_range_for_bbox,
    worldcover_tile_ids_for_bbox,
)
from nightlights_hd.viirs import Vnp46a4Provider, tonemap_radiance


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

    # Verify linear-light (gamma 2.2) integration preserves sparse point-light visibility
    # without ever amplifying isolated pixels or shifting grayscale neutrality.
    sparse = np.zeros((256, 256, 4), dtype=np.uint8)
    sparse[0::2, 0::2] = (255, 220, 170, 220)  # 1 of 4 pixels lit
    p_sparse = downsample_quad(sparse, None, None, None, target_z=11)
    # Gamma-space average would be 220/4 = 55; linear-light integration yields ~117.
    assert int(p_sparse[32, 32, 3]) > 105
    assert int(p_sparse[200, 200, 3]) == 0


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


def _granule_bytes(dataset=Vnp46a4Provider.DATASET_PATH):
    buf = io.BytesIO()
    with h5py.File(buf, "w") as h5:
        h5.create_dataset(dataset, data=np.full((3, 3), 42, dtype=np.uint16))
    return buf.getvalue()


def _response(status, data=b"", **headers):
    response = requests.Response()
    response.status_code = status
    response.url = "https://data.earthdata.nasa.gov/file.h5"
    response.headers.update(headers)
    response.raw = io.BytesIO(data)
    return response


def test_earthdata_redirect_auth_and_retries(tmp_path, monkeypatch):
    vp = Vnp46a4Provider(cache_dir=tmp_path, token="test")
    assert "Authorization" not in vp._session.headers
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    # Capture actual prepared requests, including headers added by requests itself.
    send = Mock(side_effect=[
        _response(429, **{"Retry-After": "7"}),
        _response(503),
        _response(200, b'{"feed":{"entry":[]}}'),
        requests.Timeout(),
        _response(302, Location="/relative"),
        _response(302, Location="https://urs.earthdata.nasa.gov/login"),
        _response(302, Location="https://earthdata.nasa.gov.evil.example/"),
        _response(302, Location="https://bucket.s3.amazonaws.com/a?next=earthdata.nasa.gov"),
        _response(200, _granule_bytes()),
    ])
    monkeypatch.setattr(vp._session, "send", send)
    assert vp._find_granule_url(1, 2) is None
    dest = tmp_path / "a.h5"
    vp._download_with_earthdata_auth("https://data.earthdata.nasa.gov/file.h5", dest)
    requests_sent = [call.args[0] for call in send.call_args_list]
    assert [r.headers.get("Authorization") for r in requests_sent] == ["Bearer test"] * 7 + [None] * 2
    assert requests_sent[5].url == "https://data.earthdata.nasa.gov/relative"
    assert sleeps[0] == 7 and 2 <= sleeps[1] <= 3 and 1 <= sleeps[2] <= 2
    assert dest.is_file()


@pytest.mark.parametrize("status, attempts", [(401, 1), (500, 4)])
def test_earthdata_retry_bound(tmp_path, monkeypatch, status, attempts):
    vp = Vnp46a4Provider(cache_dir=tmp_path, token="test")
    send = Mock(side_effect=lambda *a, **kw: _response(status))
    monkeypatch.setattr(vp._session, "send", send)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(requests.HTTPError):
        vp._find_granule_url(1, 2)
    assert send.call_count == attempts


def test_granule_validation_and_interrupted_stream(tmp_path, monkeypatch):
    vp = Vnp46a4Provider(cache_dir=tmp_path, token="test")
    dest = tmp_path / "tile.h5"
    url = "https://data.earthdata.nasa.gov/file.h5"
    for data, error in [(b"not hdf5", OSError), (_granule_bytes("other"), KeyError)]:
        monkeypatch.setattr(vp._session, "send", Mock(return_value=_response(200, data)))
        with pytest.raises(error):
            vp._download_with_earthdata_auth(url, dest)
        assert not dest.exists() and not list(tmp_path.glob("*.part.*"))

    def interrupted(chunk_size):
        yield b"partial"
        assert not dest.exists()
        assert len(list(tmp_path.glob(f"tile.h5.part.{os.getpid()}.*"))) == 1
        raise requests.ConnectionError("lost stream")

    broken = _response(200)
    broken.iter_content = interrupted
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(vp._session, "send", Mock(side_effect=[broken, _response(200, _granule_bytes())]))
    vp._download_with_earthdata_auth(url, dest)
    assert dest.is_file() and not list(tmp_path.glob("*.part.*"))


def _load_concurrent_granule(root):
    vp = Vnp46a4Provider(cache_dir=root, token="test")
    vp._tile_url_cache[1, 2] = "https://data.earthdata.nasa.gov/file.h5"

    def download(*args, **kwargs):
        with (root / "downloads").open("a") as log:
            log.write("download\n")
        time.sleep(0.1)  # Give the second process time to contend for the lock.
        return _response(200, _granule_bytes())

    vp._session.send = download
    return float(vp._load_hv_tile(1, 2)[0].mean())


def test_concurrent_granule_cache_and_lru(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=20)
    with ProcessPoolExecutor(2, mp_context=ctx, initializer=barrier.wait) as pool:
        assert list(pool.map(_load_concurrent_granule, [tmp_path, tmp_path])) == [42, 42]
    assert (tmp_path / "downloads").read_text() == "download\n"
    vp = Vnp46a4Provider(cache_dir=tmp_path, max_cached_tiles=2)
    assert len(list(vp.cache_dir.glob("*.h5.lock"))) == 1
    assert not list(vp.cache_dir.glob("*.part.*"))
    for h in (2, 3):
        (vp.cache_dir / f"VNP46A4_2025_h{h:02d}v02.h5").write_bytes(_granule_bytes())
    for h in (1, 2, 1, 3):
        vp._load_hv_tile(h, 2)
    assert list(vp._tile_array_cache) == [(1, 2), (3, 2)]


def test_overture_retries_only_failed_theme(tmp_path, monkeypatch):
    fetcher = OvertureFetcher(cache_dir=tmp_path)
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    calls = []

    def fetch(sql):
        path = Path(sql.split(") TO '")[1].split("'")[0])
        path.write_bytes(b"partial")
        calls.append(path)
        if len(calls) in (2, 3):
            raise duckdb.IOException("S3 temporarily unavailable")
        path.write_bytes(b"complete")

    monkeypatch.setattr(fetcher, "_connect", lambda: SimpleNamespace(execute=fetch))
    result = fetcher.fetch_bbox((0, 0, 1, 1))
    assert len(calls) == 8 and sum("buildings" in p.name for p in calls) == 1
    assert len(delays) == 2 and delays[1] > delays[0]
    assert result.places.read_bytes() == b"complete"
    assert not list(fetcher.cache_dir.glob("*.part.*"))


def test_stage_fingerprint_reset_and_atomic_commit(tmp_path):
    path = tmp_path / "stage.sqlite"
    fingerprint = {"mode": "emitters", "bbox": (1, 2, 3, 4), "year": 2025}
    tile = (12, 2, 3, b"tile")
    with closing(TileStageDB(path)) as db:
        db.put_tiles([tile])
        with pytest.raises(StageError, match="missing build fingerprint"):
            db.prepare_build(fingerprint, resume=True)
        db.prepare_build(fingerprint, resume=False)
        assert db.con.execute("SELECT * FROM tiles").fetchall() == []
        db.con.execute("""
            CREATE TRIGGER fail_marker BEFORE INSERT ON completed_blocks
            BEGIN SELECT RAISE(ABORT, 'marker failed'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="marker failed"):
            db.commit_block("a", [tile])
        assert not db.is_block_done("a")
        assert db.con.execute("SELECT * FROM tiles").fetchall() == []
        db.con.execute("DROP TRIGGER fail_marker")
        db.commit_block("a", [tile])
    with closing(TileStageDB(path)) as db:
        db.prepare_build(fingerprint, resume=True)
        changed = dict(fingerprint, year=2024)
        with pytest.raises(StageError, match="fingerprint mismatch.*year"):
            db.prepare_build(changed, resume=True)
        assert db.is_block_done("a")
        assert db.con.execute("SELECT * FROM tiles").fetchall() == [tile]
        db.prepare_build(changed, resume=False)
        assert not db.is_block_done("a")
        assert db.con.execute("SELECT * FROM tiles").fetchall() == []
        db.prepare_build(changed, resume=True)


def test_disk_guards_and_stale_overviews(tmp_path, monkeypatch):
    output = tmp_path / "out.pmtiles"
    output.write_bytes(b"previous")
    with closing(TileStageDB(tmp_path / "stage.sqlite")) as db:
        dark = encode_tile_png(np.zeros((256, 256, 4), dtype=np.uint8))
        db.put_tiles([(2, 0, 0, dark), (1, 1, 1, b"stale"), (0, 0, 0, b"old")])
        with monkeypatch.context() as m:
            m.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=100))
            with pytest.raises(StageError, match="overviews.*GB available.*GB required"):
                db.build_overviews(2, 1)
            assert db.con.execute("SELECT COUNT(*) FROM tiles").fetchone()[0] == 3
            with pytest.raises(StageError, match="PMTiles export.*GB available.*GB required"):
                db.export_pmtiles(output, (0, 0, 1, 1), 1, 2, {})
            assert output.read_bytes() == b"previous"
        assert db.build_overviews(2, 1) == {2: 1, 1: 0}
        assert db.con.execute("SELECT z FROM tiles").fetchall() == [(2,)]


@pytest.mark.parametrize("step,salt,jitter", [(72, 14, 0.60), (65, 16, 0.55)])
def test_oversized_floodlight_grid_matches_across_north_south_blocks(step, salt, jitter):
    # Each half alone exceeds both old cutoffs. Compare the shared padded strip.
    geom = shapely.box(10, 59.8, 10.5, 60.2)
    west, south = lonlat_to_mercator(10, 59.8)
    east, north = lonlat_to_mercator(10.5, 60.2)
    _, seam = lonlat_to_mercator(10, 60)
    overlap = []
    for lo, hi in [(south, seam + 2000), (seam - 2000, north)]:
        strips = list(_floodlight_strips(geom, (west, lo, east, hi), step, salt, jitter))
        assert sum(len(x) for x, _ in strips) > 40_000
        assert all(len(x) <= 20_000 for x, _ in strips)
        xy = np.concatenate([np.column_stack(strip) for strip in strips])
        overlap.append(xy[np.abs(xy[:, 1] - seam) < 1900])
    assert len(overlap[0]) > 1000
    np.testing.assert_array_equal(*overlap)


def test_worker_reuse_and_high_latitude_padding(tmp_path):
    con = _render_connection(os.getpid())
    assert _render_connection(os.getpid()) is con
    assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 2
    config = (os.getpid(), "vnp46a4", 2025, "", None, tmp_path)
    vp = cli._worker_viirs(*config)
    assert cli._worker_viirs(*config) is vp
    assert cli._worker_viirs(os.getpid(), "vnp46a4", 2024, "", None, tmp_path) is not vp
    margins = [cli._emitter_extent(12, 0, 3, y, y + 3)[1] for y in (2048, 1200, 600, 0)]
    assert margins == sorted(margins)
    assert margins[0] == 96 < margins[-1] <= 168


def test_chunk_filters_dark_blocks_before_render_and_resumes(tmp_path, monkeypatch):
    vp = Mock()
    vp.attribution.return_value = "test VIIRS"
    vp.has_lit_pixels.side_effect = [True, False, True]  # chunk, west block, east block
    monkeypatch.setattr(cli, "build_viirs_provider", lambda *args: vp)
    fetch = Mock(return_value=SimpleNamespace(buildings=tmp_path / "x_buildings.parquet"))
    monkeypatch.setattr(OvertureFetcher, "fetch_bbox", fetch)
    tile = encode_tile_png(np.full((256, 256, 4), 255, dtype=np.uint8))
    render = Mock(return_value=[(12, 2049, 2047, tile)])
    monkeypatch.setattr(cli, "process_emitters_block", render)
    args = [
        "build", "--bbox=0.01,0.01,0.15,0.05", "--block-tiles", "1", "--min-zoom", "12",
        "--cache-dir", str(tmp_path), "--resume", "--keep-stage", "-o", str(tmp_path / "test.pmtiles"),
    ]
    assert cli.main(args) == 0
    assert cli.main(args) == 0
    assert cli.main(args + ["--exposure", "2"]) == 1
    assert vp.has_lit_pixels.call_count == 3
    assert fetch.call_count == render.call_count == 1
    assert render.call_args.kwargs["x0"] == 2049
    with closing(TileStageDB(tmp_path / "test.stage.sqlite")) as db:
        assert db.is_block_done("12/2048-2048/2047-2047")
        assert db.is_block_done("12/2049-2049/2047-2047")


def test_overview_preflight_reserves_both_pmtiles_copies(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    # Room for one copy and SQLite overhead, insufficient for Writer's second copy.
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=1_001_750_000))
    with closing(TileStageDB(tmp_path / "stage.sqlite")) as db:
        db.commit_block("a", [(2, 0, 0, bytes(1_000_000))])
        with pytest.raises(StageError, match="overviews and export"):
            db.build_overviews(2, 2, output_path=tmp_path / "out.pmtiles")
        assert db.is_block_done("a")


def test_downsample_quad_monotonic_decay_and_neutral_grayscale() -> None:
    """Isolated points must decay monotonically across zooms, and grayscale/orange stay true."""
    # Single opaque pixel at z12 must decay strictly and vanish well before z0.
    tile = np.zeros((256, 256, 4), dtype=np.uint8)
    tile[64, 64] = (255, 180, 60, 255)
    prev_max = 255
    for z in range(11, -1, -1):
        tile = downsample_quad(tile, None, None, None, target_z=z)
        cur_max = int(tile[..., 3].max())
        assert cur_max <= prev_max
        prev_max = cur_max
    assert prev_max == 0

    # Uniform orange must stay orange (never whiten to gray/cream) across reductions.
    orange = np.zeros((256, 256, 4), dtype=np.uint8)
    orange[:, :] = (255, 180, 60, 255)
    for z in (10, 8, 6, 4):
        orange = downsample_quad(orange, orange, orange, orange, target_z=z)
    assert int(orange[64, 64, 0]) == 255
    assert int(orange[64, 64, 2]) < 80

    # Grayscale must stay strictly R == G == B with zero tint drift.
    gray = np.zeros((256, 256, 4), dtype=np.uint8)
    gray[32:96, 32:96] = (255, 255, 255, 200)
    g_out = downsample_quad(gray, None, None, None, target_z=6)
    lit = g_out[..., 3] > 0
    assert np.array_equal(g_out[..., 0][lit], g_out[..., 1][lit])
    assert np.array_equal(g_out[..., 1][lit], g_out[..., 2][lit])


def test_viirs_overviews_conserve_area_weighted_radiance_and_hierarchy(tmp_path: Path) -> None:
    """Verify exact cos^2(lat) conservation, seamless granule stitching, and z4 metro-vs-town hierarchy."""
    from nightlights_hd.viirs_overviews import (
        blend_emitter_and_viirs,
        mercator_cos2_weights,
        radiance_to_rgba,
        read_stitched_excess_radiance,
        reduce_radiance_quad,
    )

    # 1. Exact spherical cos^2(lat) radiance conservation across 2x2 quad reduction.
    r_tl = np.full((256, 256), 12.0, dtype=np.float32)
    r_tr = np.full((256, 256), 4.0, dtype=np.float32)
    r_bl = np.full((256, 256), 30.0, dtype=np.float32)
    # Missing BR child represents 0 nW dark ocean/desert with full cos^2(lat) area.
    children = {(20, 40): r_tl, (21, 40): r_tr, (20, 41): r_bl}
    parent = reduce_radiance_quad(8, 10, 20, children)

    c_top = mercator_cos2_weights(8, 40)
    c_bot = mercator_cos2_weights(8, 41)
    c_par = mercator_cos2_weights(7, 20)
    total_child = float((r_tl * c_top).sum() + (r_tr * c_top).sum() + (r_bl * c_bot).sum())
    # Each parent pixel aggregates 4 child pixels (each 1/4 Mercator dx*dy), so parent area = 4x child cell
    total_parent = float((parent * c_par).sum() * 4.0)
    assert abs(total_parent - total_child) / total_child < 1e-3

    # 2. Seamless granule stitching across 120W (h=5 -> h=6) and 40N (v=4 -> v=5) boundary.
    provider = Vnp46a4Provider(year=2025, cache_dir=tmp_path)
    for h, v in ((5, 4), (6, 4), (5, 5), (6, 5)):
        g_path = provider.cache_dir / f"VNP46A4_2025_h{h:02d}v{v:02d}.h5"
        g_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(g_path, "w") as hf:
            arr = np.full((2400, 2400), 10.6, dtype=np.float32)
            ds = hf.create_dataset(provider.dataset_path, data=arr)
            ds.attrs["_FillValue"] = 65535.0
            ds.attrs["scale_factor"] = 1.0
            ds.attrs["add_offset"] = 0.0

    stitched, _ = read_stitched_excess_radiance(provider, -120.2, 39.8, -119.8, 40.2)
    # All pixels across the 4-granule junction should be uniformly ~10.0 nW (10.6 - 0.50 floor - 0.10 margin).
    assert float(stitched.min()) > 9.95
    assert float(stitched.max()) < 10.05

    # 3. Non-recursive hierarchy: 100 nW metro >> 1.5 nW town >> 0 nW dark desert, and gray is neutral.
    rad_test = np.array([[0.0, 0.5, 1.5, 40.0, 110.0]], dtype=np.float32)
    warm_rgba = radiance_to_rgba(rad_test, palette="warm")
    gray_rgba = radiance_to_rgba(rad_test, palette="gray")
    assert int(warm_rgba[0, 0, 3]) == 0
    assert int(warm_rgba[0, 1, 3]) < int(warm_rgba[0, 2, 3]) < int(warm_rgba[0, 3, 3]) < int(warm_rgba[0, 4, 3])
    assert int(warm_rgba[0, 2, 3]) < 95   # 1.5 nW town stays realistic, NOT blown out to 230!
    assert int(warm_rgba[0, 4, 3]) >= 250  # 110 nW metro blazes!
    lit_g = gray_rgba[..., 3] > 0
    assert np.array_equal(gray_rgba[..., 0][lit_g], gray_rgba[..., 1][lit_g])
    assert np.array_equal(gray_rgba[..., 1][lit_g], gray_rgba[..., 2][lit_g])

    # 4. Linear-light blend stays neutral for gray and strictly transparent on zero support.
    e_tile = np.zeros((256, 256, 4), dtype=np.uint8)
    v_tile = np.zeros((256, 256, 4), dtype=np.uint8)
    e_tile[10:20, 10:20] = (255, 255, 255, 180)
    v_tile[10:20, 10:20] = (255, 255, 255, 120)
    blended = blend_emitter_and_viirs(e_tile, v_tile, 0.5)
    assert int(blended[0, 0, 3]) == 0
    assert 140 < int(blended[15, 15, 3]) < 170
    assert int(blended[15, 15, 0]) == int(blended[15, 15, 1]) == int(blended[15, 15, 2])


def test_viewer_html_embeds_bounds_and_comparison_layers() -> None:
    from nightlights_hd.viewer import _build_viewer_html, _default_iss_dir, _load_iss_overlays

    header = {
        "min_lon_e7": int(-124.6 * 1e7),
        "min_lat_e7": int(32.4 * 1e7),
        "max_lon_e7": int(-114.0 * 1e7),
        "max_lat_e7": int(42.1 * 1e7),
        "min_zoom": 0,
        "max_zoom": 12,
    }
    iss_overlays = _load_iss_overlays(_default_iss_dir(), (-124.6, 32.4, -114.0, 42.1))
    assert {item["id"] for item in iss_overlays} == {"las_vegas", "los_angeles", "sf_bay"}

    html_text = _build_viewer_html(
        "california-vnp2025-z12.pmtiles", header, "2026-12-10", iss_overlays
    ).decode()
    assert "california-vnp2025-z12.pmtiles" in html_text
    assert "Las Vegas" in html_text
    assert "Tokyo" not in html_text
    assert "ISS-73 (2025)" in html_text
    assert "VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance" in html_text


def test_overture_fetcher_thread_local_connections_and_parallel_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # 1. Thread-local DuckDB connections are isolated per thread and resource-capped.
    fetcher = OvertureFetcher(cache_dir=tmp_path, duckdb_memory_limit="2GB", duckdb_threads=2)
    try:
        def _inspect(_: int) -> tuple[int, int, str]:
            con = fetcher._connect()
            threads = int(con.execute("SELECT current_setting('threads')").fetchone()[0])
            mem = str(con.execute("SELECT current_setting('memory_limit')").fetchone()[0])
            return id(con), threads, mem

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_inspect, 1)
            f2 = pool.submit(_inspect, 2)
            r1, r2 = f1.result(), f2.result()
        assert r1[1] == 2 and r2[1] == 2
        assert "GiB" in r1[2] or "GB" in r1[2]
    finally:
        fetcher.close()
        assert fetcher._conns == []

    # 2. Multi-threaded prefetch overlaps two S3 chunk fetches concurrently and cleans up cache.
    vp = Mock()
    vp.attribution.return_value = "test VIIRS"
    vp.has_lit_pixels.return_value = True
    monkeypatch.setattr(cli, "build_viirs_provider", lambda *args: vp)

    barrier = threading.Barrier(2, timeout=5.0)
    created_files: list[Path] = []
    lock = threading.Lock()

    def _fake_fetch(self_ov, bbox):
        barrier.wait()  # Fails with BrokenBarrierError unless >=2 chunks fetch concurrently!
        stem = tmp_path / f"chunk_{bbox[0]:.2f}_{bbox[1]:.2f}"
        paths = [
            Path(f"{stem}_buildings.parquet"),
            Path(f"{stem}_places.parquet"),
            Path(f"{stem}_roads_v2.parquet"),
            Path(f"{stem}_landuse.parquet"),
            Path(f"{stem}_infrastructure.parquet"),
        ]
        for p in paths:
            p.write_bytes(b"ok")
        with lock:
            created_files.extend(paths)
        return SimpleNamespace(
            buildings=paths[0],
            places=paths[1],
            roads=paths[2],
            landuse=paths[3],
            infrastructure=paths[4],
        )

    monkeypatch.setattr(OvertureFetcher, "fetch_bbox", _fake_fetch)
    tile = encode_tile_png(np.full((256, 256, 4), 255, dtype=np.uint8))
    monkeypatch.setattr(
        cli, "process_emitters_block", lambda **kw: [(kw["z"], kw["x0"], kw["y0"], tile)]
    )

    args = [
        "build",
        "--bbox=0.05,0.05,1.95,0.15",
        "--overture-chunk-deg", "1.0",
        "--prefetch-chunks", "2",
        "--cleanup-chunk-cache",
        "--block-tiles", "1",
        "--min-zoom", "12",
        "--max-zoom", "12",
        "--cache-dir", str(tmp_path),
        "-o", str(tmp_path / "prefetch.pmtiles"),
    ]
    assert cli.main(args) == 0
    assert len(created_files) == 10
    assert all(not p.exists() for p in created_files)


def test_inland_industrial_excluded_while_edge_pier_port_lit_and_block_invariant(
    tmp_path: Path,
) -> None:
    """Inland industrial polygons stay dark, edge-pier container yards light up across their
    entire footprint (Port Newark / Jebel Ali pattern), isolated gas flares stay compact,
    and rendering across a north-south block seam is layout-invariant."""
    from nightlights_hd.point_emitters import render_point_emitters

    con = duckdb.connect()
    b_pq = tmp_path / "b.parquet"
    p_pq = tmp_path / "p.parquet"
    r_pq = tmp_path / "r.parquet"
    lu_pq = tmp_path / "lu.parquet"
    inf_empty = tmp_path / "inf_empty.parquet"
    inf_edge_pier = tmp_path / "inf_edge_pier.parquet"

    con.execute(
        f"COPY (SELECT 0.0::DOUBLE AS lon, 0.0::DOUBLE AS lat, 100.0::DOUBLE AS area_m2, "
        f"5.0::DOUBLE AS height_m, 'residential'::VARCHAR AS subtype, ''::VARCHAR AS bclass WHERE FALSE) TO '{b_pq}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT 0.0::DOUBLE AS lon, 0.0::DOUBLE AS lat, ''::VARCHAR AS category, 0.9::DOUBLE AS confidence WHERE FALSE) TO '{p_pq}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT ''::BLOB AS wkb, 'residential'::VARCHAR AS class, FALSE AS is_bridge, "
        f"0.0::DOUBLE AS xmin, 0.0::DOUBLE AS ymin, 0.0::DOUBLE AS xmax, 0.0::DOUBLE AS ymax WHERE FALSE) TO '{r_pq}' (FORMAT PARQUET)"
    )
    # Multi-km industrial yard (~3 km x 3 km); pier sits ONLY along its northern edge (>2 km from south side)
    ind_poly = shapely.box(10.02, 30.01, 10.05, 30.04)
    con.execute(
        "CREATE TABLE lu (wkb BLOB, subtype VARCHAR, lclass VARCHAR, xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE)"
    )
    con.execute(
        "INSERT INTO lu VALUES (?, 'developed', 'industrial', 10.02, 30.01, 10.05, 30.04)",
        [ind_poly.wkb],
    )
    con.execute(f"COPY lu TO '{lu_pq}' (FORMAT PARQUET)")

    con.execute(
        f"COPY (SELECT ''::BLOB AS wkb, 'pier'::VARCHAR AS iclass, "
        f"0.0::DOUBLE AS xmin, 0.0::DOUBLE AS ymin, 0.0::DOUBLE AS xmax, 0.0::DOUBLE AS ymax WHERE FALSE) TO '{inf_empty}' (FORMAT PARQUET)"
    )
    pier_edge = shapely.LineString([(10.025, 30.042), (10.045, 30.042)])
    con.execute(
        "CREATE TABLE infp (wkb BLOB, iclass VARCHAR, xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE)"
    )
    con.execute(
        "INSERT INTO infp VALUES (?, 'pier', 10.025, 30.042, 10.045, 30.042)",
        [pier_edge.wkb],
    )
    con.execute(f"COPY infp TO '{inf_edge_pier}' (FORMAT PARQUET)")
    con.close()

    bounds = (*lonlat_to_mercator(10.0, 30.0), *lonlat_to_mercator(10.07, 30.06))
    rad = np.full((192, 192), 110.0, dtype=np.float32)
    valid = np.ones((192, 192), dtype=bool)

    rgba_inland = render_point_emitters(bounds, 192, 192, None, b_pq, p_pq, r_pq, lu_pq, 1.85, rad, valid, inf_empty)
    rgba_port = render_point_emitters(bounds, 192, 192, None, b_pq, p_pq, r_pq, lu_pq, 1.85, rad, valid, inf_edge_pier)

    # 1. Inland industrial polygon with no piers produces zero synthetic carpet.
    assert int(rgba_inland[..., 3].max()) == 0
    # 2. Same polygon adjoining an edge-only pier lights BOTH northern and southern halves (>2 km from pier).
    assert int(rgba_port[:96, :, 3].max()) > 180
    assert int(rgba_port[96:, :, 3].max()) > 180
    assert float((rgba_port[96:, :, 3] > 80).mean()) > 0.05

    # 3. Isolated unmapped VIIRS hotspot stays a compact orange gas flare (not a speckle cloud).
    yy, xx = np.mgrid[0:192, 0:192]
    flare_rad = (80.0 * np.exp(-((xx - 96) ** 2 + (yy - 96) ** 2) / (2.0 * 5.0**2))).astype(np.float32)
    rgba_flare = render_point_emitters(bounds, 192, 192, None, b_pq, p_pq, r_pq, lu_pq, 1.85, flare_rad, valid, inf_empty)
    lit_flare = int((rgba_flare[..., 3] > 20).sum())
    assert 1 <= lit_flare <= 12
    peak_y, peak_x = np.unravel_index(np.argmax(rgba_flare[..., 3]), (192, 192))
    assert int(rgba_flare[peak_y, peak_x, 0]) > int(rgba_flare[peak_y, peak_x, 2]) + 150

    # 4. North-south block-layout invariance: splitting the port across two padded N/S blocks
    #    matches the combined render within <= 2/255 displayed RGB.
    minx, miny = lonlat_to_mercator(10.0, 30.0)
    maxx, maxy = lonlat_to_mercator(10.07, 30.06)
    midy = 0.5 * (miny + maxy)
    pad_y = (maxy - miny) * 0.5  # 96 px halo matching production padding
    comb = render_point_emitters((minx, miny - pad_y, maxx, maxy + pad_y), 192, 384, None, b_pq, p_pq, r_pq, lu_pq, 1.85, np.full((384, 192), 110.0, dtype=np.float32), np.ones((384, 192), dtype=bool), inf_edge_pier)[96:288]
    top_b = render_point_emitters((minx, midy - pad_y, maxx, maxy + pad_y), 192, 288, None, b_pq, p_pq, r_pq, lu_pq, 1.85, np.full((288, 192), 110.0, dtype=np.float32), np.ones((288, 192), dtype=bool), inf_edge_pier)[96:192]
    bot_b = render_point_emitters((minx, miny - pad_y, maxx, midy + pad_y), 192, 288, None, b_pq, p_pq, r_pq, lu_pq, 1.85, np.full((288, 192), 110.0, dtype=np.float32), np.ones((288, 192), dtype=bool), inf_edge_pier)[96:192]
    stitched = np.concatenate([top_b, bot_b], axis=0)
    disp_c = comb[..., :3].astype(np.float32) * (comb[..., 3:4].astype(np.float32) / 255.0)
    disp_s = stitched[..., :3].astype(np.float32) * (stitched[..., 3:4].astype(np.float32) / 255.0)
    assert float(np.abs(disp_c - disp_s).max()) <= 2.5

    # 5. Coastline land mask carves open harbor water channels out of coarse port polygons,
    #    handles shared polygon seams, and treats a valid 0-row land file as all-water (no seam!).
    land_pq = tmp_path / "land.parquet"
    land_empty_pq = tmp_path / "land_empty.parquet"
    # Two abutting land polygons sharing y=30.0325; southern half (<30.025) is open water
    land_a = shapely.box(10.02, 30.025, 10.05, 30.0325)
    land_b = shapely.box(10.02, 30.0325, 10.05, 30.04)
    con2 = duckdb.connect()
    con2.execute("CREATE TABLE lnd (wkb BLOB, xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE)")
    con2.execute("INSERT INTO lnd VALUES (?, 10.02, 30.025, 10.05, 30.0325)", [land_a.wkb])
    con2.execute("INSERT INTO lnd VALUES (?, 10.02, 30.0325, 10.05, 30.04)", [land_b.wkb])
    con2.execute(f"COPY lnd TO '{land_pq}' (FORMAT PARQUET)")
    con2.execute(f"COPY (SELECT * FROM lnd WHERE FALSE) TO '{land_empty_pq}' (FORMAT PARQUET)")
    con2.close()
    rgba_carved = render_point_emitters(
        bounds, 192, 192, None, b_pq, p_pq, r_pq, lu_pq, 1.85, rad, valid, inf_edge_pier, land_pq
    )
    assert int(rgba_carved[:96, :, 3].max()) > 180
    assert float((rgba_carved[128:, :, 3] > 20).mean()) == 0.0
    # Valid 0-row land parquet over open water must reject yard masts (not disable masking!)
    rgba_all_water = render_point_emitters(
        bounds, 192, 192, None, b_pq, p_pq, r_pq, lu_pq, 1.85, rad, valid, inf_edge_pier, land_empty_pq
    )
    assert int(rgba_all_water[128:, :, 3].max()) == 0


def test_cross_chunk_pier_fetch_extends_to_industrial_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A port polygon straddling two Overture chunks whose pier sits outside Chunk A's
    bbox must extend Chunk A's pier/quay fetch envelope so both chunks render seamlessly."""
    fetcher = OvertureFetcher(cache_dir=tmp_path)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    # Build a tiny local mock Overture S3 layout using real DuckDB parquet queries
    s3_root = tmp_path / "mock_s3" / f"release/{fetcher.release}"
    (s3_root / "theme=base/type=land_use").mkdir(parents=True)
    (s3_root / "theme=base/type=infrastructure").mkdir(parents=True)
    # 10 km wide industrial port polygon spanning lon 9.95..10.10; pier sits ONLY at lon 10.095
    port_poly = shapely.box(9.95, 30.01, 10.10, 30.04)
    pier_line = shapely.LineString([(10.095, 30.015), (10.095, 30.035)])
    con.execute(
        "CREATE TABLE mock_lu (geometry GEOMETRY, subtype VARCHAR, class VARCHAR, "
        "bbox STRUCT(xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE))"
    )
    con.execute(
        "INSERT INTO mock_lu VALUES (ST_GeomFromWKB(?), 'developed', 'industrial', "
        "{'xmin': 9.95, 'ymin': 30.01, 'xmax': 10.10, 'ymax': 30.04})",
        [port_poly.wkb],
    )
    con.execute(f"COPY mock_lu TO '{s3_root / 'theme=base/type=land_use/part0.parquet'}' (FORMAT PARQUET)")

    con.execute(
        "CREATE TABLE mock_inf (geometry GEOMETRY, subtype VARCHAR, class VARCHAR, "
        "bbox STRUCT(xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE))"
    )
    con.execute(
        "INSERT INTO mock_inf VALUES (ST_GeomFromWKB(?), 'water', 'pier', "
        "{'xmin': 10.095, 'ymin': 30.015, 'xmax': 10.095, 'ymax': 30.035})",
        [pier_line.wkb],
    )
    con.execute(f"COPY mock_inf TO '{s3_root / 'theme=base/type=infrastructure/part0.parquet'}' (FORMAT PARQUET)")

    # Intercept S3 URLs to read from our local mock parquet files; skip buildings/places/roads
    real_execute = con.execute
    captured_inf_sql: list[str] = []

    class _ProxyCon:
        def execute(self, sql: str):
            rewritten = sql.replace(
                f"s3://overturemaps-us-west-2/release/{fetcher.release}", str(s3_root)
            )
            if "type=infrastructure" in rewritten:
                captured_inf_sql.append(rewritten)
            if any(k in rewritten for k in ("type=building", "type=place", "type=segment", "type=land/")):
                dest = rewritten.split(") TO '")[1].split("'")[0]
                Path(dest).write_bytes(b"stub")
                return None
            return real_execute(rewritten)

    monkeypatch.setattr(fetcher, "_connect", lambda: _ProxyCon())

    # Chunk A covers lon 9.90..10.00 (pier at 10.095 is ~9.5 km outside Chunk A's bbox!)
    chunk_a = fetcher.fetch_bbox((9.90, 30.00, 10.00, 30.05))
    # Chunk B covers lon 10.00..10.12 (contains the pier directly)
    chunk_b = fetcher.fetch_bbox((10.00, 30.00, 10.12, 30.05))

    assert chunk_a.infrastructure is not None and chunk_a.infrastructure.name.endswith("_infrastructure_v2.parquet")
    assert len(captured_inf_sql) == 2
    # Chunk A must have extended its top-level AND bounding box past 10.10 and fetched the pier!
    assert "bbox.xmax >=" in captured_inf_sql[0]
    n_piers_a = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{chunk_a.infrastructure}') WHERE iclass = 'pier'"
    ).fetchone()[0]
    n_piers_b = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{chunk_b.infrastructure}') WHERE iclass = 'pier'"
    ).fetchone()[0]
    assert n_piers_a == 1 and n_piers_b == 1
    con.close()


def test_parallel_overviews_and_webp_export_match_serial_and_viirs_floor_conservative(
    tmp_path: Path,
) -> None:
    """Multi-threaded overview downsampling and ordered WebP export must be byte-identical
    to serial execution, and Vnp46a4Provider.has_lit_pixels must use minimum chunk latitude."""
    rng = np.random.default_rng(7)
    tiles = []
    for y in range(6):
        for x in range(6):
            arr = np.zeros((256, 256, 4), dtype=np.uint8)
            arr[16:240, 16:240, :3] = rng.integers(80, 255, size=(224, 224, 3), dtype=np.uint8)
            arr[16:240, 16:240, 3] = rng.integers(30, 255, size=(224, 224), dtype=np.uint8)
            tiles.append((4, x, y, encode_tile_png(arr)))

    out_serial = tmp_path / "serial.pmtiles"
    out_parallel = tmp_path / "parallel.pmtiles"
    for workers, out_path, db_name in (
        (1, out_serial, "s1.sqlite"),
        (4, out_parallel, "s4.sqlite"),
    ):
        with closing(TileStageDB(tmp_path / db_name)) as db:
            db.put_tiles(tiles)
            db.build_overviews(4, 2, workers=workers)
            db.export_pmtiles(out_path, (0, 0, 10, 10), 2, 4, {"test": True}, workers=workers)
    assert out_serial.read_bytes() == out_parallel.read_bytes()

    # Conservative VIIRS chunk floor: chunk spanning 50N..60N with a pixel at 50.5N (0.90 nW)
    # is above 50N floor+0.30 (0.80) but below 55N center floor+0.30 (0.94); must return True!
    vp = Vnp46a4Provider(year=2025, cache_dir=tmp_path)
    g_path = vp.cache_dir / "VNP46A4_2025_h18v03.h5"  # 0..10E, 50..60N
    g_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(g_path, "w") as hf:
        arr = np.zeros((2400, 2400), dtype=np.float32)
        arr[2280, 1200] = 0.90  # ~50.5N, 5.0E
        ds = hf.create_dataset(vp.dataset_path, data=arr)
        ds.attrs["_FillValue"] = 65535.0
        ds.attrs["scale_factor"] = 1.0
        ds.attrs["add_offset"] = 0.0
    bounds = (*lonlat_to_mercator(0.5, 50.1), *lonlat_to_mercator(9.5, 59.9))
    assert vp.has_lit_pixels(bounds) is True


def test_southern_hemisphere_aurora_floor_and_viewer_alt_header() -> None:
    """Southern Ocean aurora australis floor starts below -48 deg without affecting NZ,
    and viewer --alt-pmtiles uses the alternate archive's own zoom bounds and label."""
    from nightlights_hd.viirs import viirs_noise_floor_nw
    from nightlights_hd.viewer import _build_viewer_html

    assert viirs_noise_floor_nw(-46.4) == 0.50
    assert viirs_noise_floor_nw(-55.0) > 1.05
    assert viirs_noise_floor_nw(-60.0) == pytest.approx(1.35)

    primary = {
        "min_lon_e7": -1800000000,
        "min_lat_e7": -600000000,
        "max_lon_e7": 1800000000,
        "max_lat_e7": 750000000,
        "min_zoom": 0,
        "max_zoom": 12,
    }
    alt = {**primary, "min_zoom": 2, "max_zoom": 8}
    html_text = _build_viewer_html(
        "primary.pmtiles",
        primary,
        "2026-12-10",
        alt_label="Custom Alt",
        alt_header=alt,
    ).decode("utf-8")
    assert "minzoom: 2" in html_text
    assert "maxzoom: 8" in html_text
    assert "Overture Maps / OSM (Custom Alt)" in html_text
    assert "ISS low-zoom" not in html_text
    assert "eol.jsc.nasa.gov" in html_text
