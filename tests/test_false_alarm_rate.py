"""Phase 4 step 0: script 16 (false alarm rate per km). GPS distance, Poisson bounds, q per pass,
verdict counting, and the real distances when the RoadSens-4M files are on this machine."""
import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fa16", ROOT / "scripts" / "16_false_alarm_rate.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_haversine_one_degree_latitude():
    assert m.haversine_m(0, 0, 1, 0) == pytest.approx(111195, rel=1e-3)
    assert m.haversine_m(12.97, 77.59, 12.97, 77.59) == 0


def test_per_second_keeps_last_fix_and_window():
    rows = [(0.1, 1.0, 2.0), (0.9, 1.1, 2.1), (1.5, None, 2.2), (2.2, 1.3, 2.3), (5.0, 9.0, 9.0)]
    assert m.per_second(rows, 0.0, 3.0) == [(0, 1.1, 2.1), (2, 1.3, 2.3)]
    with pytest.raises(ValueError):
        m.per_second(rows, 3.0, 1.0)


def test_distance_drops_jumps():
    # 0.001 deg latitude per second = about 111 m/s = 400 km/h -> dropped
    fixes = [(0, 0.0, 0.0), (1, 0.0001, 0.0), (2, 0.0011, 0.0)]
    km, dropped = m.distance_km(fixes)
    assert dropped == 1
    assert km == pytest.approx(0.01112, rel=1e-2)
    assert m.distance_km([]) == (0.0, 0)
    with pytest.raises(ValueError):
        m.distance_km([(2, 0, 0), (1, 0, 0)])


def test_poisson_upper_matches_known_values():
    assert m.poisson_upper(0) == pytest.approx(-math.log(0.05), rel=1e-6)      # rule of three
    assert m.poisson_upper(3) == pytest.approx(7.7537, rel=1e-3)               # chi2(0.95, 8) / 2
    assert m.poisson_cdf(-1, 2.0) == 0.0 and m.poisson_cdf(0, 0.0) == 1.0
    with pytest.raises(ValueError):
        m.poisson_upper(-1)


def test_rate_and_division_by_zero():
    r, up = m.rate(0, 2.0)
    assert r == 0 and up == pytest.approx(2.9957 / 2, rel=1e-3)
    with pytest.raises(ValueError):
        m.rate(1, 0.0)


def test_q_pass():
    assert m.q_pass(0, 0.3) == 0
    assert m.q_pass(1.0, 0.3) == pytest.approx(1 - math.exp(-0.3))
    assert 0 < m.q_pass(100, 1) <= 1
    with pytest.raises(ValueError):
        m.q_pass(-1, 0.3)


def test_hex_width_res9_about_300_m():
    assert m.hex_width_km(9) == pytest.approx(0.302, abs=0.001)
    assert m.hex_width_km(8) > m.hex_width_km(9) > m.hex_width_km(10)


def test_count_false():
    assert m.count_false(["", "", ""], 3) == (0, 3)
    assert m.count_false(["false", "sure", "unsure"], 3) == (1, 2)
    assert m.count_false(["false", "false", "false"], 3) == (3, 3)
    with pytest.raises(ValueError):
        m.count_false(["false"], 3)
    with pytest.raises(ValueError):
        m.count_false(["maybe", "", ""], 3)


def test_real_good_road_distances():
    if not (m.SENSOR_DIR / "100.csv").exists() or not m.FRAMES_11.exists():
        pytest.skip("RoadSens-4M files not on this machine")
    expect = {88: 1.563, 92: 1.453, 100: 2.722}                 # measured 16 Dec 2026
    for s, km in expect.items():
        fixes = m.per_second(m.read_gps(s), 0.0, m.last_frame_t(s))
        got, dropped = m.distance_km(fixes)
        assert got == pytest.approx(km, abs=0.01) and dropped == 0
