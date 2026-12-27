import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import route as T

need_saved = pytest.mark.skipif(bool([p for p in T.saved_files() if not p.exists()]), reason="run scripts/49_bangladesh_demo.py first")
need_bundle = pytest.mark.skipif(bool(D.missing_files()), reason="run scripts/46_dashboard_bundle.py first")


def rows(n=1001, lat0=10.0, lon0=20.0, step=1e-6):
    t = np.arange(n) * 0.01 + 0.09
    return pd.DataFrame({"seconds_elapsed": t, "location_latitude": lat0 + step * np.arange(n), "location_longitude": lon0})


def test_fixes_keep_one_point_a_second_and_the_last_row():
    f = T.fixes_from_rows(rows())
    assert len(f) == 11 and f["fix_s"].iloc[0] == pytest.approx(0.09) and f["fix_s"].iloc[-1] == pytest.approx(10.09)
    assert (np.diff(f["fix_s"]) > 0).all() and np.diff(f["fix_s"]).max() <= 1.011
    r = rows()
    r.loc[5:400, "location_latitude"] = np.nan
    assert np.diff(T.fixes_from_rows(r)["fix_s"]).max() > 2
    r = pd.concat([rows(50), rows(50)])
    assert (np.diff(T.fixes_from_rows(r)["fix_s"]) > 0).all()
    for bad in (rows(1), rows(0)):
        with pytest.raises(ValueError):
            T.fixes_from_rows(bad)
    with pytest.raises(ValueError):
        T.fixes_from_rows(rows(), 0)


def test_a_mark_is_placed_where_the_car_was_at_its_last_frame():
    f = T.fixes_from_rows(rows())
    tr = pd.DataFrame([dict(track=1, t0=1.0, t1=5.09, frames=3, max_score=0.5), dict(track=2, t0=1.0, t1=99.0, frames=3, max_score=0.5)])
    p = T.place(tr, f, 88)
    assert p["lat"].iloc[0] == pytest.approx(10.0005) and p["lon"].iloc[0] == 20.0 and p["drive"].tolist() == [88, 88]
    assert p["in_span"].tolist() == [True, False] and pd.isna(p["cell"].iloc[1])


def test_one_drive_flags_a_short_cell_with_a_mark_and_lowers_an_empty_one():
    f = T.fixes_from_rows(rows(1001, step=1e-5))
    tr = pd.DataFrame([dict(track=1, t0=0.5, t1=0.6, frames=3, max_score=0.5)])
    run = T.run_drive(1, tr, f)
    cells, belief, n = T.run_map([run])
    t = T.cell_table(cells, belief, n, [run], {})
    assert t["km"].sum() == pytest.approx(run["length_km"]) and t["marks"].sum() == 1 and (t["drives"] == 1).all()
    assert (t.loc[t["marks"] == 0, "belief"] < C.MAP_PRIOR).all() and (t.loc[t["marks"] == 1, "belief"] > C.MAP_PRIOR).all()
    d = T.drive_table([run, dict(run, length_km=0.0)])
    assert d["marks_per_km"].iloc[0] == pytest.approx(1 / run["length_km"]) and np.isnan(d["marks_per_km"].iloc[1])


def test_the_drives_are_the_ones_with_a_video():
    assert len(T.sessions()) == 13 and 99 not in T.sessions() and 101 in T.sessions()


def test_route_map_draws_the_roads_under_the_marks():
    cells = pd.DataFrame(dict(cell=["a", "b"], lat=[1.0, 1.1], lon=[2.0, 2.1]))
    tracks = pd.DataFrame(dict(lat=[1.0], lon=[2.0], drive=[1], track=[1], surface=[""]))
    route = pd.DataFrame(dict(drive=[1, 1, 2, 2], lat=[1, 1.1, 1, 1.2], lon=[2, 2.1, 2, 2.2]))
    fig = F.route_map(cells, [0.1, 0.9], [False, True], tracks, route, D.map_view(route["lon"], route["lat"]))
    assert [t.mode for t in fig.data] == ["lines", "lines", "markers", "markers", "markers"]


def test_script_49_runs_start_to_end_without_the_internet(tmp_path, monkeypatch, capsys):
    gps, res = tmp_path / "gps", tmp_path / "tracks"
    gps.mkdir()
    res.mkdir()
    names, tr = T.sessions(), []
    for i, s in enumerate(names):
        rows(2001, 10 + 0.02 * i, 20.0, 1e-5).to_csv(gps / f"{s}.csv", index=False)
        tr += [dict(session=s, track=k, t0=2.0 + k, t1=2.5 + k, frames=3, max_score=0.5) for k in range(i % 4)]
    pd.DataFrame(tr).to_csv(res / "tracks_12.csv", index=False)
    pd.DataFrame([dict(session=s, tracks=i % 4) for i, s in enumerate(names)]).to_csv(res / "sessions_12.csv", index=False)
    pd.DataFrame([dict(lat=10 + 0.02 * i + 0.0002 * k, lon=20.0, length_m=22.0, highway="x", road_class="other", edge=i) for i in range(13) for k in range(100)]).to_csv(tmp_path / "roads.csv.gz", index=False)
    for k, v in dict(RS_ROUTE_GPS_DIR=gps, RS_ROUTE_TRACKS=res, RS_ROUTE_ROADS=tmp_path / "roads.csv.gz", RS_ROUTE_RESULTS=tmp_path / "out").items():
        monkeypatch.setattr(C, k, v)
    spec = importlib.util.spec_from_file_location("s49", ROOT / "scripts" / "49_bangladesh_demo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main([]) == 0
    assert "ALL CHECKS PASSED" in capsys.readouterr().out
    assert not [p for p in T.saved_files() if not p.exists()]
    pd.DataFrame([dict(session=s, tracks=9) for s in names]).to_csv(res / "sessions_12.csv", index=False)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main([]) == 1


@need_saved
def test_saved_demo_adds_up():
    cells, drives, tracks, repairs = (pd.read_csv(C.RS_ROUTE_RESULTS / f"{t}.csv") for t in ("cells", "drives", "tracks", "repairs"))
    assert len(tracks) == drives["marks"].sum() == cells["marks"].sum() == 577 and len(drives) == 13
    assert set(repairs["cell"]) == set(cells.loc[cells["flagged"], "cell"]) and ((cells["belief"] >= C.MATCH_FA_THRESHOLD) == cells["flagged"]).all()
    assert cells["km"].sum() == pytest.approx(drives["km"].sum())
    q = T.mark_quality()
    assert (q["marks"], q["false"], q["clear"], q["found"]) == (104, 40, 68, 33)


@need_bundle
def test_page_says_what_to_run_when_the_results_are_missing(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(C, "RS_ROUTE_RESULTS", tmp_path)
    at = AppTest.from_file(str(ROOT / "app" / "views" / "route.py"), default_timeout=60).run()
    assert not at.exception and "49_bangladesh_demo.py" in " ".join(m.value for m in at.markdown)


@need_saved
@need_bundle
def test_page_runs_for_every_drive_and_shows_no_codes():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / "route.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    joined = " ".join(re.sub("<[^>]+>", " ", m.value) for m in at.markdown if "<style>" not in m.value)
    assert "577" in joined and "40 of 104" in joined and "Brazil" not in joined
    assert re.findall(r"\b(?:P[12]|T[12]|CP-SAT|posterior|rho|nan)\b", joined) == []
    for d in T.sessions():
        at.selectbox(key="drive").set_value(d).run()
        assert not at.exception, (d, [e.value for e in at.exception])
