import ast
import importlib.util
import io
import json
import math
import tokenize
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

from irat import ahp
from irat import config as C
from irat import demo as D
from irat import schedule as S
from irat import sim_map as M

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s45 = load("demo45", "45_demo_pipeline.py")
s45a = load("roads45a", "45a_pvs_osm_roads.py")
s06 = load("track06", "06_tracking.py")


def moving_frames(n=80, seed=3):
    rng = np.random.default_rng(seed)
    frames = []
    for f in range(n):
        dets = []
        if 5 <= f < 30:
            dets.append(((100 + 4 * f, 50 + 2 * f, 160 + 4 * f, 110 + 2 * f), 0.8))
            dets.append(((110 + 4 * f, 60 + 2 * f, 130 + 4 * f, 80 + 2 * f), 0.5))
        if 40 <= f < 70 and f % 4 != 0:
            dets.append(((600 - 3 * f, 200, 680 - 3 * f, 260), 0.45))
        if f % 17 == 0:
            x = float(rng.integers(0, 900))
            dets.append(((x, 20.0, x + 40, 70.0), 0.35))
        frames.append((f, f * 0.04, dets))
    return frames


def test_pothole_frames_keeps_pothole_boxes_at_or_above_conf_on_every_frame():
    fr = pd.DataFrame({"frame": [0, 1, 2, 3], "t": [0.0, 0.04, 0.09, 0.12]})
    bx = pd.DataFrame({"frame": [1, 1, 1, 3, 3], "t": [0.04] * 3 + [0.12] * 2, "cls": ["pothole", "pothole", "linear_crack", "pothole", "pothole"],
                       "conf": [0.30, 0.29, 0.9, 0.5, 0.95], "x1": [1, 2, 3, 4, 5], "y1": [1, 2, 3, 4, 5], "x2": [9, 9, 9, 9, 9], "y2": [9, 9, 9, 9, 9]})
    out = D.pothole_frames(fr, bx, 0.30)
    assert [f for f, _, _ in out] == [0, 1, 2, 3]
    assert [t for _, t, _ in out] == [0.0, 0.04, 0.09, 0.12]
    assert out[0][2] == [] and out[2][2] == []
    assert out[1][2] == [((1.0, 1.0, 9.0, 9.0), 0.30)]
    assert [s for _, s in out[3][2]] == [0.5, 0.95]


def test_pothole_frames_with_no_boxes_gives_empty_frames():
    fr = pd.DataFrame({"frame": [0, 1], "t": [0.0, 0.04]})
    bx = pd.DataFrame({"frame": [], "t": [], "cls": [], "conf": [], "x1": [], "y1": [], "x2": [], "y2": []})
    assert D.pothole_frames(fr, bx, 0.3) == [(0, 0.0, []), (1, 0.04, [])]


def test_tracker_gives_the_same_tracks_as_script_06_run_2_settings():
    frames = moving_frames()
    mine = D.run_tracker(frames, C.YOLO_CONF, C.DEMO_TRACK_MAX_LOST, C.DEMO_TRACK_INSIDE)
    theirs, _, _ = s06.run_clip(frames, [], 1280, inside=True, place_rule="any")
    assert len(mine) >= 2
    assert [(t["id"], t["t0"], t["t1"], t["frames"]) for t in mine] == [(t["id"], t["t0"], t["t1"], t["frames"]) for t in theirs]
    assert [t["boxes"] for t in mine] == [t["boxes"] for t in theirs]
    assert [t["scores"] for t in mine] == [t["scores"] for t in theirs]


def test_tracker_settings_are_the_run_2_settings():
    assert s06.HIGH == s06.LOW == C.YOLO_CONF
    assert s06.MAX_LOST == C.DEMO_TRACK_MAX_LOST
    assert s06.INSIDE_FRAC == C.DEMO_TRACK_INSIDE


def test_tracker_on_no_boxes_gives_no_tracks():
    assert D.run_tracker([(i, i * 0.04, []) for i in range(10)], 0.3, 30, 0.7) == []


def test_track_table_reports_first_and_last_frame_and_last_box():
    frames = moving_frames()
    tracks = D.run_tracker(frames, 0.3, 30, 0.7)
    times = [t for _, t, _ in frames]
    nos = [f for f, _, _ in frames]
    tab = D.track_table(tracks, nos, times, 3)
    assert list(tab["drive"].unique()) == [3]
    for tr, row in zip(tracks, tab.itertuples()):
        assert times[row.frame0] == tr["t0"] and times[row.frame1] == tr["t1"]
        assert row.hits == tr["frames"] and row.max_conf == tr["max_score"]
        assert (row.x1, row.y1, row.x2, row.y2) == tr["boxes"][-1]


def test_track_table_stops_when_a_time_is_not_a_frame_time():
    tr = [dict(id=1, t0=0.0, t1=0.05, frames=2, max_score=0.5, boxes=[(0, 0, 1, 1), (0, 0, 1, 1)], scores=[0.5, 0.5])]
    with pytest.raises(ValueError):
        D.track_table(tr, [0, 1, 2], [0.0, 0.04, 0.08], 3)


def test_track_table_with_no_tracks_has_the_columns_and_no_rows():
    tab = D.track_table([], [0, 1], [0.0, 0.04], 6)
    assert len(tab) == 0 and "frame1" in tab.columns


def fixes_line(n=11, step_s=1.0, lat0=-27.0, lon0=-51.0, dlat=0.0001):
    return pd.DataFrame({"fix_s": np.arange(n) * step_s, "lat": lat0 + np.arange(n) * dlat, "lon": lon0 + np.zeros(n),
                         "surface": ["asphalt"] * (n // 2) + ["dirt"] * (n - n // 2)})


def one_track(t1, drive=3):
    return pd.DataFrame({"drive": [drive], "track": [1], "frame0": [0], "frame1": [5], "t0": [t1 - 0.2], "t1": [t1], "hits": [4], "max_conf": [0.6],
                         "x1": [0.0], "y1": [0.0], "x2": [5.0], "y2": [5.0]})


def test_place_tracks_adds_the_shift_and_reads_the_last_frame_position():
    fx = fixes_line()
    out = D.place_tracks(one_track(2.0), fx, 3.0, 2.0)
    assert out["sensor_s"].iloc[0] == pytest.approx(5.0)
    assert out["lat"].iloc[0] == pytest.approx(-27.0 + 5 * 0.0001)
    assert bool(out["in_span"].iloc[0]) and bool(out["gps_ok"].iloc[0])


def test_place_tracks_interpolates_linearly_between_fixes():
    fx = fixes_line()
    out = D.place_tracks(one_track(2.25), fx, 3.0, 2.0)
    assert out["lat"].iloc[0] == pytest.approx(-27.0 + 5.25 * 0.0001)


def test_place_tracks_outside_the_gps_span_is_flagged_not_extrapolated():
    fx = fixes_line()
    out = D.place_tracks(one_track(9.0), fx, 3.0, 2.0)
    assert not bool(out["in_span"].iloc[0]) and not bool(out["gps_ok"].iloc[0])
    assert np.isnan(out["lat"].iloc[0]) and np.isnan(out["lon"].iloc[0])


def test_place_tracks_over_a_long_gap_is_placed_but_not_ok():
    fx = fixes_line(n=11, step_s=1.0)
    fx = fx.drop(index=[4, 5, 6]).reset_index(drop=True)
    out = D.place_tracks(one_track(2.0), fx, 3.0, 2.0)
    assert bool(out["in_span"].iloc[0]) and not bool(out["gps_ok"].iloc[0])
    assert out["lat"].iloc[0] == pytest.approx(-27.0 + 5 * 0.0001)


def test_place_tracks_surface_is_the_nearest_fix_surface():
    fx = fixes_line()
    near_start = D.place_tracks(one_track(0.5), fx, 0.0, 2.0)["surface"].iloc[0]
    near_end = D.place_tracks(one_track(9.5), fx, 0.0, 2.0)["surface"].iloc[0]
    assert (near_start, near_end) == ("asphalt", "dirt")


def test_place_tracks_negative_shift_works():
    fx = fixes_line()
    out = D.place_tracks(one_track(8.0), fx, -2.0, 2.0)
    assert out["sensor_s"].iloc[0] == pytest.approx(6.0) and bool(out["in_span"].iloc[0])


def test_place_tracks_with_no_tracks_does_not_fail():
    out = D.place_tracks(one_track(1.0).iloc[0:0], fixes_line(), 1.0, 2.0)
    assert len(out) == 0 and {"lat", "lon", "in_span", "gps_ok", "surface"} <= set(out.columns)


def test_nearest_index():
    xs = [0.0, 1.0, 2.0, 10.0]
    assert list(D.nearest_index(xs, [-5, 0.4, 0.6, 5.9, 6.1, 99])) == [0, 0, 1, 2, 3, 3]
    assert list(D.nearest_index([4.0], [1.0, 9.0])) == [0, 0]
    assert len(D.nearest_index(xs, [])) == 0
    with pytest.raises(ValueError):
        D.nearest_index([], [1.0])


def test_rate_by_part_counts_frames_per_second_in_each_third():
    t = np.r_[np.arange(0, 30, 0.1), np.arange(30, 60, 0.5), np.arange(60, 90.0001, 1.0)]
    r = D.rate_by_part(t, 3)
    assert r == pytest.approx([10.0, 2.0, 1.0], abs=0.1)
    with pytest.raises(ValueError):
        D.rate_by_part([1.0], 3)


def test_drive_polyline_has_interpolated_ends_and_the_fixes_between():
    fx = fixes_line()
    lat, lon = D.drive_polyline(fx, 1.5, 4.5)
    assert len(lat) == 5
    assert lat[0] == pytest.approx(-27.0 + 1.5e-4) and lat[-1] == pytest.approx(-27.0 + 4.5e-4)
    assert list(lat[1:-1]) == pytest.approx([-27.0 + k * 1e-4 for k in (2, 3, 4)])


def test_drive_polyline_refuses_a_window_outside_the_gps_span():
    with pytest.raises(ValueError):
        D.drive_polyline(fixes_line(), -1.0, 4.0)
    with pytest.raises(ValueError):
        D.drive_polyline(fixes_line(), 4.0, 3.0)


def test_cut_pieces_lengths_add_up_to_the_path_length_exactly():
    fx = fixes_line(n=40, dlat=0.0003)
    la, lo, ln = D.cut_pieces(fx["lat"], fx["lon"], 25.0)
    assert ln.sum() == pytest.approx(D.track_length_km(fx["lat"], fx["lon"]) * 1000.0, rel=1e-12)
    assert (ln <= 25.0 + 1e-9).all() and (ln > 0).all()
    assert len(la) == len(lo) == len(ln)


def test_cut_pieces_skips_zero_length_segments_and_short_input():
    la, lo, ln = D.cut_pieces([-27.0, -27.0, -27.0], [-51.0, -51.0, -51.0], 25.0)
    assert len(ln) == 0
    assert len(D.cut_pieces([-27.0], [-51.0], 25.0)[0]) == 0


def test_cell_km_sums_to_the_total_in_h3_resolution_9_cells():
    fx = fixes_line(n=60, dlat=0.0003)
    la, lo, ln = D.cut_pieces(fx["lat"], fx["lon"], 25.0)
    km = D.cell_km(la, lo, ln, 9)
    assert km.sum() == pytest.approx(ln.sum() / 1000.0)
    assert len(km) > 3 and (km > 0).all()
    assert all(h3.get_resolution(c) == 9 for c in km.index)


def test_cell_km_of_nothing_is_empty():
    assert len(D.cell_km([], [], [], 9)) == 0


def test_false_alarm_q_floor_and_formula():
    q = D.false_alarm_q([0.0, 0.001, 1.0, 100.0], 0.52, 0.001)
    assert q[0] == 0.001 and q[1] == 0.001
    assert q[2] == pytest.approx(1 - math.exp(-0.52))
    assert q[3] < 1.0


def test_pass_update_seen_and_not_seen_by_hand():
    km = 0.5
    q = 1 - math.exp(-0.52 * km)
    d = 33 / 68
    start = math.log(0.2 / 0.8)
    seen = D.pass_update([start], [km], [True], d, 0.52, 0.001, 100.0)[0]
    empty = D.pass_update([start], [km], [False], d, 0.52, 0.001, 100.0)[0]
    assert seen == pytest.approx(start + math.log(d / q))
    assert empty == pytest.approx(start + math.log((1 - d) / (1 - q)))


def test_pass_update_leaves_a_cell_with_zero_km_untouched():
    start = np.array([0.3, -0.2])
    out = D.pass_update(start, [0.0, 0.4], [True, False], 0.5, 0.52, 0.001, 100.0)
    assert out[0] == 0.3 and out[1] != -0.2
    assert np.isfinite(out).all()


def test_pass_update_odds_are_clipped_so_a_cell_can_recover():
    out = D.pass_update([math.log(90.0)], [0.001], [True], 0.9, 0.52, 0.001, 100.0)[0]
    assert out == pytest.approx(math.log(100.0))
    low = D.pass_update([-math.log(90.0)], [3.0], [False], 0.05, 0.52, 0.001, 100.0)[0]
    assert low >= -math.log(100.0) - 1e-12


def test_pass_update_rejects_a_bad_d():
    for d in (0.0, 1.0, -0.2):
        with pytest.raises(ValueError):
            D.pass_update([0.0], [1.0], [True], d, 0.52, 0.001, 100.0)


def test_run_map_matches_sim_map_on_a_toy():
    q = 0.12
    km = -math.log(1 - q) / 0.52
    seen_seq = [True, False, True, True, False]
    cells = ["a"]
    passes = [(f"p{i}", pd.Series({"a": km}), {"a"} if s else set()) for i, s in enumerate(seen_seq)]
    post, n_pass = D.run_map(cells, passes, 0.5, 0.52, 0.2, 0.001, 100.0)
    n = np.ones((len(seen_seq), 1), dtype=int)
    sn = np.array(seen_seq, dtype=int).reshape(-1, 1)
    ref = M.map_posterior(n, sn, np.array([q]), 0.5, 0.2, 0.001, 100.0)[:, 0]
    assert post["p4"].iloc[0] == pytest.approx(ref[-1], rel=1e-5)
    assert [post[f"p{i}"].iloc[0] for i in range(5)] == pytest.approx(list(ref), rel=1e-5)
    assert n_pass[0] == 5


def test_one_seen_pass_with_d_over_q_under_4_does_not_flag_and_three_do():
    q = 0.2
    km = -math.log(1 - q) / 0.52
    d = 33 / 68
    assert d / q < 4
    passes = [(f"p{i}", pd.Series({"a": km}), {"a"}) for i in range(3)]
    post, _ = D.run_map(["a"], passes, d, 0.52, 0.2, 0.001, 100.0)
    assert post["p0"].iloc[0] < 0.5
    assert post["p2"].iloc[0] >= 0.5


def test_a_cell_the_drive_never_crossed_is_never_updated_even_if_a_track_ends_there():
    passes = [("p0", pd.Series({"a": 0.4}), {"a", "b"})]
    post, n_pass = D.run_map(["a", "b"], passes, 0.5, 0.52, 0.2, 0.001, 100.0)
    assert post["p0"].loc["b"] == pytest.approx(0.2)
    assert list(n_pass) == [1, 0]


def test_run_map_rejects_a_bad_prior():
    with pytest.raises(ValueError):
        D.run_map(["a"], [], 0.5, 0.52, 1.0, 0.001, 100.0)


def road_args(lat, lon, length, cls, cells):
    return dict(road_lat=np.array(lat), road_lon=np.array(lon), road_len=np.array(length), road_class=np.array(cls, dtype=object), road_cells=np.array(cells, dtype=object))


def test_main_road_class_takes_the_class_with_most_length_near_the_drive():
    dl, dn = np.array([-27.0, -27.0001]), np.array([-51.0, -51.0])
    r = road_args([-27.0, -27.00005, -27.00005, -27.05], [-51.00005, -51.00005, -51.00006, -51.0], [25.0, 25.0, 25.0, 900.0],
                  ["other", "arterial", "arterial", "arterial"], ["c1", "c1", "c1", "c1"])
    out = D.main_road_class(**r, drive_lat=dl, drive_lon=dn, max_dist_m=30.0, order=("arterial", "sub_arterial", "other"))
    assert out["c1"] == "arterial"
    r2 = road_args([-27.0, -27.0], [-51.00005, -51.00006], [25.0, 25.0], ["other", "sub_arterial"], ["c1", "c1"])
    tie = D.main_road_class(**r2, drive_lat=dl, drive_lon=dn, max_dist_m=30.0, order=("arterial", "sub_arterial", "other"))
    assert tie["c1"] == "sub_arterial"


def test_main_road_class_ignores_roads_far_from_the_drive_and_handles_empty_input():
    dl, dn = np.array([-27.0]), np.array([-51.0])
    far = road_args([-27.01], [-51.0], [100.0], ["arterial"], ["c1"])
    assert len(D.main_road_class(**far, drive_lat=dl, drive_lon=dn, max_dist_m=30.0, order=("arterial",))) == 0
    empty = road_args([], [], [], [], [])
    assert len(D.main_road_class(**empty, drive_lat=dl, drive_lon=dn, max_dist_m=30.0, order=("arterial",))) == 0


def tracks_frame():
    return pd.DataFrame({"drive": [3, 3, 6, 9, 9, 9], "cell": ["a", "a", "a", "b", "b", None], "surface": ["dirt", "dirt", "asphalt", "asphalt", "asphalt", "dirt"]})


def test_priority_table_scores_equal_the_ahp_numbers_and_bands():
    post = pd.Series({"a": 0.9, "b": 0.6, "c": 0.3})
    rc = pd.Series({"a": "arterial", "b": "other"})
    out = D.priority_table(["a", "b", "c"], post, tracks_frame(), rc, "Medium", 0.5)
    assert list(out["cell"]) == ["a", "b"]
    for row in out.itertuples():
        by_hand = 0.571 * 0.67 + 0.286 * C.TIER4_ROAD_VALUE[row.road_class] + 0.143 * post[row.cell]
        assert row.score == pytest.approx(by_hand)
        assert row.band == ahp.label(by_hand)
    assert list(out["tracks"]) == [3, 2]
    assert list(out["potholes"]) == [2, 2]
    assert list(out["surface"]) == ["dirt", "asphalt"]


def test_priority_bands_at_the_cut_offs():
    post = pd.Series({"a": 1.0})
    rc = pd.Series({"a": "arterial"})
    out = D.priority_table(["a"], post, tracks_frame(), rc, "High", 0.5)
    assert out["score"].iloc[0] == pytest.approx(0.571 + 0.286 + 0.143)
    assert out["band"].iloc[0] == "High"
    low = D.priority_table(["a"], pd.Series({"a": 0.5}), tracks_frame(), pd.Series({"a": "other"}), "Low", 0.5)
    assert low["band"].iloc[0] == ahp.label(low["score"].iloc[0])


def test_priority_table_without_a_road_uses_other_and_says_so():
    out = D.priority_table(["a"], pd.Series({"a": 0.8}), tracks_frame(), pd.Series(dtype=object), "Medium", 0.5)
    assert out["road_class"].iloc[0] == "other" and not bool(out["road_matched"].iloc[0])
    assert out["T"].iloc[0] == C.TIER4_ROAD_VALUE["other"]


def test_priority_table_with_nothing_flagged_is_empty_with_columns():
    out = D.priority_table(["a"], pd.Series({"a": 0.2}), tracks_frame(), pd.Series(dtype=object), "Medium", 0.5)
    assert len(out) == 0 and "score" in out.columns


def priority_toy(potholes, scores, cells=None):
    cells = cells or [f"c{i}" for i in range(len(potholes))]
    return pd.DataFrame({"cell": cells, "tracks": potholes, "potholes": potholes, "score": scores})


def test_repair_list_never_spends_more_than_the_budget_and_matches_brute_force():
    pr = priority_toy([1, 2, 3, 1, 2], [0.8, 0.7, 0.9, 0.5, 0.6])
    rep, info = D.repair_list(pr, 0.5, 100, 10, 10)
    cost = S.to_int_costs(pr["potholes"] * 100)
    score = S.to_int_scores(pr["score"])
    assert info["spent"] <= info["budget"] == int(math.floor(cost.sum() * 0.5))
    best, _ = S.brute_force_best(score, cost, info["budget"], 10)
    assert info["objective"] == best
    assert info["objective"] >= info["ranked_objective"] and info["objective"] >= info["greedy_objective"]
    assert int(rep["cost_rs"][rep["selected"]].sum()) == info["spent"]


def test_repair_list_respects_the_crew_limit():
    pr = priority_toy([1, 1, 1, 1], [0.9, 0.8, 0.7, 0.6])
    rep, info = D.repair_list(pr, 1.0, 100, 2, 10)
    assert int(rep["selected"].sum()) == 2


def test_repair_list_zero_budget_share_selects_nothing():
    rep, info = D.repair_list(priority_toy([1, 2], [0.9, 0.8]), 0.0, 100, 10, 10)
    assert int(rep["selected"].sum()) == 0 and info["spent"] == 0 and info["budget"] == 0


def test_repair_list_with_no_candidates_is_empty_not_a_crash():
    rep, info = D.repair_list(priority_toy([], []), 0.25, 1412, 2000, 10)
    assert len(rep) == 0 and info["status"] == "EMPTY" and info["spent"] == 0


def write_synthetic_inputs(tmp, with_boxes=True):
    k44 = tmp / "kaggle_44" / "phase8_44"
    k44.mkdir(parents=True)
    rows = []
    n = 400
    t = np.arange(n) * 0.04
    for d in (3, 6, 9):
        fr = pd.DataFrame({"frame": np.arange(n), "t": t, "ok": 1, "band_w": 1280, "band_h": 403, "boxes": 0, "potholes": 0})
        recs = []
        if with_boxes:
            for start in (50, 200, 330):
                for k in range(8):
                    recs.append(dict(frame=start + k, t=t[start + k], cls="pothole", conf=0.7, x1=300.0 + 5 * k, y1=100.0 + 3 * k, x2=380.0 + 5 * k, y2=170.0 + 3 * k))
            recs.append(dict(frame=10, t=t[10], cls="linear_crack", conf=0.4, x1=1.0, y1=1.0, x2=50.0, y2=20.0))
        bx = pd.DataFrame(recs, columns=["frame", "t", "cls", "conf", "x1", "y1", "x2", "y2"])
        fr.to_csv(k44 / f"frames_44_drive{d}.csv", index=False)
        bx.to_csv(k44 / f"boxes_44_drive{d}.csv", index=False)
        pot = bx[(bx["cls"] == "pothole") & (bx["conf"] >= 0.3)]
        rows.append(dict(drive=d, frames=n, first_s=0.0, last_s=float(t[-1]), potholes_030=len(pot), frames_with_pothole_030=pot["frame"].nunique()))
        m = 150
        fx = pd.DataFrame({"fix_s": np.arange(m) * 1.0 - 0.5, "lat": -27.7 + np.arange(m) * 0.00012, "lon": -51.1 + np.arange(m) * 0.00004,
                           "speed_ms": 10.0, "surface": "dirt", "quality": "regular", "bump": "none"})
        fx.to_csv(tmp / f"pvs{d}_track.csv.gz", index=False, compression="gzip")
    pd.DataFrame(rows).to_csv(k44 / "drives_44.csv", index=False)
    (k44 / "summary_44.json").write_text(json.dumps(dict(problems=[], video="video_environment.mp4", best_pt_sha256=C.YOLO11S_SHA_PREFIX + "0" * 48,
                                                         stride=1, conf_floor=0.10)))
    fx = pd.read_csv(tmp / "pvs3_track.csv.gz")
    la, lo, ln = D.cut_pieces(fx["lat"], fx["lon"], 25.0)
    pd.DataFrame({"lat": la + 0.00003, "lon": lo, "length_m": ln, "highway": "residential", "road_class": "other", "edge": 0}).to_csv(
        tmp / "pvs_osm_roads.csv.gz", index=False, compression="gzip")
    return k44


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    k44 = write_synthetic_inputs(tmp_path)
    monkeypatch.setattr(C, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(C, "DEMO_ROADS", tmp_path / "pvs_osm_roads.csv.gz")
    monkeypatch.setattr(C, "DEMO_RESULTS_45", tmp_path / "out")
    monkeypatch.setattr(s45, "K44", k44)
    return tmp_path


def test_script_45_runs_end_to_end_on_synthetic_inputs(synthetic, capsys):
    s45.problems.clear()
    s45.main()
    out = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in out and "PROBLEMS: none" in out
    res = synthetic / "out"
    for name in ("tracks.csv", "cells.csv", "priority.csv", "repairs.csv", "summary_45.json"):
        assert (res / name).exists()
    for d in (3, 6, 9):
        assert (synthetic / f"frames_45_drive{d}.csv.gz").exists()
    summary = json.loads((res / "summary_45.json").read_text())
    assert summary["problems"] == [] and summary["route_cells"] >= 2
    cells = pd.read_csv(res / "cells.csv")
    km3 = cells["km_d3"].sum()
    assert km3 == pytest.approx(D.track_length_km(*D.drive_polyline(pd.read_csv(synthetic / "pvs3_track.csv.gz"), 65.26 - 0.0, 65.26 + 15.96)), rel=1e-6)
    assert (cells["passes"] == (cells[["km_d3", "km_d6", "km_d9"]] > 0).sum(axis=1)).all()
    assert cells["passes"].between(1, 3).all()
    prio = pd.read_csv(res / "priority.csv")
    assert set(prio["cell"]) == set(cells.loc[cells["flagged"], "cell"])


def test_script_45_replay_twice_gives_identical_files(synthetic):
    s45.problems.clear()
    s45.main()
    first = {p.name: p.read_bytes() for p in (synthetic / "out").glob("*.csv")}
    s45.problems.clear()
    s45.main()
    second = {p.name: p.read_bytes() for p in (synthetic / "out").glob("*.csv")}
    assert first == second


def test_script_45_stops_when_the_roads_file_is_missing(synthetic):
    (synthetic / "pvs_osm_roads.csv.gz").unlink()
    with pytest.raises(SystemExit) as e:
        s45.main()
    assert "45a" in str(e.value)


def test_script_45_stops_on_the_old_nearly_empty_box_files(synthetic):
    (synthetic / "kaggle_44" / "phase8_44" / "boxes_44_drive3.csv").write_text("frame,t,cls,conf,x1,y1,x2,y2\n")
    with pytest.raises(SystemExit) as e:
        s45.main()
    assert "almost empty" in str(e.value)


def test_script_45_flags_a_problem_when_the_box_count_differs_from_script_44(synthetic):
    d = pd.read_csv(synthetic / "kaggle_44" / "phase8_44" / "drives_44.csv")
    d.loc[d["drive"] == 6, "potholes_030"] += 1
    d.to_csv(synthetic / "kaggle_44" / "phase8_44" / "drives_44.csv", index=False)
    s45.problems.clear()
    s45.main()
    assert any("drive 6" in p and "pothole boxes" in p for p in s45.problems)
    s45.problems.clear()


def test_script_45_with_no_boxes_gives_empty_lists_not_a_crash(tmp_path, monkeypatch, capsys):
    k44 = write_synthetic_inputs(tmp_path, with_boxes=False)
    monkeypatch.setattr(C, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(C, "DEMO_ROADS", tmp_path / "pvs_osm_roads.csv.gz")
    monkeypatch.setattr(C, "DEMO_RESULTS_45", tmp_path / "out")
    monkeypatch.setattr(s45, "K44", k44)
    for d in (3, 6, 9):
        (k44 / f"boxes_44_drive{d}.csv").write_text("frame,t,cls,conf,x1,y1,x2,y2\n" + "0,0.0,linear_crack,0.5,1,1,9,9\n" * 30)
    dr = pd.read_csv(k44 / "drives_44.csv")
    dr["potholes_030"], dr["frames_with_pothole_030"] = 0, 0
    dr.to_csv(k44 / "drives_44.csv", index=False)
    s45.problems.clear()
    s45.main()
    out = capsys.readouterr().out
    assert "no cell reaches the flag threshold" in out
    assert len(pd.read_csv(tmp_path / "out" / "priority.csv")) == 0
    assert len(pd.read_csv(tmp_path / "out" / "repairs.csv")) == 0
    assert s45.problems == []


def test_forbidden_columns_and_labels():
    assert s45.forbidden_columns(["cell", "owner_name", "Phone", "road"]) == ["owner_name", "Phone"]
    assert s45.forbidden_columns(["cell", "lat"]) == []
    assert s45.labels_ok({"a": "Measured", "b": "Demo"})
    assert not s45.labels_ok({"a": "Measured", "b": "Guess"})
    assert not s45.labels_ok({})


def test_every_label_in_the_summary_is_allowed(synthetic):
    s45.problems.clear()
    s45.main()
    labels = json.loads((synthetic / "out" / "summary_45.json").read_text())["labels"]
    assert s45.labels_ok(labels)


def test_script_45_uses_no_test_seeds_or_test_years():
    text = (ROOT / "scripts" / "45_demo_pipeline.py").read_text()
    for word in ("SIM_SEEDS_TEST", "TEST_YEARS", "SIM_SEEDS_TUNE", "fix_my_street", "WORK_ORDERS", "GRIEVANCES"):
        assert word not in text


def test_drive_box_adds_the_margin_and_rejects_bad_input():
    assert s45a.drive_box([-27.0, -27.2], [-51.0, -51.3], 0.01) == pytest.approx((-51.31, -27.21, -50.99, -26.99))
    with pytest.raises(ValueError):
        s45a.drive_box([], [], 0.01)
    with pytest.raises(ValueError):
        s45a.drive_box([1.0], [1.0], -0.1)


def test_edge_pieces_lengths_add_up_and_classes_are_mapped():
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import LineString
    geoms = [LineString([(-51.0, -27.0), (-51.0, -27.003)]), LineString([(-51.0, -27.0), (-51.002, -27.0)])]
    out = s45a.edge_pieces(geoms, ["primary", ["residential", "secondary"]], 25.0)
    from irat import geo
    total = sum(geo.haversine_path_m(np.array([c[1] for c in g.coords]), np.array([c[0] for c in g.coords])) for g in geoms)
    assert out["length_m"].sum() == pytest.approx(total, rel=1e-9)
    assert (out["length_m"] <= 25.0 + 1e-9).all()
    assert set(out.loc[out["edge"] == 0, "road_class"]) == {"arterial"}
    assert set(out.loc[out["edge"] == 1, "road_class"]) == {"sub_arterial"}
    first = out[out["edge"] == 0]
    assert first["lon"].between(-51.0001, -50.9999).all() and first["lat"].between(-27.003, -27.0).all()


def test_edge_pieces_of_nothing_is_empty():
    assert len(s45a.edge_pieces([], [], 25.0)) == 0


def test_share_near():
    road_lat, road_lon = np.array([-27.0, -27.0001, -27.0002]), np.array([-51.0, -51.0, -51.0])
    s = s45a.share_near(np.array([-27.0001, -27.5]), np.array([-51.0, -51.0]), road_lat, road_lon, 30.0)
    assert s == 0.5


def test_script_45a_main_with_a_fake_download(tmp_path, monkeypatch, capsys):
    pytest.importorskip("shapely")
    from shapely.geometry import LineString
    for d in (3, 6, 9):
        fixes_line(n=30, dlat=0.0003, lat0=-27.0, lon0=-51.0)[["fix_s", "lat", "lon"]].to_csv(tmp_path / f"pvs{d}_track.csv.gz", index=False, compression="gzip")
    geoms = [LineString([(-51.0, -27.0 + 0.0003 * k), (-51.0, -27.0 + 0.0003 * (k + 1))]) for k in range(29)]
    edges = pd.DataFrame({"geometry": geoms, "highway": ["secondary"] * 29})
    monkeypatch.setattr(C, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(C, "DEMO_ROADS", tmp_path / "pvs_osm_roads.csv.gz")
    monkeypatch.setattr(C, "DEMO_ROADS_META", tmp_path / "pvs_osm_roads.json")
    monkeypatch.setattr(s45a, "download_edges", lambda box: (edges, "fake"))
    monkeypatch.setattr("sys.argv", ["45a"])
    s45a.problems.clear()
    s45a.main()
    out = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in out
    assert (tmp_path / "pvs_osm_roads.csv.gz").exists() and (tmp_path / "pvs_osm_roads.json").exists()
    s45a.problems.clear()
    s45a.main()
    assert "saved roads from" in capsys.readouterr().out


def test_new_files_have_no_comments_or_docstrings():
    paths = [ROOT / "scripts" / "45_demo_pipeline.py", ROOT / "scripts" / "45a_pvs_osm_roads.py", ROOT / "irat" / "demo.py", Path(__file__)]
    for p in paths:
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)], p.name
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)], p.name


def test_new_config_lines_have_no_comments():
    lines = (ROOT / "irat" / "config.py").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("DEMO_RESULTS_45"))
    assert all("#" not in l for l in lines[start:])


def test_the_new_constants_are_what_the_design_says():
    assert C.DEMO_COST_RS == 1412 and C.DEMO_S_GRADE == "Medium" and C.DEMO_POS_RULE == "last_frame"
    assert C.BUDGET_CENTRAL == 0.25 and C.CREW_CENTRAL == 2000 and C.H3_RESOLUTION == 9 and C.YOLO_CONF == 0.30


def test_script_45a_keeps_roads_that_cross_the_query_box_edge(tmp_path, monkeypatch, capsys):
    pytest.importorskip("shapely")
    from shapely.geometry import LineString
    for d in (3, 6, 9):
        fixes_line(n=30, dlat=0.0003)[["fix_s", "lat", "lon"]].to_csv(tmp_path / f"pvs{d}_track.csv.gz", index=False, compression="gzip")
    geoms = [LineString([(-51.0, -27.0 + 0.0003 * k), (-51.0, -27.0 + 0.0003 * (k + 1))]) for k in range(29)]
    geoms.append(LineString([(-51.0, -27.0), (-51.0, -26.9805)]))
    edges = pd.DataFrame({"geometry": geoms, "highway": ["secondary"] * 30})
    monkeypatch.setattr(C, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(C, "DEMO_ROADS", tmp_path / "pvs_osm_roads.csv.gz")
    monkeypatch.setattr(C, "DEMO_ROADS_META", tmp_path / "pvs_osm_roads.json")
    monkeypatch.setattr(s45a, "download_edges", lambda box: (edges, "fake"))
    monkeypatch.setattr("sys.argv", ["45a"])
    s45a.problems.clear()
    s45a.main()
    assert "ALL CHECKS PASSED" in capsys.readouterr().out
