"""Tests for scripts/kaggle/14_pvs_alignment_all.py (made-up signals only; no PVS data, no video)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pa14", ROOT / "scripts" / "kaggle" / "14_pvs_alignment_all.py")
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)

FIRST_ROW_3 = pa.epoch("2019-12-24T18:36:09") + 0.18       # drive 3: first sensor row, 21:36:09.18 UTC


def _smooth_noise(n, seed):
    x = np.random.default_rng(seed).standard_normal(n)
    return np.convolve(x, np.ones(15) / 15, mode="same")


def _make(shift, seconds=120.0, seed=1):
    """Sensor signal g at 100 Hz (time from the listed start) and a video signal v that sees the same motion
    `shift` s earlier: sensor time = video time + shift. Video frames come at an uneven rate."""
    ts = np.arange(-10.0, seconds + 10.0, 0.01)
    g = _smooth_noise(len(ts), seed)
    rng = np.random.default_rng(seed + 1)
    tv = np.cumsum(rng.uniform(0.03, 0.05, int(seconds / 0.03)))
    tv = tv[tv < seconds]
    v = np.interp(tv + shift, ts, g)
    return ts, g, tv, v


def test_epoch_drive3_is_21_37_14_utc():
    from datetime import datetime, timezone
    assert datetime.fromtimestamp(pa.epoch(pa.VIDEO_TIMES[3][0]), timezone.utc).strftime("%H:%M:%S") == "21:37:14"


def test_all_nine_drives_listed_with_positive_length():
    assert sorted(pa.VIDEO_TIMES) == list(range(1, 10))
    for d, (a, b) in pa.VIDEO_TIMES.items():
        assert pa.epoch(b) > pa.epoch(a), d


def test_standardise_has_no_division_by_zero():
    z = pa.standardise(np.ones(50))
    assert np.isfinite(z).all() and (z == 0).all()
    y = pa.standardise(np.arange(10.0))
    assert abs(y.mean()) < 1e-12 and abs(y.std() - 1) < 1e-12


@pytest.mark.parametrize("shift", [0.44, -1.3, 2.05, 0.0])
def test_correlation_curve_recovers_known_shift(shift):
    ts, g, tv, v = _make(shift)
    shifts, c = pa.correlation_curve(tv, v, ts, g, 30.0)
    best, corr, second = pa.best_and_second(shifts, c)
    assert abs(best - shift) <= 0.02
    assert corr > 0.9
    assert pa.peak_ratio(abs(corr), second) > 1.2


def test_best_and_second_ignores_neighbours_of_the_peak():
    shifts = np.arange(-4, 4.001, 0.01)
    c = np.exp(-((shifts - 1.0) / 0.05) ** 2)           # one narrow peak at +1.0, nothing else
    best, cb, second = pa.best_and_second(shifts, c)
    assert abs(best - 1.0) < 1e-9 and cb == pytest.approx(1.0)
    assert second < 1e-3                                  # shoulders within 0.25 s are not counted as a rival
    c2 = c + 0.6 * np.exp(-((shifts + 2.0) / 0.05) ** 2)  # a rival peak at -2.0
    assert pa.best_and_second(shifts, c2)[2] == pytest.approx(0.6, abs=1e-3)


def test_negative_correlation_counts_as_a_peak():
    shifts = np.arange(-4, 4.001, 0.01)
    c = -np.exp(-((shifts - 0.5) / 0.05) ** 2)
    best, cb, _ = pa.best_and_second(shifts, c)
    assert abs(best - 0.5) < 1e-9 and cb < 0


def test_peak_ratio_handles_zero():
    assert pa.peak_ratio(0.8, 0.0) == math.inf
    assert pa.peak_ratio(0.8, 0.4) == pytest.approx(2.0)


def _parts(shifts, matches=None, ratio=3.0):
    n = len(shifts)
    return pd.DataFrame(dict(mid_s=np.arange(n) * 40.0 + 24, shift_s=shifts,
                             match=matches if matches is not None else [0.8] * n, ratio=[ratio] * n))


def test_judge_parts_fixed_shift():
    r = pa.judge_parts(_parts([0.44, 0.45, 0.43, 0.44, 0.46, 0.42, 0.44, 0.45, 0.44, 0.43]))
    assert r["status"].startswith("PASS") and abs(r["shift"] - 0.44) < 0.01 and r["n_clear"] == 10
    assert r["median_ratio"] == pytest.approx(3.0) and not r["edge"]


def test_judge_parts_too_few_clear_parts():
    r = pa.judge_parts(_parts([0.4] * 12, matches=[0.3] * 9 + [0.9] * 3))
    assert r["status"].startswith("FAIL") and r["n_clear"] == 3 and math.isnan(r["shift"])


def test_judge_parts_edge_shift_is_not_clear_and_flagged():
    r = pa.judge_parts(_parts([0.4] * 10 + [3.98, -4.0]))
    assert r["edge"] and r["n_clear"] == 10


def test_judge_parts_drifting_shift_is_not_fixed():
    r = pa.judge_parts(_parts(list(np.linspace(0.0, 1.5, 12))))
    assert r["status"].startswith("NOT FIXED")


def test_judge_parts_negative_sign_everywhere_still_clear():
    r = pa.judge_parts(_parts([0.44] * 10, matches=[-0.8] * 10))
    assert r["n_clear"] == 10


def test_judge_parts_empty_table_does_not_crash():
    r = pa.judge_parts(pd.DataFrame(dict(mid_s=[], shift_s=[], match=[], ratio=[])))
    assert r["status"].startswith("FAIL") and r["n_parts"] == 0


def test_first_row_to_video_drive3_is_65_26():
    t0 = pa.epoch(pa.VIDEO_TIMES[3][0])
    assert t0 - FIRST_ROW_3 == pytest.approx(64.82, abs=1e-6)
    assert pa.shift_from_first_row(t0, FIRST_ROW_3, 0.44) == pytest.approx(pa.CHECK_FIRST_ROW_S, abs=1e-6)


def test_method_b_drive3_matches_the_settled_clock_range():
    # Clock first reads 18:37:15 at stored time 0.40 s: video starts at 18:37:14.6, i.e. 65.42 s after the first row.
    lo, hi = pa.method_b(3, "18:37:15", 0.40, FIRST_ROW_3)
    assert lo == pytest.approx(65.42, abs=1e-6) and hi == pytest.approx(65.52, abs=1e-6)
    dist, ok = pa.agreement(65.26, lo, hi)
    assert dist == pytest.approx(0.16, abs=1e-6) and ok          # settled: 0.18 to 0.38 s apart on the 8 Dec reading, rule 0.5 s


def test_agreement_inside_range_and_outside_rule():
    assert pa.agreement(65.5, 65.4, 65.6) == (0.0, True)
    d, ok = pa.agreement(64.0, 65.4, 65.6)
    assert d == pytest.approx(1.4) and not ok
    assert pa.agreement(65.0, 65.5, 65.6)[1]                      # exactly 0.5 s away is still inside the rule


def test_clock_to_epoch_uses_the_drive_day():
    # drive 4 is on 25 Dec, drive 7 on 26 Dec
    assert pa.clock_to_epoch(4, "17:44:49") == pa.epoch(pa.VIDEO_TIMES[4][0])
    assert pa.clock_to_epoch(7, "18:24:10") == pa.epoch(pa.VIDEO_TIMES[7][0])


def test_whole_chain_on_made_up_numbers():
    # Whole chain on made-up numbers: A says sensor = video + 1.0, listed start 100 s after the first row.
    first_row = pa.epoch(pa.VIDEO_TIMES[1][0]) - 100.0
    a = pa.shift_from_first_row(pa.epoch(pa.VIDEO_TIMES[1][0]), first_row, 1.0)
    assert a == pytest.approx(101.0)
    clock_time = pa.epoch(pa.VIDEO_TIMES[1][0]) + 1.0 + 2.0          # video start 1 s after listed start; tile at 2.0 s
    h = pa.datetime.fromtimestamp(clock_time, pa.BRT)
    lo, hi = pa.method_b(1, h.strftime("%H:%M:%S"), 2.0, first_row)
    assert lo - 1e-6 <= 101.0 <= hi + 1e-6


def test_judge_mode_reads_files(tmp_path, capsys):
    t0 = pa.epoch(pa.VIDEO_TIMES[3][0])
    pd.DataFrame([dict(drive=3, listed_start_minus_first_row_s=t0 - FIRST_ROW_3, first_row_to_video_s=65.26)]).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame([dict(drive=3, clock="18:37:15", video_time_s=0.40)]).to_csv(tmp_path / "b.csv", index=False)
    pa.judge_mode(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"))
    out = capsys.readouterr().out
    assert "ACCEPTED" in out and "every listed drive accepted" in out
