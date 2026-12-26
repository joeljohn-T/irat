import importlib.util
import io
import json
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import tracking as tk


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def s29():
    return load("s29_gaps", "29_chicago_test.py")


@pytest.fixture(scope="module")
def scored(s29):
    rng = np.random.default_rng(5)
    rows = pd.DataFrame(dict(target_month=np.repeat(["2022-01", "2022-02", "2022-03", "2022-04"], 60), in_report_universe=1))
    rows["y_count"] = rng.poisson(np.repeat([0.3, 0.8, 1.5, 3.0], 60))
    rows["y_any"] = (rows["y_count"] > 0).astype(int)
    good, bad = rows["y_count"] + rng.random(240) * 0.1, rng.random(240) + 0.01
    preds = {m: (bad, bad) for m in s29.MODELS}
    preds["G"] = (good, good)
    preds["B3"] = preds["B2"] = (good.copy(), good.copy())
    return s29.score(rows, preds, {})


def test_script_29_difference_is_model_minus_rival(scored):
    metrics, diffs = scored[0].set_index("model"), scored[3]
    for r in diffs.itertuples():
        assert r.difference == pytest.approx(metrics.loc[r.model, r.metric] - metrics.loc[r.versus, r.metric])
        assert r.low <= r.difference <= r.high
    g = diffs[(diffs["model"] == "G") & (diffs["versus"] == "B0")]
    assert (g["difference"] > 0).all() and (g["low"] > 0).all()


def test_script_29_intervals_are_paired_by_month(scored):
    diffs = scored[3]
    same = diffs[(diffs["model"] == "G") & (diffs["versus"] == "B3")]
    assert len(same) == 2 and (same[["difference", "low", "high"]] == 0).all().all()


def test_script_30_verdict_needs_both_measures():
    s30 = load("s30_gaps", "30_bengaluru_transfer.py")

    def table(spearman, top, ap=1.0):
        return pd.DataFrame([dict(model="Chicago", versus="B0", metric=m, difference=v, low=v, high=v) for m, v in (("spearman", spearman), ("top_share", top), ("ap", ap))])

    assert s30.transfers(table(0.1, 0.1)) and s30.transfers(table(0.1, 0.1, -1.0))
    assert not s30.transfers(table(0.1, -0.1)) and not s30.transfers(table(-0.1, 0.1)) and not s30.transfers(table(0.1, 0.0))


@pytest.mark.parametrize("limit", [5, 30])
def test_a_track_ends_right_after_max_lost_frames(limit):
    box = (100.0, 100.0, 200.0, 200.0)

    def tracks(gap):
        seen = {0, 1, 2, 3, 3 + gap, 4 + gap}
        frames = [(k, k / 30, [(box, 0.9)] if k in seen else []) for k in range(5 + gap)]
        return len(tk.bytetrack(frames, high=0.3, low=0.3, max_lost=limit))

    assert tracks(limit) == 1
    assert tracks(limit + 1) == 1
    assert tracks(limit + 2) == 2


def test_script_06_saved_scores_come_from_the_chosen_setting():
    for folder in ("phase2_06_run2", "phase2_06_run3", "phase2_06_imgsz960"):
        d = C.RESULTS / folder
        chosen = json.loads((d / "summary_06.json").read_text(encoding="utf-8"))["setting_chosen"]
        tried = pd.read_csv(d / "settings_06.csv").set_index("setting").loc[chosen]
        clips = pd.read_csv(d / "clips_06.csv")
        keys = ["sure", "caught_sure", "missed_sure", "false_tracks", "duplicate_tracks", "tracks", "tracks_on_unsure"]
        assert (clips.loc[clips["use"] == "tuning", keys].sum() == tried[keys]).all(), folder
        assert (clips["setting"] == chosen).all()


def test_script_06_final_run_uses_the_chosen_setting(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["06_tracking.py"])
    s06 = load("s06_gaps", "06_tracking.py")
    needed = [s06.DET_DIR / "detections_06e.csv", s06.DET_DIR / "frames_06e.csv", *s06.FRAME_TIMES_06D]
    if not all(p.exists() for p in needed):
        pytest.skip("the saved boxes are not on this computer")
    calls, real = [], s06.run_clip

    def spy(frames, potholes, width, low=s06.LOW, use_place=True, inside=False, place_rule="majority", confirm_within=1, match_new=0.7, new_buffer=0.0):
        calls.append((inside, place_rule, confirm_within, match_new, new_buffer))
        return real(frames, potholes, width, low, use_place, inside, place_rule, confirm_within, match_new, new_buffer)

    monkeypatch.setattr(s06, "run_clip", spy)
    monkeypatch.setattr(s06, "OUT", tmp_path)
    s06.main()
    chosen = json.loads((tmp_path / "summary_06.json").read_text(encoding="utf-8"))["setting_chosen"]
    final = calls[2 * len(s06.SETTINGS):]
    assert len(final) == 18
    assert set(final) == {next(tuple(x[1:]) for x in s06.SETTINGS if x[0] == chosen)}


def test_no_comments():
    text = Path(__file__).read_text(encoding="utf-8")
    assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
