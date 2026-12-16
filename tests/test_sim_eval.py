"""Phase 4: irat/sim_eval.py and script 22: chosen settings, sweeps, intervals, exit rule, break-even, test-seed lock."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_eval as E
from irat import sim_run as R

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sim22", ROOT / "scripts" / "22_sim_test.py")
s22 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s22)


def test_parse_param():
    assert E.parse_param("map", "0.5") == 0.5
    assert E.parse_param("B2", "(4.0, 5)") == (4.0, 5)


def test_chosen_settings_uses_fewest_false_alarms_when_not_matched():
    grid = pd.DataFrame({"method": ["B1", "B1", "B1", "B2", "B2"], "param": ["1.0", "4.0", "8.0", "(1.0, 5)", "(4.0, 5)"],
                         "fa_cell_days": [500, 100, 100, 900, 300]})
    out = E.chosen_settings({"map": "0.5", "B1": None, "B2": "(1.0, 5)"}, grid)
    assert out["map"] == (0.5, True)
    assert out["B1"] == (8.0, False)                # tie at 100: the stricter threshold
    assert out["B2"] == ((1.0, 5), True)
    with pytest.raises(ValueError):
        E.chosen_settings({"map": None}, grid)


def test_label_methods_renames_only_the_map_at_zero():
    t = pd.DataFrame({"method": ["map", "map", "B1", "B2"], "param": ["0.5", "0.0", "0.0", "(1.0, 5)"]})
    assert list(E.label_methods(t)["method"]) == ["map", "flag_all", "B1", "B2"]


def test_variants_change_one_thing_and_sources_share_the_simulation():
    v = E.variants()
    names = [n for n, _, _ in v]
    assert names[0] == "central" and len(names) == len(set(names))
    by_name = {n: o for n, o, _ in v}
    for name, over, source in v:
        R.default_cfg(**over)                       # every key is a known setting
        if source is None:
            assert len(over) <= 1
        else:
            assert names.index(source) < names.index(name)
            map_only = {"prior", "map_fa"}
            assert {k: x for k, x in over.items() if k not in map_only} == by_name[source]
    for r in C.SIM_FA_BREAKEVEN_GRID:
        assert r == C.SIM_FA_PER_KM or f"fa{r:g}" in names


def test_mean_ci_and_paired():
    m, lo, hi = E.mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and hi - m == pytest.approx(4.302653 / math.sqrt(3), rel=1e-5) and m - lo == pytest.approx(hi - m)
    assert math.isnan(E.mean_ci([1.0])[1]) and math.isnan(E.mean_ci([np.nan])[0])
    t = pd.DataFrame({"method": ["map"] * 3 + ["B1"] * 3, "seed": [1, 2, 3, 3, 2, 1], "x": [1, 2, 3, 13, 12, 11]})
    assert E.paired(t, "map", "B1", "x") == pytest.approx((-10.0, -10.0, -10.0))     # matched by seed, not by row
    with pytest.raises(ValueError):
        E.paired(t[t["seed"] != 1].iloc[:-1], "map", "B1", "x")


def test_verdict():
    better, worse, same = (-1, -2, -0.5), (1, 0.5, 2), (0, -1, 1)
    assert E.verdict(dict(a=better, b=same)) == "WIN"
    assert E.verdict(dict(a=worse, b=same)) == "LOSE"
    assert E.verdict(dict(a=better, b=worse)) == "MIXED"
    assert E.verdict(dict(a=same)) == "TIE"
    assert E.verdict(dict(a=(1, math.nan, math.nan))) == "UNDECIDED"


def test_breakeven():
    kind, r = E.breakeven([1, 4, 16], [-10, 10, 20])
    assert kind == "at" and r == pytest.approx(2.0)                       # half way in log(rate)
    assert E.breakeven([1, 4], [-5, -1]) == ("still_better", 4.0)
    assert E.breakeven([1, 4], [0, -1]) == ("never_better", 1.0)
    assert E.breakeven([1, 4], [math.nan, 1])[0] == "unknown"
    with pytest.raises(ValueError):
        E.breakeven([4, 1], [1, 2])


def test_breakeven_table_needs_the_whole_grid():
    one = pd.DataFrame([dict(baseline=b, metric=m, diff=-1.0) for b in E.BASELINES for m in C.EVAL_METRICS])
    assert E.breakeven_table({"central": one}).empty
    full = {("central" if r == C.SIM_FA_PER_KM else f"fa{r:g}"): one for r in C.SIM_FA_BREAKEVEN_GRID}
    out = E.breakeven_table(full)
    assert len(out) == len(E.BASELINES) * len(C.EVAL_METRICS) and set(out["kind"]) == {"still_better"}


def test_precision_no_division_by_zero():
    assert E.precision(10, 100) == pytest.approx(0.9)
    assert math.isnan(E.precision(0, 0))


def test_lock_refuses_new_settings(tmp_path):
    p = tmp_path / "lock.json"
    s22.same_or_stop(p, dict(B2=(1.0, 5)), "settings")
    s22.same_or_stop(p, dict(B2=(1.0, 5)), "settings")                     # tuple and list read back the same
    with pytest.raises(SystemExit):
        s22.same_or_stop(p, dict(B2=(2.0, 5)), "settings")


def test_quick_tuning_run_cannot_score_test_seeds(tmp_path, monkeypatch):
    (tmp_path / "summary_21.json").write_text(json.dumps(dict(problems=[], quick=True, settings={}, chosen={})))
    (tmp_path / "tuning_grid.csv").write_text("method,param,seed,fa_cell_days\n")
    monkeypatch.setattr(s22, "TUNE_DIR", tmp_path)
    with pytest.raises(SystemExit):
        s22.load_tuning(trial=False)


def test_tuning_and_test_seeds_never_overlap():
    assert not set(C.SIM_SEEDS_TUNE) & set(C.SIM_SEEDS_TEST)
