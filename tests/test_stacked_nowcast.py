# Checks for the stacked NOWCAST baseline (experiment_baseline.py with SPARTA_BASELINE_VIEW=stacked). Synthetic
# arrays only. Plain asserts; run from anywhere with the SPaRTA_env interpreter:
#   /Users/brunodeprez/anaconda3/envs/SPaRTA_env/bin/python tests/test_stacked_nowcast.py
#
#   1. features   nowcast + stack_nowcast reads ALL K window steps flattened (K*90, step order kept, anchor last);
#                 nowcast without it still reads the anchor step only; forecast and the local view are unchanged;
#                 an absent step (-1) reads as zeros.
#   2. reporting  a `_nowcast_stacked[_<models>].txt` dump is parsed by collect_results / extra_metrics and is the
#                 `stacked` view; missing_predictions counts it as its own family.
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import xgboost  # noqa: F401  (import BEFORE torch: OpenMP clash segfaults otherwise)

import numpy as np

from scripts import collect_results as cr
from scripts import extra_metrics as em
from scripts import missing_predictions as mp
from scripts.experiment_baseline import _xgb_arrays

K, F = 3, 4


def _toy():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(10, F))
    idx = np.array([[0, 1, 2], [3, 4, 5], [-1, 6, 7], [-1, -1, 8]])      # row 3: only the anchor step is present
    return values, idx


def test_stacked_nowcast_features():
    values, idx = _toy()
    st = _xgb_arrays(values, idx, K, "nowcast", stack_nowcast=True)
    assert st.shape == (4, K * F)
    for r in range(4):
        for s in range(K):
            want = np.zeros(F) if idx[r, s] < 0 else values[idx[r, s]]
            assert np.array_equal(st[r, s * F:(s + 1) * F], want)            # step order kept, absent step = zeros
    assert np.array_equal(st[:, -F:], _xgb_arrays(values, idx, K, "nowcast"))      # the anchor block IS the snapshot view
    # the forecast window baseline already is the stacked view, so the flag changes nothing there
    assert np.array_equal(_xgb_arrays(values, idx, K, "forecast"), st)
    assert np.array_equal(_xgb_arrays(values, idx, K, "forecast", stack_nowcast=True), st)
    # nowcast default and the local view still read the anchor step only
    assert _xgb_arrays(values, idx, K, "nowcast").shape == (4, F)
    assert _xgb_arrays(values, idx, K, "forecast", local=True).shape == (4, F)


def test_stacked_nowcast_reporting():
    name = "AMLSim_d1_echo3_K7_nowcast_stacked_XGBoost-IsolationForest.txt"
    m = cr.DYNAMIC_RE.match(name)
    assert m and m["kind"] == "stacked" and m["task"] == "nowcast" and m["models"] == "XGBoost-IsolationForest"
    assert cr.DYNAMIC_RE.match("AMLSim_d1_echo3_K7_nowcast_stacked.txt")
    assert cr.view_of("stacked", "nowcast") == "stacked"
    assert cr.view_of("baselines", "nowcast") == "snapshot" and cr.view_of("baselines", "forecast") == "stacked"
    assert em.describe(name.replace(".txt", ".parquet")) == ("AMLSim", "d1_echo3", 7, "nowcast", "stacked", 2)
    assert em.describe("AMLSim_d1_echo3_o1_K7_nowcast_stacked_XGBoost.parquet") == ("AMLSim", "d1_echo3_o1", 7, "nowcast", "stacked", 1)
    fams = [label for label, pat in mp.FAMILIES if __import__("re").search(pat, name)]
    assert fams == ["stacked nowcast baselines"], fams       # not swallowed by the window-baseline family


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} checks passed")
