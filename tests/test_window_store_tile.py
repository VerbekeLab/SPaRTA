# Checks for the anchor-tile window layer (window store v2 + sequence_data). Plain asserts with a
# pytest-style `tmp_path` argument: runs under pytest, or directly from anywhere with the
# SPaRTA_env interpreter (pytest is not installed there):
#   /Users/brunodeprez/anaconda3/envs/SPaRTA_env/bin/python tests/test_window_store_tile.py
#
# Everything lives in a throw-away directory on SYNTHETIC tables — no file under data/ or results/.
#
# What is verified (ANCHOR_LABELS_CONTRACT.md §3.3 / §3.4)
#   1. snapshot   _load_snapshot returns the feature columns + is_laundering + active; a feature node
#                 absent from the labels table is INACTIVE (not a silent negative); labels that are
#                 not a subset of the feature nodes raise.
#   2. rows       the samples of an anchor are its tile-active rows only, in feature-file order, with
#                 the tile label; history lookups still use every feature row of earlier snapshots.
#   3. cold start all-absent windows are kept; has_history flags them.
#   4. identity   nowcast and forecast give identical (anchor, node, y) for every common anchor, and
#                 the rows of an anchor do not depend on K.
#   5. versions   a store of another format / label_def is refused; build_store refuses features
#                 without the label marker; build_sequence_windows has ONE path (store).
#   6. split      temporal_split bands are identical across K / task; the positive guards fire.
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import xgboost  # noqa: F401  (import BEFORE torch: OpenMP clash segfaults otherwise)

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import window_store
from src.data.feature_schema import feature_columns
from src.data.sequence_data import (_load_snapshot, build_sequence_dataset,
                                    build_sequence_windows, has_history, temporal_split)
from src.utils.feature_io import save_table
from src.utils.setup import LABEL_DEF, LABEL_MARKER, write_label_marker

TYPE, SUFFIX = "TST", ""
COLS = feature_columns(2)                    # the default order: 90 columns

# One entry per snapshot: (feature-file row order, {tile-active node: laundering flag}).
# Feature rows beyond the active ones are HISTORY ONLY (they sit in the echo/width window but had
# no transaction in the tile). Snapshot 3 lists its nodes unsorted on purpose: row order must be
# the file's, restricted to the active rows.
SNAPSHOTS = [
    (["a", "b", "c"],           {"a": 1, "b": 0}),
    (["a", "b", "c", "d"],      {"b": 0, "d": 1}),
    (["a", "c", "d", "e"],      {"c": 0, "e": 1}),
    (["f", "e", "c", "b", "d"], {"f": 1, "e": 0, "c": 0}),
]
T = len(SNAPSHOTS)


def _marker_free_order():
    """The tests assume the default neighbourhood order; an exported SPARTA_ORDER must not leak in."""
    os.environ.pop("SPARTA_ORDER", None)


def _write_tag(features_dir, marker=True):
    """Write the synthetic tag directory; the first feature column of (snapshot i, node n) is
    100*i + ord(n) so a gathered row can be traced back to its cell."""
    _marker_free_order()
    Path(features_dir).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1997)
    for i, (nodes, active) in enumerate(SNAPSHOTS):
        feat = pd.DataFrame(rng.normal(size=(len(nodes), len(COLS))), columns=COLS)
        feat[COLS[0]] = [100.0 * i + ord(n) for n in nodes]
        feat.insert(0, "node", nodes)
        save_table(feat, os.path.join(features_dir, f"{TYPE}_dynamic_{i}_features{SUFFIX}"))
        lab = pd.DataFrame({"Account": list(active), "is_laundering": list(active.values())})
        save_table(lab, os.path.join(features_dir, f"{TYPE}_dynamic_{i}_labels{SUFFIX}"))
    if marker:
        write_label_marker(features_dir, 1, "days")


def _store(tmp_path, K=2, task="nowcast"):
    """Build the synthetic store on disk, reopen it and derive one (K, task) cell."""
    feats, sdir = str(tmp_path / "features"), str(tmp_path / "store")
    _write_tag(feats)
    window_store.build_store(sdir, TYPE, SUFFIX, feats, T, verbose=False)
    st = window_store.load_window_store(sdir, TYPE, SUFFIX, mmap=False)
    return st, window_store.windows_from_store(st, K, task), feats, sdir


def _rows(res):
    """[(anchor, node, y)] of a windows tuple, in emitted order."""
    values, idx, y, anchors, nodes = res
    return [(int(a), str(n), float(v)) for a, n, v in zip(anchors, nodes, y)]


def _expected_rows(first_anchor):
    """The tile rows a (K, task) cell must emit: active nodes only, file order, tile label."""
    return [(a, n, float(SNAPSHOTS[a][1][n]))
            for a in range(first_anchor, T) for n in SNAPSHOTS[a][0] if n in SNAPSHOTS[a][1]]


def _row_of(st, snapshot, node):
    """Row of `values` holding (snapshot, node)'s feature row, found by its tracer column."""
    tracer = 100.0 * snapshot + ord(node)
    lo, hi = st.offsets[snapshot], st.offsets[snapshot + 1]
    hit = np.flatnonzero(np.asarray(st.values[lo:hi, 0]) == tracer)
    assert len(hit) == 1, (snapshot, node)
    return int(lo + hit[0])


# ------------------------------------------------------------------------------------- 1. snapshot
def test_load_snapshot_flags_active_and_does_not_fill_negatives(tmp_path):
    feats = str(tmp_path / "features")
    _write_tag(feats)
    snap = _load_snapshot(0, TYPE, SUFFIX, feats)         # a, b active; c is history only
    assert list(snap.index) == ["a", "b", "c"]
    assert snap["active"].dtype == bool and snap["is_laundering"].dtype == float
    assert snap["active"].tolist() == [True, True, False]
    assert snap["is_laundering"].tolist() == [1.0, 0.0, 0.0]
    assert all(c in snap.columns for c in COLS)
    # b (active, negative) and c (inactive) both read 0.0 — `active` is what tells them apart
    assert snap.loc["b", "active"] and not snap.loc["c", "active"]


def test_load_snapshot_rejects_labels_outside_the_feature_nodes(tmp_path):
    feats = str(tmp_path / "features")
    _write_tag(feats)
    bad = pd.DataFrame({"Account": ["a", "zzz"], "is_laundering": [1, 0]})   # zzz has no feature row
    save_table(bad, os.path.join(feats, f"{TYPE}_dynamic_0_labels{SUFFIX}"))
    try:
        _load_snapshot(0, TYPE, SUFFIX, feats)
    except ValueError as e:
        assert "no row" in str(e) and "relabel_snapshots" in str(e)
    else:
        raise AssertionError("labels that are not a subset of the feature nodes must raise")

    nonbinary = pd.DataFrame({"Account": ["a", "b"], "is_laundering": [1.0, np.nan]})
    save_table(nonbinary, os.path.join(feats, f"{TYPE}_dynamic_0_labels{SUFFIX}"))
    try:
        _load_snapshot(0, TYPE, SUFFIX, feats)
    except ValueError as e:
        assert "0/1" in str(e)
    else:
        raise AssertionError("a NaN label must raise, not be filled")


# ---------------------------------------------------------------------------------------- 2. rows
def test_anchor_rows_are_tile_active_only_and_history_uses_all_rows(tmp_path):
    st, res, _, _ = _store(tmp_path, K=2, task="nowcast")
    values, idx, y, anchors, nodes = res
    assert _rows(res) == _expected_rows(first_anchor=1)   # active only, file order, tile labels
    assert int(st.active.sum()) == sum(len(a) for _, a in SNAPSHOTS)
    assert values.shape == (sum(len(n) for n, _ in SNAPSHOTS), len(COLS))   # EVERY feature row stored

    for r, (a, n) in enumerate(zip(anchors, nodes)):
        a = int(a)
        for step in range(2):
            snap = a - 1 + step                           # nowcast window = [a-1, a]
            present = n in SNAPSHOTS[snap][0]             # history counts ALL feature rows
            assert (idx[r, step] >= 0) == present, (a, n, step)
            if present:
                assert idx[r, step] == _row_of(st, snap, n)
    # c is history-only at snapshot 1 (not a sample there) yet feeds c's window at anchor 2
    r = [i for i, (a, n) in enumerate(zip(anchors, nodes)) if (int(a), n) == (2, "c")][0]
    assert idx[r, 0] == _row_of(st, 1, "c") and ("c" not in SNAPSHOTS[1][1])


# --------------------------------------------------------------------------------- 3. cold start
def test_cold_start_rows_are_kept_and_flagged(tmp_path):
    st, res, _, _ = _store(tmp_path, K=2, task="forecast")
    values, idx, y, anchors, nodes = res
    assert _rows(res) == _expected_rows(first_anchor=2)
    hh = has_history(idx)
    assert hh.dtype == bool and hh.shape == (len(idx),)
    cold = {(int(a), n) for a, n, h in zip(anchors, nodes, hh) if not h}
    # e first appears at snapshot 2 and f at 3: nothing earlier in their windows. Both stay.
    assert cold == {(2, "e"), (3, "f")}
    assert (idx[hh] >= 0).any(axis=1).all() and (idx[~hh] == -1).all()
    # nowcast always has the anchor's own row
    _, nres, _, _ = _store(tmp_path / "again", K=2, task="nowcast")
    assert has_history(nres[1]).all()


# -------------------------------------------------------------------------------------- 4. identity
def test_nowcast_forecast_and_K_give_the_same_rows(tmp_path):
    st, _, _, _ = _store(tmp_path, K=1, task="nowcast")
    cells = {(K, task): window_store.windows_from_store(st, K, task)
             for K in (1, 2, 3) for task in ("nowcast", "forecast")}
    by_cell = {k: _rows(v) for k, v in cells.items()}
    for (K, task), rows in by_cell.items():
        first = K - 1 if task == "nowcast" else K
        assert rows == _expected_rows(first), (K, task)   # forecast just starts one anchor later
    # nowcast vs forecast: identical (anchor, node, y) wherever both have the anchor
    for K in (1, 2, 3):
        now, fore = by_cell[(K, "nowcast")], by_cell[(K, "forecast")]
        assert [r for r in now if r[0] >= K] == fore
    # across K: the rows of an anchor are the same whatever the window length
    for a in range(3, T):
        assert {tuple(r for r in by_cell[(K, "nowcast")] if r[0] == a) for K in (1, 2, 3)} == \
               {tuple(r for r in by_cell[(1, "nowcast")] if r[0] == a)}
    # the history differs per cell, only the row set does not
    assert cells[(3, "nowcast")][1].shape[1] == 3 and cells[(1, "nowcast")][1].shape[1] == 1


def test_window_too_long_for_the_store_raises(tmp_path):
    st, _, _, _ = _store(tmp_path)
    for K, task in ((T + 1, "nowcast"), (T, "forecast")):   # forecast needs T >= K + 1
        try:
            window_store.windows_from_store(st, K, task)
        except ValueError as e:
            assert "Lower K" in str(e)
        else:
            raise AssertionError((K, task))
    try:
        window_store.windows_from_store(st, 2, "backcast")
    except ValueError as e:
        assert "nowcast" in str(e)
    else:
        raise AssertionError("unknown task must raise")


# -------------------------------------------------------------------------------------- 5. versions
def test_store_format_and_label_def_are_checked(tmp_path):
    st, _, feats, sdir = _store(tmp_path)
    meta_path = window_store.store_paths(sdir, TYPE, SUFFIX)["meta"]
    assert st.meta["format_version"] == window_store.FORMAT_VERSION == 2
    assert st.meta["label_def"] == LABEL_DEF
    assert st.meta["n_active"] == int(st.active.sum())

    meta = json.load(open(meta_path))
    for key, value, needle in (("format_version", 1, "format version"),
                               ("label_def", "whole-window-v0", "label definition"),
                               ("label_def", None, "label definition")):
        bad = dict(meta, **{key: value})
        json.dump(bad, open(meta_path, "w"))
        try:
            window_store.load_window_store(sdir, TYPE, SUFFIX)
        except ValueError as e:
            assert needle in str(e) and "build_window_store.py" in str(e)
        else:
            raise AssertionError(f"{key}={value!r} must be refused")
    json.dump(meta, open(meta_path, "w"))
    window_store.load_window_store(sdir, TYPE, SUFFIX)    # restored: loads again

    # a v1 store has no _active part, so it does not even look complete
    os.remove(window_store.store_paths(sdir, TYPE, SUFFIX)["active"])
    assert not window_store.store_exists(sdir, TYPE, SUFFIX)


def test_build_store_requires_the_label_marker(tmp_path):
    feats, sdir = str(tmp_path / "features"), str(tmp_path / "store")
    _write_tag(feats, marker=False)
    try:
        window_store.build_store(sdir, TYPE, SUFFIX, feats, T, verbose=False)
    except ValueError as e:
        assert LABEL_MARKER in str(e) and "relabel_snapshots" in str(e)
    else:
        raise AssertionError("features without the label marker must be refused")
    assert not os.path.exists(sdir) or not window_store.store_exists(sdir, TYPE, SUFFIX)

    json.dump({"label_def": "whole-window-v0"}, open(os.path.join(feats, LABEL_MARKER), "w"))
    try:
        window_store.build_store(sdir, TYPE, SUFFIX, feats, T, verbose=False)
    except ValueError as e:
        assert "whole-window-v0" in str(e)
    else:
        raise AssertionError("a marker for another label definition must be refused")


def test_build_sequence_windows_has_one_path(tmp_path):
    feats, sdir = str(tmp_path / "features"), str(tmp_path / "store")
    cache = str(tmp_path / "ts_cache")
    _write_tag(feats)
    # T=4 daily snapshots: end dates Jan 2..Jan 5 for transactions spanning Jan 1..Jan 5
    tx = pd.DataFrame({"timestamp": pd.to_datetime(["2020-01-01", "2020-01-05"])})
    kw = dict(features_dir=feats, cache_dir=cache, use_cache=True, transactions=tx,
              time_step=1, time_width=1, time_type="days")

    # no store yet and none required: it is built (and written), then the windows derived from it
    res = build_sequence_windows("x", TYPE, False, 2, "nowcast", store_dir=sdir, **kw)
    assert window_store.store_exists(sdir, TYPE, SUFFIX)
    assert _rows(res) == _expected_rows(first_anchor=1)
    assert not os.path.exists(cache), "the legacy .npz cache must not be written any more"

    # store present: same windows, and no transaction file is needed any more
    again = build_sequence_windows("x", TYPE, False, 2, "nowcast", store_dir=sdir,
                                   features_dir=feats, mmap_values=True)
    assert _rows(again) == _rows(res) and np.array_equal(again[1], res[1])
    assert isinstance(again[0], np.memmap)

    # the dense wrapper (notebooks) still works on top of it
    X, mask, y, anchors, nodes = build_sequence_dataset("x", TYPE, False, 2, "nowcast",
                                                        store_dir=sdir, features_dir=feats)
    assert X.shape == (len(y), 2, len(COLS)) and mask.shape == (len(y), 2)
    assert np.array_equal(mask, res[1] >= 0) and (X[~mask] == 0).all()

    # no store directory at all: assembled in memory, same rows
    mem = build_sequence_windows("x", TYPE, False, 2, "forecast", store_dir=None, **kw)
    assert _rows(mem) == _expected_rows(first_anchor=2)

    # a GPU job must fail fast instead of assembling
    try:
        build_sequence_windows("x", TYPE, False, 2, "nowcast", features_dir=feats,
                               store_dir=str(tmp_path / "nope"), require_prebuilt=True)
    except SystemExit as e:
        assert "build_windows.slurm" in str(e)
    else:
        raise AssertionError("require_prebuilt without a store must exit")

    # a stale store (other label_def) is refused by the loader, not silently used
    meta_path = window_store.store_paths(sdir, TYPE, SUFFIX)["meta"]
    meta = json.load(open(meta_path))
    json.dump(dict(meta, label_def="whole-window-v0"), open(meta_path, "w"))
    try:
        build_sequence_windows("x", TYPE, False, 2, "nowcast", store_dir=sdir, features_dir=feats)
    except ValueError as e:
        assert "label definition" in str(e)
    else:
        raise AssertionError("a store with another label_def must be refused")


# ----------------------------------------------------------------------------------------- 6. split
def test_temporal_split_bands_and_guards(tmp_path):
    st, _, _, _ = _store(tmp_path)
    bands = {}
    for K, task in ((1, "nowcast"), (1, "forecast"), (2, "nowcast")):
        _, idx, y, anchors, nodes = window_store.windows_from_store(st, K, task)
        tr, va, te = temporal_split(anchors, y, n_test_anchors=1, n_val_anchors=1)
        assert set(anchors[te]) == {3} and set(anchors[va]) == {2}
        assert set(anchors[tr]) <= {0, 1}
        assert len(set(tr) | set(va) | set(te)) == len(y)
        bands[(K, task)] = [(str(n), float(v)) for n, v in zip(nodes[te], y[te])]
    assert len({tuple(b) for b in bands.values()}) == 1          # same test rows in every cell
    assert bands[(1, "nowcast")] == [("f", 1.0), ("e", 0.0), ("c", 0.0)]

    # K=2 forecast has only anchors 2..3: too few for 1 test + 1 val + 1 train
    _, _, y, anchors, _ = window_store.windows_from_store(st, 2, "forecast")
    try:
        temporal_split(anchors, y, n_test_anchors=1, n_val_anchors=1)
    except ValueError as e:
        assert "unique valid anchors" in str(e)
    else:
        raise AssertionError("too few anchors must raise")

    # the positive guards run on the rows as they are
    anchors = np.array([0, 0, 1, 1, 2, 2])
    for y, band in ((np.array([1, 0, 1, 0, 0, 0]), "test"), (np.array([1, 0, 0, 0, 1, 0]), "validation")):
        try:
            temporal_split(anchors, y.astype(np.float32), n_test_anchors=1, n_val_anchors=1)
        except ValueError as e:
            assert f"{band} band" in str(e)
        else:
            raise AssertionError(f"{band} band without positives must raise")


if __name__ == "__main__":
    # pytest is not installed in SPaRTA_env: give each test its own temp dir, as `tmp_path` would.
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as tmp:
            fn(Path(tmp))
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
