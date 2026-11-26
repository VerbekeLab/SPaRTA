# Checks for the anchor-tile label definition (network_data_loader tile labels, the label marker,
# scripts/relabel_snapshots.py). Synthetic transactions only: nothing under data/ or results/ is
# read or written. Plain asserts: runs under pytest or directly, from anywhere, with the SPaRTA_env
# interpreter:
#   /Users/brunodeprez/anaconda3/envs/SPaRTA_env/bin/python tests/test_anchor_labels.py
#
# What is verified
#   1. labels      a hand-checked 7-snapshot frame (tile boundaries, the '> 0' rule, an empty tile) and a
#                  brute-force row-by-row reference over several grids / widths / echo settings.
#   2. population  the row set and labels of a snapshot are identical across width and echo settings
#                  (they only depend on the step), while the feature graph differs and contains them.
#   3. guard       a feature window shorter than the step is refused (width and echo, days and hours).
#   4. features    window_graph is byte-for-byte the feature-graph half of the pre-tile _window_network,
#                  and _window_network still returns exactly that graph.
#   5. marker      write/check_label_marker, incl. the message that points at relabel_snapshots.py.
#   6. relabel     old whole-window labels -> tile labels, features untouched, marker last, idempotent,
#                  and the refusals (missing feature table, tile account without a feature row).
#   7. extraction  process_graph returns rows sorted by node.
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import xgboost  # noqa: F401  (import BEFORE torch: OpenMP clash segfaults otherwise)

import json
import tempfile

import networkx as nx
import numpy as np
import pandas as pd

from src.data.network_data_loader import (_window_network, check_window_contains_tile, construct_network_time_iter,
                                          define_ML_labels, tile_labels, window_graph)
from src.data.utils.dates import define_dates, get_time_delta, tile_bounds
from src.utils.feature_io import find_table, load_table, save_table
from src.utils.setup import (LABEL_DEF, LABEL_MARKER, check_label_marker, write_label_marker)

T0 = pd.Timestamp("2024-01-01")


def make_transactions():
    """14 transactions over 7 days. With a 1-day step the snapshot ends are T0+24h .. T0+168h, so
    tile i = [24 i, 24 (i+1)) hours:
        tile 0  A->B                      R = {A, B}                 all 0
        tile 1  B->C (laundering), C->D   R = {B, C, D}              B, C = 1
        tile 2  A->D, E->F (laundering)   R = {A, D, E, F}           E, F = 1
        tile 3  A->B, G->A                R = {A, B, G}              all 0   (D->E at 96h is NOT here)
        tile 4  D->E (at exactly 96h), B->C, H->I x2 (one laundering)
                                          R = {B, C, D, E, H, I}     H, I = 1  (B is 0: its laundering was in tile 1)
        tile 5  nothing                   R = {}
        tile 6  F->G                      R = {F, G}                 all 0   (A->C at 168h is the max ts: no tile)
    """
    rows = [
        (0, "A", "B", 0), (30, "B", "C", 1), (42, "C", "D", 0), (53, "A", "D", 0),
        (68, "E", "F", 1), (82, "A", "B", 0), (94, "G", "A", 0), (96, "D", "E", 0),
        (100, "B", "C", 0), (110, "H", "I", 1), (111, "H", "I", 0), (150, "F", "G", 0),
        (168, "A", "C", 0),
    ]
    return pd.DataFrame({
        "from_account": [r[1] for r in rows],
        "to_account": [r[2] for r in rows],
        "timestamp": [T0 + pd.Timedelta(hours=r[0]) for r in rows],
        "amount": [10.0 + k for k in range(len(rows))],
        "is_laundering": [bool(r[3]) for r in rows],
    })


EXPECTED_TILES = {
    0: {"A": 0, "B": 0},
    1: {"B": 1, "C": 1, "D": 0},
    2: {"A": 0, "D": 0, "E": 1, "F": 1},
    3: {"A": 0, "B": 0, "G": 0},
    4: {"B": 0, "C": 0, "D": 0, "E": 0, "H": 1, "I": 1},
    5: {},
    6: {"F": 0, "G": 0},
}

# (time_step, time_width, time_type, echo, days_echo): the feature window of each contains the tile
COMBOS = [
    (1, 1, "days", False, 3), (1, 3, "days", False, 3), (1, 1, "days", True, 1),
    (1, 1, "days", True, 3), (1, 1, "days", True, 7),
]


def brute_labels(tx, end, step):
    """Row-by-row reference: accounts active in [end - step, end), positive iff in a laundering tx."""
    start = end - step
    seen, pos = set(), set()
    for r in tx.itertuples():
        if start <= r.timestamp < end:
            seen |= {r.from_account, r.to_account}
            if r.is_laundering:
                pos |= {r.from_account, r.to_account}
    return {a: int(a in pos) for a in seen}


def grid(tx, time_step, time_width, time_type):
    return define_dates(tx["timestamp"], time_step=time_step, time_width=time_width, time_type=time_type)


# ------------------------------------------------------------------------------------------ 1. labels
def test_hand_checked_tiles():
    tx = make_transactions()
    _, ends = grid(tx, 1, 1, "days")
    assert len(ends) == 7
    for i, end in enumerate(ends):
        labels = tile_labels(tx, end, 1, "days")
        assert labels.index.name == "Account" and list(labels.columns) == ["is_laundering"]
        assert labels["is_laundering"].to_dict() == EXPECTED_TILES[i], i
        assert set(labels["is_laundering"]) <= {0, 1}


def test_tile_is_half_open():
    tx = make_transactions()
    lo, hi = tile_bounds(T0 + pd.Timedelta(hours=96), 1, "days")
    assert (lo, hi) == (T0 + pd.Timedelta(hours=72), T0 + pd.Timedelta(hours=96))
    tile3 = tile_labels(tx, T0 + pd.Timedelta(hours=96), 1, "days")
    assert "E" not in tile3.index                        # D->E at exactly `end` belongs to the NEXT tile
    tile4 = tile_labels(tx, T0 + pd.Timedelta(hours=120), 1, "days")
    assert {"D", "E"} <= set(tile4.index)                # ... and a tx at exactly `start` belongs to this one


def test_any_laundering_edge_marks_the_node():
    """The '> 0' rule: one laundering tx among many clean ones still makes both ends positive."""
    n = 25
    tx = pd.DataFrame({
        "from_account": ["X"] * n + ["Y"], "to_account": [f"n{k}" for k in range(n)] + ["X"],
        "timestamp": [T0 + pd.Timedelta(hours=1)] * (n + 1), "amount": 1.0,
        "is_laundering": [True] + [False] * n,
    })
    labels = define_ML_labels(tx)["is_laundering"].to_dict()
    assert labels["X"] == 1 and labels["n0"] == 1        # X has 1 laundering of 26 edges (< 10%)
    assert labels["n1"] == 0 and labels["Y"] == 0


def test_tile_labels_match_bruteforce():
    tx = make_transactions()
    for step, width, time_type, echo, days_echo in COMBOS + [(12, 12, "hours", False, 3), (12, 36, "hours", True, 2)]:
        _, ends = grid(tx, step, width, time_type)
        delta = get_time_delta(step, time_type)
        for end in ends:
            got = tile_labels(tx, end, step, time_type)["is_laundering"].to_dict()
            assert got == brute_labels(tx, end, delta), (step, time_type, end)


# --------------------------------------------------------------------------------------- 2. population
def test_tile_rows_and_labels_identical_across_width_and_echo():
    tx = make_transactions()
    per_combo = {}
    for step, width, time_type, echo, days_echo in COMBOS:
        starts, ends = grid(tx, step, width, time_type)
        per_combo[(width, echo, days_echo)] = [
            _window_network(tx, s, e, step, time_type, echo=echo, days_echo=days_echo)
            for s, e in zip(starts, ends)
        ]
    ref = per_combo[(1, False, 3)]
    for key, snaps in per_combo.items():
        assert len(snaps) == len(ref) == 7
        for i, (G, labels) in enumerate(snaps):
            assert labels.equals(ref[i][1]), (key, i)                       # same rows, same labels
            assert labels["is_laundering"].to_dict() == EXPECTED_TILES[i]
            assert set(labels.index) <= set(G.nodes)                        # window contains the tile
    # the feature graphs DO differ (else this test proves nothing): a 3-day window sees accounts
    # that are idle in the tile, and echo/width change the node set too
    G_w1, labels_w1 = ref[2]
    G_w3, labels_w3 = per_combo[(3, False, 3)][2]
    assert set(G_w1.nodes) == set(labels_w1.index) and set(G_w3.nodes) > set(G_w1.nodes)
    assert {"B", "C"} <= set(G_w3.nodes) - set(labels_w3.index)            # B, C: window-active, tile-idle
    assert "B" not in labels_w3.index and labels_w3["is_laundering"].sum() == 2   # their old laundering is gone


def test_echo_decay_never_touches_labels():
    tx = make_transactions()
    starts, ends = grid(tx, 1, 1, "days")
    G, labels = _window_network(tx, starts[4], ends[4], 1, "days", echo=True, days_echo=3)
    assert all(0 < d["weight"] <= 1 for _, _, d in G.edges(data=True))      # decayed edge weights ...
    assert set(labels["is_laundering"]) <= {0, 1}                           # ... but integer 0/1 labels
    assert labels["is_laundering"].dtype.kind == "i"


# ------------------------------------------------------------------------------------------ 3. guard
def _raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("expected ValueError")


def test_window_must_contain_tile():
    end = T0 + pd.Timedelta(days=10)
    # width: time_width (1 day) < time_step (2 days)
    msg = _raises_value_error(check_window_contains_tile, end - pd.Timedelta(days=1), end, 2, "days")
    assert "time_width" in msg
    # echo: days_echo (1 day) < step (2 days); hours step 36h > 1 day
    assert "days_echo" in _raises_value_error(check_window_contains_tile, end, end, 2, "days", echo=True, days_echo=1)
    _raises_value_error(check_window_contains_tile, end, end, 36, "hours", echo=True, days_echo=1)
    # equality is fine, and so is a wider window
    check_window_contains_tile(end - pd.Timedelta(days=2), end, 2, "days")
    check_window_contains_tile(end - pd.Timedelta(days=5), end, 2, "days")
    check_window_contains_tile(end, end, 24, "hours", echo=True, days_echo=1)
    check_window_contains_tile(end - pd.Timedelta(hours=6), end, 6, "hours")
    # the same guard fires inside the snapshot generator, before anything is built
    tx = make_transactions()
    starts, ends = grid(tx, 1, 1, "days")
    gen = construct_network_time_iter(starts, ends, 2, "days", transactions=tx)
    _raises_value_error(next, gen)
    _raises_value_error(_window_network, tx, starts[0], ends[0], 2, "days", echo=True, days_echo=1)


# ---------------------------------------------------------------------------------------- 4. features
def _legacy_feature_graph(transactions, start_date, end_date, echo=False, days_echo=3):
    """The graph half of the pre-tile _window_network, copied verbatim (the labels half is gone)."""
    from src.data.network_data_loader import load_network
    if echo:
        start_date = end_date - pd.Timedelta(days=days_echo)
        filtered = transactions[(transactions['timestamp'] >= start_date) &
                                (transactions['timestamp'] < end_date)].copy()
        gamma = -np.log(0.01) / days_echo
        delta_days = ((end_date - filtered['timestamp']) // pd.Timedelta(seconds=1)) / (3600 * 24)
        filtered['decay'] = np.exp(-gamma * delta_days)
        agg = filtered.groupby(['from_account', 'to_account'], observed=True).agg({
            'decay': 'max', 'amount': ['sum', 'count']}).reset_index()
        agg.columns = ['from_account', 'to_account', 'decay', 'amount_trans', 'num_trans']
        return load_network(agg, echo=True)
    filtered = transactions[(transactions['timestamp'] >= start_date) &
                            (transactions['timestamp'] < end_date)]
    agg = filtered.groupby(['from_account', 'to_account'], observed=True).agg({
        'amount': ['sum', 'count']}).reset_index()
    agg.columns = ['from_account', 'to_account', 'amount_trans', 'num_trans']
    return load_network(agg)


def _edges(G):
    return {(u, v): d for u, v, d in G.edges(data=True)}


def test_feature_graph_is_unchanged():
    tx = make_transactions()
    for step, width, time_type, echo, days_echo in COMBOS:
        starts, ends = grid(tx, step, width, time_type)
        for s, e in zip(starts, ends):
            legacy = _legacy_feature_graph(tx, s, e, echo=echo, days_echo=days_echo)
            new = window_graph(tx, s, e, echo=echo, days_echo=days_echo)
            assert isinstance(new, nx.DiGraph)
            assert set(new.nodes) == set(legacy.nodes) and _edges(new) == _edges(legacy)
            G, _ = _window_network(tx, s, e, step, time_type, echo=echo, days_echo=days_echo)
            assert set(G.nodes) == set(legacy.nodes) and _edges(G) == _edges(legacy)


# ------------------------------------------------------------------------------------------ 5. marker
def test_label_marker_roundtrip_and_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "d1_echo3")
        msg = _raises_value_error(check_label_marker, d)                    # no directory, no marker
        assert "relabel_snapshots.py" in msg
        os.makedirs(d)
        assert "relabel_snapshots.py" in _raises_value_error(check_label_marker, d)
        write_label_marker(d, 1, "days")
        check_label_marker(d)
        with open(os.path.join(d, LABEL_MARKER)) as f:
            assert json.load(f) == {"label_def": LABEL_DEF, "time_step": 1, "time_type": "days"}
        assert not [f for f in os.listdir(d) if f.endswith(".tmp")]         # atomic write leaves no temp file
        with open(os.path.join(d, LABEL_MARKER), "w") as f:
            json.dump({"label_def": "whole-window-v0", "time_step": 1, "time_type": "days"}, f)
        assert "relabel_snapshots.py" in _raises_value_error(check_label_marker, d)
        write_label_marker(d, 1, "days")                                    # overwrite in place
        check_label_marker(d)


# ----------------------------------------------------------------------------------------- 6. relabel
def _build_old_feature_dir(tx, d, step, width, time_type, echo, days_echo, type_dataset="SYN"):
    """What an extraction under the OLD definition left behind: one feature table per snapshot
    (rows = the window graph's nodes, as graph_community keeps all of them) and whole-window labels."""
    suffix = "_echo" if echo else ""
    starts, ends = grid(tx, step, width, time_type)
    for i, (s, e) in enumerate(zip(starts, ends)):
        G = window_graph(tx, s, e, echo=echo, days_echo=days_echo)
        nodes = sorted(G.nodes)
        save_table(pd.DataFrame({"node": nodes, "measure_00": np.arange(len(nodes), dtype=float)}),
                   os.path.join(d, f"{type_dataset}_dynamic_{i}_features{suffix}"))
        start = e - pd.Timedelta(days=days_echo) if echo else s
        old = define_ML_labels(tx[(tx["timestamp"] >= start) & (tx["timestamp"] < e)])
        save_table(old.reset_index(), os.path.join(d, f"{type_dataset}_dynamic_{i}_labels{suffix}"))
    return len(ends)


def _read_dir(d):
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".parquet"):
            with open(os.path.join(d, f), "rb") as fh:
                out[f] = fh.read()
    return out


def test_relabel_rewrites_labels_idempotently():
    from scripts import relabel_snapshots as rs
    tx = make_transactions()
    kw = dict(time_step=1, time_width=1, time_type="days", echo=True, days_echo=3)
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "d1_echo3")
        os.makedirs(d)
        n = _build_old_feature_dir(tx, d, 1, 1, "days", True, 3)
        before = _read_dir(d)
        old_labels = {i: load_table(os.path.join(d, f"SYN_dynamic_{i}_labels_echo")) for i in range(n)}
        assert "relabel_snapshots.py" in _raises_value_error(check_label_marker, d)     # old dir is refused
        # old labels cover the whole 3-day window, so they are NOT the tile labels
        assert any(len(old_labels[i]) != len(EXPECTED_TILES[i]) for i in range(n))

        n_snap, n_rows, n_pos = rs.relabel_tag(tx, d, "SYN", **kw)
        assert n_snap == 7 and n_rows == sum(len(v) for v in EXPECTED_TILES.values()) == 20 and n_pos == 6
        check_label_marker(d)
        after = _read_dir(d)
        for name in before:
            if "_features" in name:
                assert after[name] == before[name]                                       # features untouched
        for i in range(n):
            labels = load_table(os.path.join(d, f"SYN_dynamic_{i}_labels_echo"))
            assert list(labels.columns) == ["Account", "is_laundering"], i
            assert dict(zip(labels["Account"], labels["is_laundering"])) == EXPECTED_TILES[i], i
            feats = load_table(os.path.join(d, f"SYN_dynamic_{i}_features_echo"))
            assert set(labels["Account"]) <= set(feats["node"])                          # rows are a subset of the features

        # second run: marker current -> nothing happens
        assert rs.relabel_tag(tx, d, "SYN", **kw) is None
        assert _read_dir(d) == after
        # marker removed (killed run / copied directory): recomputed from scratch, same result
        os.remove(os.path.join(d, LABEL_MARKER))
        assert rs.relabel_tag(tx, d, "SYN", **kw) == (7, 20, 6)
        assert _read_dir(d) == after
        # a marker that describes another grid does not count as current
        write_label_marker(d, 2, "days")
        assert rs.relabel_tag(tx, d, "SYN", **kw) == (7, 20, 6)
        with open(os.path.join(d, LABEL_MARKER)) as f:
            assert json.load(f)["time_step"] == 1


def test_relabel_refuses_inconsistent_directories():
    from scripts import relabel_snapshots as rs
    tx = make_transactions()
    kw = dict(time_step=1, time_width=1, time_type="days", echo=False, days_echo=3)
    # a feature table is missing: nothing is rewritten, no marker
    with tempfile.TemporaryDirectory() as tmp:
        _build_old_feature_dir(tx, tmp, 1, 1, "days", False, 3)
        os.remove(find_table(os.path.join(tmp, "SYN_dynamic_3_features")))
        before = _read_dir(tmp)
        try:
            rs.relabel_tag(tx, tmp, "SYN", **kw)
        except FileNotFoundError as exc:
            assert "snapshot 3" in str(exc)
        else:
            raise AssertionError("missing feature table must be refused")
        assert _read_dir(tmp) == before and not os.path.exists(os.path.join(tmp, LABEL_MARKER))
    # a tile account without a feature row (stale / mismatching extraction): refused, marker not written
    with tempfile.TemporaryDirectory() as tmp:
        _build_old_feature_dir(tx, tmp, 1, 1, "days", False, 3)
        stem = os.path.join(tmp, "SYN_dynamic_4_features")
        feats = load_table(stem)
        save_table(feats[feats["node"] != "H"], stem)
        msg = _raises_value_error(rs.relabel_tag, tx, tmp, "SYN", **kw)
        assert "snapshot 4" in msg and "'H'" in msg
        assert not os.path.exists(os.path.join(tmp, LABEL_MARKER))
    # the guard applies here too
    with tempfile.TemporaryDirectory() as tmp:
        _raises_value_error(rs.relabel_tag, tx, tmp, "SYN", time_step=2, time_width=1,
                            time_type="days", echo=False, days_echo=3)


# --------------------------------------------------------------------------------------- 7. extraction
def test_process_graph_rows_are_sorted_by_node():
    from src.methods import measure_calculation as mc
    rng = np.random.default_rng(3)
    names = [f"n{k:02d}" for k in range(30)]
    rng.shuffle(names)                                    # insertion order != sorted order
    G = nx.DiGraph()
    G.add_nodes_from(names)
    for u in names:
        for v in rng.choice(names, 3, replace=False):
            if u != v:
                G.add_edge(u, v, weight=1, amount_trans=float(rng.uniform(1, 9)), num_trans=int(rng.integers(1, 5)))
    df = mc.process_graph(G, order=1)
    assert list(df["node"]) == sorted(G.nodes) and df.index.tolist() == list(range(len(G)))


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} checks passed")
