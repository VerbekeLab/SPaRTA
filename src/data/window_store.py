# Prebuilt per-TAG window store: the Stage-1.5 artefact that sits between the per-snapshot
# feature tables (results/features/<tag>/) and the K-step window tensors the experiments train
# on.
#
# WHY THIS EXISTS. The deduplicated `values` block build_sequence_dataset produces — each
# present (snapshot, node) feature row, once — depends only on the TAG. K and the task select
# which rows each window points at; they do not change the rows. The sweep has 6 (K x task)
# combos per tag, so the old flow re-read every feature file and re-assembled the same block
# six times, ~40 min each, and stored six near-identical copies. This module builds it ONCE per
# tag on a CPU node; a training job then derives its own (K, task) windows from it by index
# arithmetic in seconds, touching no feature files and no transaction file.
#
# LAYOUT (one set of files per tag directory, prefixed by {type_dataset}{suffix}):
#   _values.npy         [M, F]  float32  every snapshot's F feature columns (F=90 for neighbourhood
#                                        order 2, 20 for the first-order baseline), stacked
#                                        snapshot-major; within a snapshot, rows keep the
#                                        feature FILE's order (see ORDERING below)
#   _offsets.npy        [T+1]   int64    snapshot i occupies values[offsets[i]:offsets[i+1]]
#   _node_codes.npy     [M]     int32    each row's node, as an index into _node_universe
#   _node_universe.npy  [U]     <U       sorted unique node ids
#   _labels.npy         [M]     float32  tile label per (snapshot, node) row; 0 where not active
#   _active.npy         [M]     bool     True iff the row's node has >= 1 transaction in that
#                                        snapshot's TILE, i.e. is a sample of that anchor
#   _meta.json                           T, M, U, the column names, neighbourhood order, format
#                                        version, label_def
#
# LABELS (FORMAT_VERSION 2, label_def "anchor-tile-v1"). The feature rows of snapshot i cover the
# echo/width window; the labels and the sample population cover only the snapshot's TILE (its own
# step interval, ANCHOR_LABELS_CONTRACT.md §2). The two differ: a feature row without a tile
# transaction is HISTORY ONLY — it feeds the windows of later anchors but is never a sample of its
# own snapshot. `active` marks the samples; `labels` is meaningful only where `active` is True.
# windows_from_store is the single place that turns rows into samples.
#
# ORDERING. Rows stay in the feature file's order (sorted by node since the anchor-label
# revision) rather than re-sorted here, so the derived (idx, y, anchors, nodes) follow the feature
# files row for row — restricted to the active rows — and every band of temporal_split is
# reproducible from the files alone.
import json
import os

import numpy as np
import pandas as pd

from src.data.sequence_data import _load_snapshot, _snapshot_index, _columns
from src.utils.setup import resolve_order, LABEL_DEF, check_label_marker

FORMAT_VERSION = 2

_PARTS = ("values", "offsets", "node_codes", "node_universe", "labels", "active", "meta")


def store_paths(store_dir, type_dataset, suffix):
    """Absolute path of every file in the store, keyed by part name."""
    stem = os.path.join(store_dir, f"{type_dataset}{suffix}")
    return {p: f"{stem}_{p}.json" if p == "meta" else f"{stem}_{p}.npy" for p in _PARTS}


def store_exists(store_dir, type_dataset, suffix):
    """True only when EVERY part is present — a half-written store must not look usable."""
    if not store_dir:
        return False
    return all(os.path.exists(p) for p in store_paths(store_dir, type_dataset, suffix).values())


class WindowStore:
    """In-memory handle on a store. `values` is a memmap when mmap=True (the derive step never
    touches it — only offsets/node_codes/labels/active — so a job that keeps the compact form
    never pages the 2.6 GB block in at all)."""

    def __init__(self, values, offsets, node_codes, node_universe, labels, active, meta):
        self.values = values
        self.offsets = offsets
        self.node_codes = node_codes
        self.node_universe = node_universe
        self.labels = labels
        self.active = active
        self.meta = meta
        self.T = int(meta["T"])

    def __repr__(self):
        return (f"WindowStore(T={self.T}, rows={len(self.node_codes):,}, "
                f"active={int(self.active.sum()):,}, nodes={len(self.node_universe):,}, "
                f"features={self.meta['n_features']})")


def assemble_store(type_dataset, suffix, features_dir, T, verbose=True):
    """Read the T per-snapshot feature/label tables once and return the store IN MEMORY (build_store
    writes it out). Peak memory is one snapshot DataFrame plus two copies of the stacked block (the
    per-snapshot list and the concatenation), which is ~2 x 2.6 GB at AMLWorld scale — an order of
    magnitude under the dense [N, K, 90] tensor the old in-job build materialised.

    Refuses feature tables whose labels are not the anchor-tile ones (check_label_marker), and any
    snapshot whose labels table is not a subset of its feature nodes (_load_snapshot)."""
    check_label_marker(features_dir)
    cols = _columns()           # the active neighbourhood order's columns (90 for 2, 20 for 1)
    blocks, label_parts, active_parts, node_parts, counts = [], [], [], [], []
    for i in range(T):
        snap = _load_snapshot(i, type_dataset, suffix, features_dir)
        blocks.append(snap[cols].to_numpy(dtype=np.float32))
        label_parts.append(snap["is_laundering"].to_numpy(dtype=np.float32))
        active_parts.append(snap["active"].to_numpy(dtype=bool))
        node_parts.append(snap.index.to_numpy().astype(str))
        counts.append(len(snap))
        if verbose:
            print(f"  snapshot {i + 1}/{T}: {len(snap):,} nodes, {int(active_parts[-1].sum()):,} "
                  f"tile-active", flush=True)
        del snap

    # Scrub NaN/inf once per unique row, not once per window copy.
    values = np.nan_to_num(np.concatenate(blocks), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    del blocks
    labels = np.concatenate(label_parts)
    active = np.concatenate(active_parts)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    # One global universe so a node's code means the same thing in every snapshot; sorted, so
    # the codes are reproducible across rebuilds.
    node_universe, inverse = np.unique(np.concatenate(node_parts), return_inverse=True)
    del node_parts
    node_codes = inverse.astype(np.int32)

    meta = {"format_version": FORMAT_VERSION, "label_def": LABEL_DEF,
            "type_dataset": type_dataset, "suffix": suffix,
            "T": int(T), "n_rows": int(values.shape[0]), "n_active": int(active.sum()),
            "n_nodes": int(len(node_universe)),
            "n_features": int(values.shape[1]), "feature_columns": list(cols),
            "neighbourhood_order": resolve_order(),
            "features_dir": features_dir, "snapshot_counts": [int(c) for c in counts]}
    return WindowStore(values, offsets, node_codes, node_universe, labels, active, meta)


def build_store(store_dir, type_dataset, suffix, features_dir, T, verbose=True):
    """Assemble the store from the feature/label tables (check_label_marker first) and write it.

    Written to a per-process temp file and os.replace'd into place part by part, so a reader
    never sees a partial part (mirrors the atomic table writes in feature_io); meta goes LAST,
    and a store of another format or label_def is refused on load, not read half-way."""
    check_label_marker(features_dir)
    os.makedirs(store_dir, exist_ok=True)
    store = assemble_store(type_dataset, suffix, features_dir, T, verbose=verbose)
    paths = store_paths(store_dir, type_dataset, suffix)
    for part in _PARTS[:-1]:
        tmp = f"{paths[part]}.{os.getpid()}.tmp"
        # Passing a file object stops np.save from appending its own ".npy" to the temp name.
        with open(tmp, "wb") as fh:
            np.save(fh, getattr(store, part), allow_pickle=False)
        os.replace(tmp, paths[part])
    tmp = f"{paths['meta']}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(store.meta, fh, indent=2)
    os.replace(tmp, paths["meta"])       # meta LAST: store_exists() only passes once it lands
    return store.meta


def load_window_store(store_dir, type_dataset, suffix, mmap=True):
    """Open a store and validate it against the current feature schema. mmap=True leaves
    `values` on disk until something indexes it."""
    paths = store_paths(store_dir, type_dataset, suffix)
    with open(paths["meta"]) as fh:
        meta = json.load(fh)
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{paths['meta']} is format version {meta.get('format_version')}, this code reads "
            f"{FORMAT_VERSION}. Rebuild with scripts/build_window_store.py.")
    # The label definition decides which rows are samples and what y means; a store built from
    # other labels would silently score the wrong population.
    if meta.get("label_def") != LABEL_DEF:
        raise ValueError(
            f"{paths['meta']} was built with label definition {meta.get('label_def')!r}, this code "
            f"needs {LABEL_DEF!r}. Rebuild with scripts/build_window_store.py (after "
            f"scripts/relabel_snapshots.py has relabelled the features).")
    # The order is part of the tag (run_tag adds _o1), so a store is normally only found by the
    # run that wants it; this guard catches a repointed store dir / hand-set SPARTA_WINDOW_STORE
    # that would otherwise hand a first-order job the 90-column block (or the reverse).
    # Stores written before the order existed carry no key and are order 2 by definition.
    store_order = meta.get("neighbourhood_order", 2)
    if store_order != resolve_order():
        raise ValueError(
            f"{paths['meta']} holds neighbourhood-order-{store_order} features but this job runs "
            f"with SPARTA_ORDER={resolve_order()}. Point SPARTA_WINDOW_STORE at the matching store "
            f"or rebuild it with scripts/build_window_store.py.")
    cols = _columns()
    if meta.get("feature_columns") != list(cols):
        raise ValueError(
            f"{paths['meta']} was built from a different feature schema "
            f"({meta.get('n_features')} columns) than feature_schema.feature_columns("
            f"{resolve_order()}) ({len(cols)}). Rebuild the store with scripts/build_window_store.py.")
    store = WindowStore(
        values=np.load(paths["values"], mmap_mode="r" if mmap else None),
        offsets=np.load(paths["offsets"]),
        node_codes=np.load(paths["node_codes"]),
        node_universe=np.load(paths["node_universe"]),
        labels=np.load(paths["labels"]),
        active=np.load(paths["active"]),
        meta=meta)
    if store.active.dtype != bool or not (len(store.active) == len(store.labels)
                                          == len(store.node_codes) == len(store.values)):
        raise ValueError(f"{paths['active']} does not match the other parts of the store "
                         f"(a torn or mixed rebuild). Rebuild with scripts/build_window_store.py.")
    return store


def windows_from_store(store, K, task):
    """Derive (values, idx, y, anchors, nodes) for one (K, task) from a store.

    Returns the same DEDUPLICATED form build_sequence_windows documents: `values` holds each
    (snapshot, node) row once and idx[sample, step] points into it (-1 = node absent at that
    step, i.e. mask False). Cost is O(T*K) vectorized Index.get_indexer calls — a few hundred —
    instead of O(N*K) Python iterations with a pandas .loc per cell.

    ROWS. The samples of anchor a are its tile-ACTIVE rows only, in feature-file order; y is their
    tile label. History lookups still use ALL feature rows of the earlier snapshots (a node that
    was only in the echo/width window there still carries a feature row), and an all-absent window
    — a cold start — is kept, not dropped. Nothing here depends on K or the task except which
    anchors exist: nowcast starts at K-1, forecast at K, and for every anchor in both the
    (nodes, y) are identical.

    Membership and row lookup fall out of the SAME call: get_indexer returns -1 for labels it
    cannot find, which is exactly the mask semantics."""
    T = store.T
    if task not in ("nowcast", "forecast"):
        raise ValueError(f"task must be 'nowcast' or 'forecast', got {task!r}")
    first_anchor = K - 1 if task == "nowcast" else K
    if T <= first_anchor:
        raise ValueError(f"store has T={T} snapshots but K={K} ({task}) needs at least "
                         f"{first_anchor + 1}. Lower K.")

    off = store.offsets
    # One hashtable per snapshot over its node CODES (ints, not strings — cheaper to hash and
    # the universe is shared, so a code means the same node in every snapshot). Built over all
    # rows, active or not: history is every feature row.
    indexes = [pd.Index(store.node_codes[off[i]:off[i + 1]]) for i in range(T)]

    idx_parts, y_parts, anchor_parts, code_parts = [], [], [], []
    for a in range(first_anchor, T):
        lo, hi = int(off[a]), int(off[a + 1])
        act = np.asarray(store.active[lo:hi])
        anchor_codes = store.node_codes[lo:hi][act]
        win = np.full((len(anchor_codes), K), -1, dtype=np.int32)
        for step in range(K):
            si = _snapshot_index(a, step, K, task)
            pos = indexes[si].get_indexer(anchor_codes)
            hit = pos >= 0
            win[hit, step] = off[si] + pos[hit]
        idx_parts.append(win)
        y_parts.append(store.labels[lo:hi][act])
        anchor_parts.append(np.full(len(anchor_codes), a, dtype=int))
        code_parts.append(anchor_codes)

    idx = np.concatenate(idx_parts)
    y = np.concatenate(y_parts).astype(np.float32)
    anchors = np.concatenate(anchor_parts)
    # object dtype so callers can index it with node ids as they always did.
    nodes = store.node_universe[np.concatenate(code_parts)].astype(object)
    return store.values, idx, y, anchors, nodes
