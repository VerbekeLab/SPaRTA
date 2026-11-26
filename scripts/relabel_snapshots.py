# Relabel an already-extracted feature directory with the anchor-tile labels (Phase 3, CPU).
#
# Node labels AND the row population of snapshot i come from the anchor's own step interval, the
# tile [end_i - step, end_i); the features stay on the echo / width window and are NOT touched
# here (no Louvain, no re-extraction). For each snapshot this recomputes the tile labels from the
# raw transactions (network_data_loader.tile_labels — the same function a fresh extraction uses),
# checks that every tile account has a feature row, and overwrites
# results/features/<tag>/{type}_dynamic_{i}_labels{suffix}.parquet (exactly [Account,
# is_laundering]). The label-definition marker is written LAST: a killed run leaves a directory
# that every reader still refuses, and rerunning is safe — a directory whose marker is already
# current for this grid is left alone, anything else is relabelled from snapshot 0.
#
# Picks dataset / timing exactly like src/methods/measure_calculation.py (resolve_dataset,
# resolve_timing, run_tag and the same SPARTA_* env vars, SPARTA_ORDER included), so the Slurm
# array that extracted a tag can relabel it with the same submission. Run from the repo root:
#   python -u scripts/relabel_snapshots.py
import os
import sys
DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import warnings; warnings.simplefilter('ignore')

import json

import pandas as pd

from src.data.network_data_loader import load_transactions, tile_labels, check_window_contains_tile
from src.data.utils.dates import define_dates
from src.utils.feature_io import find_table, save_table
from src.utils.setup import (load_config, resolve_dataset, resolve_timing, run_tag,
                             LABEL_MARKER, check_label_marker, write_label_marker)


def _marker_is_current(features_dir, time_step, time_type):
    """True when the directory's marker is for the current label definition AND this grid
    (a directory copied from another grid keeps a marker that does not describe its labels)."""
    try:
        check_label_marker(features_dir)
    except ValueError:
        return False
    with open(os.path.join(features_dir, LABEL_MARKER)) as f:
        marker = json.load(f)
    return marker.get("time_step") == int(time_step) and marker.get("time_type") == str(time_type)


def _feature_nodes(path):
    """Set of node ids (as str, like sequence_data) of one feature table, reading only the node
    column."""
    if path.endswith(".parquet"):
        nodes = pd.read_parquet(path, columns=["node"])["node"]
    else:
        nodes = pd.read_csv(path, usecols=["node"], dtype={"node": str})["node"]
    return set(nodes.astype(str))


def relabel_tag(transactions, features_dir, type_dataset, time_step, time_width, time_type,
                echo, days_echo):
    """Rewrite every snapshot's labels table in ``features_dir`` with the tile labels, then write
    the marker. Returns ``(n_snapshots, n_rows, n_positives)`` of what it wrote, or ``None`` when
    the directory was already current."""
    if _marker_is_current(features_dir, time_step, time_type):
        print(f"{features_dir}: labels already follow the anchor-tile definition — nothing to do.")
        return None

    start_dates, end_dates = define_dates(
        transactions['timestamp'], time_step=time_step, time_width=time_width, time_type=time_type
    )
    n_snapshots = len(start_dates)
    if n_snapshots:
        check_window_contains_tile(start_dates[0], end_dates[0], time_step, time_type,
                                   echo=echo, days_echo=days_echo)

    suffix = "_echo" if echo else ""
    stem = lambda i, kind: os.path.join(features_dir, f"{type_dataset}_dynamic_{i}_{kind}{suffix}")

    # All feature tables must be there BEFORE the first label is overwritten: relabelling needs
    # them for the subset check, and a half-rewritten directory is worse than an untouched one.
    feature_paths = [find_table(stem(i, "features")) for i in range(n_snapshots)]
    absent = [i for i, path in enumerate(feature_paths) if path is None]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)}/{n_snapshots} feature tables missing in {features_dir} (first: snapshot "
            f"{absent[0]}); finish the extraction (slurm/extract_features_dynamic.slurm) before relabelling.")

    n_rows = n_pos = 0
    for i, end_date in enumerate(end_dates):
        labels = tile_labels(transactions, end_date, time_step, time_type)
        # The feature window contains the tile, so every tile account is a feature row; if not,
        # these are not the features this grid was extracted with.
        uncovered = set(labels.index.astype(str)) - _feature_nodes(feature_paths[i])
        if uncovered:
            raise ValueError(
                f"snapshot {i}: {len(uncovered)} tile accounts have no row in {feature_paths[i]} "
                f"(first: {sorted(uncovered)[0]!r}). The feature tables do not match this "
                f"dataset / timing — wrong SPARTA_* settings or a stale extraction.")
        save_table(labels.reset_index(), stem(i, "labels"))
        n_rows += len(labels)
        n_pos += int(labels['is_laundering'].sum())
        if (i + 1) % 25 == 0 or i + 1 == n_snapshots:
            print(f"Relabelled snapshot {i + 1}/{n_snapshots}", flush=True)

    # LAST: only now is the directory consistent.
    write_label_marker(features_dir, time_step, time_type)
    return n_snapshots, n_rows, n_pos


if __name__ == "__main__":
    data_config = load_config("config/data/config.yaml")

    network = resolve_dataset(data_config)
    if network not in ('AMLWorld', 'AMLSim', 'Tide'):
        raise ValueError(f"Relabelling not supported for dataset: {network}")
    type_dataset = data_config[network]['type_dataset']
    timing = resolve_timing(data_config, network)
    features_dir = os.path.join("results/features", run_tag(timing))

    if not os.path.isdir(features_dir):
        raise FileNotFoundError(f"{features_dir} does not exist: extract the features of this "
                                f"timing combo first (slurm/extract_features_dynamic.slurm).")

    transactions = load_transactions(network, type_dataset=type_dataset)
    result = relabel_tag(
        transactions, features_dir, type_dataset,
        time_step=timing['time_step'], time_width=timing['time_width'], time_type=timing['time_type'],
        echo=timing['echo'], days_echo=timing['days_echo'],
    )
    if result is not None:
        n_snapshots, n_rows, n_pos = result
        print(f"Done: {n_snapshots} snapshots in {features_dir}, {n_rows} tile rows, "
              f"{n_pos} positive ({n_pos / max(n_rows, 1):.4%}). Marker {LABEL_MARKER} written.")
