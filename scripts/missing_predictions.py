# Which finished cells still lack a usable test-prediction table? Compares the metrics dumps in
# results/experiments/*.txt with results/predictions/*.parquet (same basename: the experiment
# scripts write both from one stem, see evaluation.save_predictions) and prints, per model
# family, how many are covered and which are missing. Backfill a missing cell by re-running its
# job with SPARTA_RESCORE=1 (reload the .pt / refit from the stored best params; no tuning):
#   SPARTA_RESCORE=1 sbatch --time=01:00:00 slurm/train_lstm.slurm AMLWorld lstm
# A per-model fan-out dump (..._baselines_XGBoost-IsolationForest.txt) must be rescored with the
# same SPARTA_BASELINE_MODELS / SPARTA_SEQ_MODELS / SPARTA_CNN_SEQ_MODELS selection, because the
# predictions file takes the same suffix.
#
# STALE TABLES. Under the anchor-tile label definition every predictions parquet carries a
# has_history column (evaluation.save_predictions). A parquet WITHOUT it was written by the old
# code (labels over the whole feature window, forecast rows dropped for missing history), so it
# counts as MISSING here — an old cell can never look complete — and is marked "(stale: no
# has_history)" in the --list output. `--stale` prints just the basenames of such parquets, one per
# line (what slurm/missing_runs.sh uses for the same rule).
#
# Run from the repo root: python scripts/missing_predictions.py [--list | --stale]
import os
import sys
DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import glob
import re
from collections import defaultdict

import pyarrow.parquet as pq

EXP_DIR, PRED_DIR = "results/experiments", "results/predictions"
FAMILIES = [  # (label, regex on the metrics basename)
    ("LSTM/Transformer", r"_(?:nowcast|forecast)_timeseries"),
    ("CNN-LSTM/CNN-Transformer", r"_(?:nowcast|forecast)_cnnseq"),
    ("window baselines", r"_(?:nowcast|forecast)_baselines"),
    ("local baselines", r"_(?:nowcast|forecast)_local"),
    ("stacked nowcast baselines", r"_nowcast_stacked"),
    ("GraphSAGE", r"_(?:nowcast|forecast)_gnn"),
]


def pred_name(txt):
    """Predictions basename for a metrics dump."""
    return os.path.basename(txt)[:-len(".txt")] + ".parquet"


def has_history_column(path):
    """True iff the predictions parquet carries has_history (schema read only)."""
    return "has_history" in pq.read_schema(path).names


# First-order (SPARTA_ORDER=1) dumps carry an `_o1` infix before _K{K}. They are reported as their
# own families so the order-2 counts stay comparable.
ORDER1 = " [order 1]"
_ORDER1_RE = re.compile(r"_o1_K\d+_(?:nowcast|forecast)_")


def scan(exp_dir=EXP_DIR, pred_dir=PRED_DIR):
    """(total, missing, stale): {family label: set of predictions basenames} for every metrics dump.
    `missing` holds the cells with no usable table (absent, or stale); `stale` the subset whose
    parquet exists but has no has_history."""
    ok, stale = set(), set()
    for p in glob.glob(os.path.join(pred_dir, "*.parquet")):
        (ok if has_history_column(p) else stale).add(os.path.basename(p))
    total, missing, stale_cells = defaultdict(set), defaultdict(set), defaultdict(set)
    for txt in sorted(glob.glob(os.path.join(exp_dir, "*.txt"))):
        base = os.path.basename(txt)
        for label, pat in FAMILIES:
            if re.search(pat, base):
                key = label + ORDER1 if _ORDER1_RE.search(base) else label
                name = pred_name(txt)
                total[key].add(name)
                if name not in ok:
                    missing[key].add(name)
                    if name in stale:
                        stale_cells[key].add(name)
                break
    return total, missing, stale_cells


if __name__ == "__main__":
    if "--stale" in sys.argv:
        for p in sorted(glob.glob(os.path.join(PRED_DIR, "*.parquet"))):
            if not has_history_column(p):
                print(os.path.basename(p))
        sys.exit(0)
    show = "--list" in sys.argv
    total, missing, stale = scan()
    for label in [l for l, _ in FAMILIES] + [l + ORDER1 for l, _ in FAMILIES if total[l + ORDER1]]:
        n, miss = len(total[label]), missing[label]
        print(f"{label:36s} {n - len(miss):4d}/{n:<4d} have predictions"
              + (f"  ({len(stale[label])} stale: no has_history)" if stale[label] else ""))
        if show:
            for name in sorted(miss):
                print(f"    missing: {name}" + ("  (stale: no has_history)" if name in stale[label] else ""))
    if not show and any(missing.values()):
        print("\n(--list shows the missing cells)")
