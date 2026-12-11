# Was any training cell run by two jobs? Two checks on what is ON DISK (both orders):
#
#   1. Optuna studies (results/tuning/*.db). Every study here is optimised by ONE process (no n_jobs),
#      so its finished trials never overlap in time. Two jobs on the same cell at once — e.g. an order-1
#      submission that lost SPARTA_ORDER (wICE does not forward the shell environment without
#      --export=ALL) and so ran the order-2 cell again — interleave their trials: a trial starts before an
#      earlier one has finished. A study with MORE finished trials than its budget (config/methods
#      n_trials / nn_n_trials) was also topped up twice. Either means that cell got extra tuning.
#   2. Metrics vs predictions. A run writes results/experiments/<name>.txt and
#      results/predictions/<name>.parquet back to back from the same scores, so the AUC-PR in the .txt must
#      equal the one recomputed from the .parquet. A mismatch means a second run (or a SPARTA_RESCORE job,
#      which rewrites only the .parquet) refit the cell later with a non-identical result (the MLP refit is
#      seeded but not bit-reproducible on GPU): summary.csv (from the .txt) and extra_metrics.csv (from the
#      .parquet) then describe two different fits.
#
# Neither check can see a duplicate run that left a consistent pair behind (e.g. a deterministic refit of
# a complete study, which rewrites identical files) — and those change nothing. Order-1 and order-2
# artefacts cannot mix: the _o1 run-tag infix separates every file, and load_window_store refuses a store
# of the other order.
#
# Run from the repo root (exit status 1 on any finding, 0 when clean):
#   python scripts/audit_duplicate_runs.py [--root results]

import os
import sys
DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import argparse
import glob
import re
import sqlite3
from datetime import datetime

import pandas as pd
from sklearn.metrics import average_precision_score

from src.utils.setup import load_config

# Optuna study-name prefix -> (methods-config section, budget key); see the experiment scripts.
STUDY_BUDGET = {
    "LSTM": ("timeseries", "n_trials"), "Transformer": ("timeseries", "n_trials"),
    "CNN-LSTM": ("cnn_seq", "n_trials"), "CNN-Transformer": ("cnn_seq", "n_trials"),
    "baseline_xgb": ("baselines", "n_trials"), "local_xgb": ("baselines", "n_trials"),
    "stacked_xgb": ("baselines", "n_trials"), "baseline_nn": ("baselines", "nn_n_trials"),
    "local_nn": ("baselines", "nn_n_trials"), "stacked_nn": ("baselines", "nn_n_trials"),
}
FINISHED = ("COMPLETE", "PRUNED", "FAIL")
_BLOCK = re.compile(r"^Model:\s*(\S+)\s*\nAUC PR:\s*([0-9.eE+\-]+)", re.MULTILINE)


def _budget_lookup():
    """study name -> trial budget (None when the name is not a tuned study of this repo)."""
    data_cfg = load_config("config/data/config.yaml")
    methods = load_config("config/methods/config.yaml")
    types = {blk["type_dataset"]: ds for ds, blk in data_cfg.items()
             if isinstance(blk, dict) and "type_dataset" in blk}

    def budget(study):
        for prefix, (sec, key) in STUDY_BUDGET.items():
            if not study.startswith(prefix + "_"):
                continue
            rest = study[len(prefix) + 1:]
            for t in sorted(types, key=len, reverse=True):      # 'HI-Small' before 'HI'
                if rest.startswith(t + "_"):
                    own = (methods.get(types[t]) or {}).get(sec) or {}
                    return own.get(key, ((methods.get("defaults") or {}).get(sec) or {}).get(key))
        return None
    return budget


def audit_studies(tuning_dir):
    """[(study, finished, budget, overlapping trials, zombie RUNNING trials)] of the suspicious studies."""
    budget, found, n_db = _budget_lookup(), [], 0
    for path in sorted(glob.glob(os.path.join(tuning_dir, "*.db"))):
        n_db += 1
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            for sid, name in con.execute("select study_id, study_name from studies"):
                trials = con.execute("select state, datetime_start, datetime_complete from trials "
                                     "where study_id = ?", (sid,)).fetchall()
                done = sorted((datetime.fromisoformat(a), datetime.fromisoformat(b))
                              for st, a, b in trials if st in FINISHED and a and b)
                zombies = sum(st == "RUNNING" for st, _, _ in trials)   # left behind by a killed job
                overlaps, latest_end = 0, None
                for start, end in done:
                    if latest_end is not None and start < latest_end:
                        overlaps += 1
                    latest_end = end if latest_end is None else max(latest_end, end)
                bud = budget(name)
                if overlaps or (bud is not None and len(done) > bud):
                    found.append((name, len(done), bud, overlaps, zombies))
        finally:
            con.close()
    return found, n_db


def audit_dumps(root):
    """[(dump basename, model, AUC-PR in the .txt, AUC-PR from the .parquet or None)] of the mismatches."""
    found, checked = [], 0
    for txt in sorted(glob.glob(os.path.join(root, "experiments", "*.txt"))):
        base = os.path.basename(txt)[:-len(".txt")]
        blocks = _BLOCK.findall(open(txt).read())
        pred = os.path.join(root, "predictions", base + ".parquet")
        if not blocks or not os.path.exists(pred):
            continue                      # no predictions table: missing_predictions.py reports those
        df = pd.read_parquet(pred)
        for model, auc in blocks:
            col = f"score_{model}"
            if col not in df.columns:
                found.append((base, model, float(auc), None))
                continue
            checked += 1
            ap = average_precision_score(df["y_true"], df[col])
            if abs(ap - float(auc)) > 1e-9:
                found.append((base, model, float(auc), ap))
    return found, checked


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Find training cells that were run by more than one job.")
    ap.add_argument("--root", default="results", help="results root holding tuning/, experiments/, predictions/")
    a = ap.parse_args()

    studies, n_db = audit_studies(os.path.join(a.root, "tuning"))
    print(f"1. Optuna studies: {n_db} databases scanned")
    if not studies:
        print("   CLEAN: no study has overlapping trials or more finished trials than its budget.")
    else:
        print(f"   {len(studies)} studies were fed by two jobs (overlapping trials) or exceed their budget:")
        print(f"   {'study':62s} {'finished':>8s} {'budget':>6s} {'overlaps':>8s} {'zombies':>7s}")
        for name, n, bud, ov, zb in sorted(studies):
            print(f"   {name:62s} {n:8d} {str(bud):>6s} {ov:8d} {zb:7d}")

    dumps, checked = audit_dumps(a.root)
    print(f"\n2. Metrics vs predictions: {checked} (dump, model) pairs checked")
    if not dumps:
        print("   CONSISTENT: every AUC-PR in a metrics dump equals the one recomputed from its predictions table.")
    else:
        print(f"   {len(dumps)} mismatches (the .txt and the .parquet come from two different fits):")
        for base, model, txt_ap, pq_ap in dumps:
            other = "(no score column)" if pq_ap is None else f"{pq_ap:.6f}"
            print(f"   {base} | {model}: txt {txt_ap:.6f} vs parquet {other}")

    sys.exit(1 if studies or dumps else 0)
