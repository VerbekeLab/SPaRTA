# Extra test metrics -- F1 at the 0.5 cut-off, best-F1 and the top-k trio precision@k / recall@k / F1@k -- computed
# OFFLINE from the saved per-row test scores in results/predictions/*.parquet (written by every experiment script,
# or backfilled with SPARTA_RESCORE=1; see slurm/README.md). Nothing is retrained. Writes one tidy table with the
# same key columns and the same model / view naming as results/experiments/summary.csv (collect_results.py:
# NeuralNetwork shown as MLP, view = snapshot|stacked|sequence|graph), so the two merge on
# (dataset, run_tag, K, task, model, view, split):
#   results/experiments/extra_metrics.csv
# A predictions table without a has_history column was written under the old label definition: it is
# skipped with a warning, so stale scores never reach the table.
#
# F1@0.5 is the F1 of the fixed rule score >= 0.5 (meaningful for the supervised models'
# probabilities; arbitrary for IsolationForest's anomaly scores, which are not on that scale).
# F1_best is the MAXIMUM F1 over thresholds on the test band ("F1_best", with its threshold /
# precision / recall): an oracle operating point, optimistic, and not a deployable F1 -- see
# evaluation.best_f1.
# The top-k trio flags the k highest-scored accounts: P@k = share of them that launder, R@k = share of ALL laundering
# accounts they catch, F1@k = 2 hits / (k + positives), their harmonic mean. Do not confuse F1@100 (top 100
# flagged) with F1@0.5 (score >= 0.5). k defaults to 100 only; --ks (counts) / --fracs (fractions of the test
# rows) add more, each giving all three columns; --r-precision adds P@R (k = #positives; R and F1 at that k are the
# same number). Counts above the test size are NaN. See evaluation.topk_metrics for the ceilings.
#
# Run from the repo root: python scripts/extra_metrics.py [--ks 100,500] [--fracs 0.01] [--r-precision]
import os
import sys
DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import argparse
import glob

import pandas as pd

from scripts.collect_results import DYNAMIC_RE, EXP_DIR, display_model, view_of
from src.methods import evaluation

OUT_PATH = os.path.join(EXP_DIR, "extra_metrics.csv")
KEYS = ["dataset", "run_tag", "K", "task", "model", "view", "split", "neighbourhood_order"]


def describe(basename):
    """(dataset, run_tag, K, task, view, neighbourhood_order) for a predictions file, or None. The
    names are the metrics dumps' with .parquet for .txt, so collect_results' regex applies; run_tag /
    dataset follow collect_results' conventions for the order-1 infix and `view` is its view_of()."""
    m = DYNAMIC_RE.match(basename[:-len(".parquet")] + ".txt")
    if m:
        return (m["type"], m["tag"], int(m["K"]), m["task"], view_of(m["kind"], m["task"]),
                int(m["order"]) if m["order"] else 2)
    return None


def main(ks, fracs, r_precision):
    rows, skipped, stale = [], [], []
    for path in sorted(glob.glob(os.path.join(evaluation.PRED_DIR, "*.parquet"))):
        base = os.path.basename(path)
        info = describe(base)
        if info is None:
            skipped.append(base)
            continue
        dataset, tag, K, task, view, order = info
        y, scores, df = evaluation.load_predictions(path)
        if "has_history" not in df.columns:
            stale.append(base)
            continue
        for model, s in scores.items():
            rows.append({"dataset": dataset, "run_tag": tag, "K": K, "task": task,
                         "model": display_model(model), "view": view, "split": "test",
                         "neighbourhood_order": order,
                         "n_test": len(y), "n_pos": int(y.sum()),
                         **evaluation.extra_metrics(y, s, ks=ks, fracs=fracs,
                                                       r_precision=r_precision)})
    df = pd.DataFrame(rows)
    if len(df):
        # a per-model fan-out and a combined run of one cell give the same row twice
        df = df.drop_duplicates(subset=KEYS, keep="last")
        df = df.sort_values(["dataset", "run_tag", "task", "K", "model", "view"])
    df.reset_index(drop=True).to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows -> {OUT_PATH}")
    if skipped:
        print(f"[warn] skipped (unrecognised name): {skipped}")
    if stale:
        print(f"[warn] skipped {len(stale)} table(s) without has_history (old label definition; rerun the cell): "
              f"{stale[:3]}{' ...' if len(stale) > 3 else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--ks", default="100", help="comma-separated counts k for precision@k, recall@k and F1@k")
    ap.add_argument("--fracs", default="",
                    help="comma-separated fractions of the test rows for precision@k, recall@k and F1@k")
    ap.add_argument("--r-precision", action="store_true", help="also report P@R (k = number of positives)")
    a = ap.parse_args()
    main(ks=[int(x) for x in a.ks.split(",") if x], fracs=[float(x) for x in a.fracs.split(",") if x],
         r_precision=a.r_precision)
