# Do all models of a dataset really share one test set? Reads every results/predictions/*.parquet
# (written by the experiment scripts; name {type}_{tag}_K{K}_{task}_{kind}[_<models>].parquet, columns
# y_true, anchor, node, has_history, score_<model>), groups the files by dataset and checks the
# acceptance invariants of the anchor-tile label definition:
#   1. every file of a dataset — all tags (timing combos, both neighbourhood orders), K, tasks and
#      model families — has the IDENTICAL set of (anchor, node, y_true) rows, each (anchor, node) once;
#   2. every file carries the has_history column (a file without it was written by the old code:
#      stale labels);
#   3. unless --no-expected: the dataset's test set matches the default-test-band replay of the raw
#      transactions (EXPECTED below: rows, positives, anchors). Pass --no-expected after changing
#      n_test_anchors on purpose.
# Prints per dataset one summary line (rows, positives, prevalence, anchors) and the cold-start share
# (rows with has_history == False) per tag x task x K, then the problems found. Exit status 1 on any
# problem, 0 otherwise; files with an unrecognised name are only reported.
#
# Run from the repo root (after the training arrays and collect_results.py):
#   python scripts/audit_test_sets.py [--dir results/predictions] [--no-expected]
# audit(pred_dir) is importable for tests.
import os
import sys
DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import argparse
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.collect_results import DYNAMIC_RE

PRED_DIR = "results/predictions"
# (rows, positives, first test anchor, last test anchor) per dataset type (type_dataset in
# config/data/config.yaml), from replaying the raw transactions with the default test bands.
EXPECTED = {
    "AMLSim": (39330, 131, 192, 198),
    "HI-Small": (39167, 265, 38, 38),       # AMLWorld
    "HI": (169165, 647, 174, 180),          # Tide
}


def _canonical(df):
    """The rows as a sorted (anchor, node, y_true) frame, node as str, so files compare by content."""
    return (pd.DataFrame({"anchor": df["anchor"].to_numpy(np.int64),
                          "node": df["node"].astype(str).to_numpy(),
                          "y_true": df["y_true"].to_numpy(np.int64)})
            .sort_values(["anchor", "node"], ignore_index=True))


def _diff(ref, cur):
    """Human-readable difference between two canonical frames."""
    m = ref.merge(cur, on=["anchor", "node"], how="outer", suffixes=("_ref", "_file"), indicator=True)
    both = m[m["_merge"] == "both"]
    return (f"{int((m['_merge'] == 'left_only').sum())} rows only in the reference, "
            f"{int((m['_merge'] == 'right_only').sum())} only here, "
            f"{int((both['y_true_ref'] != both['y_true_file']).sum())} label conflicts")


def audit(pred_dir=PRED_DIR, expected=EXPECTED):
    """Audit every predictions parquet in `pred_dir`.
    Returns (files, datasets, problems, skipped): `files` has one row per recognised file (dataset,
    run_tag, K, task, kind, n_rows, n_pos, cold_share), `datasets` one row per dataset (reference
    rows, positives, prevalence, anchors, files, identical), `problems` the failures (strings) and
    `skipped` the unrecognised names. Pass expected=None to skip the replay check."""
    problems, skipped, recs = [], [], []
    refs = {}                                      # dataset -> (reference file name, canonical frame)
    bad = set()                                    # datasets with a mismatching file
    for path in sorted(glob.glob(os.path.join(pred_dir, "*.parquet"))):
        base = os.path.basename(path)
        m = DYNAMIC_RE.match(base[:-len(".parquet")] + ".txt")
        if not m:
            skipped.append(base)
            continue
        names = pq.read_schema(path).names
        missing = [c for c in ("y_true", "anchor", "node") if c not in names]
        if missing:
            problems.append(f"{base}: no {'/'.join(missing)} column, rows cannot be audited")
            continue
        df = pd.read_parquet(path, columns=[c for c in ("y_true", "anchor", "node", "has_history") if c in names])
        if "has_history" not in names:
            problems.append(f"{base}: no has_history column (old label definition; rerun the cell)")
            cold = np.nan
        else:
            cold = float((~df["has_history"].astype(bool)).mean()) if len(df) else np.nan
        dataset = m["type"]
        cur = _canonical(df)
        if cur.duplicated(["anchor", "node"]).any():
            problems.append(f"{base}: {int(cur.duplicated(['anchor', 'node']).sum())} duplicated (anchor, node) rows")
            bad.add(dataset)
        if dataset not in refs:
            refs[dataset] = (base, cur)
        elif not refs[dataset][1].equals(cur):
            problems.append(f"{dataset}: {base} differs from {refs[dataset][0]} "
                            f"({len(cur)} vs {len(refs[dataset][1])} rows; {_diff(refs[dataset][1], cur)})")
            bad.add(dataset)
        recs.append(dict(dataset=dataset, run_tag=m["tag"], K=int(m["K"]), task=m["task"], kind=m["kind"],
                         n_rows=len(df), n_pos=int(df["y_true"].sum()), cold_share=cold))
    files = pd.DataFrame(recs, columns=["dataset", "run_tag", "K", "task", "kind", "n_rows", "n_pos", "cold_share"])

    ds_rows = []
    for dataset, (name, ref) in sorted(refs.items()):
        n, pos = len(ref), int(ref["y_true"].sum())
        a_lo, a_hi = int(ref["anchor"].min()), int(ref["anchor"].max())
        ds_rows.append(dict(dataset=dataset, files=int((files["dataset"] == dataset).sum()), n_rows=n, n_pos=pos,
                            prevalence=pos / n if n else np.nan, anchor_min=a_lo, anchor_max=a_hi,
                            n_anchors=int(ref["anchor"].nunique()), identical=dataset not in bad))
        if expected is not None and dataset in expected:
            e_n, e_pos, e_lo, e_hi = expected[dataset]
            if (n, pos, a_lo, a_hi) != (e_n, e_pos, e_lo, e_hi):
                problems.append(f"{dataset}: test set has {n} rows / {pos} positives / anchors {a_lo}-{a_hi}, "
                                f"the replay of the raw transactions expects {e_n} / {e_pos} / {e_lo}-{e_hi} "
                                f"(--no-expected if the test bands were changed on purpose)")
    datasets = pd.DataFrame(ds_rows, columns=["dataset", "files", "n_rows", "n_pos", "prevalence", "anchor_min",
                                              "anchor_max", "n_anchors", "identical"])
    if files.empty:
        problems.append(f"no recognised predictions parquet in {pred_dir}")
    return files, datasets, problems, skipped


def cold_start_table(files):
    """Cold-start share (%) per dataset x task x K, one column per run_tag. Cells whose files do not
    all agree show their mean: has_history is a property of the (tag, K, task) cell, not of the model."""
    if files.empty:
        return files
    t = files.groupby(["dataset", "task", "K", "run_tag"])["cold_share"].mean().mul(100).round(2)
    return t.unstack("run_tag")


def cold_start_disagreements(files):
    """(dataset, run_tag, K, task) cells whose files report different cold-start shares."""
    g = files.dropna(subset=["cold_share"]).groupby(["dataset", "run_tag", "K", "task"])["cold_share"]
    spread = g.max() - g.min()
    return [k for k, v in spread.items() if v > 1e-9]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit that all models of a dataset share one test set.")
    ap.add_argument("--dir", default=PRED_DIR, help="directory with the predictions parquets")
    ap.add_argument("--no-expected", action="store_true",
                    help="skip the comparison with the default-test-band replay (EXPECTED)")
    a = ap.parse_args(argv)

    files, datasets, problems, skipped = audit(a.dir, expected=None if a.no_expected else EXPECTED)
    pd.set_option("display.width", 220)
    if len(datasets):
        print("Test sets (reference rows of each dataset; identical = every file has the same "
              "(anchor, node, y_true) set):")
        show = datasets.assign(prevalence=datasets["prevalence"].map("{:.4%}".format),
                               anchors=datasets.apply(lambda r: f"{r.anchor_min}-{r.anchor_max} ({r.n_anchors})", axis=1))
        print(show[["dataset", "files", "n_rows", "n_pos", "prevalence", "anchors", "identical"]]
              .to_string(index=False))
        print("\nCold-start share, % of test rows with has_history == False (dataset, task, K x run_tag):")
        print(cold_start_table(files).to_string(na_rep="-"))
    spread = cold_start_disagreements(files) if len(files) else []
    if spread:
        print(f"\n[warn] files of one (dataset, tag, K, task) cell disagree on the cold-start share: {spread[:5]}"
              f"{' ...' if len(spread) > 5 else ''}")
    if skipped:
        print(f"\n[warn] skipped {len(skipped)} file(s) with an unrecognised name: {skipped[:5]}"
              f"{' ...' if len(skipped) > 5 else ''}")
    if problems:
        print(f"\nAUDIT FAILED: {len(problems)} problem(s)")
        for p in problems[:50]:
            print(f"  - {p}")
        if len(problems) > 50:
            print(f"  ... and {len(problems) - 50} more")
        return 1
    print(f"\nAUDIT OK: {len(files)} files, {len(datasets)} dataset(s), identical test sets within each dataset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
