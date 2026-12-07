# Aggregate every model's metrics into one tidy long-format table for the
# "effect of timing parameters" analysis. Walks results/experiments/ for metric dumps from
# experiment_LSTM.py / experiment_CNN_LSTM.py / experiment_baseline.py / experiment_GNN.py
# and writes results/experiments/summary.csv with one row per
# (dataset, run_tag, K, task, model, view, split).
#
# Run from the repo root: python scripts/collect_results.py
#
# Filename conventions parsed (set by the experiment scripts, unchanged):
#   {type}_{tag}_K{K}_{task}_{timeseries|cnnseq|baselines|local|stacked|gnn}[_<models>].txt   (write_metrics
#   blocks; cnnseq = the CNN->LSTM/Transformer models of experiment_CNN_LSTM.py; local =
#   experiment_baseline.py's SPARTA_BASELINE_VIEW=local; stacked = SPARTA_BASELINE_VIEW=stacked, the
#   nowcast baselines on all K steps flattened; gnn = the GraphSAGE-1L / GraphSAGE-2L
#   models of experiment_GNN.py)
# where tag matches <g><step>_(echo<days>|w<width>)[_o<order>] with g the time_type initial
# (d=days, h=hours, ...), e.g. d1_echo3 / d2_w3 / h6_echo1.
#
# summary.csv columns, in this order (W7's notebook reads them by name):
#   dataset, run_tag, K, task, model, view, split, AUC_PR, AUC_ROC, PREVALENCE, N_TEST, N_POS,
#   COLD_SHARE, neighbourhood_order
# K is an int and task is nowcast|forecast on every row (the aggregated/static family no longer
# exists). The naming is a DISPLAY layer: file names, study names and the kind infixes are not touched.
#   model  base name: XGBoost, MLP (the 'NeuralNetwork' blocks), IsolationForest, LSTM, Transformer,
#          CNN-LSTM, CNN-Transformer, GraphSAGE-1L, GraphSAGE-2L. No 'Local ' prefix: what the
#          local-view baselines see is the `view` column.
#   view   what the model reads, derived from (file kind, task): baselines+nowcast -> snapshot,
#          baselines+forecast -> stacked (all K steps flattened), local+forecast -> snapshot (the
#          last step only), stacked+nowcast -> stacked (all K steps flattened, like the forecast window
#          baselines), timeseries|cnnseq -> sequence, gnn -> graph.
#   N_TEST, N_POS, COLD_SHARE  from results/predictions/<same basename>.parquet (y_true,
#          has_history): test rows, positives among them, share of rows with NO observed history in
#          the K-step window (has_history == False). PREVALENCE = N_POS / N_TEST, the AUC-PR of a
#          no-skill ranker; only when that parquet is missing does it fall back to the first entry
#          of the dump's Precision array (N_TEST / N_POS stay empty then). A parquet written before
#          has_history existed (old label definition) leaves COLD_SHARE empty and is warned about.
#
# NEIGHBOURHOOD ORDER. The first-order baseline (SPARTA_ORDER=1) carries an `_o1` infix in the tag
# (d1_echo3_o1, before _K). Order-2 names have no infix, so every existing file parses exactly as
# before. The `neighbourhood_order` column (appended LAST, so positional readers are unaffected) is
# 2 or 1; `run_tag` keeps the full tag incl. `_o1`, so a consumer that ignores the column sees
# first-order rows as separate tags instead of silently mixing them into the order-2 groups. The two
# orders pair on (dataset, base tag, K, task, model, view).
import os
import sys
DIR = "./"
os.chdir(DIR)
sys.path.append(DIR)

import re
import glob
import pandas as pd
import pyarrow.parquet as pq

EXP_DIR = "results/experiments"
PRED_DIR = "results/predictions"        # = evaluation.PRED_DIR (not imported: keep this script light)
OUT_PATH = os.path.join(EXP_DIR, "summary.csv")

COLUMNS = ["dataset", "run_tag", "K", "task", "model", "view", "split", "AUC_PR", "AUC_ROC",
           "PREVALENCE", "N_TEST", "N_POS", "COLD_SHARE", "neighbourhood_order"]

# {type}_{tag}_K{K}_{task}_{kind}[_<models>].txt — tag has the fixed <g><step>_(echo<d>|w<w>)
# shape (g = run_tag's time_type initial: d, h, ...), so the non-greedy {type} can't swallow it.
# type may contain hyphens (HI-Small) but no '_'. The optional trailing _<models> group is the
# per-model/per-arch fan-out suffix (experiment_baseline.py with SPARTA_BASELINE_MODELS, or
# experiment_LSTM.py with SPARTA_SEQ_MODELS): per-model/per-arch tasks write e.g.
# ..._baselines_XGBoost.txt / ..._baselines_NeuralNetwork-IsolationForest.txt /
# ..._timeseries_LSTM.txt. It is purely for filename uniqueness; the actual model names come
# from the 'Model:' blocks inside.
# The tag may end in the neighbourhood-order infix _o<order> (order 1 only; see run_tag). It sits
# BEFORE _K, so it can never be mistaken for the trailing _<models> fan-out group.
DYNAMIC_RE = re.compile(
    r"^(?P<type>.+?)_(?P<tag>[a-z]\d+_(?:echo\d+|w\d+)(?:_o(?P<order>\d+))?)_K(?P<K>\d+)_"
    r"(?P<task>nowcast|forecast)_(?P<kind>timeseries|cnnseq|baselines|local|stacked|gnn)"
    r"(?:_(?P<models>[A-Za-z][A-Za-z-]*))?\.txt$"
)
_PR = re.compile(r"AUC PR:\s*([0-9.eE+\-]+)")
_ROC = re.compile(r"AUC ROC:\s*([0-9.eE+\-]+)")
# First entry of the dumped Precision array = precision at the lowest threshold (everything predicted
# positive) = positive rate of the test set = the AUC-PR of a no-skill classifier. numpy truncates the
# middle of the array when printing, never its first element.
_PREC0 = re.compile(r"^Precision:\s*\[\s*([0-9.eE+\-]+)", re.MULTILINE)

DISPLAY_MODEL = {"NeuralNetwork": "MLP"}


def _f(m):
    """Float from a regex match, or None."""
    return float(m.group(1)) if m else None


def display_model(name):
    """Model name as shown in summary.csv: the 'Model:' block name, with NeuralNetwork -> MLP."""
    return DISPLAY_MODEL.get(name, name)


def view_of(kind, task):
    """What the model reads, from the metrics file's kind infix and its task (see the header)."""
    if kind == "baselines":
        return "snapshot" if task == "nowcast" else "stacked"
    if kind == "local":
        return "snapshot"                   # the local view: the last window step only
    if kind == "stacked":
        return "stacked"                    # nowcast baselines on all K steps flattened
    if kind in ("timeseries", "cnnseq"):
        return "sequence"
    if kind == "gnn":
        return "graph"
    raise ValueError(f"unknown result kind {kind!r}")


def parse_write_metrics(text):
    """Per-model (AUC_PR, AUC_ROC, prevalence) from an evaluation.write_metrics dump — one block per
    'Model:' line. Returns {model_name: (aucpr, aucroc, prevalence)}; prevalence is the test positive
    rate (the no-skill AUC-PR), None if the dump has no Precision line."""
    out = {}
    blocks = re.split(r"^Model:\s*", text, flags=re.MULTILINE)
    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        name = blk.splitlines()[0].strip()
        out[name] = (_f(_PR.search(blk)), _f(_ROC.search(blk)), _f(_PREC0.search(blk)))
    return out


def prediction_stats(path):
    """{n_test, n_pos, cold_share} of a predictions parquet (y_true, has_history), read column-wise.
    None when the file does not exist; cold_share is None when the table predates has_history
    (written under the old label definition)."""
    if not os.path.exists(path):
        return None
    names = pq.read_schema(path).names
    df = pd.read_parquet(path, columns=[c for c in ("y_true", "has_history") if c in names])
    cold = float((~df["has_history"].astype(bool)).mean()) if "has_history" in df.columns and len(df) else None
    return {"n_test": len(df), "n_pos": int(df["y_true"].sum()), "cold_share": cold}


def _warn_list(msg, names, show=3):
    head = ", ".join(names[:show]) + (", ..." if len(names) > show else "")
    print(f"[warn] {len(names)} {msg}: {head}")


def collect(exp_dir=None, pred_dir=None):
    """(summary DataFrame, unparsed file names); warnings about predictions tables are printed."""
    exp_dir = EXP_DIR if exp_dir is None else exp_dir
    pred_dir = PRED_DIR if pred_dir is None else pred_dir
    rows = []
    unparsed, no_pred, no_hist = [], [], []

    for path in sorted(glob.glob(os.path.join(exp_dir, "*.txt"))):
        fname = os.path.basename(path)
        with open(path) as fh:
            text = fh.read()

        m = DYNAMIC_RE.match(fname)
        if not m:
            # anything else (e.g. a leftover static dump from before the aggregated family was
            # removed) is not a result of this pipeline: skip it quietly unless it looks like one
            if _PR.search(text):
                unparsed.append(fname)
            continue

        # LSTM/baseline/GNN: multi-model write_metrics dump, scored on the test band.
        order = int(m["order"]) if m["order"] else 2
        view = view_of(m["kind"], m["task"])
        pred_name = fname[:-len(".txt")] + ".parquet"
        stats = prediction_stats(os.path.join(pred_dir, pred_name))
        if stats is None:
            no_pred.append(pred_name)
        elif stats["cold_share"] is None:
            no_hist.append(pred_name)
        for model, (pr, roc, prec0) in parse_write_metrics(text).items():
            if stats is not None:
                n_test, n_pos, cold = stats["n_test"], stats["n_pos"], stats["cold_share"]
                prev = n_pos / n_test if n_test else None
            else:
                n_test = n_pos = cold = None
                prev = prec0                    # fallback: positive rate from the dumped Precision[0]
            rows.append(dict(dataset=m["type"], run_tag=m["tag"], K=int(m["K"]), task=m["task"],
                             model=display_model(model), view=view, split="test",
                             AUC_PR=pr, AUC_ROC=roc, PREVALENCE=prev, N_TEST=n_test, N_POS=n_pos,
                             COLD_SHARE=cold, neighbourhood_order=order))

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["K"] = df["K"].astype(int)
    df["N_TEST"] = df["N_TEST"].astype("Int64")         # blank (not '39330.0') in the CSV when unknown
    df["N_POS"] = df["N_POS"].astype("Int64")
    # A per-model baseline fan-out and a combined all-models run of the same combo produce the
    # same (dataset, run_tag, K, task, model, view) metrics in two files; keep one so it isn't
    # counted twice. keep="last" is arbitrary — they are identical (same seed, same code). The order
    # is in the key so a first-order cell can never displace its order-2 counterpart.
    df = df.drop_duplicates(subset=["dataset", "run_tag", "K", "task", "model", "view", "split",
                                    "neighbourhood_order"], keep="last")
    df = df.sort_values(["dataset", "run_tag", "task", "K", "model", "view"]).reset_index(drop=True)

    if no_pred:
        _warn_list("metrics dump(s) have no predictions table (N_TEST/N_POS/COLD_SHARE empty, "
                   "PREVALENCE from the dump's Precision[0])", no_pred)
    if no_hist:
        _warn_list("predictions table(s) have no has_history column (old label definition; COLD_SHARE "
                   "empty — rerun the cell)", no_hist)
    return df, unparsed


def _n(x):
    return "?" if pd.isna(x) else f"{int(x)}"


if __name__ == "__main__":
    os.makedirs(EXP_DIR, exist_ok=True)
    df, unparsed = collect()
    df.to_csv(OUT_PATH, index=False)

    print(f"Wrote {len(df)} rows -> {OUT_PATH}")
    if len(df):
        # Coverage at a glance: which (dataset, tag, task) combos produced results, so gaps
        # (e.g. infeasible large-K cells that raised in temporal_split) are visible.
        print("\nCombos present (dataset | run_tag | task | K values):")
        for (ds, tag, task), g in df.groupby(["dataset", "run_tag", "task"]):
            print(f"  {ds:10s} | {tag:12s} | {task:8s} | K={sorted(int(k) for k in g['K'].unique())}")
        # One best row per view: the views are different input families, and the test sets are the
        # same tile rows for all of them, so the context printed is N_POS / N_TEST (no-skill AUC-PR
        # = prevalence) and the lift over it.
        print("\nTop AUC-PR per dataset, order and view (lift = AUC-PR / prevalence):")
        scored = df.dropna(subset=["AUC_PR"])
        for (ds, order, view), g in scored.groupby(["dataset", "neighbourhood_order", "view"]):
            best = g.loc[g["AUC_PR"].idxmax()]
            prev = best["PREVALENCE"]
            lift = f"{best['AUC_PR'] / prev:.1f}x" if pd.notna(prev) and prev > 0 else "?"
            print(f"  {ds:10s} | order {order} | {view:8s} | {best['model']:16s} | {best['run_tag']}"
                  f" K={best['K']} {best['task']:8s} | AUC-PR={best['AUC_PR']:.4f} | "
                  f"N_POS={_n(best['N_POS'])}/N_TEST={_n(best['N_TEST'])} lift={lift}")
    if unparsed:
        print(f"\n[warn] {len(unparsed)} result file(s) had an AUC line but didn't match a "
              f"known naming pattern (skipped; leftovers of the removed static family?): {unparsed}")
