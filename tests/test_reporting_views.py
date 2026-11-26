# Checks for the reporting layer of the anchor-tile revision (synthetic files only). Plain asserts: runs
# under pytest or directly, from anywhere (it locates the repo root itself) with the SPaRTA_env interpreter:
#   /Users/brunodeprez/anaconda3/envs/SPaRTA_env/bin/python tests/test_reporting_views.py
#
# What is verified
#   1. summary.csv   scripts/collect_results.py writes the columns of the contract in order, with the view
#                    mapping (baselines+nowcast -> snapshot, baselines+forecast -> stacked, local+forecast ->
#                    snapshot, timeseries|cnnseq -> sequence, gnn -> graph), model display names
#                    (NeuralNetwork -> MLP, no 'Local ' prefix) and no K / task gaps.
#   2. test sets     N_TEST / N_POS / COLD_SHARE / PREVALENCE come from the predictions parquet; the
#                    Precision[0] fallback only without a parquet; a parquet without has_history gives an empty
#                    COLD_SHARE and a printed warning; leftover static dumps are reported, not collected.
#   3. extra metrics extra_metrics.py uses the same model / view naming and skips stale tables.
#   4. stale cells   missing_predictions.scan counts a parquet without has_history (or none) as missing.
#   5. audit         scripts/audit_test_sets.py passes on identical test sets and fails (non-zero exit) on a
#                    different row, a flipped label, a duplicated row, a missing has_history, a wrong replay
#                    count or an empty directory; it reports the cold-start share per task x K.
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import xgboost  # noqa: F401  (import BEFORE torch: OpenMP clash segfaults otherwise)

import contextlib
import io
import tempfile

import numpy as np
import pandas as pd

CONTRACT_COLUMNS = ["dataset", "run_tag", "K", "task", "model", "view", "split", "AUC_PR", "AUC_ROC",
                    "PREVALENCE", "N_TEST", "N_POS", "COLD_SHARE", "neighbourhood_order"]
_DUMP = "Model: {m}\nAUC PR: {pr}\nAUC ROC: 0.9\nPrecision: [0.25 0.5]\n"


def _dump(model, pr=0.3):
    return _DUMP.format(m=model, pr=pr)


def _write(dirname, fname, text):
    with open(os.path.join(dirname, fname), "w") as fh:
        fh.write(text)


def _rows(n=40, seed=0, n_anchors=2, pos_every=10):
    """A synthetic test set: (anchor, node, y_true) with a positive every `pos_every` rows."""
    rng = np.random.default_rng(seed)
    anchor = np.repeat(np.arange(5, 5 + n_anchors), n // n_anchors)
    node = np.array([f"acc{k}" for k in range(n)])
    y = (np.arange(n) % pos_every == 0).astype(np.int8)
    return pd.DataFrame({"y_true": y, "anchor": anchor.astype(np.int32), "node": node}), rng


def _write_pred(dirname, fname, rows, models=("LSTM",), history=None, shuffle_seed=None, seed=0):
    """A predictions parquet as evaluation.save_predictions lays it out: y_true, anchor, node,
    [has_history], score_<model>. `history` = None writes an OLD table (no has_history column)."""
    df = rows.copy()
    rng = np.random.default_rng(seed)
    if history is not None:
        df.insert(3, "has_history", np.asarray(history, dtype=bool))
    for m in models:
        df[f"score_{m}"] = rng.random(len(df)) + 0.5 * df["y_true"].to_numpy()
    if shuffle_seed is not None:
        df = df.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)
    df.to_parquet(os.path.join(dirname, fname), index=False)


# --------------------------------------------------------------------------------------- 1. summary.csv
def test_summary_schema_views_and_names():
    from scripts import collect_results as cr
    files = {
        "HI-Small_d1_echo3_K7_nowcast_baselines.txt": ["XGBoost", "NeuralNetwork", "IsolationForest"],
        "HI-Small_d1_echo3_K7_forecast_baselines.txt": ["XGBoost", "NeuralNetwork", "IsolationForest"],
        "HI-Small_d1_echo3_K7_forecast_local.txt": ["XGBoost", "NeuralNetwork", "IsolationForest"],
        "HI-Small_d1_echo3_K7_nowcast_timeseries.txt": ["LSTM", "Transformer"],
        "HI-Small_d1_echo3_K7_forecast_cnnseq.txt": ["CNN-LSTM", "CNN-Transformer"],
        "HI-Small_d1_echo3_K7_nowcast_gnn.txt": ["GraphSAGE-1L", "GraphSAGE-2L"],
        "HI-Small_d1_echo3_o1_K7_nowcast_baselines_XGBoost.txt": ["XGBoost"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        for fname, models in files.items():
            _write(tmp, fname, "\n".join(_dump(m) for m in models))
        with contextlib.redirect_stdout(io.StringIO()):
            df, unparsed = cr.collect(exp_dir=tmp, pred_dir=os.path.join(tmp, "none"))
        out = os.path.join(tmp, "summary.csv")
        df.to_csv(out, index=False)
        back = pd.read_csv(out)
    assert unparsed == [] and list(df.columns) == CONTRACT_COLUMNS
    assert list(back.columns) == CONTRACT_COLUMNS
    assert str(df["K"].dtype).startswith("int") and not df["task"].isna().any()
    assert set(df["model"]) == {"XGBoost", "MLP", "IsolationForest", "LSTM", "Transformer",
                                "CNN-LSTM", "CNN-Transformer", "GraphSAGE-1L", "GraphSAGE-2L"}
    assert not df["model"].str.startswith("Local").any()
    assert not df["model"].isin(["NN", "NeuralNetwork", "LogisticRegression"]).any()

    def view(model):
        sel = df[(df["run_tag"] == "d1_echo3") & (df["model"] == model)]
        return sorted(zip(sel["task"], sel["view"]))

    assert view("XGBoost") == [("forecast", "snapshot"), ("forecast", "stacked"), ("nowcast", "snapshot")]
    assert view("MLP") == [("forecast", "snapshot"), ("forecast", "stacked"), ("nowcast", "snapshot")]
    assert view("LSTM") == [("nowcast", "sequence")]
    assert view("CNN-Transformer") == [("forecast", "sequence")]
    assert view("GraphSAGE-2L") == [("nowcast", "graph")]
    assert set(df["view"]) == {"snapshot", "stacked", "sequence", "graph"}
    # the local view and the window baseline of the same forecast cell are two rows, not one overwritten
    xgb = df[(df["model"] == "XGBoost") & (df["task"] == "forecast") & (df["neighbourhood_order"] == 2)]
    assert sorted(xgb["view"]) == ["snapshot", "stacked"]
    o1 = df[df["neighbourhood_order"] == 1]
    assert list(o1["run_tag"]) == ["d1_echo3_o1"] and list(o1["view"]) == ["snapshot"]

    assert cr.view_of("baselines", "nowcast") == "snapshot" and cr.view_of("baselines", "forecast") == "stacked"
    assert cr.view_of("local", "forecast") == "snapshot" and cr.view_of("gnn", "nowcast") == "graph"
    assert cr.view_of("timeseries", "forecast") == "sequence" and cr.view_of("cnnseq", "nowcast") == "sequence"
    assert cr.display_model("NeuralNetwork") == "MLP" and cr.display_model("XGBoost") == "XGBoost"


def test_per_model_fanout_and_combined_dump_collapse():
    from scripts import collect_results as cr
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "A_d1_echo3_K3_nowcast_baselines_XGBoost.txt", _dump("XGBoost", 0.4))
        _write(tmp, "A_d1_echo3_K3_nowcast_baselines.txt", _dump("XGBoost", 0.4) + _dump("NeuralNetwork", 0.2))
        with contextlib.redirect_stdout(io.StringIO()):
            df, _ = cr.collect(exp_dir=tmp, pred_dir=os.path.join(tmp, "none"))
    assert sorted(df["model"]) == ["MLP", "XGBoost"]


# ------------------------------------------------------------------------------------- 2. test sets
def test_test_set_columns_come_from_the_predictions():
    from scripts import collect_results as cr
    rows, _ = _rows(n=40, pos_every=10)                              # 4 positives of 40 -> prevalence 0.1
    history = np.arange(40) % 4 != 0                                 # 10 of 40 rows cold -> 0.25
    with tempfile.TemporaryDirectory() as tmp:
        exp, pred = os.path.join(tmp, "exp"), os.path.join(tmp, "pred")
        os.makedirs(exp), os.makedirs(pred)
        _write(exp, "A_d1_echo3_K3_nowcast_timeseries.txt", _dump("LSTM"))           # parquet with has_history
        _write_pred(pred, "A_d1_echo3_K3_nowcast_timeseries.parquet", rows, history=history)
        _write(exp, "A_d1_echo3_K3_forecast_timeseries.txt", _dump("LSTM"))          # OLD parquet: no has_history
        _write_pred(pred, "A_d1_echo3_K3_forecast_timeseries.parquet", rows, history=None)
        _write(exp, "A_d1_echo3_K7_nowcast_timeseries.txt", _dump("LSTM"))           # no parquet at all
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            df, _ = cr.collect(exp_dir=exp, pred_dir=pred)
        csv = os.path.join(tmp, "s.csv")
        df.to_csv(csv, index=False)
        raw = open(csv).read()
    log = out.getvalue()
    ok = df[(df["K"] == 3) & (df["task"] == "nowcast")].iloc[0]
    assert ok["N_TEST"] == 40 and ok["N_POS"] == 4
    assert np.isclose(ok["PREVALENCE"], 0.1) and np.isclose(ok["COLD_SHARE"], 0.25)   # NOT the dump's 0.25 Precision[0]
    old = df[(df["K"] == 3) & (df["task"] == "forecast")].iloc[0]
    assert old["N_TEST"] == 40 and np.isnan(old["COLD_SHARE"])                         # stale table: counts yes, cold share no
    assert "has_history" in log and "old label definition" in log                     # ... and a warning
    none = df[df["K"] == 7].iloc[0]
    assert pd.isna(none["N_TEST"]) and pd.isna(none["N_POS"]) and np.isnan(none["COLD_SHARE"])
    assert np.isclose(none["PREVALENCE"], 0.25)                                       # fallback: Precision[0]
    assert "no predictions table" in log
    assert ",40," in raw and "40.0" not in raw                                        # integer counts in the CSV


def test_leftover_static_dumps_are_reported_not_collected():
    from scripts import collect_results as cr
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, "HI-Small_features_XGBoost.txt", "AUC ROC: 0.8\nAUC PR: 0.4\n")
        _write(tmp, "HI-Small_CNN.txt", _dump("CNN"))
        _write(tmp, "HI-Small_HPT_features_XGBoost.txt", "best params only\n")
        _write(tmp, "A_d1_echo3_K3_nowcast_baselines.txt", _dump("XGBoost"))
        with contextlib.redirect_stdout(io.StringIO()):
            df, unparsed = cr.collect(exp_dir=tmp, pred_dir=os.path.join(tmp, "none"))
    assert list(df["dataset"]) == ["A"]
    assert sorted(unparsed) == ["HI-Small_CNN.txt", "HI-Small_features_XGBoost.txt"]


# ---------------------------------------------------------------------------------- 3. extra metrics
def test_extra_metrics_uses_the_summary_naming_and_skips_stale_tables():
    from scripts import extra_metrics as em
    from src.methods import evaluation
    assert em.describe("A_d1_echo3_K3_nowcast_baselines.parquet") == ("A", "d1_echo3", 3, "nowcast", "snapshot", 2)
    assert em.describe("A_d1_echo3_K3_forecast_baselines_XGBoost.parquet")[4] == "stacked"
    assert em.describe("A_d1_echo3_o1_K3_forecast_local.parquet") == ("A", "d1_echo3_o1", 3, "forecast", "snapshot", 1)
    assert em.describe("A_d1_echo3_K3_nowcast_gnn.parquet")[4] == "graph"
    assert em.describe("A_features.parquet") is None
    rows, _ = _rows(n=60, pos_every=6)
    history = np.ones(60, dtype=bool)
    old_dir, old_out = evaluation.PRED_DIR, em.OUT_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            evaluation.PRED_DIR, em.OUT_PATH = tmp, os.path.join(tmp, "extra.csv")
            _write_pred(tmp, "A_d1_echo3_K3_nowcast_baselines.parquet", rows,
                        models=("XGBoost", "NeuralNetwork"), history=history)
            _write_pred(tmp, "A_d1_echo3_K3_forecast_local.parquet", rows, models=("XGBoost",), history=history)
            _write_pred(tmp, "A_d1_echo3_K3_nowcast_timeseries.parquet", rows, models=("LSTM",), history=None)  # stale
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                em.main(ks=[5], fracs=[], r_precision=False)
            df = pd.read_csv(em.OUT_PATH)
    finally:
        evaluation.PRED_DIR, em.OUT_PATH = old_dir, old_out
    assert sorted(zip(df["model"], df["task"], df["view"])) == [
        ("MLP", "nowcast", "snapshot"), ("XGBoost", "forecast", "snapshot"), ("XGBoost", "nowcast", "snapshot")]
    assert "P@5" in df.columns and set(df["n_test"]) == {60}
    assert "without has_history" in out.getvalue()                      # the stale LSTM table was skipped, loudly


# ---------------------------------------------------------------------------------------- 4. stale cells
def test_missing_predictions_counts_stale_and_absent_tables_as_missing():
    from scripts import missing_predictions as mp
    rows, _ = _rows()
    with tempfile.TemporaryDirectory() as tmp:
        exp, pred = os.path.join(tmp, "exp"), os.path.join(tmp, "pred")
        os.makedirs(exp), os.makedirs(pred)
        for k in (3, 5, 7):
            _write(exp, f"A_d1_echo3_K{k}_nowcast_timeseries.txt", _dump("LSTM"))
        _write(exp, "A_d1_echo3_o1_K3_nowcast_baselines.txt", _dump("XGBoost"))
        _write(exp, "A_features_XGBoost.txt", _dump("XGBoost"))                       # static leftover: no family
        _write_pred(pred, "A_d1_echo3_K3_nowcast_timeseries.parquet", rows, history=np.ones(len(rows)))   # fine
        _write_pred(pred, "A_d1_echo3_K5_nowcast_timeseries.parquet", rows, history=None)                  # stale
        _write_pred(pred, "A_d1_echo3_o1_K3_nowcast_baselines.parquet", rows, history=np.ones(len(rows)))
        total, missing, stale = mp.scan(exp, pred)
        assert mp.has_history_column(os.path.join(pred, "A_d1_echo3_K3_nowcast_timeseries.parquet"))
        assert not mp.has_history_column(os.path.join(pred, "A_d1_echo3_K5_nowcast_timeseries.parquet"))
    fam = "LSTM/Transformer"
    assert len(total[fam]) == 3
    assert missing[fam] == {"A_d1_echo3_K5_nowcast_timeseries.parquet", "A_d1_echo3_K7_nowcast_timeseries.parquet"}
    assert stale[fam] == {"A_d1_echo3_K5_nowcast_timeseries.parquet"}               # absent K7 is missing, not stale
    assert len(total["window baselines [order 1]"]) == 1 and not missing["window baselines [order 1]"]
    assert not any("static" in k for k in total)


# --------------------------------------------------------------------------------------------- 5. audit
def _audit_dir(tmp, mutate=None):
    """Two datasets, several files each, all sharing one test set per dataset (rows shuffled differently)."""
    rows_a, _ = _rows(n=40, seed=1)
    rows_b, _ = _rows(n=24, seed=2, pos_every=8)
    cold = np.arange(40) % 4 != 0                                  # 25% cold
    specs = [
        ("HI-Small_d1_echo3_K3_nowcast_timeseries_LSTM.parquet", rows_a, ("LSTM",), cold, 11),
        ("HI-Small_d1_echo3_K3_forecast_baselines.parquet", rows_a, ("XGBoost", "NeuralNetwork"), cold, 12),
        ("HI-Small_d1_echo7_K7_forecast_local.parquet", rows_a, ("XGBoost",), np.arange(40) % 2 == 0, 13),
        ("HI-Small_d1_echo3_o1_K3_nowcast_baselines.parquet", rows_a, ("XGBoost",), cold, 14),
        ("AMLSim_d1_echo3_K3_nowcast_gnn.parquet", rows_b, ("GraphSAGE-1L",), np.ones(24, dtype=bool), 15),
        ("AMLSim_d1_w1_K3_forecast_cnnseq.parquet", rows_b, ("CNN-LSTM",), np.ones(24, dtype=bool), 16),
    ]
    for name, rows, models, hist, seed in specs:
        _write_pred(tmp, name, rows, models=models, history=hist, shuffle_seed=seed)
    if mutate:
        mutate(tmp)


def _read(tmp, name):
    return pd.read_parquet(os.path.join(tmp, name))


def _audit(tmp, **kw):
    from scripts import audit_test_sets as at
    return at.audit(tmp, **kw)


def test_audit_passes_on_identical_test_sets_and_reports_cold_starts():
    from scripts import audit_test_sets as at
    with tempfile.TemporaryDirectory() as tmp:
        _audit_dir(tmp)
        files, datasets, problems, skipped = _audit(tmp, expected={"HI-Small": (40, 4, 5, 6), "AMLSim": (24, 3, 5, 6)})
        assert problems == [] and skipped == []
        assert len(files) == 6 and set(files["dataset"]) == {"HI-Small", "AMLSim"}
        d = datasets.set_index("dataset")
        assert d.loc["HI-Small", "n_rows"] == 40 and d.loc["HI-Small", "n_pos"] == 4
        assert np.isclose(d.loc["HI-Small", "prevalence"], 0.1) and d.loc["HI-Small", "n_anchors"] == 2
        assert d.loc["AMLSim", "n_rows"] == 24 and d.loc["AMLSim", "n_pos"] == 3
        assert d["identical"].all() and d.loc["HI-Small", "files"] == 4
        cold = at.cold_start_table(files)
        assert np.isclose(cold.loc[("HI-Small", "nowcast", 3), "d1_echo3"], 25.0)
        assert np.isclose(cold.loc[("HI-Small", "forecast", 7), "d1_echo7"], 50.0)
        assert np.isclose(cold.loc[("AMLSim", "forecast", 3), "d1_w1"], 0.0)
        assert at.cold_start_disagreements(files) == []
        # a stray file with an unrecognised name is reported, not failed
        _write_pred(tmp, "HI-Small_features.parquet", _rows()[0], history=None)
        _, _, problems, skipped = _audit(tmp, expected=None)
        assert problems == [] and skipped == ["HI-Small_features.parquet"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert at.main(["--dir", tmp, "--no-expected"]) == 0
        assert "AUDIT OK" in out.getvalue() and "25.0" in out.getvalue()


def test_audit_fails_on_a_different_row_label_or_duplicate():
    from scripts import audit_test_sets as at

    def drop_row(tmp):
        n = "HI-Small_d1_echo3_K3_forecast_baselines.parquet"
        _read(tmp, n).iloc[1:].to_parquet(os.path.join(tmp, n), index=False)

    def flip_label(tmp):
        n = "HI-Small_d1_echo7_K7_forecast_local.parquet"
        df = _read(tmp, n)
        df.loc[df["node"] == "acc1", "y_true"] = 1
        df.to_parquet(os.path.join(tmp, n), index=False)

    def other_node(tmp):
        n = "AMLSim_d1_w1_K3_forecast_cnnseq.parquet"
        df = _read(tmp, n)
        df.loc[0, "node"] = "someone_else"
        df.to_parquet(os.path.join(tmp, n), index=False)

    def duplicate(tmp):
        n = "HI-Small_d1_echo3_o1_K3_nowcast_baselines.parquet"
        df = _read(tmp, n)
        pd.concat([df, df.iloc[:1]]).to_parquet(os.path.join(tmp, n), index=False)

    for mutate, needle in [(drop_row, "rows only in the reference"), (flip_label, "1 label conflicts"),
                           (other_node, "1 only here"), (duplicate, "duplicated")]:
        with tempfile.TemporaryDirectory() as tmp:
            _audit_dir(tmp, mutate)
            _, datasets, problems, _ = _audit(tmp, expected=None)
            assert problems and any(needle in p for p in problems), (mutate.__name__, problems)
            assert not datasets["identical"].all()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = at.main(["--dir", tmp, "--no-expected"])
            assert rc == 1 and "AUDIT FAILED" in out.getvalue(), mutate.__name__


def test_audit_fails_without_has_history_and_on_wrong_counts():
    from scripts import audit_test_sets as at
    with tempfile.TemporaryDirectory() as tmp:
        _audit_dir(tmp)
        name = "HI-Small_d1_echo3_K3_forecast_baselines.parquet"
        _read(tmp, name).drop(columns="has_history").to_parquet(os.path.join(tmp, name), index=False)
        files, _, problems, _ = _audit(tmp, expected=None)
        assert len(problems) == 1 and "has_history" in problems[0] and name in problems[0]
        assert np.isnan(files.loc[files["K"] == 3, "cold_share"]).any()
        with contextlib.redirect_stdout(io.StringIO()):
            assert at.main(["--dir", tmp, "--no-expected"]) == 1
    with tempfile.TemporaryDirectory() as tmp:
        _audit_dir(tmp)
        _, _, problems, _ = _audit(tmp, expected={"HI-Small": (39167, 265, 38, 38)})     # the replay says otherwise
        assert len(problems) == 1 and "expects 39167 / 265 / 38-38" in problems[0]
        with contextlib.redirect_stdout(io.StringIO()):
            assert at.main(["--dir", tmp]) == 1             # default EXPECTED knows no 'HI-Small' of 40 rows
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            assert at.main(["--dir", tmp]) == 1              # nothing to audit is a failure, not a pass
        _, _, problems, _ = _audit(tmp)
        assert any("no recognised" in p for p in problems)


def test_audit_warns_when_files_of_one_cell_disagree_on_cold_starts():
    from scripts import audit_test_sets as at
    rows, _ = _rows()
    with tempfile.TemporaryDirectory() as tmp:
        _write_pred(tmp, "A_d1_echo3_K3_nowcast_timeseries.parquet", rows, history=np.ones(len(rows)))
        _write_pred(tmp, "A_d1_echo3_K3_nowcast_baselines.parquet", rows, history=np.arange(len(rows)) % 2 == 0)
        files, _, problems, _ = _audit(tmp, expected=None)
        assert problems == []                                        # not a failure ...
        assert at.cold_start_disagreements(files) == [("A", "d1_echo3", 3, "nowcast")]     # ... but flagged
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert at.main(["--dir", tmp, "--no-expected"]) == 0
        assert "disagree on the cold-start share" in out.getvalue()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} checks passed")
