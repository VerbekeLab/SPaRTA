# SPaRTA — Snapshots for Pattern Recognition in Time-variant Adjacency matrices

Research code for the SPaRTA paper (Deprez, Verdonck, Verbeke). Builds 3×3 ego-network
"pictures" from financial transaction graphs and trains classifiers (XGBoost, MLP, IsolationForest,
LSTM, Transformer, CNN-LSTM / CNN-Transformer, GraphSAGE) to flag money-laundering accounts. The
construction is time-windowed (snapshots on a grid) with optional exponential time-decay ("echo").
There is **no** static (aggregated) pipeline and no VGG16 picture track any more: both were removed
in the anchor-label revision, so every model of a dataset is scored on the same temporal test rows.

## Where things live

- **Dataset loaders** — [src/data/utils/AMLWorld.py](src/data/utils/AMLWorld.py),
  [AMLSim.py](src/data/utils/AMLSim.py), [Tide.py](src/data/utils/Tide.py). Loader
  contract: read raw CSVs from `data/<DatasetName>/`, rename to the canonical schema
  `{from_account, to_account, timestamp, amount, is_laundering}`, drop self-loops,
  convert `amount` to USD, parse `timestamp` to `datetime64[ns]`, and return a
  DataFrame. Add a new dataset by mirroring an existing loader and wiring it into
  `load_transactions` in [src/data/network_data_loader.py](src/data/network_data_loader.py:11).
- **Network construction** — [src/data/network_data_loader.py](src/data/network_data_loader.py):
  `window_graph` (the feature graph of one snapshot on the echo / width window: edge aggregation + echo
  decay, no labels), `tile_labels` (the snapshot's row set and labels from its tile, see "Node labels"),
  `_window_network` (both, plus the window-contains-tile guard) and the lazy generator
  `construct_network_time_iter` (one `(G, labels)` per snapshot). Time-windowing helpers
  (`define_dates`, `get_time_delta`, `tile_bounds`) live in [src/data/utils/dates.py](src/data/utils/dates.py).
- **GARG-AML / SPaRTA measures** — 3×3 block-density measures in
  [src/methods/utils/measure_functions.py](src/methods/utils/measure_functions.py)
  and per-node assembly in [src/methods/neighbourhood_picture.py](src/methods/neighbourhood_picture.py)
  (`gargaml_node_measures`, `transaction_measures`, `node_measures`).
  Neighbourhood selection in [src/methods/utils/neighbourhood_functions.py](src/methods/utils/neighbourhood_functions.py).
- **Feature extraction entry point** — [src/methods/measure_calculation.py](src/methods/measure_calculation.py)
  (`__main__`). Run from the repo root; per timing combo it writes
  `results/features/<tag>/{type}_dynamic_{i}_features[_echo]` and the matching `..._labels[_echo]`
  (zstd Parquet, via [src/utils/feature_io.py](src/utils/feature_io.py), which writes to a temp file and
  `os.replace`s it into place so a killed job never leaves a truncated table). Feature rows are sorted by
  `node`. The **labels table has exactly two columns, `[Account, is_laundering]`, and only the tile-active
  accounts** (see "Node labels"); it is a subset of the feature table's nodes. Extraction is resumable: it
  filters the date grid to snapshots whose feature+label tables are not yet on disk, so a wall-time kill
  continues on resubmit instead of restarting from snapshot 0.
  Readers take extension-less stems and prefer Parquet with a legacy `.csv` fallback;
  `scripts/convert_features_to_parquet.py` migrates pre-existing CSVs in place
  (`--delete` to reclaim the disk space).
- **Label stamp + relabel stage** — every tag directory carries `label_definition.json`
  (`{"label_def": "anchor-tile-v1", "time_step", "time_type"}`; `LABEL_DEF`, `write_label_marker`,
  `check_label_marker` in [src/utils/setup.py](src/utils/setup.py)). At start `measure_calculation` checks the
  marker when label files already exist in the tag directory (`ValueError`, naming the relabel script, when it is
  missing or differs) and writes it otherwise. [scripts/relabel_snapshots.py](scripts/relabel_snapshots.py) +
  [slurm/relabel.slurm](slurm/relabel.slurm) (CPU, `--array=0-3`, one task per timing combo, like
  `extract_features_dynamic.slurm`) is the **relabel stage**: it rewrites the label tables of an existing tag from
  the raw transactions — no Louvain, no feature re-extraction, because the features do not change — asserts that
  the tile accounts are a subset of the feature nodes, saves atomically, writes the marker LAST and is idempotent.
  Run from the repo root; it picks dataset/timing exactly like `measure_calculation.py` (`resolve_dataset`,
  `resolve_timing`, `run_tag`, same env vars). Everything downstream (window store, experiments, the `missing_*`
  audits) keys off the marker / `label_def`, so nothing built on the old whole-window labels can be mixed in.
- **Compact windows, not dense tensors.** `build_sequence_windows`
  ([src/data/sequence_data.py](src/data/sequence_data.py)) returns `(values, idx, y, anchors,
  nodes)`: `values` [M, 90] holds each (snapshot, node) row once and `idx` [N, K] points into
  it (-1 = absent, so `mask` is `idx >= 0`). The N rows are the **tile-active** accounts of each anchor and `y`
  is their tile label. Adjacent anchors share K-1 snapshots, so the dense
  [N, K, 90] tensor is ~K times larger (3 GB -> ~30 GB at AMLWorld K=17) — it is what used to
  set the training jobs' `--mem` and GPU residency. **The experiments never build it**: the
  baselines gather each band's 2D array straight from `values` (nowcast takes ONE column
  instead of building all K and discarding 16/17 of it), and the sequence models keep one
  shared `values_t` on the device and gather `values_t[idx[batch]]` per batch via
  `gather_windows`. `fit_scaler_compact` / `apply_scaler_compact` are the compact-form scalers
  (`np.unique` over referenced rows replaces the per-cell Python set). `build_sequence_dataset`
  remains as a dense wrapper for notebooks and ad-hoc analysis — don't use it in the pipeline.
  **Cold start is kept:** a forecast node active in the anchor's tile but without a feature row in any of the K
  previous snapshots has an all-absent window (`idx` all -1); it is scored, not dropped, so the forecast test rows
  equal the nowcast test rows. `has_history(idx)` (= `(idx >= 0).any(axis=1)`, `sequence_data.py`) flags the rest;
  the sequence models must stay finite on an all-masked window (Transformer guard in `models.py`,
  [tests/test_cold_start.py](tests/test_cold_start.py)). `temporal_split` runs its positive-count guards on the
  final rows.
- **Window store (Stage 1.5)** — [src/data/window_store.py](src/data/window_store.py) +
  [scripts/build_window_store.py](scripts/build_window_store.py), submitted as
  [slurm/build_windows.slurm](slurm/build_windows.slurm) (one task per timing combo). Stacks
  every snapshot's feature columns ONCE PER TAG into `_values.npy` + `_offsets.npy` +
  `_node_codes.npy` + `_node_universe.npy` + `_labels.npy` + `_active.npy` + `_meta.json`.
  **Format 2** (`FORMAT_VERSION = 2`): `_active.npy` is a bool [M] aligned with the stacked rows (True iff the
  node has a row in the snapshot's labels table, i.e. it is tile-active) and `_meta.json` carries
  `"label_def"`. `build_store` calls `check_label_marker(features_dir)` first; `load_window_store` rejects a
  store of another format or `label_def` (message: rebuild with `scripts/build_window_store.py`). The block depends
  on the tag alone — K and task only select which rows a window points at — so all 6
  (K × task) cells of a tag derive their windows from it via `windows_from_store(store, K, task)` in seconds.
  `windows_from_store` is the ONE definition of rows and labels: anchor rows are the `active` rows only,
  history lookups use ALL feature rows of earlier snapshots, all-absent windows are kept, and nowcast and forecast
  give identical `(anchors, nodes, y)` wherever both exist (forecast simply starts at anchor K).
  `build_sequence_windows` loads the store (building it from the feature files first when none exists and
  `SPARTA_REQUIRE_WINDOWS` is not set); the legacy `.npz` cache and the second row/label implementation are
  gone (`cache_dir` / `use_cache` are accepted and ignored). GPU jobs set `SPARTA_REQUIRE_WINDOWS=1` so a missing
  store fails fast rather than costing ~40 min of single-threaded pandas with an idle A100;
  `SPARTA_WINDOW_STORE=off` disables the persisted store (it is then assembled in memory by the same code path).
  Tests: [tests/test_window_store_tile.py](tests/test_window_store_tile.py).
- **Neighbourhood order / first-order baseline (`SPARTA_ORDER`)** — default `2` = the paper's 90-column
  SPaRTA features; `1` = the baseline that answers "is the 2nd-order neighbourhood needed?": the
  node's **own** in-/out-edges only (cells 01 and 10 of the same code run on a radius-1 ego graph —
  `node_measures(..., radius=1)` — **20 columns**; no neighbour↔neighbour cell 11). Column schema per order
  lives in [src/data/feature_schema.py](src/data/feature_schema.py) (`feature_columns(order)`; pure python —
  `sequence_data`/`window_store` read the active order's columns from it, not from `measure_calculation`).
  `resolve_order` / `order_suffix` / `require_default_order` are in `src/utils/setup.py`.
  Order 1 adds an **`_o1` infix to `run_tag` (`d1_echo3_o1`, before `_K…`)**, which namespaces features,
  window store, Optuna studies/`.db`/`_best_trial.pt`, models, predictions and metrics in one go; order-2 names are
  byte-identical to before. The baseline is **windowed only** (the static family is gone).
  Existing 2-hop files can't be masked into order 1 (group 0 of the 2-hop picture holds off-path nodes, so
  its 01/10 cells are not pure own-edge statistics) — it is re-extracted (with the tile labels and marker from the
  start). Run for order 1: LSTM/Transformer, window baselines (+ local view, + stacked nowcast view). **Not** run (refused by
  `require_default_order` / `require_order2`): CNN-LSTM/Transformer (need the 3×3 picture) and GraphSAGE
  (log-degree only; order-2 results are the reference). Reporting: `summary.csv` has a `neighbourhood_order` column
  and `run_tag` keeps the infix; [scripts/compare_orders.py](scripts/compare_orders.py) pairs the cells (and
  optionally a paired bootstrap); checks in [tests/test_first_order_features.py](tests/test_first_order_features.py).
  Runbook: `slurm/README.md` ("First-order baseline"). Never leave `SPARTA_ORDER=1` exported in a login shell.
- **Removed in the anchor-label revision** — the static (aggregated) family (`experiment_features.py`
  LogReg/XGBoost/NN, `experiment_CNN.py`, `feature_data.py`, the `time_dynamic` switch, `static_stem`,
  `construct_network` / `construct_network_time`), the VGG16 picture track (`experiment_pictures.py`,
  `visualising_network.py`, `vis_to_pd.py`, `combine_pictures.py`, `results/pickle/`) and the 224×224
  network → image renderer with its igraph + cairo dependency. The static models used a different population
  and a random node split, so they were not comparable with the temporal ones. History is in git; don't
  resurrect them without a paper-level reason.
- **Model definitions** — [src/methods/models.py](src/methods/models.py)
  (`NeuralNetwork`, `LSTMClassifier`, `TransformerClassifier`, `PositionalEncoding`, `FrameEncoder`, `CNNSequenceClassifier`, `GraphSAGE`).
- **Training entry points** —
  [scripts/experiment_LSTM.py](scripts/experiment_LSTM.py) (LSTM + Transformer over
  K-snapshot windows with Optuna HPO; sequence models only),
  [scripts/experiment_CNN_LSTM.py](scripts/experiment_CNN_LSTM.py) (the paper's architecture:
  a shared per-frame CNN `FrameEncoder` embeds each 3×3×10 snapshot, then the same LSTM /
  Transformer body reads the K embeddings — `CNNSequenceClassifier` in `models.py`; same
  windows/split/losses/Optuna protocol as `experiment_LSTM.py`, whose flat-input models are its
  ablation; shared training loop in [src/methods/sequence_training.py](src/methods/sequence_training.py);
  outputs `*_cnnseq*.txt`, studies `CNN-LSTM_*`/`CNN-Transformer_*`, config block `cnn_seq`),
  [scripts/experiment_GNN.py](scripts/experiment_GNN.py) (GraphSAGE as in GARG-AML: log(1 + degree)
  as the only node feature, a 1- and a 2-layer model, fixed hyperparameters from the `gnn` config
  block, no Optuna; the rows come from the same windows as the other models (tile-active nodes, cold-start rows
  included, no window logic of its own), each row scored on its anchor snapshot's
  graph (forecast: the snapshot before), built with `window_graph` from the raw transactions exactly as in
  extraction — a cold-start node is an isolated node; `GraphSAGE` in `models.py`;
  [slurm/train_gnn.slurm](slurm/train_gnn.slurm), `--array=0-23`; outputs `*_gnn.txt`, models
  `GraphSAGE-1L`/`GraphSAGE-2L`; needs `torch_geometric` + `pyg-lib`),
  [scripts/experiment_baseline.py](scripts/experiment_baseline.py) (non-sequential
  baselines — tuned XGBoost, a tuned feed-forward MLP (standardised inputs, mini-batch +
  early stopping), and unsupervised IsolationForest — on the **same** K-snapshot windows
  the sequence experiment uses, so the two are directly comparable). Its input differs by task:
  **nowcast reads only the anchor snapshot (90 feats), forecast flattens all K steps (K×90)**.
  `SPARTA_BASELINE_VIEW=local` is the **local view**: the same rows/split per cell but only the
  last window step, so it is forecast-only (the nowcast window baseline already is local) —
  [slurm/train_local.slurm](slurm/train_local.slurm) / `train_local_nn.slurm`, `--array=1-23:2`;
  outputs `*_local*.txt`, studies `local_xgb_*`/`local_nn_*`, same `baselines` config block.
  No experiment filters rows any more (the old "drop all-masked windows" filter is gone), and every one passes
  `has_history=` to `save_predictions`.
  **Model / view naming is a display layer** (`collect_results.py`, the notebook, the docs): file names, study names, the
  kind infixes `timeseries|cnnseq|baselines|local|gnn` and the slurm scripts keep their names. `summary.csv` has a
  `model` column (base name only, no `Local ` prefix) and a `view` column: `snapshot` (baselines+nowcast and
  local+forecast: only the anchor snapshot), `stacked` (baselines+forecast: all K snapshots flattened),
  `sequence` (`timeseries` / `cnnseq`), `graph` (`gnn`). The baselines also exist as **stacked nowcast** runs
  (`SPARTA_BASELINE_VIEW=stacked`, nowcast cells only, `--array=0-22:2` on `train_baseline*.slurm`): all K steps flattened
  with the anchor last, kind infix `stacked`, studies `stacked_xgb_*` / `stacked_nn_*`, `view = stacked` on nowcast
  (run for both neighbourhood orders).
  `src/data/utils/synthetic.py` is an empty placeholder to
  be implemented — fill them in following the patterns of the populated siblings; don't delete.
- **Configs** — [config/data/config.yaml](config/data/config.yaml) selects the active `dataset` and holds
  the per-dataset `network_construction` (time grid, `echo` / `days_echo`) and `sequence` (K, task, test/val
  anchors) blocks; [config/methods/config.yaml](config/methods/config.yaml) holds the per-dataset
  hyperparameters and Optuna search spaces (`timeseries`, `cnn_seq`, `baselines`, `gnn`). Load with
  `src.utils.setup.load_config`. Both
  configs are indexed by the active `dataset` key — add a matching block when adding
  a new dataset, otherwise downstream `data_config[network]` accesses will `KeyError`.
- **Utilities** — [src/utils/graph_processing.py](src/utils/graph_processing.py)
  (`graph_community` Louvain pruning, hub removal), [src/utils/setup.py](src/utils/setup.py)
  (YAML loader, `resolve_*` env helpers, `run_tag`, Optuna helpers, the label marker).
- **Reporting and audit** — `scripts/collect_results.py` → `results/experiments/summary.csv` (schema below),
  `scripts/extra_metrics.py` → `extra_metrics.csv`, [scripts/audit_test_sets.py](scripts/audit_test_sets.py) →
  asserts the one-test-set-per-dataset invariant (see "Node labels"),
  [scripts/audit_duplicate_runs.py](scripts/audit_duplicate_runs.py) → finds cells run by two jobs (Optuna studies
  with time-overlapping trials or over budget; metrics `.txt` whose AUC-PR differs from its predictions `.parquet`),
  `slurm/status.sh` / `missing_runs.sh` /
  `scripts/missing_predictions.py` for monitoring. Checks: [tests/test_reporting_views.py](tests/test_reporting_views.py).
- **Notebooks** — exploratory in `notebooks/`; not part of the experimental pipeline.
  `notebooks/results_overview.ipynb` reads `summary.csv` (and `extra_metrics.csv`) only.

## Library preferences

- **Graphs:** networkx for all algorithmic work (ego graphs, communities, adjacency).
- **DL:** PyTorch (no Lightning trainer is actually wired up despite the dependency);
  PyTorch Geometric (`SAGEConv`, `NeighborLoader`) for the GraphSAGE baseline only.
- **Tabular / preprocessing:** pandas; matplotlib for figures.
- **Classical ML:** xgboost, sklearn `IsolationForest`.
- **HPO:** optuna (sequence models, baseline XGBoost / MLP).
- **Metrics:** sklearn `average_precision_score` and `roc_auc_score`. **AUC-PR is the
  primary metric**, AUC-ROC is secondary — report both, optimise against AUC-PR.
- **Config:** YAML via PyYAML.

## Conventions

- **Canonical transaction schema:** `from_account, to_account, timestamp, amount,
  is_laundering`. Self-loops dropped. Amounts in USD. New loaders must conform.
- **Node labels (anchor tile).** Snapshot `i` on the grid of `define_dates(ts, time_step, time_width, time_type)`
  has a *tile* `[end_i - step, end_i)`, half-open (`start <= ts < end`) like the feature windows, with
  `step = get_time_delta(time_step, time_type)` (`tile_bounds` in `dates.py`). Its **row set** is the accounts
  with >= 1 (non-self-loop) transaction in the tile; the **label** of an account is 1 iff it is sender OR receiver
  of >= 1 laundering transaction in the tile. Rows AND labels come from the tile alone, for train / val / test,
  both tasks and every model family. The features stay on the echo / width window, which must contain the tile
  (`time_width >= time_step` in the same unit, `days_echo` days `>= step`; `ValueError` otherwise), so the row
  set is a subset of the feature table's nodes. Echo decay weights edges / features only, never labels. The `> 0`
  rule itself ("positive if ANY in/out transaction is laundering", i.e. the per-account laundering fraction is
  `> 0`) still lives in exactly one place, `define_ML_labels` in `network_data_loader.py`; it is now applied to the
  tile slice (`tile_labels`). Don't change that threshold, or the tile, without a paper-level reason.
  Test anchors are the last `n_test_anchors` snapshots (independent of K and task), so a dataset has **one test
  set**: identical `(anchor, node, y_true)` for every timing combo, K, task and model.
  `scripts/audit_test_sets.py` asserts it on `results/predictions/`; expected sizes from the replay of the raw
  transactions with the default test bands: AMLSim anchors 192-198, 39,330 rows, 131 positives; AMLWorld HI-Small
  anchor 38, 39,167 rows, 265 positives; Tide HI anchors 174-180, 169,165 rows, 647 positives.
- **Random seed:** `1997` everywhere (`train_test_split`, Louvain). Keep it.
- **Multiprocessing:** `n_cpu = min(4, cpu_count() // 2)`; use the `init_worker` +
  global-graph pattern already in `measure_calculation.py`.
- **Script preamble:** scripts and the `__main__` modules under `src/methods/` start with
  `os.chdir("./"); sys.path.append("./")` and must be **run from the repo root**.
- **Output layout:**
  - `results/features/` — extracted measure tables, zstd Parquet, one directory per tag
    (`results/features/<tag>/`: features + `[Account, is_laundering]` labels per snapshot, plus
    `label_definition.json`; pre-migration runs may still be `.csv` — readers accept both). First-order
    (`SPARTA_ORDER=1`) runs live beside them under `<tag>_o1/`.
  - `results/windows/<tag>/` — prebuilt per-tag window store, format 2 (`$VSC_SCRATCH/SPaRTA/windows/<tag>`
    on VSC; see `resolve_window_store_dir`). Transient — rebuild with `build_windows.slurm`.
  - `results/experiments/` — per-model metric dumps (text), `summary.csv`, `extra_metrics.csv`.
  - `results/tuning/` — Optuna / grid-search best params, plus one **persistent** SQLite per
    Optuna study (`<study_name>.db`). These are never deleted: `optimize_study`
    ([src/utils/setup.py](src/utils/setup.py)) tops a study up to `n_trials` and runs nothing
    when it is already there, so a resubmitted job skips tuning instead of restarting it, and
    a `.db` with `n_trials` finished trials is the on-disk record that that cell is done
    (what [slurm/missing_runs.sh](slurm/missing_runs.sh) audits). Delete one by hand only to
    force a fresh search — required after changing a `search_space` categorical.
    The sequence-model studies (LSTM, Transformer, CNN-LSTM, CNN-Transformer) also keep
    `<study_name>_best_trial.pt` beside the
    `.db`: the early-stopped weights of the study's best trial (`tune_arch(ckpt_path=...)` in
    [src/methods/sequence_training.py](src/methods/sequence_training.py)), so the end-of-job
    "refit" — an exact re-run of that trial, 3–4 h on AMLWorld — is skipped. It is keyed by the
    best trial's params + value, so a stale file is ignored (the script then refits and
    re-caches). Delete it together with its `.db`.
  - `results/models/` — saved `state_dict`s.
  - `results/predictions/` — per-row test scores (`y_true`, `anchor`, `node`, `has_history`, `score_<model>`), one
    parquet per metrics dump, written by `evaluation.save_predictions` (the `has_history` column, after `node`,
    comes from every experiment's `has_history(idx[test_idx])`). **A predictions parquet without `has_history` is
    stale** (old label definition): `missing_predictions.py` / `missing_runs.sh` count it as MISSING, so an old cell
    can never look complete. Compute any new metric from these; the
    ROC/PR arrays in the metrics `.txt` are truncated by numpy and unusable. Finished cells that predate
    this are backfilled with `SPARTA_RESCORE=1` on the same job (no tuning/training; see
    `slurm/README.md`); `scripts/missing_predictions.py` lists what is still missing.
    `scripts/extra_metrics.py` derives F1@0.5 (score cut-off), best-F1 (oracle threshold) and the top-k trio
    precision@k / recall@k / F1@k from them into `results/experiments/extra_metrics.csv`; the metric functions
    live in `evaluation.py`. `F1@k` flags the k highest-scored rows (`2 hits / (k + positives)`), so it is not
    `F1@0.5`; R@k and F1@k are capped at `k / positives` and `2 min(k, positives) / (k + positives)`, P@k at
    `positives / k`. [tests/test_topk_metrics.py](tests/test_topk_metrics.py) checks them.
  - `results/experiments/summary.csv` — the one tidy table, one row per (dataset, run_tag, K, task, model, view,
    split). Columns, in order: `dataset, run_tag, K, task, model, view, split, AUC_PR, AUC_ROC, PREVALENCE,
    N_TEST, N_POS, COLD_SHARE, neighbourhood_order`. `K` (int) and `task` (`nowcast` / `forecast`) are never empty.
    `model` is the base name only (`XGBoost, MLP, IsolationForest, LSTM, Transformer, CNN-LSTM, CNN-Transformer,
    GraphSAGE-1L, GraphSAGE-2L`; `NeuralNetwork` is shown as `MLP`), `view` is one of `snapshot, stacked, sequence,
    graph` (derived from file kind and task, see "Training entry points"). `N_TEST`, `N_POS` and `COLD_SHARE`
    (the share of test rows with `has_history == False`) come from `results/predictions/<name>.parquet`;
    `PREVALENCE = N_POS / N_TEST` (the metrics-dump `Precision[0]` regex only when the parquet is missing). A
    predictions file without `has_history` gives a NaN `COLD_SHARE` and a printed warning. No static rows exist.
- **Class imbalance:** `BCEWithLogitsLoss(pos_weight=...)` with the empirical
  negative/positive ratio (sometimes scaled). Don't substitute focal loss etc. silently.
- **No `_t` suffix on feature files.** Feature/label files are `<type>_dynamic_{i}_…`
  (`_echo` for time-decay). A legacy `_t` suffix once marked transaction-weight features; it was
  dropped — all current outputs include the transaction summaries. (`<type>_static_…` files belonged to the
  removed static family.)
- **Echo mode:** when `echo=True`, the feature window is overridden to `[end - days_echo,
  end]` and the feature graph's edges are weighted by the exponential time decay inside `window_graph`
  (see [network_data_loader.py](src/data/network_data_loader.py)). Labels are never decay-weighted: they come
  from the tile.

## Hard rules

- **`data/` is read-only.** All subdirectories (`data/AMLWorld/`, `data/Tide/`, `data/amlsim/`,
  `data/Elliptic/`, MNIST/CIFAR) hold raw or vendor-supplied files. Never write,
  rename, or regenerate inside `data/`; generated artefacts go under `results/`.
  (There is no `data/raw/` — the convention applies to all of `data/`.)
- **Persistent-node, timestamped datasets only.** Use AMLWorld, AMLSim, Tide. **Do not
  add transaction-as-node datasets** (e.g. the classic Elliptic dataset). The
  `data/Elliptic/` directory exists as a placeholder but must stay empty.
- **Legacy GARG-AML code is frozen for reproducibility.** The nine
  `measure_XY_function`s in [src/methods/utils/measure_functions.py](src/methods/utils/measure_functions.py),
  `node_selection` in [neighbourhood_functions.py](src/methods/utils/neighbourhood_functions.py),
  and `gargaml_node_measures` in [neighbourhood_picture.py](src/methods/neighbourhood_picture.py)
  must remain bit-exact — don't refactor or change their numeric outputs. (`node_measures` itself is
  not frozen: its `radius` argument, default 2, is what the first-order baseline uses.) Adding new
  measures, summaries, or columns alongside them is fine (e.g. `summary_functions.py`
  and `transaction_measures` are SPaRTA-side and freely extensible).
- **Don't commit data, results, notebooks, or generated images.** `.gitignore`
  already excludes `/data/`, `/res/`, `/results/`, `/notebooks/`,
  `src/data/pictures/`, `*.png`, `*.pdf` — keep it that way.
- **Don't break the canonical column schema.** Downstream code (network builder,
  label derivation, snapshot windowing) assumes those exact names.

## Environment

Conda recipe in [environment.txt](environment.txt) (Python 3.12, includes the
igraph + pycairo + h5py + optuna extras; igraph / pycairo / h5py only served the removed picture renderer).
The minimal `requirements.txt` is for
pip-only installs and omits igraph/pycairo/h5py/pyarrow — prefer `environment.txt`
for full reproducibility.
