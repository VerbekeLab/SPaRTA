# Configuration

Two YAML files drive the pipeline. Load them with `src.utils.setup.load_config`.
Both are **indexed by the active `dataset`** — every dataset you use needs its own block
or downstream `config[dataset]` lookups will `KeyError`. Each file also has a `defaults:` key that
only holds YAML anchors (`&sequence`, `&timeseries`, ...) shared by the dataset blocks; no script reads it.

| File | Controls | Read by |
|------|----------|---------|
| [`data/config.yaml`](data/config.yaml) | which dataset, how the snapshots (grid, windows, echo) are built, the K / task / test-band defaults | `measure_calculation.py`, `relabel_snapshots.py`, the window store, all experiment scripts |
| [`methods/config.yaml`](methods/config.yaml) | model hyperparameters, Optuna budgets and search spaces, where the features live | the `scripts/experiment_*.py` |

The sweep (`slurm/`) overrides the timing and K/task of the data config through `SPARTA_*` environment
variables (`resolve_timing`, `resolve_sequence` in `src/utils/setup.py`), so the YAML only holds the defaults.

---

## `data/config.yaml`

### `parameters` — global switch
| Key | Meaning | Values |
|-----|---------|--------|
| `dataset` | Active dataset. Selects the block below and the loader. | `AMLWorld`, `AMLSim`, `Tide` |

There is no static/aggregated mode any more: every dataset is built as a sequence of time-windowed snapshots
(the old `time_dynamic` switch and the `n_channels` key were removed with the static family and the static CNN).

### `<dataset>` — per-dataset block (keyed by the active `dataset`)
| Key | Meaning | Read by |
|-----|---------|---------|
| `type_dataset` | Variant passed to the loader; also the output-file prefix. e.g. `HI-Small` (AMLWorld), `AMLSim`, `HI` (Tide → `data/Tide/generated_edges_HI.csv`). | loaders, output filenames |

### `<dataset>.network_construction`
| Key | Meaning |
|-----|---------|
| `time_type` | Time unit for the grid: `hours`, `days`, `weeks`, `months`. |
| `time_step` | Stride between consecutive snapshots (in `time_type` units). It is also the length of each anchor's **tile** `[end − time_step, end)`, whose accounts are the rows and whose laundering transactions are the labels of that snapshot. |
| `time_width` | Width of each feature window (in `time_type` units). `step < width` ⇒ overlapping windows. Must be `>= time_step` (the window has to contain the tile), else a `ValueError`. |
| `echo` | If `True`, weight the feature graph's edges by exponential time-decay toward the window end (recent = heavier). Labels are never decay-weighted. |
| `days_echo` | Echo half-life control. When `echo: True` the feature window is forced to `[end − days_echo, end]` and decay reaches 0.01 at `days_echo` (`γ = −ln(0.01)/days_echo`). `days_echo` days must be `>= time_step` (same containment rule). |

### `<dataset>.sequence` — windowing and split defaults
| Key | Meaning |
|-----|---------|
| `K` | Number of snapshots per window. |
| `task` | `nowcast` (window `[a−K+1 … a]`) or `forecast` (window `[a−K … a−1]`, anchor withheld). Both tasks score the same rows. |
| `n_test_anchors` | The last `n_test_anchors` snapshots are the test band. It does **not** depend on K or task, so a dataset has one test set. |
| `n_val_anchors` | The band before the test band, used for Optuna and early stopping. |

---

## `methods/config.yaml`

One block per experiment under each dataset. Every block carries `data_directory` (where `measure_calculation.py`
wrote the feature/label tables, `results/features/`) and, where tuned, `n_trials`, `patience`, `storage`
(per-study SQLite under `results/tuning/`), `pruner` and `search_space`.

| Block | Read by | What it holds |
|-------|---------|---------------|
| `timeseries` | `scripts/experiment_LSTM.py` | LSTM / Transformer Optuna budget (`n_trials`), `patience`, `pruner`, `search_space` |
| `cnn_seq` | `scripts/experiment_CNN_LSTM.py` | the same for the per-frame-CNN models (CNN-LSTM, CNN-Transformer), plus the frame-encoder search entries |
| `baselines` | `scripts/experiment_baseline.py` (also the local view) | XGBoost (`n_trials`, `xgb_search_space`, `xgb_early_stopping_rounds`), MLP (`nn_n_trials`, `nn_search_space`, `patience`), IsolationForest (`iforest`) |
| `gnn` | `scripts/experiment_GNN.py` | fixed GraphSAGE hyperparameters (`layers`, `hidden`, `dropout`, `lr`, ...); no Optuna |

The top-level `experiment` key and the `features_*` / `CNN` blocks of the static family no longer exist.
Changing a `search_space` categorical invalidates the existing study: delete the matching
`results/tuning/<study>.db` (and `_best_trial.pt`) first.

---

## Where to change things

| I want to… | Edit |
|------------|------|
| Switch dataset | `data/config.yaml → parameters.dataset` (add a matching block in **both** files) |
| Resize/re-stride snapshot windows | `data/config.yaml → <dataset>.network_construction.time_*` (keep `time_width >= time_step`) |
| Turn time-decay on/off | `data/config.yaml → <dataset>.network_construction.echo` / `days_echo` |
| Change K, the task or the val/test bands | `data/config.yaml → <dataset>.sequence` |
| Change an Optuna budget or search space | `methods/config.yaml → <dataset>.<block>` |
| Point experiments at a feature dir | `methods/config.yaml → <dataset>.<block>.data_directory` |

A new grid or window (`time_step`, `time_width`, `echo`, `days_echo`) is a new run tag and needs its own feature
extraction. Changing only the label rule (the tile definition) leaves the features valid: re-run the relabel stage
(`slurm/relabel.slurm`, see `slurm/README.md`) and rebuild the window stores before training.
