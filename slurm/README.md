# SPaRTA SLURM runbook — run + tune all models, with a timing sweep

All jobs are Slurm scripts for VSC (preset to `--clusters=wice --account=lp_verbekelab`;
change those headers + the `miniconda3` path if your setup differs). They select what to run
via `SPARTA_*` env vars (see `src/utils/setup.py`: `resolve_dataset`,
`resolve_timing`, `resolve_sequence`, `run_tag`) — **no edits to `config/*.yaml` are needed
for the sweep**. Run from the repo root. Logs land in `slurm/logs/` (created on submit).

The pipeline is windowed only (the static / aggregated experiments and the VGG16 track were removed). Rows AND
labels of every snapshot come from the anchor's own step interval, the *tile* (`CLAUDE.md`, "Node labels"), so each
dataset has one test set shared by all timing combos, K, tasks and models. **After the label change the order of a
full rerun is: archive the old results → relabel → build windows → train → collect / audit → notebook** (see
"Phase-3 runbook" below).

## One dataset per submission

Every extraction/training script takes the **dataset as its submission argument**, so the
three datasets run as separate jobs (one whole-sweep submission was too long for the VSC
wall-time limits):

```bash
sbatch slurm/relabel.slurm AMLWorld                    # tile labels for the existing feature tables
sbatch slurm/relabel.slurm AMLSim
sbatch slurm/relabel.slurm Tide
sbatch slurm/extract_features_dynamic.slurm AMLWorld   # only for tags without features yet
```

Valid names: `AMLWorld`, `AMLSim`, `Tide` (the `DATASETS` list in `sweep_common.sh`).
Omitting or misspelling the argument fails the job immediately with a usage message.
Alternatively pass it as an env var: `sbatch --export=ALL,SPARTA_DATASET=Tide <script>`.
Each dataset is fully independent — submit them all at once, on different days, or only
re-run the one that failed.

## The sweep grid (edit in ONE place: `slurm/sweep_common.sh`)

- **Datasets:** AMLWorld, AMLSim, Tide — chosen per submission, NOT part of the arrays.
- **Per-dataset grids** — each dataset sweeps around its own defaults from
  `config/data/config.yaml`, because the spans and laundering-pattern durations differ
  (measured in `notebooks/pattern_durations.ipynb`). Timing combos are the expensive axis
  (one feature re-extraction each; tag = output namespace); K/task are free (re-windowed
  from the same snapshots):

  | Dataset  | Snapshot grid | Timing combos (tags)                        | K            |
  |----------|---------------|---------------------------------------------|--------------|
  | AMLWorld | 6-hour step   | `h6_echo1`, `h6_echo2`, `h6_w6`, `h6_w24`   | 7, **13**, 17 |
  | AMLSim   | daily step    | `d1_echo3`, `d1_echo7`, `d1_w1`, `d1_w3`    | 3, **7**, 9  |
  | Tide     | 2-day step    | `d2_echo3`, `d2_echo7`, `d2_w2`, `d2_w3`    | 3, **5**, 7  |

  Bold = the YAML default. `task ∈ {nowcast, forecast}` for all. Within a dataset the
  snapshot count `T` is constant across its combos, so its K-windows stay comparable.
  The val/test bands (`n_val/n_test_anchors`) are not swept — they come from the YAML.
- **Axis sizes are identical across datasets** (4 timing × 3 K × 2 tasks), so one
  `--array` range fits all three.

`bash slurm/sweep_common.sh` prints the per-dataset array ranges. After editing the grid,
update each script's `--array` range to match (the dynamic scripts source this file, so the
grid itself stays in lockstep — only the `#SBATCH --array=` line is hand-kept):

- `extract_features_dynamic.slurm`: `0-3` (timing combos)
- `relabel.slurm`: `0-3` (timing combos — the same tags as the extraction)
- `build_windows.slurm`: `0-3` (timing combos — K/task are free re-slices of one store)
- `train_lstm.slurm` / `train_cnn_seq.slurm` / `train_baseline.slurm` / `train_baseline_nn.slurm`: `0-23` (timing × K × task)
- `train_local.slurm` / `train_local_nn.slurm`: `1-23:2` (the forecast half of the same grid)
- `train_gnn.slurm`: `0-23` (same grid; both GraphSAGE depths in one task)

## What depends on what

- **Relabel stage, `relabel.slurm`** (CPU, one task per timing combo; `scripts/relabel_snapshots.py`) rewrites the
  `*_labels*` tables of an already-extracted tag with the anchor-tile labels, from the raw transactions. It reuses the
  features (no Louvain, no re-extraction) and stamps the tag directory with `label_definition.json` **last**, so a killed
  task leaves a directory that every reader still refuses, and a rerun is safe (a directory whose marker is already
  current is left alone; otherwise it relabels from snapshot 0). A fresh extraction with the current code writes the tile
  labels and the marker itself and needs no relabel. Everything downstream refuses a tag without the marker
  (`check_label_marker`: the window-store build, and `measure_calculation` when it finds label files), so old labels cannot
  slip through. It takes the dataset argument and the same `SPARTA_*` env vars as the extraction (`SPARTA_ORDER` included).
- **All models** (`experiment_LSTM.py` = LSTM/Transformer, `experiment_baseline.py` =
  XGB/MLP/IsolationForest) read `results/features/<tag>/` (via the window store) → one run per (tag × K × task),
  per dataset. The MLP is split into its own GPU script, `train_baseline_nn.slurm` — on
  these window sizes (millions of rows) mini-batch training is far slower per Optuna trial
  than XGBoost's single tree fit, and needs the GPU + bigger batches that `train_baseline.slurm`
  (CPU, XGBoost + IsolationForest only) doesn't provide. See `train_baseline_nn.slurm`'s header.
  LSTM and Transformer share the same GPU resources, so `train_lstm.slurm` tunes both
  sequentially by default; pass `lstm` or `transformer` as a 2nd arg (or set
  `SPARTA_SEQ_MODELS`) to fan them into separate concurrent tasks instead — see that
  script's header.
  `train_cnn_seq.slurm` (`experiment_CNN_LSTM.py`) runs the SPaRTA architecture — a per-frame CNN
  embedding feeding the same LSTM / Transformer — on identical windows and protocol; its per-arch
  fan-out (`lstm` / `transformer`, or `SPARTA_CNN_SEQ_MODELS`) is recommended since trials are slower
  than the flat models'.
  `train_local.slurm` (CPU: XGBoost + IsolationForest) / `train_local_nn.slurm` (GPU: MLP) run the
  **local view** — `experiment_baseline.py` with `SPARTA_BASELINE_VIEW=local`: the same rows and
  split as each window cell, but only the last window step's 90 features. Forecast-only, because
  the nowcast window baseline already reads just the anchor snapshot (it *is* the local nowcast);
  hence `--array=1-23:2`, the odd = forecast cells. Separate `local_*` studies and `*_local*.txt`
  dumps, so it never resumes or overwrites the window baseline's. In `summary.csv` the local view is not a separate
  model: its rows are the `snapshot` view of XGBoost / MLP / IsolationForest on forecast (the nowcast baselines are
  the `snapshot` view on nowcast), while the window baselines on forecast are the `stacked` view.
  **Stacked nowcast baselines** — the missing fourth cell of that 2 x 2 (nowcast/forecast x anchor-only/all-K): the same
  `train_baseline.slurm` (XGBoost + IsolationForest) and `train_baseline_nn.slurm` (MLP) scripts, run with
  `--export=ALL,SPARTA_BASELINE_VIEW=stacked` on the EVEN indices (`--array=0-22:2`, the nowcast cells). The script then
  flattens the K window steps `t-K+1..t` (anchor last, K*90 features, memory like a forecast cell) instead of the anchor step
  alone, so a sequence model and a baseline see the same history on nowcast too. The view is refused on a forecast cell
  (the window baseline already is the stacked forecast). Own `stacked_xgb_*` / `stacked_nn_*` studies and
  `*_nowcast_stacked*.txt` dumps; in `summary.csv` they are the `stacked` view on nowcast. `missing_runs.sh` audits them as
  `Stacked-XGBoost` / `Stacked-NeuralNetwork` / `Stacked-IsolationForest` and prints the `--export` command. Run for
  order 1 too (see "First-order baseline"), so every baseline view pairs with its order-2 twin.
  `train_gnn.slurm` (GPU, `experiment_GNN.py`) runs **GraphSAGE** as in GARG-AML: log(1 + degree)
  as the only node feature, a 1- and a 2-layer model (one vs two hops), fixed hyperparameters (the
  `gnn` config block, no Optuna). Same rows and split as each window cell (the rows come from the window store,
  cold-start rows included); the graph is the anchor snapshot's (nowcast) or the one before (forecast), built from the
  raw transactions with the extraction's own feature-window logic (a cold-start node is an isolated node), so it needs
  `data/` as well as the window store, and `torch_geometric` + `pyg-lib` (see `environment.txt`).
  All 24 cells; dumps `*_gnn.txt` with models `GraphSAGE-1L` / `GraphSAGE-2L`.
- **Stage 1.5, `build_windows.slurm`** sits between them. The stacked snapshot block a
  window build needs depends on the **tag alone**, not on K or the task, so it is built once
  per tag (4 CPU tasks) into a prebuilt *window store* (`src/data/window_store.py`); each of
  that tag's 6 (K × task) training cells then derives its own windows from it by index
  arithmetic in seconds. Without it every cell re-read the feature files and re-assembled the
  block itself — ~40 min of single-threaded pandas, **two of the six on a GPU node**. The GPU
  scripts therefore set `SPARTA_REQUIRE_WINDOWS=1`: a missing store fails them in seconds
  instead of quietly paying that cost with an A100 idle. Store location follows
  `resolve_window_store_dir` (`$VSC_SCRATCH/SPaRTA/windows/<tag>` on VSC);
  `SPARTA_WINDOW_STORE=off` disables the persisted store (it is then assembled in memory, the same ~40 min).
  The store is **format 2**: it also holds which stacked rows are tile-active (`_active.npy`) and the `label_def` it was
  built under. Building one needs the tag's `label_definition.json` (so after `relabel.slurm`), and loading one that is
  older (format 1 or another `label_def`) fails with "rebuild with `scripts/build_window_store.py`" — so a store built
  before the relabel can never feed a training cell. The per-combo `.npz` cache of the old builder is gone.

## Phase-3 runbook: rerun on the anchor-tile labels

Do this once, in this order, for each dataset (the three datasets are independent):

1. **Archive** the old results; nothing computed on the old (whole-window) labels may stay where a script looks for it.
   Move, don't delete: `results/experiments/`, `results/predictions/`, `results/tuning/` (the Optuna `.db`s and
   `_best_trial.pt` — `optimize_study` would otherwise count their trials as finished cells), `results/models/`,
   `results/timeseries/` and the window stores (`$VSC_SCRATCH/SPaRTA/windows/`). The old `*_labels*` tables are
   overwritten in place by step 2; copy `results/features/` too if you want to keep them. The feature tables are
   reused as they are.
2. **Relabel** (`slurm/relabel.slurm`, CPU, `--array=0-3`): tile labels from the raw transactions, features untouched,
   marker written last. Done when every task has printed `Done: ... snapshots ...` (or `nothing to do` on a rerun).
3. **Build the window stores** (`slurm/build_windows.slurm`, `--array=0-3`, after the relabel).
4. **Train** (the sweeps below: LSTM / CNN-seq / baselines / local view / GNN, after the window stores).
5. **Audit the grid**: `bash slurm/missing_runs.sh` (a predictions parquet without `has_history` counts as MISSING, so
   an old cell can never look complete) and resubmit the gaps; `python scripts/missing_predictions.py --list` lists the
   cells that still lack a predictions table.
6. **Collect**: `sbatch slurm/collect.slurm` (`summary.csv`) and `sbatch slurm/extra_metrics.slurm` (`extra_metrics.csv`).
7. **Audit the test sets**: `python scripts/audit_test_sets.py` reads `results/predictions/*.parquet`, groups them by
   dataset and asserts that every file of every tag, K, task and model has the same `(anchor, node, y_true)` set. It
   prints a per-dataset table (rows, positives, anchors, `has_history` share) and exits non-zero on a mismatch. Expected
   from a replay of the raw transactions with the default test bands: AMLSim anchors 192-198, 39,330 rows, 131
   positives; AMLWorld HI-Small anchor 38, 39,167 rows, 265 positives; Tide HI anchors 174-180, 169,165 rows, 647
   positives. The `has_history` share is the cold-start part of the forecast rows (nowcast rows always have history).
   A predictions file without `has_history` is reported as stale; `--no-expected` skips the comparison with the replay
   sizes (use it only after changing `n_test_anchors` on purpose); both neighbourhood orders are covered.
8. **Notebook**: download `results/experiments/summary.csv` and `extra_metrics.csv` (and, for the trial counts, the
   `results/tuning/*.db` and `*_best_params.json`) next to a checkout and run `notebooks/results_overview.ipynb`. It reads
   `summary.csv` (`model`, `view`, `N_TEST`, `N_POS`, `COLD_SHARE`, ...) and prints the test-set size per dataset first.

## Submission order (per dataset)

```bash
cd $VSC_DATA/SPaRTA
DS=AMLWorld           # then repeat the block with AMLSim, Tide

# 1. Relabel the existing feature tables with the tile labels (CPU, no re-extraction). A timing combo with no
#    features yet is extracted instead: `sbatch slurm/extract_features_dynamic.slurm $DS` (4 tasks, the expensive
#    stage) writes the tile labels and the marker itself, so it replaces this step.
RELABEL=$(sbatch --parsable slurm/relabel.slurm $DS)                          # 4 tasks (CPU)

# 1.5 Window store — one per tag, on CPU. Every training cell reads this instead of
#     re-assembling windows from the feature files (~40 min each, two of them on a GPU).
WINDOWS=$(sbatch --parsable --dependency=afterok:$RELABEL slurm/build_windows.slurm $DS)  # 4 tasks (CPU)

# 2. Training — all models depend on the WINDOW STORE (which already depends on the relabel / extraction;
#    afterok = only if that stage succeeded).
LSTM=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_lstm.slurm $DS)        # 24 (GPU)
CNNSEQ=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_cnn_seq.slurm $DS)    # 24 (GPU: CNN->LSTM/Transformer)
BASE=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_baseline.slurm $DS)    # 24 (CPU: XGBoost + IsolationForest)
BASE_NN=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_baseline_nn.slurm $DS) # 24 (GPU: MLP)
LOCAL=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_local.slurm $DS)      # 12 (CPU: local XGBoost + IForest, forecast)
LOCAL_NN=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_local_nn.slurm $DS) # 12 (GPU: local MLP, forecast)
GNN=$(sbatch --parsable --dependency=afterok:$WINDOWS slurm/train_gnn.slurm $DS)          # 24 (GPU: GraphSAGE 1 + 2 layers)
```

Once the training jobs of **all datasets you care about** have finished, aggregate
everything into `results/experiments/summary.csv` (afterany: don't let an infeasible
per-combo cell block the summary — it's reported as a gap instead):

```bash
# collect all LSTM/baseline job ids across the datasets you ran, e.g.:
sbatch --dependency=afterany:$LSTM_AMLWORLD:$BASE_AMLWORLD:$BASE_NN_AMLWORLD:$LSTM_AMLSIM:$BASE_AMLSIM:$BASE_NN_AMLSIM:$LSTM_TIDE:$BASE_TIDE:$BASE_NN_TIDE slurm/collect.slurm
```

`collect.slurm` needs no dataset argument — it sweeps whatever per-combo outputs exist in
`results/`, so you can also run it after each dataset for a partial summary; missing cells
are reported as gaps. `summary.csv` has one row per (dataset, run_tag, K, task, model, view, split) with the
columns `dataset, run_tag, K, task, model, view, split, AUC_PR, AUC_ROC, PREVALENCE, N_TEST, N_POS, COLD_SHARE,
neighbourhood_order`. `model` is the base name only (`XGBoost, MLP, IsolationForest, LSTM, Transformer, CNN-LSTM,
CNN-Transformer, GraphSAGE-1L, GraphSAGE-2L`) and `view` is `snapshot` (baselines on nowcast, the local view on
forecast: only the anchor snapshot), `stacked` (baselines on forecast: K flattened snapshots), `sequence`
(`timeseries` / `cnnseq` files) or `graph` (`gnn`). This is a display layer: file names, study names and the
kind infixes keep their names. `N_TEST`, `N_POS` and `COLD_SHARE` (share of test rows with `has_history == False`) come
from the predictions parquets, so a cell without a current predictions table has no `COLD_SHARE`.

Tips: append a throttle to a training script's `--array` (e.g. `0-23%4`) to cap concurrent
tasks — submitting all three datasets' GPU sweeps unthrottled is 216 tasks each wanting its
own A100, which queues for hours and depresses your fair-share priority. `squeue -M wice -u
$USER -o "%.14i %.26j %.9T %.11M %R"` shows the pending REASON, which distinguishes genuine
contention (`Priority`/`Resources`) from a per-user GPU cap (`AssocGrpGpuLimit`).

Because `decode_train` puts task on the fastest axis, EVEN array indices are `nowcast` and ODD
are `forecast`, and the two differ by ~5x in memory and ~6x in per-epoch compute (nowcast
input is 90 features, forecast is K*90). Splitting the submission stops the nowcast half
over-requesting — and since wice allocates cores in proportion to the memory share, a smaller
`--mem` also shrinks the core count these single-process jobs leave idle:

```bash
sbatch --mem=20G --time=04:00:00 --array=0-22:2%4 slurm/train_baseline_nn.slurm $DS  # nowcast
sbatch                           --array=1-23:2%4 slurm/train_baseline_nn.slurm $DS  # forecast
```

**Keep the GPUs busy: pack cells with `pack_gpu.slurm`.** The training cells are single-process,
launch-bound loops that use a small share of an A100 (VSC flagged one at 5% utilisation / 6 GB
VRAM and blocks accounts that keep doing this), so one cell per GPU is wasteful — and a bigger
GPU (H100) only makes the share smaller. `pack_gpu.slurm` holds ONE GPU and runs `PACK` (default
4) cells concurrently by running the unchanged inner script once per cell:

```bash
sbatch --array=0-5 slurm/pack_gpu.slurm slurm/train_lstm.slurm    $DS lstm          # 24 cells / 4
sbatch --array=0-5 slurm/pack_gpu.slurm slurm/train_cnn_seq.slurm $DS transformer
# nowcast-only baseline MLP (small, ~12 GB each): all EVEN cells, 4 per job
sbatch --array=0-2 --mem=64G --export=ALL,PACK_CELLS=0,2,4,6,8,10,12,14,16,18,20,22 \
       slurm/pack_gpu.slurm slurm/train_baseline_nn.slurm $DS
```

Validate before the full sweep: submit ONE pack task (`--array=0`, optionally
`--partition=gpu_a100_debug --time=00:40:00`) and read the last lines of its `.out`: it prints
the GPU's mean/max utilisation and peak VRAM (also sampled in `slurm/logs/gpu_<jobid>.csv`). If
the mean is still low, raise `PACK`/`--cpus-per-task`/`--mem` together. All packed cells share the
job's wall time, so each does fewer trials per job; resubmit top-ups via `missing_runs.sh`.
The `pack_gpu.slurm` header lists the knobs and sizing (forecast baseline-MLP cells need ~53 GB
each — pack at most 2). The conda env's PyTorch (2.9.1+cu128) has kernels for sm_70+ only, so
P100s (sm_60) cannot be used; V100/A100/H100 can. To let a GPU job start on whichever of them frees
first, submit it with `--partition=gpu_v100,gpu_a100,gpu_h100 --cpus-per-task=4`: a job that lists
several partitions must fit all of them, and V100 allows 4 cores and 84000 MiB per GPU (A100 18 /
126000, H100 16 / 187200); `sbatch --test-only` shows whether it is accepted and where it would start.
A pending job can be moved in place with `scontrol update -M wice JobId=<id>
Partition=gpu_v100,gpu_a100,gpu_h100` (8-core jobs: `gpu_a100,gpu_h100`), but on 2026-11-27 wice refused
that for every pending array with "Requested time limit is invalid". Then cancel the pending tasks and
resubmit them through `missing_runs.sh` with the flags above, once no GPU cell is still queued or running
(the audit sees files, not the queue).

**Wall times are capped at 6 h** across every script (queue priority; the old 24 h requests
were also what the VSC resource-usage warnings flagged). The Optuna jobs absorb that fine —
each study persists to SQLite, stops starting trials `SPARTA_WALL_MARGIN_S` before the kill,
and tops its trial count up on resubmit (`bash slurm/missing_runs.sh` lists which cells still
need one). The **dynamic extraction** resumes too: `measure_calculation.py` skips snapshots
whose feature *and* label tables are already on disk (`find_table`, so legacy `.csv` runs
count), and `save_table` writes to a temp file + `os.replace`, so a file that exists is
complete rather than a truncated `.parquet` a kill left behind. Resubmit it until it reports
`nothing to do`.

The relabel stage is idempotent too: a killed `relabel.slurm` task leaves a tag without the label marker (so nothing
reads it) and the resubmitted task relabels it again; a tag whose marker is already current is skipped.

## Failed / timed-out tasks: what to resubmit

Every Optuna study's SQLite in `results/tuning/` is **kept** — nothing deletes it after a
completed run. So a resubmitted task never retunes from scratch: it reopens the study, sees the
budget already spent, logs `[optuna] <study>: 50/50 trials already in storage -- skipping
tuning`, and goes straight to the final refit + metrics dump. An accidental duplicate
submission therefore costs one refit, not a full search. Resubmitting a whole training array is
still wasteful (every cell redoes its refit and rewrites its outputs), so to find the actual
gaps run

```bash
bash slurm/missing_runs.sh            # all datasets; or: bash slurm/missing_runs.sh AMLSim
```

from the repo root (on the cluster — it audits `results/` on disk, not Slurm exit codes).
For every model it lists, per dataset, the array indices that are **missing** (task crashed
or never ran — no `Model:` block in any `results/experiments/` dump) or need a **top-up**
(metrics written, but the study's `results/tuning/*.db` holds fewer than `n_trials` finished
trials, i.e. the walltime timeout stopped it short), and prints the exact `sbatch --array=...
<script> <Dataset> <model>` command for each gap. Cells it does not list are complete. A third
bucket, **unknown?**, means the trial count could not be read (no `sqlite3` on `PATH` — load
the conda env — or an unreadable `.db`); no command is printed for those, so check them by hand.
Resubmitted tasks resume their studies from the per-study SQLite and rewrite the outputs. To
find out *why* a task died, check its `slurm/logs/*_<jobid>_<idx>.err` or
`sacct -M wice -j <jobid> --format=JobID%20,State,ExitCode`.

Studies do still need a manual reset in one case: **changing a `search_space` categorical**
(Optuna rejects a changed `CategoricalDistribution`). Delete the affected
`results/tuning/*.db` before resubmitting, as the `config/methods/config.yaml` comments note.

## Limited disk: stage one dataset at a time

The stage-in/out variant of the extraction (`extract_features_sequential.slurm`, with an external `STAGE_ROOT`) was
static-only and was removed with the static family. With little disk, run one dataset at a time: chain the submissions
with `--dependency=afterany:<prev>` so only one dataset's features, window stores and predictions are being written at
once, and append `%1` to the `--array` of the extraction / relabel scripts.

## Test-set predictions and re-scoring (extra metrics without retraining)

Every experiment script also writes `results/predictions/<same basename as the metrics .txt>.parquet`:
`y_true`, `anchor`/`node` of each test row, `has_history` (False = cold-start row: no feature row in any of the K
window steps) and one `score_<model>` column per model. **A predictions parquet without `has_history` is stale (it was
written under the old label definition)**: `missing_predictions.py` and `missing_runs.sh` treat it as missing. Any further
metric (precision@k, recall@k, lift, F1 at a threshold, calibration, bootstrap CIs, paired tests
between models) is then an offline calculation on those tables. The ROC/PR arrays in the metrics
`.txt` files are **not** usable for this: numpy truncates them with `...` past 1000 elements.
`python scripts/extra_metrics.py` turns the tables into `results/experiments/extra_metrics.csv` (same key
columns as `summary.csv`): **F1@0.5** (fixed cut-off `score >= 0.5`; arbitrary for IsolationForest's
anomaly scores), **best-F1** (max over thresholds on the test band, an oracle/optimistic operating
point, not a deployable F1) with its threshold/precision/recall, and the top-k trio **precision@100 /
recall@100 / F1@100** (flag the 100 highest-scored accounts; `F1@100` is not `F1@0.5`, which flags every
score >= 0.5). `--ks` (counts) and `--fracs` (fractions of the test rows) add more k, each giving all three
columns (`P@500`, `R@500`, `F1@500`, `P@1%`, ...); `--r-precision` adds P@R (recall and F1 at k = #positives
are the same number). A perfect ranking scores at most `positives / k` (precision), `k / positives` (recall)
and `2 min(k, positives) / (k + positives)` (F1), so compare settings with different numbers of positives
with care. On VSC: `sbatch slurm/extra_metrics.slurm`.

Cells finished **before** the predictions tables existed (but already on the current labels) are backfilled with
`SPARTA_RESCORE=1`: the same job, same
env, but no Optuna and no training. Sequence/CNN models reload their `.pt`; XGBoost / MLP are
refit once from the stored `results/tuning/*_best_params.json`; IsolationForest is refit (fixed
params). Metrics `.txt` / params JSON are left untouched, and the reproduced AUC-PR / AUC-ROC are
printed next to the stored ones (`MATCH` / `DIFF`) as a check. wICE does not forward the submitting shell's
environment by default, so pass the switch with `--export`:

```bash
python scripts/missing_predictions.py --list                    # what still lacks a table
sbatch --export=ALL,SPARTA_RESCORE=1 --time=01:00:00 slurm/train_lstm.slurm AMLWorld lstm   # GPU, minutes
sbatch --export=ALL,SPARTA_RESCORE=1 --time=02:00:00 slurm/train_baseline.slurm AMLWorld xgboost
```

Use the **same fan-out selection** as the original run (the model argument /
`SPARTA_*_MODELS`), because the predictions file takes the metrics file's suffix. The GPU scripts
still need the window store (`SPARTA_REQUIRE_WINDOWS=1`). Expect exact matches for XGBoost,
IsolationForest and reloaded checkpoints (to ~1e-5 across devices); the refit MLP may show `DIFF` — its saved
scores are then those of the refit, not of the run behind the old `.txt`. A rescore never changes the labels: results
from before the relabel are not rescored but archived and rerun (see the Phase-3 runbook).

## First-order baseline: is the 2nd-order neighbourhood needed? (`SPARTA_ORDER=1`)

The same experiments, but on features built only from each node's **own** transactions (its
in-/out-edges to its 1-hop neighbours; no neighbour↔neighbour edges, no second hop). It is the
`SPARTA_ORDER` axis: unset / `2` = the paper's 90-column SPaRTA features, `1` = **20 columns**
(cells 01 = out-edges, 10 = in-edges, × the 10 channels; `src/data/feature_schema.py`). The
existing 2-hop feature files cannot be masked into this — group 0 of the 2-hop picture also holds
off-path 2-hop nodes, so its 01/10 cells are *not* just the node's own edges for most nodes — so
it needs its own extraction (which writes the tile labels and the label marker itself, so there is no relabel step).
Same graph, node set, labels and temporal split as order 2, so the two are paired cell by cell. The baseline is
windowed only: the static first-order variant went away with the static family.

`SPARTA_ORDER=1` adds an `_o1` infix to the run tag (`d1_echo3` → `d1_echo3_o1`, **before** `_K…`).
That one infix separates the feature dir, the window store, every Optuna study / `.db` / `_best_trial.pt`,
models, predictions and metrics from the order-2 ones, so nothing is reused or overwritten; order-2 names are unchanged.
The order reaches a job only through its environment, and **wICE does not forward the submitting shell's
environment by default**: a plain `SPARTA_ORDER=1 sbatch ...` starts the job without `SPARTA_ORDER`, so it
silently runs order 2 and rewrites the order-2 outputs (what the 2026-12-11 smoke test did). Every order-1
`sbatch` therefore needs `--export=ALL` (or `--export=ALL,...`) on its command line; `slurm/submit.sh` and the
commands `missing_runs.sh` prints add it for you. Set the order in a subshell (do **not** leave `SPARTA_ORDER=1`
exported in your login shell, or your next order-2 submission becomes order 1) and check the first log line of
each job: it must say `tag=..._o1`.

```bash
cd $VSC_DATA/SPaRTA
DS=AMLWorld           # then repeat with AMLSim, Tide
(
  export SPARTA_ORDER=1
  EXTRACT_DYN=$(bash slurm/submit.sh slurm/extract_features_dynamic.slurm $DS --parsable)
  WINDOWS=$(bash slurm/submit.sh slurm/build_windows.slurm $DS --parsable --dependency=afterok:$EXTRACT_DYN)
  bash slurm/submit.sh slurm/train_lstm.slurm $DS --dependency=afterok:$WINDOWS              # LSTM + Transformer (flat)
  bash slurm/submit.sh slurm/train_baseline.slurm $DS --dependency=afterok:$WINDOWS          # XGBoost + IsolationForest
  bash slurm/submit.sh slurm/train_baseline_nn.slurm $DS --dependency=afterok:$WINDOWS       # MLP
  bash slurm/submit.sh slurm/train_local.slurm $DS --dependency=afterok:$WINDOWS             # local view
  bash slurm/submit.sh slurm/train_local_nn.slurm $DS --dependency=afterok:$WINDOWS
  bash slurm/submit.sh slurm/train_baseline.slurm $DS --dependency=afterok:$WINDOWS --array=0-22:2 --export=ALL,SPARTA_BASELINE_VIEW=stacked     # stacked nowcast
  bash slurm/submit.sh slurm/train_baseline_nn.slurm $DS --dependency=afterok:$WINDOWS --array=0-22:2 --export=ALL,SPARTA_BASELINE_VIEW=stacked
)
```

Job names get an `_o1` suffix (`slurm/submit.sh`). **Not run for order 1** — the scripts refuse
`SPARTA_ORDER=1` with a clear message: `train_cnn_seq.slurm` (the CNN needs the
3×3 picture, so the paper's CNN-LSTM has no first-order counterpart) and `train_gnn.slurm`
(GraphSAGE uses only log-degree; its order-2 results are the reference). Audit and monitor the
order-1 sweep with the same env: `SPARTA_ORDER=1 bash slurm/missing_runs.sh AMLSim` /
`SPARTA_ORDER=1 bash slurm/status.sh` (CNN-seq/GNN are left out of the audit; the Stacked-* nowcast baselines are in it). Resubmission commands
it prints carry the `SPARTA_ORDER=1` prefix. `missing_runs.sh` also has a **prerequisite guard**: a cell whose
tag has no stamped features or no current window store gets no `->` command; a `GUARD` note on stderr says which
stage to run first. When extraction → build → training are submitted in the *same* command (the block above with
`--dependency=afterok`), export `MISSING_RUNS_CHAINED=1` next to `SPARTA_ORDER=1` to switch the guard off.

`collect_results.py` keeps both orders in `summary.csv`: `run_tag` retains the infix
(`d1_echo3_o1`) and a last column `neighbourhood_order` is 2 or 1. Then
`python scripts/compare_orders.py` pairs the cells and writes `results/experiments/order_comparison.csv`
(d = metric(order 2) − metric(order 1); positive = the second hop helps). `--bootstrap 200
--only AMLSim` adds a paired bootstrap of ΔAUC-PR over the shared test rows from
`results/predictions/` (it first checks both orders scored the same rows). The checks live in
`tests/test_first_order_features.py` (run with the `SPaRTA_env` interpreter).

## Outputs

- `results/features/<tag>/{type}_dynamic_{i}_features_echo.parquet` — per-combo features (`_w` combos drop the
  `_echo` suffix; readers also accept legacy `.csv`); rows sorted by `node`. The first-order baseline writes the
  same files under `results/features/<tag>_o1/`.
- `results/features/<tag>/{type}_dynamic_{i}_labels_echo.parquet` — the tile labels: exactly `[Account, is_laundering]`,
  one row per account active in the anchor's tile (a subset of that snapshot's feature nodes).
- `results/features/<tag>/label_definition.json` — the label stamp (`label_def`, `time_step`, `time_type`); written last by
  the relabel stage, at the start of a fresh extraction.
- `results/windows/<tag>/` (`$VSC_SCRATCH/SPaRTA/windows/<tag>` on VSC) — the format-2 window store: `_values.npy`,
  `_offsets.npy`, `_node_codes.npy`, `_node_universe.npy`, `_labels.npy`, `_active.npy`, `_meta.json` (with `label_def`).
- `results/experiments/{type}_{tag}_K{K}_{task}_{timeseries|cnnseq|baselines|local|stacked|gnn}.txt|.png` — per-combo metrics.
- `results/tuning/…_best_params.json` — best HPs (+ val AUC-PR where tuned) per combo / model.
- `results/models/{LSTM|Transformer|GraphSAGE-1L|GraphSAGE-2L}_{type}_{tag}_K{K}_{task}.pt` —
  saved checkpoints (state_dict + best params). XGBoost/MLP/IsolationForest are not checkpointed
  (re-scored by refit, see above).
- `results/predictions/<metrics basename>.parquet` — per-row test scores of every model in that dump (`y_true`, `anchor`,
  `node`, `has_history`, `score_<model>`).
- `results/experiments/summary.csv` — the one tidy table (schema under `collect.slurm` above); `extra_metrics.csv` — F1 /
  top-k metrics from the predictions.
