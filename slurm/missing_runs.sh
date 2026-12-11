#!/bin/bash
# Which training array tasks still need a (re)run? Audits results/ ON DISK against the full
# (timing x K x task) grid in sweep_common.sh — the ground truth is what got written, not
# Slurm exit codes — and prints ready-to-paste `sbatch --array=...` resubmission commands.
#
# For every (dataset, cell, model) a task is reported as
#   missing : no 'Model: <name>' block in any results/experiments/<stem>_<kind>*.txt
#             (combined and per-model fan-out dumps both count) whose predictions table
#             results/predictions/<same basename>.parquet exists AND carries has_history
#             -> the task crashed, timed out mid-trial, was never submitted, or was run
#             under the OLD label definition (a parquet without has_history, or none at
#             all: such a cell must never look complete; rerunning it is cheap because
#             its finished study / cached weights skip the tuning);
#   top-up  : metrics exist but the model's Optuna SQLite (results/tuning/<study>.db) holds
#             FEWER than n_trials finished (COMPLETE/PRUNED/FAIL) trials -> the walltime
#             timeout stopped the study short; resubmit and it resumes + the metrics are
#             rewritten at the full budget.
# Both lists are safe to resubmit: studies resume from their SQLite, which is never deleted, so
# a resubmitted cell that is already complete skips tuning and just rewrites its outputs.
# Cells NOT listed are complete (n_trials finished trials in their .db).
#
# A third bucket, 'unknown?', is for cells whose trial count could not be READ (no sqlite3 CLI,
# an unreadable .db, no n_trials in the config) — complete or short can't be told apart, so no
# command is printed; check those by hand (a needless resubmit is cheap, not a re-tune, but it
# does redo the refit). A cell with metrics and NO .db at all is counted complete: only the old
# auto-cleanup ever removed those files, and only once a study had spent its full budget.
#
# Models covered and the submit command each maps to:
#   LSTM / Transformer                -> train_lstm.slurm <Dataset> lstm|transformer
#   CNN-LSTM / CNN-Transformer       -> train_cnn_seq.slurm <Dataset> lstm|transformer
#   XGBoost / IsolationForest        -> train_baseline.slurm <Dataset> xgboost|iforest
#   NeuralNetwork (MLP)              -> train_baseline_nn.slurm <Dataset>
#   Local-XGBoost / Local-IsolationForest -> train_local.slurm <Dataset> xgboost|iforest
#   Local-NeuralNetwork              -> train_local_nn.slurm <Dataset>
#   Stacked-XGBoost / Stacked-IsolationForest -> train_baseline.slurm <Dataset> xgboost|iforest,
#                                       with --export=ALL,SPARTA_BASELINE_VIEW=stacked
#   Stacked-NeuralNetwork            -> train_baseline_nn.slurm <Dataset>, same --export
#   GraphSAGE-1L / GraphSAGE-2L      -> train_gnn.slurm <Dataset>   (fixed params, no study)
# The Local-* models (SPARTA_BASELINE_VIEW=local) are forecast-only, so only the ODD cells are
# audited for them; their dumps are {stem}_local*.txt with plain 'Model: XGBoost' blocks.
# The Stacked-* models (SPARTA_BASELINE_VIEW=stacked: the baselines on all K steps, NOWCAST) are
# nowcast-only, so only the EVEN cells are audited; dumps {stem}_stacked*.txt, studies stacked_xgb_* / stacked_nn_*.
#
# Usage (repo root, on the machine that holds results/ — i.e. the cluster):
#   bash slurm/missing_runs.sh                # all datasets
#   bash slurm/missing_runs.sh AMLSim Tide    # subset
#
# The has_history rule needs python + pyarrow (the helper is scripts/missing_predictions.py
# --stale); without them it is skipped with a warning and only table EXISTENCE is checked.
#
# PREREQUISITE GUARD. A training cell can only run when its tag has (1) feature tables stamped
# with label_definition.json and (2) a current format-2 window store (the GPU jobs set
# SPARTA_REQUIRE_WINDOWS=1 and die in seconds without it — jobs 63017997/63017998 were 48 such
# tasks: the first-order Tide sweep was topped up before its features were even extracted).
# So a missing/top-up cell whose tag lacks either is reported as "blocked" and gets NO `->`
# resubmission command; the reason and the stage command to run first go to STDERR (stdout is
# filtered away by the `sed -n 's/^ *-> //p'` pipelines, which would otherwise look "complete").
# The guard checks files only — it cannot see queued jobs. When the missing stages are submitted in
# the SAME command (the extract -> build -> train chain with --dependency=afterok), set
#   MISSING_RUNS_CHAINED=1
# to switch the guard off and print every command. Same for a store disabled via
# SPARTA_WINDOW_STORE=off (then only the features are checked).
#
# Caveats: a cell that fails BY DESIGN (temporal_split guard on an infeasible grid edit)
# keeps showing as missing — check its .err log before resubmitting in a loop. Assumes the
# timeseries and baselines blocks share one storage template (they do; both are
# 'sqlite:///results/tuning/{study_name}.db'). Trial budgets are read from the dataset's own
# block in config/methods/config.yaml, falling back to the `defaults:` anchors — so LOWERING
# an n_trials after a sweep makes its cells read as complete, and raising it as top-up.

set -euo pipefail
shopt -s nullglob

source slurm/sweep_common.sh

MODELS="LSTM Transformer CNN-LSTM CNN-Transformer XGBoost NeuralNetwork IsolationForest
        Local-XGBoost Local-NeuralNetwork Local-IsolationForest
        Stacked-XGBoost Stacked-NeuralNetwork Stacked-IsolationForest GraphSAGE-1L GraphSAGE-2L"
# First-order audit (SPARTA_ORDER=1 bash slurm/missing_runs.sh): the CNN-based models and
# GraphSAGE have no first-order counterpart, so they are not part of that sweep. The stems below
# come from decode_train -> SPARTA_RUN_TAG, which already carries the _o1 infix, so the dumps,
# studies and .db files audited are the order-1 ones. The stacked nowcast baselines ARE part of it
# (all three baseline views per order, so every baseline cell pairs with its order-2 twin).
if [[ "$SPARTA_ORDER" == "1" ]]; then
    MODELS="LSTM Transformer XGBoost NeuralNetwork IsolationForest
            Local-XGBoost Local-NeuralNetwork Local-IsolationForest
            Stacked-XGBoost Stacked-NeuralNetwork Stacked-IsolationForest"
    SUBMIT_ENV="SPARTA_ORDER=1 "      # prefix for the printed resubmission commands
    # wICE does NOT forward the submitting shell's environment by default: a plain
    # `SPARTA_ORDER=1 sbatch ...` starts the job WITHOUT SPARTA_ORDER, so it silently runs order 2
    # and rewrites the order-2 outputs (smoke test 63208890-93, 2026-12-11). Every order-1 command
    # therefore carries an explicit --export=ALL (unless its own --export=ALL,... already does).
    ORDER_EXPORT="--export=ALL "
else
    SUBMIT_ENV=""
    ORDER_EXPORT=""
fi
TOTAL=$((N_TIMING * N_K * N_TASK))

# Predictions tables written before has_history existed (old label definition). One python call
# for the whole audit: it lists the basenames of results/predictions/*.parquet lacking the column.
STALE_CHECK=1
STALE_PREDS=$(python scripts/missing_predictions.py --stale 2>/dev/null) || STALE_CHECK=0
if [ "$STALE_CHECK" -eq 0 ]; then
    echo "WARNING: scripts/missing_predictions.py --stale failed (no python/pyarrow on PATH?) -> the" >&2
    echo "         has_history rule is NOT applied; only the existence of the predictions tables is." >&2
fi
# 0 iff the predictions table of metrics dump $1 exists and (when checkable) carries has_history.
_pred_ok() {
    local p
    p="results/predictions/$(basename "$1" .txt).parquet"
    [ -e "$p" ] || return 1
    [ "$STALE_CHECK" -eq 1 ] || return 0
    if grep -qxF "$(basename "$p")" <<<"$STALE_PREDS"; then return 1; fi
    return 0
}

# Reading a study's trial count needs the sqlite3 CLI; without it every tuned cell that has a
# .db lands in 'unknown?' (say so once, up front, rather than 24 times per model).
HAVE_SQLITE3=$(command -v sqlite3 2>/dev/null || true)
if [ -z "$HAVE_SQLITE3" ]; then
    echo "WARNING: no sqlite3 CLI on PATH -> can't count a study's trials, so every cell with a" >&2
    echo "         surviving results/tuning/*.db is reported as 'unknown?'. Load the conda env." >&2
fi

# type_dataset (the filename prefix) for a dataset block in config/data/config.yaml.
_type_dataset() {
    awk -v ds="$1" '
        $0 ~ "^"ds":" {in_ds=1; next}
        in_ds && /^[A-Za-z]/ {in_ds=0}
        in_ds && $1 == "type_dataset:" {print $2; exit}
    ' config/data/config.yaml | tr -d "'\""
}

# Optuna storage path template from config/methods/config.yaml, e.g.
# results/tuning/{study_name}.db; empty -> in-memory studies, no top-up detection.
DB_TMPL=$(grep -m1 -Eo "sqlite:///[^\"' ]*\{study_name\}[^\"' ]*" config/methods/config.yaml || true)
DB_TMPL="${DB_TMPL#sqlite:///}"
_db_path() { printf '%s' "${DB_TMPL%%\{study_name\}*}$1${DB_TMPL##*\{study_name\}}"; }

# Value of field $3 inside the "$1:" -> 2-space-indented "$2:" block of the methods config
# (e.g. _cfg_field defaults timeseries n_trials); empty when absent.
_cfg_field() {
    awk -v top="$1" -v sec="$2" -v key="$3" '
        $0 ~ "^"top":" {in_top=1; next}
        in_top && /^[^[:space:]#]/ {in_top=0}
        in_top && $1 == sec":" {in_sec=1; next}
        in_sec && /^  [^[:space:]#]/ {in_sec=0}
        in_sec && $1 == key":" {print $2; exit}
    ' config/methods/config.yaml | tr -d "'\""
}
# Trial budget for model $1 on dataset $2: the dataset's own override if it has one, else the
# shared `defaults:` anchor the per-dataset blocks merge in.
_budget_of() {
    local sec key v
    case $1 in
        LSTM|Transformer) sec=timeseries; key=n_trials ;;
        CNN-LSTM|CNN-Transformer) sec=cnn_seq; key=n_trials ;;
        XGBoost|Local-XGBoost|Stacked-XGBoost)             sec=baselines;  key=n_trials ;;
        NeuralNetwork|Local-NeuralNetwork|Stacked-NeuralNetwork) sec=baselines;  key=nn_n_trials ;;
        *)                echo ""; return ;;
    esac
    v=$(_cfg_field "$2" "$sec" "$key")
    [ -z "$v" ] && v=$(_cfg_field defaults "$sec" "$key")
    printf '%s' "$v"
}
# Finished (COMPLETE/PRUNED/FAIL) trials study $2 has in SQLite file $1 — the same states
# src/utils/setup.py:remaining_trials counts, so this matches what a resubmit would top up.
# Empty output = couldn't tell (no sqlite3 CLI, or an unreadable / study-less file).
_finished_trials() {
    [ -n "$HAVE_SQLITE3" ] || return 0
    sqlite3 "$1" "select count(*) from trials t join studies s on s.study_id = t.study_id \
        where s.study_name = '$2' and t.state in ('COMPLETE','PRUNED','FAIL');" 2>/dev/null || true
}

_kind_of() {
    case $1 in LSTM|Transformer) echo timeseries ;; CNN-LSTM|CNN-Transformer) echo cnnseq ;;
               Local-*) echo local ;; Stacked-*) echo stacked ;; GraphSAGE-*) echo gnn ;; *) echo baselines ;; esac
}
_study_of() {   # study name for model $1 on stem $2 ('' = untuned, no study)
    case $1 in
        LSTM)            echo "LSTM_$2" ;;
        Transformer)     echo "Transformer_$2" ;;
        CNN-LSTM)        echo "CNN-LSTM_$2" ;;
        CNN-Transformer) echo "CNN-Transformer_$2" ;;
        XGBoost)         echo "baseline_xgb_$2" ;;
        NeuralNetwork)   echo "baseline_nn_$2" ;;
        Local-XGBoost)       echo "local_xgb_$2" ;;
        Local-NeuralNetwork) echo "local_nn_$2" ;;
        Stacked-XGBoost)       echo "stacked_xgb_$2" ;;
        Stacked-NeuralNetwork) echo "stacked_nn_$2" ;;
        IsolationForest|Local-IsolationForest|Stacked-IsolationForest|GraphSAGE-*) echo "" ;;
    esac
}
_submit_of() {  # script + args resubmitting model $1 for dataset $2
    case $1 in
        LSTM)            echo "slurm/train_lstm.slurm $2 lstm" ;;
        Transformer)     echo "slurm/train_lstm.slurm $2 transformer" ;;
        CNN-LSTM)        echo "slurm/train_cnn_seq.slurm $2 lstm" ;;
        CNN-Transformer) echo "slurm/train_cnn_seq.slurm $2 transformer" ;;
        XGBoost)         echo "slurm/train_baseline.slurm $2 xgboost" ;;
        NeuralNetwork)   echo "slurm/train_baseline_nn.slurm $2" ;;
        IsolationForest) echo "slurm/train_baseline.slurm $2 iforest" ;;
        Local-XGBoost)         echo "slurm/train_local.slurm $2 xgboost" ;;
        Local-NeuralNetwork)   echo "slurm/train_local_nn.slurm $2" ;;
        Local-IsolationForest) echo "slurm/train_local.slurm $2 iforest" ;;
        # the stacked nowcast baselines reuse the window-baseline scripts; the view is an sbatch --export
        Stacked-XGBoost)       echo "--export=ALL,SPARTA_BASELINE_VIEW=stacked slurm/train_baseline.slurm $2 xgboost" ;;
        Stacked-NeuralNetwork) echo "--export=ALL,SPARTA_BASELINE_VIEW=stacked slurm/train_baseline_nn.slurm $2" ;;
        Stacked-IsolationForest) echo "--export=ALL,SPARTA_BASELINE_VIEW=stacked slurm/train_baseline.slurm $2 iforest" ;;
        GraphSAGE-*)           echo "slurm/train_gnn.slurm $2" ;;
    esac
}
_sorted() { printf '%s\n' $(printf '%s' "$1" | tr ',' ' ') | sort -n | paste -sd, -; }

CHAINED="${MISSING_RUNS_CHAINED:-0}"

# Directory of the window store of tag $1 — mirrors src/utils/setup.py:resolve_window_store_dir.
# Returns 1 (prints nothing) when the store is disabled.
_store_dir_of() {
    local raw lc
    raw=$(printf '%s' "${SPARTA_WINDOW_STORE:-}" | tr -d '[:space:]')
    lc=$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]')
    case "$lc" in off|0|none|false) return 1 ;; esac
    if [ -n "$raw" ]; then printf '%s/%s' "$raw" "$1"
    elif [ -n "${VSC_SCRATCH:-}" ]; then printf '%s/SPaRTA/windows/%s' "$VSC_SCRATCH" "$1"
    else printf 'results/windows/%s' "$1"
    fi
}

# Why a training cell of tag $1 (echo flag $2: true|false) cannot run yet: prints "features" (no
# stamped feature tables -> run extraction/relabel first), "store" (no window store -> build_windows)
# or "stale-store" (a store of another format/label definition -> rebuild); nothing when ready.
# Uses the globals $type (filename prefix) set by the dataset loop below.
_blocker() {
    local tag=$1 suffix="" dir part meta
    [ "$2" = "true" ] && suffix="_echo"
    if ! grep -qs '"anchor-tile-v1"' "results/features/$tag/label_definition.json"; then
        printf 'features'; return 0
    fi
    dir=$(_store_dir_of "$tag") || return 0          # store disabled: nothing more to check
    meta="$dir/${type}${suffix}_meta.json"
    for part in values offsets node_codes node_universe labels active; do
        [ -e "$dir/${type}${suffix}_${part}.npy" ] || { printf 'store'; return 0; }
    done
    [ -e "$meta" ] || { printf 'store'; return 0; }
    if ! grep -q '"format_version": 2' "$meta" || ! grep -q '"label_def": "anchor-tile-v1"' "$meta"; then
        printf 'stale-store'
    fi
    return 0
}

datasets=("$@")
[ ${#datasets[@]} -eq 0 ] && datasets=("${DATASETS[@]}")

for ds in "${datasets[@]}"; do
    resolve_dataset_arg "$ds"
    type=$(_type_dataset "$ds")
    if [ -z "$type" ]; then
        echo "ERROR: no type_dataset for '$ds' in config/data/config.yaml" >&2
        exit 1
    fi
    echo "=== $ds (files prefixed ${type}_; $TOTAL cells per model; neighbourhood order $SPARTA_ORDER) ==="
    gaps=0
    printed=""        # resubmission commands already printed for this dataset (see below)
    guard_tags=""     # " tag:reason" entries of tags the prerequisite guard blocked (this dataset)
    for model in $MODELS; do
        kind=$(_kind_of "$model")
        budget=$(_budget_of "$model" "$ds")
        miss="" topup="" unknown="" n_stale=0
        for ((i = 0; i < TOTAL; i++)); do
            decode_train "$i"
            # Local-* are forecast-only (the nowcast window baseline already is the local view).
            [[ $model == Local-* && $SPARTA_TASK == nowcast ]] && continue
            # Stacked-* are nowcast-only (the forecast window baseline already is the stacked view).
            [[ $model == Stacked-* && $SPARTA_TASK == forecast ]] && continue
            stem="${type}_${SPARTA_RUN_TAG}_K${SPARTA_K}_${SPARTA_TASK}"
            found=0 old=0
            for f in "results/experiments/${stem}_${kind}"*.txt; do
                bare=${model#Local-}; bare=${bare#Stacked-}
                if grep -qs "^Model: ${bare}\$" "$f"; then
                    if _pred_ok "$f"; then found=1; break; fi
                    old=1                     # metrics exist, predictions absent / without has_history
                fi
            done
            if [ "$found" -eq 0 ]; then
                miss="${miss},$i"
                if [ "$old" -eq 1 ]; then n_stale=$((n_stale + 1)); fi
                continue
            fi
            # Metrics exist. The study's own trial count decides whether tuning finished:
            # the SQLite is kept either way now, so its mere presence proves nothing.
            study=$(_study_of "$model" "$stem")
            if [ -z "$study" ] || [ -z "$DB_TMPL" ]; then
                continue                                      # untuned model / in-memory studies
            fi
            db=$(_db_path "$study")
            if [ ! -e "$db" ]; then
                continue     # no .db: a run from when completed studies were auto-deleted at
                             # full budget, so its metrics are already at n_trials -> complete
            fi
            done_trials=$(_finished_trials "$db" "$study")
            if [ -z "$done_trials" ] || [ -z "$budget" ]; then
                unknown="${unknown},$i"                       # no sqlite3, or no budget in the config
            elif [ "$done_trials" -lt "$budget" ]; then
                topup="${topup},$i"
            fi
        done
        miss="${miss#,}" topup="${topup#,}" unknown="${unknown#,}"
        if [ -z "$miss" ] && [ -z "$topup" ] && [ -z "$unknown" ]; then
            printf '  %-21s complete\n' "$model"
            continue
        fi
        gaps=1
        printf '  %-21s missing: %-24s top-up: %-16s unknown?: %s\n' \
            "$model" "${miss:-—}" "${topup:-—}" "${unknown:-—}"
        if [ "$n_stale" -gt 0 ]; then
            printf '    (%d of the missing cells have metrics but no predictions table with has_history: old label definition)\n' "$n_stale"
        fi
        want="${miss}${miss:+${topup:+,}}${topup}"
        # Prerequisite guard: keep only the cells whose tag has features + a current window store.
        blocked="" ready=""
        if [ "$CHAINED" -eq 1 ]; then
            ready="$want"
        else
            for i in $(printf '%s' "$want" | tr ',' ' '); do
                decode_train "$i"
                why=$(_blocker "$SPARTA_RUN_TAG" "$SPARTA_ECHO")
                if [ -z "$why" ]; then
                    ready="${ready},$i"
                else
                    blocked="${blocked},$i"
                    case "$guard_tags " in
                        *" ${SPARTA_RUN_TAG}:${why} "*) ;;
                        *) guard_tags="${guard_tags} ${SPARTA_RUN_TAG}:${why}" ;;
                    esac
                fi
            done
            ready="${ready#,}" blocked="${blocked#,}"
        fi
        if [ -n "$blocked" ]; then
            printf '    blocked (no features / window store yet, see the note below): %s\n' "$(_sorted "$blocked")"
        fi
        rerun=""
        [ -n "$ready" ] && rerun=$(_sorted "$ready")
        if [ -n "$rerun" ]; then
            sub=$(_submit_of "$model" "$ds")
            exp="$ORDER_EXPORT"
            case "$sub" in --export=ALL*) exp="" ;; esac     # the Stacked-* commands bring their own
            cmd="${SUBMIT_ENV}sbatch ${exp}--array=${rerun} ${sub}"
            # GraphSAGE-1L and GraphSAGE-2L are trained by ONE train_gnn.slurm task, so both models
            # map to the same command: print it once, or a pipe into `bash` submits it twice.
            case "$printed" in
                *"|$cmd|"*) ;;
                *) printf '    -> %s\n' "$cmd"; printed="$printed|$cmd|" ;;
            esac
        fi
    done
    [ "$gaps" -eq 0 ] && echo "  all models complete for $ds"
    if [ -n "$guard_tags" ]; then
        # stderr, not stdout: the `sed -n 's/^ *-> //p'` pipelines drop stdout, and an empty result
        # there would read as "nothing left to do". No line here starts with "->" for the same reason.
        {
            echo "GUARD ($ds): these tags are not ready, so NO resubmission command was printed for their cells:"
            for e in $guard_tags; do
                case "${e#*:}" in
                    features)    echo "  ${e%%:*}: no stamped feature tables in results/features/${e%%:*}/" ;;
                    store)       echo "  ${e%%:*}: features exist but there is no window store" ;;
                    stale-store) echo "  ${e%%:*}: the window store is of another format / label definition" ;;
                esac
            done
            echo "  Run the missing stage first (all tags of $ds; each is skipped when already done):"
            case "$guard_tags" in
                *:features*) echo "    ${SUBMIT_ENV}bash slurm/submit.sh slurm/extract_features_dynamic.slurm $ds" ;;
            esac
            echo "    ${SUBMIT_ENV}bash slurm/submit.sh slurm/build_windows.slurm $ds   # with --dependency=afterok:<extract job> if extraction is not finished"
            echo "  Then run this audit again. If those stages are ALREADY queued or are submitted in the same command"
            echo "  (extract -> build -> train chained with --dependency=afterok), set MISSING_RUNS_CHAINED=1 to print the commands."
        } >&2
    fi
    echo
done
