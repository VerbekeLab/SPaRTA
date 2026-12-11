#!/bin/bash
# Submit a per-dataset SPaRTA job with the dataset name appended to the job name,
# so Slurm notification emails (whose subject quotes Name=<job-name>) say which
# dataset they are about. Equivalent to:
#   sbatch --job-name=<script-basename>_<Dataset> [extra sbatch args] <script> <Dataset>
#
# Usage: bash slurm/submit.sh <script.slurm> <Dataset> [extra sbatch args...]
#   bash slurm/submit.sh slurm/relabel.slurm AMLWorld --parsable
#   bash slurm/submit.sh slurm/build_windows.slurm AMLWorld --parsable --dependency=afterok:12345
#   bash slurm/submit.sh slurm/train_lstm.slurm Tide --parsable --dependency=afterok:12346
#
# Stage order per dataset: [extract_features_dynamic.slurm for a fresh dataset] -> relabel.slurm
# (tile labels + label_definition.json for feature tables that already exist) -> build_windows.slurm
# -> train_*.slurm -> collect / extra_metrics -> scripts/audit_test_sets.py.
#
# LABEL GUARD. build_windows.slurm refuses a tag whose features/ directory has no current
# label_definition.json, which would cost a queued job. So a build_windows submission WITHOUT a
# --dependency (i.e. one that expects the marker to exist already) is checked here first and
# refused when a timing combo of the dataset lacks it: run slurm/relabel.slurm first. With a
# --dependency the marker may still be on its way, so nothing is checked.
# SPARTA_SKIP_LABEL_CHECK=1 bypasses the guard (e.g. when results/ is not visible from this node).
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash slurm/submit.sh <script.slurm> <Dataset> [extra sbatch args...]" >&2
    exit 1
fi

script=$1
dataset=$2
shift 2

base=$(basename "$script" .slurm)

if [[ "$base" == build_windows && "${SPARTA_SKIP_LABEL_CHECK:-0}" != "1" ]]; then
    chained=0
    for arg in "$@"; do
        case "$arg" in --dependency*|-d) chained=1 ;; esac
    done
    if [[ $chained -eq 0 ]]; then
        source "$(dirname "$0")/sweep_common.sh"
        resolve_dataset_arg "$dataset"
        unstamped=""
        for ((t = 0; t < N_TIMING; t++)); do
            tag="$(_grid TIMING_LABELS "$t")${ORDER_SUFFIX}"
            if ! grep -qs '"anchor-tile-v1"' "results/features/$tag/label_definition.json"; then
                unstamped="$unstamped $tag"
            fi
        done
        if [[ -n "$unstamped" ]]; then
            echo "ERROR: no current label_definition.json for $dataset in results/features/:$unstamped" >&2
            echo "       run  bash slurm/submit.sh slurm/relabel.slurm $dataset  first (or chain with --dependency=afterok:<relabel jobid>)." >&2
            exit 1
        fi
    fi
fi

# SPARTA_ORDER=1 (first-order baseline) reaches the job only through the environment, and wICE does
# NOT forward the submitting shell's environment by default (a plain `SPARTA_ORDER=1 sbatch ...`
# silently runs order 2 and rewrites the order-2 outputs). So order 1 gets an explicit --export=ALL,
# placed BEFORE "$@" so a caller's own --export still wins. The job name is marked too, so squeue /
# notification emails tell the two sweeps apart.
order_tag="" order_export=()
[[ "${SPARTA_ORDER:-2}" == "1" ]] && { order_tag="_o1"; order_export=(--export=ALL); }
# ${arr[@]+...}: an empty array is "unbound" under set -u in bash < 4.4.
exec sbatch --job-name="${base}_${dataset}${order_tag}" ${order_export[@]+"${order_export[@]}"} "$@" "$script" "$dataset"
