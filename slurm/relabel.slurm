#!/bin/bash -l
# Stage 1.2 — rewrite the snapshot LABEL tables of ONE dataset to the anchor-tile definition
# (label_def "anchor-tile-v1": rows AND labels of snapshot i come from the tile [end_i - step,
# end_i), the features stay on the echo/width window), reusing the feature tables that are already
# on disk — no re-extraction, no Louvain:
#   sbatch slurm/relabel.slurm AMLWorld      # then AMLSim, Tide separately
# One array task per timing combo, the same tag decode as extract_features_dynamic.slurm, so each
# task rewrites results/features/<run_tag>/{type}_dynamic_{i}_labels* and stamps the directory
# with label_definition.json LAST. Without that marker build_windows.slurm (and the window store
# itself) refuses the tag. Cheap CPU job: it only re-reads the transactions and the feature tables'
# node columns. Idempotent: a tag already carrying the marker is a no-op re-run, and the tables are
# written atomically, so a task killed at the wall-time cap can simply be resubmitted.
#
# WHEN: after the old results are archived and BEFORE build_windows.slurm (see the chain below).
# A FRESH extraction (extract_features_dynamic.slurm) already writes tile labels and the marker, so
# this stage is only needed for feature tables extracted under the old label definition.
#   rel=$(sbatch --parsable slurm/relabel.slurm AMLWorld)
#   win=$(sbatch --parsable --dependency=afterok:$rel slurm/build_windows.slurm AMLWorld)
#
# Array range = N_TIMING-1 (4 combos -> 0-3). Keep in sync with slurm/sweep_common.sh
# (run `bash slurm/sweep_common.sh` to print the range). SPARTA_ORDER=1 relabels the first-order tags.

#SBATCH --job-name=sparta_relabel
#SBATCH --output=slurm/logs/relabel_%A_%a.out
#SBATCH --error=slurm/logs/relabel_%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
# The transactions are loaded once per task (AMLWorld / AMLSim / Tide frames, the same load as the
# extraction job, which gets 64G with its worker pool); the per-snapshot tile slices are small.
#SBATCH --mem=64G

#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --account=lp_verbekelab

#SBATCH --mail-type=ALL
#SBATCH --mail-user bruno.deprez@kuleuven.be

set -euo pipefail
mkdir -p slurm/logs

cd $VSC_DATA/SPaRTA

export PATH="${VSC_DATA}/miniconda3/bin:${PATH}"

source activate SPaRTA_env

# Dataset from the submission argument; timing combo from the array index.
source slurm/sweep_common.sh
resolve_dataset_arg "${1:-}"
decode_extract "$SLURM_ARRAY_TASK_ID"

echo "[$(date)] relabel (anchor-tile): dataset=$SPARTA_DATASET tag=$SPARTA_RUN_TAG"\
     "(echo=$SPARTA_ECHO days_echo=$SPARTA_DAYS_ECHO width=$SPARTA_TIME_WIDTH step=$SPARTA_TIME_STEP)"

python -u scripts/relabel_snapshots.py

echo finish
