#!/bin/bash -l
# Build the snapshot 3x3 ego-network features for the timing sweep, for ONE dataset per
# submission:
#   sbatch slurm/extract_features_dynamic.slurm AMLWorld   # then AMLSim, Tide separately
# One array task per timing-combo. Each task writes results/features/<run_tag>/ so the
# combos coexist (no overwrite): per snapshot the feature table (on the echo/width window) and
# the label table (rows AND labels from the anchor's tile [end - step, end), label_def
# "anchor-tile-v1"), and label_definition.json (stamped when a fresh directory is created; a
# directory holding labels without a current marker is refused). This is the
# EXPENSIVE Stage-1 axis — feature extraction per snapshot: 39 snapshots for AMLWorld (6-hour
# grid), 199 for AMLSim (daily), 181 for Tide (2-day grid); the grid is per dataset, defined in
# slurm/sweep_common.sh. The cheap K/task axis is NOT swept here (the window store re-slices
# these same files for every training job).
#
# Feature tables that ALREADY exist from the old label definition are not re-extracted: relabel
# them with slurm/relabel.slurm (same array, no Louvain) before build_windows.slurm.
#
# Array range = N_TIMING-1 (4 combos -> 0-3). Keep in sync with slurm/sweep_common.sh
# (run `bash slurm/sweep_common.sh` to print the range). CPU job (multiprocessing Pool).

#SBATCH --job-name=sparta_extract_dyn
#SBATCH --output=slurm/logs/extract_dyn_%A_%a.out
#SBATCH --error=slurm/logs/extract_dyn_%A_%a.err
#SBATCH --array=0-3
# WALL TIME capped at 6h. This job IS resumable: measure_calculation.py skips snapshots whose
# feature AND label tables are already on disk, and save_table writes atomically, so a present
# file is a complete one. A task killed at the cap therefore continues where it stopped on
# resubmit — AMLSim (199 snapshots) and Tide (181) may need several rounds.
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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

echo "[$(date)] extract DYNAMIC: dataset=$SPARTA_DATASET tag=$SPARTA_RUN_TAG"\
     "(echo=$SPARTA_ECHO days_echo=$SPARTA_DAYS_ECHO width=$SPARTA_TIME_WIDTH)"

python -u src/methods/measure_calculation.py

echo finish
