#!/bin/bash -l
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --time=120:00:00
#SBATCH --account=

set -euo pipefail

module load lang/Python/3.12.3-GCCcore-13.3.0

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ "$(basename "$SUBMIT_DIR")" = "src" ]; then
    PROJECT_ROOT="$(cd "$SUBMIT_DIR/.." && pwd)"
else
    PROJECT_ROOT="$(cd "$SUBMIT_DIR" && pwd)"
fi

workdir=/scratch/${USER}/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$workdir"

PROJECT_NAME=FullSplitConformalGNN
mkdir -p "$workdir/$PROJECT_NAME"
cp -r "$PROJECT_ROOT/." "$workdir/$PROJECT_NAME/"
cd "$workdir/$PROJECT_NAME/src"

ENV_NAME=gnn-env-ramses
ENV_ARCHIVE="${ENV_NAME}.tar.gz"
rm -rf "$ENV_NAME"
test ! -e "$ENV_NAME"
tar --extract --gzip --file "$ENV_ARCHIVE" --no-same-owner
test -x "$ENV_NAME/bin/python"
source "$ENV_NAME/bin/activate"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DATASET_NAME='Cora'
export NORMALIZE_FEATURES=FALSE
export RESULTS_FOLDERNAME='resultsAutoencoder'
export TRAIN_RATIO=0.1
export VALIDATION_RATIO=0.1
export TEST_RATIO=0.1
export N_RUNS=10
CALIBRATION_VALUES=(0.05 0.1 0.3 0.5)
LATENT_VALUES=(32 64 128 256)
CALIBRATION_INDEX=$((SLURM_ARRAY_TASK_ID / ${#LATENT_VALUES[@]}))
LATENT_INDEX=$((SLURM_ARRAY_TASK_ID % ${#LATENT_VALUES[@]}))
export CALIBRATION_RATIOS="${CALIBRATION_VALUES[$CALIBRATION_INDEX]}"
export LATENT_DIMS="${LATENT_VALUES[$LATENT_INDEX]}"
export SAVE_MODELS=FALSE
"$ENV_NAME/bin/python" main_sweep_autoencoder.py

deactivate

RESULTS_DIR="${workdir}/${PROJECT_NAME}/${RESULTS_FOLDERNAME}"
if [ -d "$RESULTS_DIR" ]; then
    mkdir -p "${PROJECT_ROOT}/${RESULTS_FOLDERNAME}"
    cp -r "$RESULTS_DIR/." "${PROJECT_ROOT}/${RESULTS_FOLDERNAME}/"
else
    echo "No ${RESULTS_FOLDERNAME} directory created under ${workdir}/${PROJECT_NAME}; skipping copy."
fi
