#!/bin/bash -l
#SBATCH --cpus-per-task=1
#SBATCH --mem=1024mb
#SBATCH --time=00:10:00
#SBATCH --account=

module load lang/Python/3.12.3-GCCcore-13.3.0

ENV_NAME=gnn-env-ramses
PYTHON=python3.12
$PYTHON -m venv $ENV_NAME

source $ENV_NAME/bin/activate

pip install -r requirements.txt

pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
pip install --quiet pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.9.1+cpu.html
pip install --quiet torch-geometric

tar -czf "${ENV_NAME}.tar.gz" "$ENV_NAME"

deactivate