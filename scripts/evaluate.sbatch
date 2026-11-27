#!/usr/bin/env bash
#SBATCH --job-name=apertus-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${VIRTUAL_ENV:-$PWD/.venv}/bin/activate"
export HF_HUB_OFFLINE=1
exec srun python evaluate.py "$@"
