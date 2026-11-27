#!/usr/bin/env bash
#SBATCH --job-name=apertus-train
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --time=02:30:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${VIRTUAL_ENV:-$PWD/.venv}/bin/activate"
export HF_HUB_OFFLINE=1
export SLURM_CPU_BIND=none
config=configs/best-single.yaml
if [[ $# -gt 0 ]]; then
    mkdir -p outputs/configs
    config=$(mktemp "outputs/configs/run-$1-XXXXXXXX")
    trap 'rm -f "$config"' EXIT
    python scripts/sweep_config.py "$1" > "$config"
fi
master=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export MASTER_ADDR=$(srun -N1 -n1 -w "$master" hostname -I | awk '{print $1}')
export MASTER_PORT=${MASTER_PORT:-29500}
export TRAIN_PROCESSES=$((SLURM_NNODES * 4))
srun --kill-on-bad-exit=1 bash -c '
    exec accelerate launch --config_file configs/zero3_multinode.yaml \
        --num_processes "$TRAIN_PROCESSES" --num_machines "$SLURM_NNODES" \
        --machine_rank "$SLURM_PROCID" --main_process_ip "$MASTER_ADDR" \
        --main_process_port "$MASTER_PORT" --mixed_precision bf16 \
        sft_train.py --config "$1" --ddp_timeout 5400
' bash "$config"
