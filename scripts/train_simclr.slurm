#!/bin/bash

#SBATCH --job-name=brainiac
#SBATCH --account=mlia
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=results/slurm_logs/%x_%j.out
#SBATCH --error=results/slurm_logs/%x_%j.err

set -euo pipefail

cd "$HOME/MLIA/BrainIAC"

export PYTHONNOUSERSITE=1
export PATH="$HOME/.conda/envs/brainiac/bin:$PATH"

export BRAINIAC_ASSETS="$HOME/MLIA/BrainIAC-main/src"
export BRAINIAC_DATA_DIR="$BRAINIAC_ASSETS/data"
export BRAINIAC_PRETRAINED_CKPT="$BRAINIAC_ASSETS/checkpoints/BrainIAC.ckpt"

CROP_MIN="${1:?Provide minimum crop area}"
EXPERIMENT="${2:?Provide experiment name}"

PYTHON="$HOME/.conda/envs/brainiac/bin/python"

echo "========================================"
echo "Experiment: $EXPERIMENT"
echo "Crop minimum: $CROP_MIN"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Git commit: $(git rev-parse HEAD)"
echo "========================================"

nvidia-smi

# Ensure the allocated GPU has sufficient memory.
"$PYTHON" - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA unavailable"

gpu = torch.cuda.get_device_properties(0)
memory = gpu.total_memory / 1024**3

print("GPU:", gpu.name)
print("GPU memory (GiB):", memory)

if memory < 75:
    raise SystemExit("An 80 GB GPU is required for this experiment.")
PY

"$PYTHON" -u src/finetune_simclr.py \
    --epochs 100 \
    --batch-size 128 \
    --lr 0.0001 \
    --weight-decay 0.00003 \
    --temperature 0.1 \
    --warmup-epochs 5 \
    --val-fraction 0.2 \
    --seed 0 \
    --crop-min "$CROP_MIN" \
    --device cuda \
    --output-dir "results/$EXPERIMENT/checkpoints"

echo "========================================"
echo "Experiment completed: $EXPERIMENT"
echo "End time: $(date)"
echo "========================================"

