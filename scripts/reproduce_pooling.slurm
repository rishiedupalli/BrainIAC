#!/bin/bash
#SBATCH --job-name=brainiac_E5
#SBATCH --account=mlia
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm_logs/%x_%j.out
#SBATCH --error=results/slurm_logs/%x_%j.err

set -euo pipefail

cd "$HOME/MLIA/BrainIAC"

export PATH="$HOME/.conda/envs/brainiac/bin:$PATH"
export PYTHONNOUSERSITE=1

export BRAINIAC_ASSETS="$HOME/MLIA/BrainIAC-main/src"
export BRAINIAC_DATA_DIR="$BRAINIAC_ASSETS/data"
export BRAINIAC_PRETRAINED_CKPT="$BRAINIAC_ASSETS/checkpoints/BrainIAC.ckpt"

PYTHON="$HOME/.conda/envs/brainiac/bin/python"

echo "========================================"
echo "Experiment: E5 - Spatial pooling"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Git commit: $(git rev-parse HEAD)"
echo "========================================"

nvidia-smi

"$PYTHON" - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA unavailable"

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory (GiB):",
      torch.cuda.get_device_properties(0).total_memory / 1024**3)

x = torch.rand(128, 128, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("GPU computation successful")
PY

echo "========================================"
echo "E5: Pretrained encoder"
echo "========================================"

"$PYTHON" -u src/experiments/extract_pooled_features.py \
    --checkpoint "$BRAINIAC_PRETRAINED_CKPT" \
    --output-dir results/E5_regenerated/pretrained/features \
    --batch-size 4 \
    --val-fraction 0.2 \
    --seed 0 \
    --device cuda

echo "========================================"
echo "E5: Our E3 adapted encoder"
echo "========================================"

"$PYTHON" -u src/experiments/extract_pooled_features.py \
    --checkpoint results/E3_control/checkpoints/BrainIAC_simclr_finetuned.ckpt \
    --output-dir results/E5_regenerated/adapted/features \
    --batch-size 4 \
    --val-fraction 0.2 \
    --seed 0 \
    --device cuda

echo "========================================"
echo "Generated feature files"
echo "========================================"

ls -lh results/E5_regenerated/pretrained/features/
ls -lh results/E5_regenerated/adapted/features/

echo "========================================"
echo "E5 feature extraction completed"
echo "End time: $(date)"
echo "========================================"

