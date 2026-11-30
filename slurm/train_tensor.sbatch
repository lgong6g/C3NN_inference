#!/bin/bash
#SBATCH -A des_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -t 01:00:00
#SBATCH -J c3nn-tensor-train
#SBATCH -o /pscratch/sd/d/dgebauer/C3NN/tensor_method/logs/%x-%j.out
# Stage-1 compressor on the precomputed ring tensors (single GPU, data in VRAM).
# Hyperparameters default to hyperparameters.py; the Nov 2026 comparison runs used
#   sbatch slurm/train_tensor.sbatch --num-filts 50 --lr 1e-4 --out-dim 10 --seed 1750
cd $HOME/projects/C3NN_inference
$HOME/.venvs/cosmo/bin/python -u train_tensor.py "$@"
