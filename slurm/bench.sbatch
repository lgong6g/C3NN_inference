#!/bin/bash
#SBATCH -A des_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -t 00:40:00
#SBATCH -J c3nn-bench
#SBATCH -o /pscratch/sd/d/dgebauer/C3NN/tensor_method/logs/%x-%j.out
# Classic C3NN vs optimised classic vs tensor method on one A100 (accuracy + speed).
cd $HOME/projects/C3NN_inference
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$HOME/.venvs/cosmo/bin/python -u benchmark_classic_vs_tensor.py "$@"
