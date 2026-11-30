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
# Stage 1 of the tensor-method C3NN (sbikit VMIM on the precomputed ring tensors), one GPU.
# Order 5 trains from host memory (61 GB of data): ask for enough --mem or a full node; a 40 GB GPU suffices.
#   sbatch slurm/train_tensor.sbatch --order 4 --num-filts 50 --patience 30 --lr-patience 10 --seed 1750
cd $HOME/projects/C3NN_inference
$HOME/.venvs/cosmo/bin/python -u train_tensor.py "$@"
