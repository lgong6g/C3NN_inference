#!/bin/bash
#SBATCH -A des_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH -t 01:30:00
#SBATCH -J c3nn-ringZ
#SBATCH -o /pscratch/sd/d/dgebauer/C3NN/tensor_method/logs/%x-%j.out
# Ring tensors Z1..Z4 for the DES Y3 observation and all 69,500 simulated maps, one shard per GPU.
# Resumable: rows already flagged in {set}_done.npy are skipped.
cd $HOME/projects/C3NN_inference
PY=$HOME/.venvs/cosmo/bin/python
$PY -u precompute_ring_tensors.py --init "$@" || exit 1
srun -n 4 -c 32 --cpu-bind=cores --gpus-per-task=1 $PY -u precompute_ring_tensors.py --nshards 4 "$@"
