#!/bin/bash
#SBATCH -A des_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH --gpus=4
#SBATCH -t 02:00:00
#SBATCH -J c3nn-classic-fast
#SBATCH -o /pscratch/sd/d/dgebauer/C3NN/tensor_method/logs/%x-%j.out
# Stage-1 compressor with the optimised classic backbone on the maps, 4 GPUs x batch 16 (DDP).
# 2 h chunks (short jobs backfill; 6 h ones did not start): stops cleanly after ~105 min and
# resubmits itself with --resume (at most MAX_CHAIN times).
# Hyperparameters default to hyperparameters.py; the Nov 2026 comparison runs used
#   sbatch slurm/train_classic_fast.sbatch --basis escnn --num-filts 50 --lr 1e-4 --out-dim 10 --batch-size 16
cd $HOME/projects/C3NN_inference
CHAIN=${CHAIN:-0}
MAX_CHAIN=${MAX_CHAIN:-10}
MARK=$PSCRATCH/C3NN/tensor_method/logs/resume-needed-$SLURM_JOB_ID
RESUME=""; [ "$CHAIN" -gt 0 ] && RESUME="--resume"
$HOME/.venvs/cosmo/bin/torchrun --nproc_per_node=4 train_classic_fast.py --stop-after-s 6300 \
    --resume-marker $MARK $RESUME "$@"
rc=$?
if [ -e $MARK ] && [ "$CHAIN" -lt "$MAX_CHAIN" ]; then
    rm -f $MARK
    sbatch --export=ALL,CHAIN=$((CHAIN + 1)) slurm/train_classic_fast.sbatch "$@"
fi
exit $rc
