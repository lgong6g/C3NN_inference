#!/bin/bash
#SBATCH -A des_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH -t 02:00:00
#SBATCH -J c3nn-classic-resume
#SBATCH -o /pscratch/sd/d/dgebauer/C3NN/tensor_method/logs/%x-%j.out
# Old training loop (train_c3nn_ddp_2nodes.train_c3nn_ddp), 8 GPUs x batch 8, continued from the
# latest readable checkpoint of the collaborator's order-4 run.  Checkpoints every epoch; 2 h chunks
# (short jobs backfill): after 110 min the job resubmits itself (at most MAX_CHAIN times) and continues.
cd $HOME/projects/C3NN_inference
PY=$HOME/.venvs/cosmo/bin/python
SRC=/pscratch/sd/l/lgong/C3NN_inference/C3NN_Models/checkpoints/c3nn_separate_order_4_filters_50_size_15_lr_1.00e-04_features_256_blocks_3_transforms_5_batchsize_256_outdim_10_c3nnbs_8_model_hybrid_inch_4_bins_20_c3nn_stage1
OUT=$PSCRATCH/C3NN/tensor_method/runs/classic_oldscript_resumed_order4_filters50_size15_outdim10_bs8x8
CHAIN=${CHAIN:-0}
MAX_CHAIN=${MAX_CHAIN:-8}
$PY resume_classic_from_checkpoint.py --prepare --from-ckpt $SRC/c3nn_epoch_0039.pt --out $OUT || exit 1
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)
export MASTER_PORT=12355
timeout --signal=TERM --kill-after=60 110m \
    srun -N 2 -n 8 --ntasks-per-node=4 -c 32 --gpus-per-node=4 --gpu-bind=none --cpu-bind=cores $PY -u resume_classic_from_checkpoint.py --out $OUT "$@"
rc=$?
if [ ! -e $OUT/FINISHED ] && [ $rc -eq 124 ] && [ "$CHAIN" -lt "$MAX_CHAIN" ]; then
    sbatch --export=ALL,CHAIN=$((CHAIN + 1)) slurm/resume_classic.sbatch "$@"
fi
exit $rc
