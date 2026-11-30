# C3NN-SBI: Physics-Informed Simulation-Based Inference with Interpretable NPCF Summaries

[![arXiv:2402.09526](https://img.shields.io/badge/arXiv-2402.09526-b31b1b.svg)](https://arxiv.org/abs/2402.09526)
[![arXiv:2602.16768](https://img.shields.io/badge/arXiv-2602.16768-b31b1b.svg)](https://arxiv.org/abs/2602.16768)

This repository contains code for **C3NN-SBI**, a simulation-based inference pipeline built on the Cosmological Correlator Convolutional Neural Network (C3NN). The learned summaries have an explicit correspondence to different orders of cosmological N-point correlation functions (NPCFs), combining ML efficiency with physical interpretability.

The current project paper is available on arXiv: https://arxiv.org/abs/2602.16768

## Architecture

The model architecture used in the original C3NN paper is shown below:

![C3NN architecture](repo_images/ccnn_architecture.png)

The model has two conceptual parts:

1. A CNN-based N-point moment map generator that builds moment maps recursively from an initial convolution.
2. A downstream network (classification or inference) that consumes these summaries.

## Interpretability

The interpretability of C3NN mainly exists in the following three aspects: (i) the output moment of a specific order N can be mathematically expressed in terms of the correlation function at the same order. This is unlike the often hard-to-interpret summary statistics extracted by conventional CNN models, (ii) through a regularization path analysis (Efron et al. 2004; Tang et al. 2014), which is integrated into the classifier part of our model, we can have a quantitative understanding of the relative importance of the different order moments in contributing to the model’s classification power. Moreover, (iii) we can investigate the trained filter weights by connecting individual pixels to form the configuration of any given NPCF. The filter weights for a given NPCF configuration directly allow us to rank different correlation function configurations within a given moment.

## Citation Request

If you use this codebase, please cite the following papers:

1. https://arxiv.org/abs/2011.03474
2. https://arxiv.org/abs/2402.09526
3. https://arxiv.org/abs/2602.16768

## Usage

Set hyperparameters in [`hyperparameters.py`](hyperparameters.py).

1. Run [`main.py`](main.py) when you want to train/evaluate a **single** configuration.
2. Run [`hyperparams_optimization.py`](hyperparams_optimization.py) when you want to do **automated hyperparameter optimization** (Optuna loop over many trials).

## Faster Stage 1: optimised backbone and tensor method

Two alternatives to `train_c3nn_ddp_2nodes.py` with the same compressor (`C3NN_MDN_Compressor`), loss, targets, train/validation split, checkpoint format and output files (`{tag}_compressor.pkl`, `{tag}_nle..._summaries.npy`, `{tag}_nle..._params.npy` for [`train_nle.py`](train_nle.py)). Hyperparameters come from [`hyperparameters.py`](hyperparameters.py); command-line options override them.

1. **Optimised classic backbone** ([`src/C3NN_fast.py`](src/C3NN_fast.py), [`train_classic_fast.py`](train_classic_fast.py)): `C3NN_hybrid_highorder_fast` is a drop-in for `C3NN_hybrid_highorder` (same constructor, `set_valid_masks`, input and escnn filters, so checkpoints of either load into the other) that convolves only the tiles containing valid anchors. Same features to float rounding; on an A100 about 4x faster per sample with 3x less memory (order 4, 50 filters).
   ```bash
   torchrun --nproc_per_node=4 train_classic_fast.py [--basis escnn|annulus] [--resume] [--test]
   ```
2. **Tensor method** ([`src/ring_tensors.py`](src/ring_tensors.py)): with isotropic filters that are constant on annuli, the masked mean of each correlator C_n is a polynomial in the ring weights whose coefficients Z_n (ring-binned n-point tensors) depend only on the map. Z is computed once per map, and training then only contracts Z with the learned weights (~3 s per epoch on one GPU, against ~5 min on 8 GPUs for the classic code). Orders up to 4 are implemented.
   ```bash
   python precompute_ring_tensors.py --init                      # output files + self-check on real maps
   srun -n 4 ... python precompute_ring_tensors.py --nshards 4   # Z for all maps (~40 min on 4 A100s)
   python train_tensor.py [--resume] [--test]
   ```
   The tensor backbone's weights (`corr_conv.conv.weights`) work unchanged in `C3NN_hybrid_highorder_fast(hparams, basis="annulus")`, so a model trained on Z can also be applied to maps.

`--twopt inferred5|first5` selects the five MOPED 2PCF coefficients (see `src/stage1_utils.py`). Checks: `python -m pytest tests/`; [`benchmark_classic_vs_tensor.py`](benchmark_classic_vs_tensor.py) compares accuracy and speed on the real maps. Like the rest of the repo, these need escnn (on Python 3.13: `lie_learn` from its GitHub repository; `py3nj`, which needs a Fortran compiler, is optional). SLURM scripts for Perlmutter are in [`slurm/`](slurm/).
