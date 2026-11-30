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

## Tensor method: C3NN on precomputed ring tensors, with sbikit

A fast version of the two-stage pipeline (`train_c3nn_ddp_2nodes.py` → `train_nle.py` → MCMC) that never convolves the maps during training.

With isotropic filters that are constant on annuli, the masked mean of each C3NN correlator C_n is a polynomial in the ring weights whose coefficients Z_n (ring-binned n-point tensors) depend only on the map. Z is computed once per map; training then only contracts Z with the learned weights (order 4: ~3 s per epoch on one GPU, against ~5 min on 8 GPUs for the map-level code). For annulus filters the features are identical to the map-level ones (`tests/`). Orders 3 to 5 are implemented.

Training, the likelihood, sampling and metrics use [sbikit](https://github.com/D-Gebauer/sbikit):

| step | script | what it does |
|---|---|---|
| precompute | [`precompute_ring_tensors.py`](precompute_ring_tensors.py) | Z_n for every map (torch only) |
| Stage 1 | [`train_tensor.py`](train_tensor.py) | `sbikit` `VMIMCompressor` with the network `c3nn_tensor`: contraction → FC → GELU → BatchNorm, 2PCF appended; trained on the MDN loss as before. The MDN is kept as the NPE. |
| Stage 2 + posteriors | [`evaluate_fom.py`](evaluate_fom.py) | `sbikit.NLE` on the summaries, posteriors of the held-out test maps in one batched `torchemcee` ensemble under the CosmoGrid prior, 5D log figure of merit; the same for the compressor's own MDN posterior and for the 2PCF alone |

```bash
python precompute_ring_tensors.py --init                         # output files + self-check on real maps
srun -n 4 ... python precompute_ring_tensors.py --nshards 4      # Z_1..Z_4 for all maps (~40 min on 4 A100s)
srun -n 4 ... python precompute_ring_tensors.py --orders 5 --patch-mean --nshards 4    # Z_5 (~2 h), after --init
python train_tensor.py --order 4 --num-filts 50 --patience 30 --lr-patience 10
python evaluate_fom.py --compressor <model dir>/tensor_..._compressor.pt --label order4
python evaluate_fom.py --twopcf-only --label 2pcf
```

- [`src/ring_tensors.py`](src/ring_tensors.py): the precompute, the contraction and the network `C3NNTensorNet` (torch only, no escnn).
- [`src/c3nn_sbikit.py`](src/c3nn_sbikit.py): registers the network with sbikit; data loading (the Z files and the 2PCF side by side, read lazily), the splits by cosmology node, the CosmoGrid prior and the Stage-1 settings. `--twopt inferred5|first5` selects the five MOPED 2PCF coefficients.
- Order 5 (61 GB of training data) trains from host memory (`--data-location host`, chosen automatically when the data do not fit on the GPU).
- Requirements: `sbikit` (which brings `sbi` 0.27 and `torchemcee`). The scripts put the installed `sbi` ahead of the old copy in [`sbi/`](sbi/). Tests: `python -m pytest tests/` (the comparison with the classic code needs escnn).
- SLURM scripts for Perlmutter are in [`slurm/`](slurm/).
