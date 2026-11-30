"""Shared pieces of the Stage-1 scripts train_classic_fast.py and train_tensor.py.

Data locations, targets, the compressor construction and the checkpoint format all
follow train_c3nn_ddp_2nodes.py, so that runs of the three scripts are interchangeable
downstream (train_nle.py reads the same summary files).
"""
import copy
import glob
import os

import numpy as np
import torch

from C3NN_MDN_compressor import C3NN_MDN_Compressor

# Inputs; override the directory with $C3NN_DATA (e.g. for tests on synthetic data).
DATA = os.environ.get("C3NN_DATA", "/pscratch/sd/l/lgong/C3NN_inference/data")
MAP_FILES = {
    "c3nn": "c3nn_training_maps_mmap_smoothed.npy",
    "nle": "nle_training_maps_mmap_smoothed.npy",
    "obs": "DES_Y3_mass_map/DES_Y3_real_obs_3patches_4zbins_512by512_smoothed.npy",
}
PARAMS_FILE = "full_parameters_2500nodes_Om_sigma8_w0_Aia_Mc_nu.npy"

# The five MOPED 2PCF coefficients appended to the summary.
#   inferred5: w.r.t. the five inferred parameters (columns 0, 4, 5, 6, 7 of the 17).  The Nov 2026
#              runs of train_c3nn_ddp_2nodes.py were trained with this input: their epoch-39
#              checkpoint reproduces its stored validation NLL only with it (2.19 vs 6.15).
#   first5:    the first five of the 17 coefficients, what load_data.load_partitioned_mmap
#              together with N_2PCF = 5 gives.
TWOPT_FILES = {
    "inferred5": "moped_coeffs_2PCF_grid_wrt_inferred_cosmologies.npy",
    "first5": "moped_coeffs_2PCF_grid.npy",
}
N_2PCF = 5      # as in train_c3nn_ddp_2nodes.py
N_PARAMS = 5    # Om, sigma8, w0, Aia, Mc


def open_maps(name: str) -> np.ndarray:
    """Memory-mapped smoothed maps [N, n_maps, 4, H, W]; the observation gets N = 1."""
    m = np.load(os.path.join(DATA, MAP_FILES[name]), mmap_mode="r")
    return m[None] if m.ndim == 4 else m


def load_targets(name: str, twopt: str = "inferred5"):
    """(parameters [N, N_PARAMS], 2PCF coefficients [N, N_2PCF]) in the row order of the map file."""
    idx = np.load(os.path.join(DATA, f"{name}_training_data_param_indices.npy"))
    params = np.load(os.path.join(DATA, PARAMS_FILE))[idx, :N_PARAMS]
    c2 = np.load(os.path.join(DATA, TWOPT_FILES[twopt]))[idx][:, :N_2PCF]
    return params.astype(np.float32), c2.astype(np.float32)


def configure_hparams(base, **overrides):
    """Copy of a `hyperparameters` object with the non-None overrides applied."""
    hp = copy.deepcopy(base)
    for k, v in overrides.items():
        if v is not None:
            if not hasattr(hp, k):
                raise AttributeError(f"hyperparameters has no field {k!r}")
            setattr(hp, k, v)
    return hp


def build_compressor(backbone, hparams, n_params=N_PARAMS, n_components=8,
                     compression_mode="separate", n_2pcf=N_2PCF):
    """C3NN_MDN_Compressor around `backbone`, wired as in train_c3nn_ddp_2nodes.train_c3nn_ddp.

    'separate': the FC layer compresses the high-order features only, the 2PCF is appended
                afterwards (summary dim = out_dim + n_2pcf).
    'joint':    the FC layer compresses high-order features and 2PCF together (summary dim = out_dim).
    """
    if compression_mode == "joint":
        raw_dim, n_2pcf_arg = backbone.highorder_dim + n_2pcf, 0
    elif compression_mode == "separate":
        raw_dim, n_2pcf_arg = backbone.highorder_dim, n_2pcf
    else:
        raise ValueError(compression_mode)
    return C3NN_MDN_Compressor(backbone=backbone, raw_dim=raw_dim, compressed_dim=hparams.out_dim,
                               n_params=n_params, n_components=n_components, n_2pcf=n_2pcf_arg)


def summary_dim(hparams, compression_mode, n_2pcf=N_2PCF):
    return hparams.out_dim + (n_2pcf if compression_mode == "separate" else 0)


def mode_suffix(compression_mode):
    """File-name suffix used by train_c3nn_ddp_2nodes.py for the 5-coefficient runs."""
    return "_moped_separate_5coeffs" if compression_mode == "separate" else "_5coeffs"


# ---------------------------------------------------------------------------
# Checkpoints: same file names and keys as train_c3nn_ddp_2nodes.py (plus "history")
# ---------------------------------------------------------------------------

def find_latest_checkpoint(checkpoint_dir: str):
    files = sorted(glob.glob(os.path.join(checkpoint_dir, "c3nn_epoch_*.pt")))
    return files[-1] if files else None


def save_checkpoint(checkpoint_dir, epoch, model, optimizer, scheduler, best_val_loss, best_state,
                    patience_ctr, history=None):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"c3nn_epoch_{epoch:04d}.pt")
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss, "best_state": best_state, "patience_ctr": patience_ctr,
                "history": history or []}, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def load_checkpoint(checkpoint_dir, model, optimizer, scheduler, device):
    """Restore the latest checkpoint in place.

    Returns None if there is none, else (path, start_epoch, best_val_loss, best_state, patience_ctr, history).
    """
    path = find_latest_checkpoint(checkpoint_dir)
    if path is None:
        return None
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    scheduler.load_state_dict(ck["scheduler_state_dict"])
    # C3NN_MDN_Compressor (and the backbones) skip BatchNorm on their first call; a restored
    # model has seen data, so its BatchNorm has to be applied from the first step on.
    for m in model.modules():
        if hasattr(m, "_bn_ready"):
            m._bn_ready = True
    return (path, ck["epoch"] + 1, ck["best_val_loss"], ck.get("best_state"), ck["patience_ctr"],
            ck.get("history", []))
