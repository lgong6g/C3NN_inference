"""The tensor-method C3NN as an sbikit pipeline: network registration, data, splits and prior.

    import sbikit as sk, c3nn_sbikit as c3
    x, theta, node = c3.load_set("c3nn", orders=[3, 4])              # lazy [Z_3 | Z_4 | 2PCF], nothing read yet
    tr, va = c3.stage1_split(node)
    vmim = sk.compress.VMIMCompressor(15, c3.vmim_config(order=4, num_filts=50), device="cuda", seed=0)
    vmim.fit(sk.LazyRows(x, tr), theta[tr], sk.LazyRows(x, va), theta[va])
    s = vmim(x)                                                      # summaries for sk.NLE
    sk.save(vmim, "compressor.pt")                                   # sk.load needs `import c3nn_sbikit` first

Importing this module registers the network "c3nn_tensor" (ring_tensors.C3NNTensorNet) with sbikit;
its options go in NetConfig.network_kwargs.
"""
import os

import numpy as np
import sbikit as sk
from sbikit.compress import register_network

from ring_tensors import C3NNTensorNet, load_patch_mean

# Inputs; override the directory with $C3NN_DATA (e.g. for tests on synthetic data).
DATA = os.environ.get("C3NN_DATA", "/pscratch/sd/l/lgong/C3NN_inference/data")
MAP_FILES = {
    "c3nn": "c3nn_training_maps_mmap_smoothed.npy",
    "nle": "nle_training_maps_mmap_smoothed.npy",
    "obs": "DES_Y3_mass_map/DES_Y3_real_obs_3patches_4zbins_512by512_smoothed.npy",
}
PARAMS_FILE = "full_parameters_2500nodes_Om_sigma8_w0_Aia_Mc_nu.npy"
PARAM_NAMES = ["Om", "sigma8", "w0", "A_ia", "bary_Mc"]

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
N_2PCF = 5
N_PARAMS = 5
ROWS_PER_NODE = 28       # rows of the 70,000-row parameter file per CosmoGrid node (2,500 nodes)
N_TRAIN_NODES = 2000     # nodes 0..1999 train, 2000..2499 are held out
POLY_OM_S8 = [[0.1, 1.4], [0.2, 1.4], [0.5, 0.65], [0.5, 0.4], [0.3, 0.4], [0.1, 0.9]]


@register_network("c3nn_tensor", overwrite=True)
def _c3nn_tensor(n_in, n_out, config):
    net = C3NNTensorNet(n_out, **config.network_kwargs)
    if net.n_in != n_in:
        raise ValueError(f"the data vectors have {n_in} columns, the c3nn_tensor network with "
                         f"{config.network_kwargs} expects {net.n_in} (Z columns + 2PCF)")
    return net


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def default_z_dir(filter_size, order):
    return os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method",
                        f"ring_tensors_fs{filter_size}_order{order}")


def default_z_dirs(filter_size=15):
    """The directories precompute_ring_tensors.py writes Z_1..Z_4 and Z_5 to."""
    return [default_z_dir(filter_size, 4), default_z_dir(filter_size, 5)]


def open_maps(name: str) -> np.ndarray:
    """Memory-mapped smoothed maps [N, n_maps, 4, H, W]; the observation gets N = 1."""
    m = np.load(os.path.join(DATA, MAP_FILES[name]), mmap_mode="r")
    return m[None] if m.ndim == 4 else m


def load_targets(name: str, twopt: str = "inferred5"):
    """(parameters [N, 5], 2PCF coefficients [N, 5], node id [N]) in the row order of the map file."""
    idx = np.load(os.path.join(DATA, f"{name}_training_data_param_indices.npy"))
    params = np.load(os.path.join(DATA, PARAMS_FILE))[idx, :N_PARAMS]
    c2 = np.load(os.path.join(DATA, TWOPT_FILES[twopt]))[idx][:, :N_2PCF]
    return params.astype(np.float64), c2.astype(np.float32), idx // ROWS_PER_NODE


def load_set(name: str, orders, twopt: str = "inferred5", z_dirs=None, in_memory: bool = False):
    """The data vectors [Z_orders[0] | .. | Z_orders[-1] | 2PCF] of a set, with parameters and node ids.

    Returns (x, theta, node): x is an sbikit LazyColumns over the patch-mean files of the
    precompute (read on access), or a float32 array with in_memory=True.
    """
    theta, c2, node = load_targets(name, twopt)
    x = sk.LazyColumns([load_patch_mean(z_dirs or default_z_dirs(), name, n) for n in orders] + [c2])
    return (np.asarray(x, dtype=np.float32) if in_memory else x), theta, node


def stage1_split(node):
    """(train rows, validation rows) of the c3nn set: nodes < 2000 / the held-out nodes (the last 20 %)."""
    return np.flatnonzero(node < N_TRAIN_NODES), np.flatnonzero(node >= N_TRAIN_NODES)


def nle_split(node, seed: int = 0):
    """(train, val, test) rows of the nle set.

    train: the nodes Stage 1 trained on.  The held-out nodes alternate between val (early stopping
    of the likelihood) and test, where one map per node (a fixed draw) is an observation.  No test
    cosmology is trained on by either stage.
    """
    held = np.unique(node[node >= N_TRAIN_NODES])
    val_nodes, test_nodes = held[0::2], held[1::2]
    rng = np.random.default_rng(seed)
    test = np.array([rng.choice(np.flatnonzero(node == n)) for n in test_nodes])
    return np.flatnonzero(node < N_TRAIN_NODES), np.flatnonzero(np.isin(node, val_nodes)), test


def cosmogrid_prior() -> sk.Prior:
    """CosmoGrid prior over PARAM_NAMES: the box of the grid, the (Om, sigma8) polygon and the
    edge w0 >= 1 / (Om - 1) + 0.01 (Kacprzak+23)."""
    grid = np.load(os.path.join(DATA, PARAMS_FILE))[:, :N_PARAMS]
    low, high = grid.min(0), grid.max(0)
    w0_edge = sk.CurveBound2D.from_function(["Om", "w0"], lambda om: 1.0 / (om - 1.0), low[0], high[0],
                                            side="above", margin=0.01)
    return sk.Prior(low, high, constraints=[sk.Polygon2D(["Om", "sigma8"], POLY_OM_S8), w0_edge], names=PARAM_NAMES)


# ---------------------------------------------------------------------------
# Stage-1 configuration
# ---------------------------------------------------------------------------

def vmim_config(order=4, num_filts=50, filter_size=15, compression="separate", lr=1e-4, batch_size=64,
                patience=30, lr_patience=10, epochs=1000, components=8, **overrides) -> dict:
    """NetConfig fields of the tensor-method Stage 1, following train_c3nn_ddp_2nodes.py:
    Adam, gradient clipping at 5, the LR halved on a validation plateau, an MDN with `components`
    Gaussians that is linear in the summaries and is kept as the NPE.  The ring tensors are not
    rescaled (that would break their correspondence with <C_n>)."""
    cfg = {
        "network": "c3nn_tensor",
        "network_kwargs": {"num_filts": num_filts, "order": order, "filter_size": filter_size,
                           "n_2pcf": N_2PCF, "compression": compression},
        "input_scaling": "identity", "optimizer": "adam", "weight_decay": 0.0, "lr": lr, "batch_size": batch_size,
        "grad_clip": 5.0, "schedule": "plateau", "plateau_factor": 0.5, "plateau_patience": lr_patience,
        "patience": patience, "epochs": epochs, "components": components, "mdn_layers": 0, "keep_mdn": True,
        "eval_batch_size": 512,
    }
    cfg.update(overrides)
    return cfg


def n_summaries(out_dim: int, compression: str = "separate") -> int:
    return out_dim + (N_2PCF if compression == "separate" else 0)
