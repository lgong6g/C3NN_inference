"""Posterior figure of merit for a set of NLE summaries (a Stage-1 compressor's, or the 2PCF alone), with sbikit.

Split of the nle set by cosmology node (node = row of the 70,000-row parameter file // 28):
  train  nodes < 2000           the nodes Stage 1 trained on
  val    held-out nodes, even   NLE early stopping only
  test   held-out nodes, odd    one map per node (fixed choice): the observations
The held-out nodes 2000..2499 are Stage 1's validation nodes, so neither stage trains on a test
cosmology and no test map is used for any model selection.

  likelihood  sbikit.NLE with its defaults, fitted on train with early stopping on val
  prior       the CosmoGrid prior: the box of the parameter grid, the (Om, sigma8) polygon and
              the CosmoGrid w0 edge w0 >= 1 / (Om - 1) + 0.01 (Kacprzak+23)
  posteriors  sbikit.sample_posteriors (batched torchemcee ensemble, default moves and
              convergence checks), walkers started around each test map's true parameters
  FoM         sbikit.metrics.log_fom over (Om, sigma8, w0, A_IA, Mc): -1/2 log det Cov

With --compressor (a train_tensor.py compressor pickle), the Stage-1 MDN head's own posterior
q(theta | x) -- the neural posterior estimate the compressor is trained with -- is evaluated on
the same test maps: 2000 draws per map inside the prior, and their log FoM.
Writes {out}/{label}.json and {label}_samples.npz.

  python evaluate_fom.py --summaries S.npy --params P.npy --label order4_seed1750 [--compressor C.pkl]
  python evaluate_fom.py --twopcf-only --label 2pcf_seed1750
"""
import argparse
import json
import os
import sys
import time

# The repo root holds an old vendored sbi (0.21): import the installed sbi (sbikit needs 0.27) by
# moving the script directory to the end of the search path.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE] + [_HERE]
sys.path.insert(0, os.path.join(_HERE, "src"))

import numpy as np  # noqa: E402
import sbikit as sk  # noqa: E402
import torch  # noqa: E402
from sbikit.metrics import log_fom  # noqa: E402

from stage1_utils import DATA, N_PARAMS, PARAMS_FILE, TWOPT_FILES, load_targets  # noqa: E402

PARAM_NAMES = ["Om", "sigma8", "w0", "A_ia", "bary_Mc"]
POLY_OM_S8 = [[0.1, 1.4], [0.2, 1.4], [0.5, 0.65], [0.5, 0.4], [0.3, 0.4], [0.1, 0.9]]
ROWS_PER_NODE = 28
N_TRAIN_NODES = 2000


def split_nodes(name="nle", seed=0):
    """Row indices (train, val, test) of the set; test has one row per test node."""
    node = np.load(os.path.join(DATA, f"{name}_training_data_param_indices.npy")) // ROWS_PER_NODE
    held = np.unique(node[node >= N_TRAIN_NODES])
    val_nodes, test_nodes = held[0::2], held[1::2]
    train = np.where(node < N_TRAIN_NODES)[0]
    val = np.where(np.isin(node, val_nodes))[0]
    rng = np.random.default_rng(seed)
    test = np.array([rng.choice(np.where(node == n)[0]) for n in test_nodes])
    return train, val, test


def cosmogrid_prior():
    """CosmoGrid prior over PARAM_NAMES: grid box, (Om, sigma8) polygon, w0 >= 1 / (Om - 1) + 0.01."""
    grid = np.load(os.path.join(DATA, PARAMS_FILE))[:, :N_PARAMS]
    low, high = grid.min(0), grid.max(0)
    w0_edge = sk.CurveBound2D.from_function(["Om", "w0"], lambda om: 1.0 / (om - 1.0), low[0], high[0],
                                            side="above", margin=0.01)
    return sk.Prior(low, high, constraints=[sk.Polygon2D(["Om", "sigma8"], POLY_OM_S8), w0_edge], names=PARAM_NAMES)


@torch.inference_mode()
def npe_samples(compressor_path, z_dirs, rows, twopt, prior, n=2000, seed=0, max_rounds=40):
    """(len(rows), n, 5) draws from the compressor's MDN posterior of each nle row, inside the prior.

    Rows whose MDN puts too little mass inside the prior (fewer than n of max_rounds * 8n draws)
    are NaN; returns (samples, fraction of draws inside the prior per row)."""
    import cloudpickle as cpk
    from ring_tensors import load_patch_mean
    with open(compressor_path, "rb") as fh:
        comp = cpk.load(fh).eval()
    bb = comp.backbone
    Z = [torch.from_numpy(np.asarray(load_patch_mean(z_dirs, "nle", k)[rows], dtype=np.float32))
         for k in range(bb.min_order, bb.order + 1)]
    pi_logits, mu, log_sigma = comp((*Z, torch.from_numpy(twopt[rows])))
    pi, sig = torch.softmax(pi_logits.double(), -1), log_sigma.double().clamp(-7.0, 7.0).exp()   # as mdn_nll_loss
    gen = torch.Generator().manual_seed(seed)
    out = np.full((len(rows), n, mu.shape[-1]), np.nan)
    frac = np.zeros(len(rows))
    for i in range(len(rows)):
        kept, got, drawn = [], 0, 0
        while got < n and drawn < max_rounds * 8 * n:
            c = torch.multinomial(pi[i], 8 * n, replacement=True, generator=gen)
            x = mu[i, c].double() + sig[i, c] * torch.randn(8 * n, mu.shape[-1], generator=gen, dtype=torch.float64)
            x = x[torch.isfinite(prior.log_prob(x.float()))]
            kept.append(x)
            got, drawn = got + len(x), drawn + 8 * n
        frac[i] = got / drawn
        if got >= n:
            out[i] = torch.cat(kept)[:n].numpy()
    return out, frac


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--summaries", help="Stage-1 NLE summaries [N_nle, d] (rows in nle-set order)")
    src.add_argument("--twopcf-only", action="store_true", help="use the 5 MOPED 2PCF coefficients as the summary")
    ap.add_argument("--params", help="Stage-1 NLE params [N_nle, 5] (checked against the data files)")
    ap.add_argument("--twopt", choices=list(TWOPT_FILES), default="inferred5")
    ap.add_argument("--compressor", default=None, help="Stage-1 tensor compressor pickle: also evaluate its MDN (NPE)")
    ap.add_argument("--z-dir", nargs="+", default=None, help="precompute directories (default: train_tensor.py's)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method", "fom"))
    ap.add_argument("--seed", type=int, default=1750, help="seed of the NLE fit")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    params, twopt = load_targets("nle", args.twopt)
    if args.twopcf_only:
        x = twopt
    else:
        x = np.load(args.summaries).astype(np.float32)
        if args.params is not None and not np.allclose(np.load(args.params), params):
            sys.exit("--params do not match the nle set's parameters: summaries in a different row order?")
    if len(x) != len(params):
        sys.exit(f"{len(x)} summaries for {len(params)} nle maps")
    train, val, test = split_nodes("nle")
    good = np.isfinite(x).all(1)
    train, val = train[good[train]], val[good[val]]
    if not good[test].all():
        sys.exit("non-finite summaries among the test observations")
    print(f"{args.label}: summary dim {x.shape[1]}; NLE train {len(train)} / val {len(val)} maps, "
          f"{len(test)} test observations; dropped {int((~good).sum())} non-finite rows", flush=True)

    nle = sk.NLE(device=args.device, seed=args.seed)
    nle.fit(x[train], params[train], x[val], params[val])
    t1 = time.time()

    prior = cosmogrid_prior()
    try:        # walkers start in a ball around each test map's true parameters
        post = sk.sample_posteriors(nle, x[test], prior, sk.MCMCConfig(seed=0), init_centre=params[test],
                                    init_sd=params[train].std(0))
        init = "ball"
    except ValueError as err:
        # a truth next to a prior edge can leave a ball walker that passes sbikit's support check in theta but
        # has a non-finite log-probability in the sampler's logit coordinates; start from prior draws instead
        print(f"{args.label}: ball start failed ({str(err)[:160]}...); sampling again with init='prior'", flush=True)
        post = sk.sample_posteriors(nle, x[test], prior, sk.MCMCConfig(seed=0, init="prior"))
        init = "prior"
    lf = log_fom(post.samples, list(range(N_PARAMS)))
    t2 = time.time()
    summary = {"label": args.label, "args": vars(args), "param_names": PARAM_NAMES, "n_test": len(test),
               "summary_dim": int(x.shape[1]), "log_fom_mean": float(np.nanmean(lf)),
               "log_fom_sem": float(np.nanstd(lf, ddof=1) / np.sqrt(np.isfinite(lf).sum())),
               "n_converged": int(post.converged.sum()), "mcmc_init": init, "time_s": {"nle": t1 - t0, "mcmc": t2 - t1},
               "test_rows": test.tolist(), "log_fom": lf.tolist()}
    arrays = {"nle_samples": post.samples, "truth": params[test], "test_rows": test}
    print(f"{args.label}: NLE mean log FoM {summary['log_fom_mean']:.3f} +- {summary['log_fom_sem']:.3f}, "
          f"{summary['n_converged']}/{len(test)} chains converged, NLE {t1 - t0:.0f} s, MCMC {t2 - t1:.0f} s",
          flush=True)

    if args.compressor:
        from precompute_ring_tensors import default_z_dir
        z_dirs = args.z_dir or [default_z_dir(15, 4), default_z_dir(15, 5)]
        s_npe, frac = npe_samples(args.compressor, z_dirs, test, twopt, prior)
        ok = np.isfinite(s_npe).all((1, 2))
        lf_npe = np.full(len(test), np.nan)
        if ok.any():
            lf_npe[ok] = log_fom(s_npe[ok], list(range(N_PARAMS)))
        summary["npe"] = {"log_fom_mean": float(np.nanmean(lf_npe)),
                          "log_fom_sem": float(np.nanstd(lf_npe, ddof=1) / np.sqrt(np.isfinite(lf_npe).sum())),
                          "n_too_little_prior_mass": int((~ok).sum()),
                          "prior_fraction_median": float(np.median(frac)), "log_fom": lf_npe.tolist()}
        arrays["npe_samples"] = s_npe
        print(f"{args.label}: NPE (MDN) mean log FoM {summary['npe']['log_fom_mean']:.3f} "
              f"+- {summary['npe']['log_fom_sem']:.3f}; {int((~ok).sum())} maps with too little prior mass, "
              f"median fraction of draws inside the prior {np.median(frac):.2f}", flush=True)

    with open(os.path.join(args.out, f"{args.label}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez(os.path.join(args.out, f"{args.label}_samples.npz"), **arrays)


if __name__ == "__main__":
    main()
