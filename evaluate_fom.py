"""Likelihood stage and posterior figure of merit of a tensor-method C3NN (or of the 2PCF alone), with sbikit.

  summaries   the Stage-1 compressor's (train_tensor.py), or the 5 MOPED 2PCF coefficients
  split       c3nn_sbikit.nle_split: nle maps of the Stage-1 training nodes train the likelihood, the
              held-out nodes alternate between its validation set and the test observations
  likelihood  sbikit.NLE with its defaults
  prior       the CosmoGrid prior (c3nn_sbikit.cosmogrid_prior)
  posteriors  sbikit.sample_posteriors: all test observations in one batched torchemcee ensemble with
              the default moves and convergence checks
  FoM         sbikit.metrics.log_fom over (Om, sigma8, w0, A_IA, Mc): -1/2 log det Cov, per observation
  NPE         with a compressor: its MDN posterior q(theta | x) restricted to the prior
              (VMIMCompressor.mdn_sample), evaluated on the same observations

Writes {out}/{label}.json and {label}_samples.npz.

    python evaluate_fom.py --compressor M/tensor_..._compressor.pt --label order4_seed1750
    python evaluate_fom.py --twopcf-only --label 2pcf_seed1750
"""
import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
# the repo root holds an old vendored sbi (0.21); sbikit needs the installed one
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE] + [_HERE]
sys.path.insert(0, os.path.join(_HERE, "src"))

import numpy as np  # noqa: E402
import sbikit as sk  # noqa: E402
from sbikit.metrics import log_fom  # noqa: E402

import c3nn_sbikit as c3  # noqa: E402


def mean_sem(values):
    good = np.isfinite(values)
    return float(np.mean(values[good])), float(np.std(values[good], ddof=1) / np.sqrt(good.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--compressor", help="Stage-1 checkpoint of train_tensor.py")
    src.add_argument("--twopcf-only", action="store_true", help="use the 5 MOPED 2PCF coefficients as the summary")
    ap.add_argument("--twopt", choices=list(c3.TWOPT_FILES), default=None,
                    help="2PCF coefficients (default: the compressor's, or inferred5)")
    ap.add_argument("--z-dir", nargs="+", default=None, help="precompute directories (default: the compressor's)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method",
                                                  "sbikit_fom"))
    ap.add_argument("--seed", type=int, default=1750, help="seed of the NLE fit")
    ap.add_argument("--n-test", type=int, default=None, help="only the first N test observations (testing)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = sk.resolve_device(args.device)
    t0 = time.time()

    vmim = x_raw = None
    if args.twopcf_only:
        theta, s, node = c3.load_targets("nle", args.twopt or "inferred5")
    else:
        vmim, meta = sk.load(args.compressor, device, return_meta=True)
        train_args = meta["meta"]["args"]
        net = vmim.config.network_kwargs
        x_raw, theta, node = c3.load_set("nle", range(3, net["order"] + 1), args.twopt or train_args["twopt"],
                                         args.z_dir or meta["meta"]["z_dirs"])
        s = vmim(x_raw)
    train, val, test = c3.nle_split(node)
    test = test[:args.n_test]
    good = np.isfinite(s).all(1)
    if not good[test].all():
        sys.exit("non-finite summaries among the test observations")
    train, val = train[good[train]], val[good[val]]
    print(f"{args.label}: summary dim {s.shape[1]}; NLE train {len(train)} / val {len(val)} maps, {len(test)} test "
          f"observations; dropped {int((~good).sum())} non-finite rows", flush=True)

    nle = sk.NLE(device=device, seed=args.seed)
    nle.fit(s[train], theta[train], s[val], theta[val])
    t1 = time.time()

    prior = c3.cosmogrid_prior()
    try:        # walkers start in a ball around each test map's true parameters
        post = sk.sample_posteriors(nle, s[test], prior, sk.MCMCConfig(seed=0), init_centre=theta[test],
                                    init_sd=theta[train].std(0))
        init = "ball"
    except ValueError as err:
        # a truth next to a prior edge can leave a walker with a non-finite start: use prior draws instead
        print(f"{args.label}: ball start failed ({str(err)[:160]}...); sampling again with init='prior'", flush=True)
        post = sk.sample_posteriors(nle, s[test], prior, sk.MCMCConfig(seed=0, init="prior"))
        init = "prior"
    lf = log_fom(post.samples, list(range(c3.N_PARAMS)))
    t2 = time.time()
    mean, sem = mean_sem(lf)
    summary = {"label": args.label, "args": vars(args), "param_names": c3.PARAM_NAMES, "n_test": len(test),
               "summary_dim": int(s.shape[1]), "log_fom_mean": mean, "log_fom_sem": sem,
               "n_converged": int(post.converged.sum()), "mcmc_init": init,
               "time_s": {"nle": t1 - t0, "mcmc": t2 - t1}, "test_rows": test.tolist(), "log_fom": lf.tolist()}
    arrays = {"nle_samples": post.samples, "truth": theta[test], "test_rows": test}
    print(f"{args.label}: NLE mean log FoM {mean:.3f} +- {sem:.3f}, {summary['n_converged']}/{len(test)} chains "
          f"converged, NLE {t1 - t0:.0f} s, MCMC {t2 - t1:.0f} s", flush=True)

    if vmim is not None:
        npe, fraction = vmim.mdn_sample(sk.LazyRows(x_raw, test), 2000, prior, seed=0, return_acceptance=True)
        ok = np.isfinite(npe).all((1, 2))
        lf_npe = np.full(len(test), np.nan)
        if ok.any():
            lf_npe[ok] = log_fom(npe[ok], list(range(c3.N_PARAMS)))
        mean, sem = mean_sem(lf_npe) if ok.any() else (float("nan"), float("nan"))
        summary["npe"] = {"log_fom_mean": mean, "log_fom_sem": sem, "n_too_little_prior_mass": int((~ok).sum()),
                          "prior_fraction_median": float(np.median(fraction)), "log_fom": lf_npe.tolist()}
        arrays["npe_samples"] = npe
        print(f"{args.label}: NPE (MDN) mean log FoM {mean:.3f} +- {sem:.3f}; {int((~ok).sum())} maps with too "
              f"little prior mass, median fraction of draws inside the prior {np.median(fraction):.2f}", flush=True)

    with open(os.path.join(args.out, f"{args.label}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez(os.path.join(args.out, f"{args.label}_samples.npz"), **arrays)


if __name__ == "__main__":
    main()
