"""Stage 1 of the tensor-method C3NN with sbikit: train the compression network on ring tensors.

The data vectors are [Z_3 | .. | Z_order | 2PCF] (precompute_ring_tensors.py); the network is
ring_tensors.C3NNTensorNet inside an sbikit VMIMCompressor, i.e. trained on -log q(theta | summary)
of a mixture density network, as train_c3nn_ddp_2nodes.py does for the map-level C3NN (same
head, optimiser, gradient clipping and train/validation split; see c3nn_sbikit.vmim_config).
The MDN is kept as the neural posterior estimate.

Outputs in --model-dir:
  {tag}_compressor.pt        sbikit checkpoint (sk.load after `import c3nn_sbikit`)
  {tag}_nle_summaries.npy    float32 [N_nle, summary dim], for the likelihood stage (evaluate_fom.py, train_nle.py)
  {tag}_nle_params.npy       float32 [N_nle, 5]
  {tag}_history.json         settings and losses per epoch

    python train_tensor.py --order 4 --num-filts 50 [--test]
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
import torch  # noqa: E402
from sbikit.compress import VMIMCompressor  # noqa: E402

import c3nn_sbikit as c3  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", type=int, default=4, help="highest correlator order (3..5)")
    ap.add_argument("--num-filts", type=int, default=50)
    ap.add_argument("--filter-size", type=int, default=15)
    ap.add_argument("--out-dim", type=int, default=10, help="compressed high-order summaries")
    ap.add_argument("--compression-mode", choices=["separate", "joint"], default="separate",
                    help="as in train_c3nn_ddp_2nodes.py: 2PCF appended after ('separate') or inside the FC layer")
    ap.add_argument("--twopt", choices=list(c3.TWOPT_FILES), default="inferred5")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=30, help="early-stopping patience in epochs")
    ap.add_argument("--lr-patience", type=int, default=10, help="epochs without improvement before the LR is halved")
    ap.add_argument("--mdn-components", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1750)
    ap.add_argument("--data-location", choices=["auto", "device", "host"], default="auto",
                    help="sbikit NetConfig.data_location; auto: 'host' if the training set exceeds 40 %% of the GPU")
    ap.add_argument("--in-memory", action="store_true", help="read the ring tensors into RAM instead of memory-mapping")
    ap.add_argument("--z-dir", nargs="+", default=None, help="precompute directories, searched in order")
    ap.add_argument("--model-dir", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method",
                                                        "sbikit_models"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("-t", "--test", action="store_true", help="smoke test: 3 epochs on the first 3200 rows")
    ap.add_argument("--verbose", action="store_true", help="log every epoch")
    args = ap.parse_args()
    t0 = time.time()
    device = sk.resolve_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False       # the contraction needs full float32

    orders = list(range(3, args.order + 1))
    x, theta, node = c3.load_set("c3nn", orders, args.twopt, args.z_dir, args.in_memory)
    tr, va = c3.stage1_split(node)
    if args.test:
        tr, va = tr[tr < 3200], va[va < 3200]
        va = va if len(va) else tr[-200:]
    location = args.data_location
    if location == "auto":
        gpu = torch.cuda.get_device_properties(device).total_memory if device.startswith("cuda") else float("inf")
        location = "host" if 4.0 * x.shape[1] * (len(tr) + len(va)) > 0.4 * gpu else "device"
    cfg = c3.vmim_config(args.order, args.num_filts, args.filter_size, args.compression_mode, args.lr,
                         args.batch_size, args.patience, args.lr_patience, 3 if args.test else args.max_epochs,
                         args.mdn_components, data_location=location)
    n_out = c3.n_summaries(args.out_dim, args.compression_mode)
    tag = (f"tensor_order{args.order}_filters{args.num_filts}_size{args.filter_size}_outdim{args.out_dim}"
           f"_{args.compression_mode}_lr{args.lr:.0e}_bs{args.batch_size}_pat{args.patience}_lrpat{args.lr_patience}"
           f"_2pcf-{args.twopt}_seed{args.seed}")
    model_dir = os.path.join(args.model_dir, "codetesting") if args.test else args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    print(f"{tag}\n  {len(tr)} train / {len(va)} validation rows, {x.shape[1]} columns "
          f"({4 * x.shape[1] * (len(tr) + len(va)) / 2**30:.1f} GiB), data on the {location}, device {device}",
          flush=True)

    lrs = []
    vmim = VMIMCompressor(n_out, cfg, device=device, seed=args.seed)
    if location == "device":            # sbikit copies the two sets to the device: read them once
        fit_args = (np.asarray(x[tr], dtype=np.float32), theta[tr], np.asarray(x[va], dtype=np.float32), theta[va])
    else:
        fit_args = (sk.LazyRows(x, tr), theta[tr], sk.LazyRows(x, va), theta[va])
    best = vmim.fit(*fit_args, callback=lambda info: lrs.append(info["lr"]), verbose=args.verbose)
    del fit_args
    epochs = len(vmim.history)
    print(f"Stage 1 complete: best validation loss {best:.4f} (epoch {int(np.argmin(vmim.history))} of {epochs}), "
          f"final LR {lrs[-1]:.1e}, {(time.time() - t0) / 60:.1f} min", flush=True)

    x_nle, theta_nle, _ = c3.load_set("nle", orders, args.twopt, args.z_dir)
    rows = slice(0, 3200) if args.test else slice(None)
    summaries = vmim(x_nle[rows] if args.test else x_nle)
    base = os.path.join(model_dir, tag)
    sk.save(vmim, base + "_compressor.pt", meta={"args": vars(args), "z_dirs": args.z_dir or c3.default_z_dirs()})
    np.save(base + "_nle_summaries.npy", summaries)
    np.save(base + "_nle_params.npy", theta_nle[rows].astype(np.float32))
    with open(base + "_history.json", "w") as fh:
        json.dump({"args": vars(args), "config": cfg, "best_val_loss": best, "val_loss": vmim.history,
                   "train_loss": vmim.train_history, "lr": lrs, "seconds": time.time() - t0}, fh, indent=1)
    print(f"Compressor  -> {base}_compressor.pt\nNLE summaries {summaries.shape} -> {base}_nle_summaries.npy\n"
          f"Stage 1 finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
