"""Stage 1 with the tensor method: train the C3NN + MDN-VMIM compressor on precomputed ring tensors.

Counterpart of train_c3nn_ddp_2nodes.py with the same head, loss, targets, train/validation
split (last 20 % = validation), optimiser, scheduler, early stopping, checkpoint format and
output files.  Only the backbone differs: RingTensorBackbone contracts the ring tensors Z
written by precompute_ring_tensors.py with the ring weights, instead of convolving the maps
(the filters are boxcar annuli instead of escnn's smooth rings).  One GPU, all Z in VRAM
(orders 3 + 4: 6 GiB for 28k training samples), ~3 s per epoch on an A100.

Outputs:
  {model_dir}/{tag}{suffix}_compressor.pkl            -- cloudpickle of the final compressor
  {model_dir}/{tag}_nle{suffix}_summaries.npy         -- float32 [N_nle, summary dim]
  {model_dir}/{tag}_nle{suffix}_params.npy            -- float32 [N_nle, n_params]
  {model_dir}/{tag}{suffix}_history.json              -- losses and timings per epoch
  {model_dir}/checkpoints/{tag}{suffix}/c3nn_epoch_{NNNN}.pt

Usage:
    python train_tensor.py [--num-filts 50 --lr 1e-4] [--resume] [--test]
Hyperparameters default to hyperparameters.py; the options override them.
"""
import argparse
import datetime
import json
import os
import random
import sys
import time

import cloudpickle as cpk
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from C3NN_MDN_compressor import mdn_nll_loss  # noqa: E402
from hyperparameters import hparams  # noqa: E402
from precompute_ring_tensors import default_z_dir  # noqa: E402
from ring_tensors import MAX_ORDER, RingTensorBackbone, load_patch_mean, to_device_chunked  # noqa: E402
from stage1_utils import (N_2PCF, TWOPT_FILES, build_compressor, configure_hparams, load_checkpoint,  # noqa: E402
                          load_targets, mode_suffix, save_checkpoint)


# ---------------------------------------------------------------------------
# Stage 1 training
# ---------------------------------------------------------------------------

def train_tensor(
    hparams,
    ring_tensors,
    training_parameters: np.ndarray,
    training_2pt: np.ndarray,
    checkpoint_dir: str,
    n_components: int = 8,
    max_epochs: int = 300,
    early_stop_patience: int = 10,
    checkpoint_every: int = 20,
    resume: bool = False,
    verbose: bool = True,
    test: bool = False,
    compression_mode: str = "separate",
    batch_size: int = 64,
    device: str = "cuda",
    lr_patience: int = 20,
):
    """Train RingTensorBackbone + MDN-VMIM compressor (arguments as train_c3nn_ddp_2nodes.train_c3nn_ddp).

    ring_tensors: [Z_3, ..., Z_order], each [N, U_n] averaged over patches (load_patch_mean).
    lr_patience: ReduceLROnPlateau patience (20 in train_c3nn_ddp; the LR is only ever reduced
    if it is smaller than early_stop_patience).
    Returns (compressor with the best weights, frozen, on CPU; best validation NLL; history).
    """
    device = torch.device(device)
    N = len(training_parameters)
    n_val = max(1, int(0.2 * N))
    n_tr = N - n_val
    Z = [to_device_chunked(z[:N], device) for z in ring_tensors]
    theta = torch.as_tensor(training_parameters, dtype=torch.float32, device=device)
    c2 = torch.as_tensor(training_2pt, dtype=torch.float32, device=device)

    backbone = RingTensorBackbone(hparams, n_2pcf=N_2PCF)
    compressor = build_compressor(backbone, hparams, theta.shape[1], n_components, compression_mode).to(device)
    optimizer = optim.Adam(compressor.parameters(), lr=hparams.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=lr_patience)

    start_epoch, best_val_loss, best_state, patience_ctr, history = 0, float("inf"), None, 0, []
    if resume:
        restored = load_checkpoint(checkpoint_dir, compressor, optimizer, scheduler, device)
        if restored is None:
            print("--resume requested but no checkpoint found; starting fresh.")
        else:
            path, start_epoch, best_val_loss, best_state, patience_ctr, history = restored
            print(f"Resumed from checkpoint: {path}  (epoch {start_epoch})")
    if verbose:
        print(f"{n_tr} train / {n_val} val samples, Z in memory: "
              f"{sum(z.numel() for z in Z) * 4 / 2**30:.1f} GiB, batch {batch_size}", flush=True)

    def inputs(idx):
        return (*[z[idx] for z in Z], c2[idx])

    n_epochs = 3 if test else max_epochs
    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()
        compressor.train()
        perm = torch.randperm(n_tr, device=device)
        epoch_loss, n_batches = 0.0, 0
        for a in range(0, n_tr - batch_size + 1, batch_size):       # the ragged last batch is dropped
            idx = perm[a:a + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = mdn_nll_loss(*compressor(inputs(idx)), theta[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(compressor.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        compressor.eval()
        with torch.no_grad():       # mean over validation batches, as in train_c3nn_ddp
            val_losses = []
            for a in range(n_tr, N, batch_size):
                idx = torch.arange(a, min(a + batch_size, N), device=device)
                val_losses.append(mdn_nll_loss(*compressor(inputs(idx)), theta[idx]).item())
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)

        avg_train = epoch_loss / max(1, n_batches)
        history.append({"epoch": epoch, "train_nll": avg_train, "val_nll": val_loss,
                        "t_epoch_s": time.time() - t0, "lr": optimizer.param_groups[0]["lr"]})
        if verbose and (epoch % 10 == 0 or epoch < 5):
            print(f"Stage 1 | Epoch {epoch:4d} | train NLL {avg_train:.4f} | val NLL {val_loss:.4f} | "
                  f"{history[-1]['t_epoch_s']:.2f} s", flush=True)

        stop = False
        if not np.isfinite(val_loss):
            print(f"Stage 1: non-finite validation loss at epoch {epoch}, stopping")
            stop = True
        elif val_loss < best_val_loss:
            best_val_loss, patience_ctr = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in compressor.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= early_stop_patience and not test:
                if verbose:
                    print(f"Stage 1: early stopping at epoch {epoch} (best val NLL {best_val_loss:.4f})")
                stop = True
        if stop or (epoch + 1) % checkpoint_every == 0:
            save_checkpoint(checkpoint_dir, epoch, compressor, optimizer, scheduler, best_val_loss, best_state,
                            patience_ctr, history)
        if stop:
            break

    if best_state is not None:
        compressor.load_state_dict(best_state)
    if verbose:
        print(f"Stage 1 complete. Best val NLL: {best_val_loss:.4f}")
    for p in compressor.parameters():
        p.requires_grad_(False)
    compressor.eval()
    return compressor.cpu(), best_val_loss, history


def extract_summaries(compressor, ring_tensors, compressed_2pt, batch_size=1024, device="cuda"):
    """Compressed summaries T(x) [N, summary dim] (float32) for patch-averaged Z and 2PCF."""
    compressor = compressor.to(device).eval()
    N = len(compressed_2pt)
    out = []
    with torch.no_grad():
        for a in range(0, N, batch_size):
            x = (*[torch.as_tensor(np.ascontiguousarray(z[a:a + batch_size]), dtype=torch.float32, device=device)
                   for z in ring_tensors],
                 torch.as_tensor(compressed_2pt[a:a + batch_size], dtype=torch.float32, device=device))
            out.append(compressor.compress(x).float().cpu())
    compressor.cpu()
    return torch.cat(out).numpy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-t", "--test", action="store_true", help="Smoke-test mode (3 epochs, first 3200 samples)")
    parser.add_argument("--resume", action="store_true", help="Resume training from the latest checkpoint")
    parser.add_argument("--mdn-components", type=int, default=8, help="MDN Gaussian components (default: 8)")
    parser.add_argument("--compression-mode", choices=["joint", "separate"], default="separate",
                        help="as in train_c3nn_ddp_2nodes.py")
    parser.add_argument("--twopt", choices=list(TWOPT_FILES), default="inferred5",
                        help="which 5 MOPED 2PCF coefficients (see stage1_utils.TWOPT_FILES)")
    parser.add_argument("--num-filts", type=int, default=None, help="override hparams.num_filts")
    parser.add_argument("--order", type=int, default=None, help=f"override hparams.order (<= {MAX_ORDER})")
    parser.add_argument("--filter-size", type=int, default=None, help="override hparams.filter_size")
    parser.add_argument("--out-dim", type=int, default=None, help="override hparams.out_dim")
    parser.add_argument("--lr", type=float, default=None, help="override hparams.learning_rate")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=10, help="early-stopping patience in epochs")
    parser.add_argument("--lr-patience", type=int, default=20,
                        help="ReduceLROnPlateau patience in epochs (halves the LR; only acts if < --patience)")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1750)
    parser.add_argument("--z-dir", nargs="+", default=None,
                        help="precompute directories, searched in order (default: the fs{filter size}_order4 and "
                             "_order5 directories of precompute_ring_tensors.py)")
    parser.add_argument("--model-dir", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method",
                                                            "C3NN_Models"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    hp = configure_hparams(hparams, num_filts=args.num_filts, order=args.order, filter_size=args.filter_size,
                           out_dim=args.out_dim, learning_rate=args.lr, c3nn_batch_size=args.batch_size,
                           model="tensor")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False     # the contraction needs full float32

    z_dir = args.z_dir or [default_z_dir(hp.filter_size, 4), default_z_dir(hp.filter_size, 5)]
    model_dir = os.path.join(args.model_dir, "codetesting") if args.test else args.model_dir
    tag = f"{hp.name_model()}_outdim_{hp.out_dim}_bs_{args.batch_size}_pat_{args.patience}_lrpat_{args.lr_patience}" \
          f"_seed_{args.seed}_2pcf_{args.twopt}_tensor_stage1"
    suffix = mode_suffix(args.compression_mode)
    checkpoint_dir = os.path.join(model_dir, "checkpoints", tag + suffix)
    limit = 3200 if args.test else None
    orders = range(3, hp.order + 1)
    time_ini = time.time()

    print("Loading ring tensors ...")
    c3nn_params, c3nn_2pt = load_targets("c3nn", args.twopt)
    c3nn_Z = [load_patch_mean(z_dir, "c3nn", n, limit) for n in orders]
    c3nn_params, c3nn_2pt = c3nn_params[:limit], c3nn_2pt[:limit]

    print("=" * 60)
    print(f"STAGE 1: tensor method + MDN-VMIM  [{args.device}]")
    print(f"  Compression mode : {args.compression_mode}")
    print(f"  Ring tensors     : {z_dir}")
    print("=" * 60)
    compressor, best_val_loss, history = train_tensor(
        hparams=hp,
        ring_tensors=c3nn_Z,
        training_parameters=c3nn_params,
        training_2pt=c3nn_2pt,
        checkpoint_dir=checkpoint_dir,
        n_components=args.mdn_components,
        max_epochs=args.max_epochs,
        early_stop_patience=args.patience,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        test=args.test,
        compression_mode=args.compression_mode,
        batch_size=args.batch_size,
        device=args.device,
        lr_patience=args.lr_patience,
    )
    del c3nn_Z

    print("=" * 60)
    print("Extracting NLE training summaries ...")
    print("=" * 60)
    nle_params, nle_2pt = load_targets("nle", args.twopt)
    nle_params, nle_2pt = nle_params[:limit], nle_2pt[:limit]
    nle_Z = [load_patch_mean(z_dir, "nle", n, limit) for n in orders]
    summaries = extract_summaries(compressor, nle_Z, nle_2pt, device=args.device)
    print(f"Summaries extracted. Shape: {summaries.shape}")

    if hp.save:
        os.makedirs(model_dir, exist_ok=True)
        compressor_path = os.path.join(model_dir, f"{tag}{suffix}_compressor.pkl")
        with open(compressor_path, "wb") as fh:
            cpk.dump(compressor, fh)
        summaries_path = os.path.join(model_dir, f"{tag}_nle{suffix}_summaries.npy")
        params_path = os.path.join(model_dir, f"{tag}_nle{suffix}_params.npy")
        np.save(summaries_path, summaries)
        np.save(params_path, nle_params.astype(np.float32))
        with open(os.path.join(model_dir, f"{tag}{suffix}_history.json"), "w") as fh:
            json.dump({"args": vars(args), "z_dir": z_dir, "best_val_nll": best_val_loss, "history": history},
                      fh, indent=1)
        print(f"Compressor saved  → {compressor_path}")
        print(f"NLE summaries     → {summaries_path}")
        print(f"NLE params        → {params_path}")
        print("Pass these paths to train_nle.py via --summaries and --params.")
    else:
        print("hparams.save=False — skipping file output.")
    print(f"Stage 1 finished. Elapsed: {datetime.timedelta(seconds=time.time() - time_ini)}")
