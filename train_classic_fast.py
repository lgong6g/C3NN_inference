"""Stage 1 with the optimised classic backbone: train the C3NN + MDN-VMIM compressor with DDP.

Same model and training as train_c3nn_ddp_2nodes.py (head, loss, targets, split, optimiser,
scheduler, early stopping, SyncBatchNorm, checkpoint format, output files), with
C3NN_hybrid_highorder_fast as the backbone: identical features, but convolutions only on
the tiles that contain valid anchors (4x faster per sample, 3x less memory on an A100).
Differences to the old script: the 2PCF input is selectable (--twopt; the old loader gives
the first five of 17 coefficients), TF32 is off unless --tf32 (with it the C3/C4 features
are only accurate to ~1e-3), the validation NLL is the mean over samples, and the
2PCF vector is not padded into a fifth image channel.

  --basis escnn     smooth escnn rings: the classic model (default)
  --basis annulus   boxcar annuli: the model of the tensor method, evaluated on the maps

Outputs (rank 0), as in train_c3nn_ddp_2nodes.py:
  {model_dir}/{tag}{suffix}_compressor.pkl
  {model_dir}/{tag}_nle{suffix}_summaries.npy, {tag}_nle{suffix}_params.npy
  {model_dir}/{tag}{suffix}_history.json
  {model_dir}/checkpoints/{tag}{suffix}/c3nn_epoch_{NNNN}.pt

Launch:
    torchrun --nproc_per_node=4 train_classic_fast.py [--num-filts 50 --lr 1e-4] [--resume] [--test]
For time-limited jobs, --stop-after-s ends cleanly after the current epoch, writes a checkpoint
and touches --resume-marker; rerun with --resume (slurm/train_classic_fast.sbatch chains this).
"""
import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import cloudpickle as cpk
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from C3NN_MDN_compressor import compute_valid_masks, mdn_nll_loss  # noqa: E402
from C3NN_fast import C3NN_hybrid_highorder_fast, MapsDataset  # noqa: E402
from hyperparameters import hparams  # noqa: E402
from stage1_utils import (N_2PCF, TWOPT_FILES, build_compressor, configure_hparams, load_checkpoint,  # noqa: E402
                          load_targets, mode_suffix, open_maps, save_checkpoint, summary_dim)


def _to(x, t, device):
    return (x[0].to(device, non_blocking=True), x[1].to(device, non_blocking=True)), t.to(device, non_blocking=True)


# ---------------------------------------------------------------------------
# Stage 1 training
# ---------------------------------------------------------------------------

def train_c3nn_fast_ddp(
    rank: int,
    local_rank: int,
    world_size: int,
    hparams,
    maps_mmap,
    training_parameters: np.ndarray,
    training_2pt: np.ndarray,
    checkpoint_dir: str,
    n_components: int = 8,
    max_epochs: int = 300,
    early_stop_patience: int = 10,
    checkpoint_every: int = 1,
    resume: bool = False,
    verbose: bool = True,
    test: bool = False,
    compression_mode: str = "separate",
    basis: str = "escnn",
    tile: int = 16,
    num_workers: int = 12,
    seed: int = 1750,
    stop_after_s: float | None = None,
    history_path: str | None = None,
    lr_patience: int = 20,
):
    """Train C3NN_hybrid_highorder_fast + MDN-VMIM compressor with DDP.

    Arguments as train_c3nn_ddp_2nodes.train_c3nn_ddp; hparams.c3nn_batch_size is the batch per GPU.
    Returns (compressor with the best weights, frozen, on CPU; best validation NLL; finished),
    where finished is False if the run stopped on stop_after_s and has to be resumed.
    """
    t_start = time.time()
    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
    batch_size = hparams.c3nn_batch_size

    # ---- data: same split as train_c3nn_ddp (last 20 % = validation) ----
    N = maps_mmap.shape[0]
    n_val = max(1, int(0.2 * N))
    n_tr = N - n_val
    data = MapsDataset(maps_mmap, training_parameters, training_2pt)
    train_set = Subset(data, range(n_tr))
    val_set = Subset(data, range(n_tr + rank, N, world_size))       # disjoint shards, no padding
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=seed,
                                       drop_last=True)
    workers = dict(num_workers=num_workers, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=train_sampler, drop_last=True,
                              pin_memory=cuda, **workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, pin_memory=cuda, **workers)

    # ---- model ----
    backbone = C3NN_hybrid_highorder_fast(hparams, n_2pcf=N_2PCF, basis=basis, tile=tile).to(device)
    rep_maps = torch.from_numpy(np.array(maps_mmap[0, :, 0])).float()
    backbone.set_valid_masks(compute_valid_masks(rep_maps, hparams.filter_size).to(device))
    compressor = build_compressor(backbone, hparams, training_parameters.shape[1], n_components,
                                  compression_mode).to(device)
    if cuda:
        compressor = nn.SyncBatchNorm.convert_sync_batchnorm(compressor)
    compressor_ddp = DDP(compressor, device_ids=[local_rank] if cuda else None)
    optimizer = optim.Adam(compressor_ddp.parameters(), lr=hparams.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=lr_patience)

    start_epoch, best_val_loss, best_state, patience_ctr, history = 0, float("inf"), None, 0, []
    if resume:
        restored = load_checkpoint(checkpoint_dir, compressor_ddp.module, optimizer, scheduler, device)
        if restored is not None:
            path, start_epoch, best_val_loss, best_state, patience_ctr, history = restored
            if verbose and rank == 0:
                print(f"Resumed from checkpoint: {path}  (epoch {start_epoch})")
        elif verbose and rank == 0:
            print("--resume requested but no checkpoint found; starting fresh.")
    if verbose and rank == 0:
        print(f"{world_size} ranks x batch {batch_size}, {n_tr} train / {n_val} val, {len(train_loader)} steps "
              f"per epoch, convolving {backbone.geom.conv_fraction:.0%} of the positions", flush=True)

    # ---- training loop ----
    n_epochs = 3 if test else max_epochs
    finished = True
    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()
        train_sampler.set_epoch(epoch)
        compressor_ddp.train()
        epoch_loss, n_batches = 0.0, 0
        for xb, tb in train_loader:
            xb, tb = _to(xb, tb, device)
            optimizer.zero_grad(set_to_none=True)
            loss = mdn_nll_loss(*compressor_ddp(xb), tb)
            loss.backward()
            nn.utils.clip_grad_norm_(compressor_ddp.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        # validation: per-sample mean over all ranks
        compressor_ddp.eval()
        acc = torch.zeros(4, dtype=torch.float64, device=device)    # val NLL sum, count, train sum, batches
        with torch.no_grad():
            for xb, tb in val_loader:
                xb, tb = _to(xb, tb, device)
                acc[0] += mdn_nll_loss(*compressor_ddp.module(xb), tb).double() * len(tb)
                acc[1] += len(tb)
        acc[2], acc[3] = epoch_loss, n_batches
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        val_loss = (acc[0] / acc[1]).item()
        avg_train = (acc[2] / acc[3].clamp(min=1)).item()
        scheduler.step(val_loss)

        history.append({"epoch": epoch, "train_nll": avg_train, "val_nll": val_loss,
                        "t_epoch_s": time.time() - t0, "lr": optimizer.param_groups[0]["lr"]})
        if verbose and rank == 0:
            print(f"Stage 1 | Epoch {epoch:4d} | train NLL {avg_train:.4f} | val NLL {val_loss:.4f} | "
                  f"{history[-1]['t_epoch_s']:.0f} s", flush=True)

        stop = False
        if not np.isfinite(val_loss):
            if rank == 0:
                print(f"Stage 1: non-finite validation loss at epoch {epoch}, stopping")
            stop = True
        elif val_loss < best_val_loss:
            best_val_loss, patience_ctr = val_loss, 0
            if rank == 0:
                best_state = {k: v.detach().cpu().clone() for k, v in compressor_ddp.module.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= early_stop_patience and not test:
                if verbose and rank == 0:
                    print(f"Stage 1: early stopping at epoch {epoch} (best val NLL {best_val_loss:.4f})")
                stop = True
        # all ranks see the same clock within seconds; decide on rank 0
        out_of_time = [stop_after_s is not None and time.time() - t_start > stop_after_s and not stop]
        dist.broadcast_object_list(out_of_time, src=0)
        if rank == 0:
            if stop or out_of_time[0] or (epoch + 1) % checkpoint_every == 0:
                save_checkpoint(checkpoint_dir, epoch, compressor_ddp.module, optimizer, scheduler, best_val_loss,
                                best_state, patience_ctr, history)
            if history_path:
                with open(history_path + ".tmp", "w") as fh:
                    json.dump({"best_val_nll": best_val_loss, "world_size": world_size, "history": history}, fh,
                              indent=1)
                os.replace(history_path + ".tmp", history_path)
        if stop:
            break
        if out_of_time[0]:
            if rank == 0:
                print(f"wall-time budget reached after epoch {epoch}; continue with --resume", flush=True)
            finished = False
            break

    # ---- best weights to all ranks ----
    state = [best_state if rank == 0 else None]
    dist.broadcast_object_list(state, src=0)
    module = compressor_ddp.module
    if state[0] is not None:
        module.load_state_dict({k: v.to(device) for k, v in state[0].items()})
    if verbose and rank == 0 and finished:
        print(f"Stage 1 complete. Best val NLL: {best_val_loss:.4f}")
    for p in module.parameters():
        p.requires_grad_(False)
    module.eval()
    return module.cpu(), best_val_loss, finished


# ---------------------------------------------------------------------------
# Distributed summary extraction for NLE training data
# ---------------------------------------------------------------------------

def extract_summaries_distributed(compressor, maps_mmap, params, compressed_2pt, rank, local_rank, world_size,
                                  out_dim, batch_size=16, num_workers=8, verbose=True):
    """Compressed summaries of all maps, each rank taking a contiguous slice (float32, no autocast).

    Returns (summaries [N, out_dim], params) on rank 0 and (None, None) on the other ranks.
    """
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    N = maps_mmap.shape[0]
    per_rank = math.ceil(N / world_size)
    lo, hi = min(rank * per_rank, N), min((rank + 1) * per_rank, N)
    if verbose and rank == 0:
        print(f"Extracting NLE summaries (distributed, {N} cosmologies) ...", flush=True)
    loader = DataLoader(Subset(MapsDataset(maps_mmap, params, compressed_2pt), range(lo, hi)), batch_size=batch_size,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    compressor = compressor.to(device).eval()
    local = torch.zeros(per_rank, out_dim, device=device)
    with torch.no_grad():
        i = 0
        for xb, tb in loader:
            xb, _ = _to(xb, tb, device)
            local[i:i + len(tb)] = compressor.compress(xb).float()
            i += len(tb)
    gathered = [torch.zeros_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    if device.type == "cuda":
        torch.cuda.synchronize()
    compressor.cpu()
    if rank != 0:
        return None, None
    summaries = torch.cat(gathered)[:N].cpu().numpy().astype(np.float32)
    if verbose:
        print(f"Summaries extracted. Shape: {summaries.shape}")
    return summaries, np.asarray(params, dtype=np.float32)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-t", "--test", action="store_true", help="Smoke-test mode (3 epochs, first 3200 samples)")
    parser.add_argument("--resume", action="store_true", help="Resume training from the latest checkpoint")
    parser.add_argument("--mdn-components", type=int, default=8, help="MDN Gaussian components (default: 8)")
    parser.add_argument("--master-port", type=str, default="12355", help="MASTER_PORT for DDP (default: 12355)")
    parser.add_argument("--compression-mode", choices=["joint", "separate"], default="separate",
                        help="as in train_c3nn_ddp_2nodes.py")
    parser.add_argument("--twopt", choices=list(TWOPT_FILES), default="inferred5",
                        help="which 5 MOPED 2PCF coefficients (see stage1_utils.TWOPT_FILES)")
    parser.add_argument("--basis", choices=["escnn", "annulus"], default="escnn")
    parser.add_argument("--num-filts", type=int, default=None, help="override hparams.num_filts")
    parser.add_argument("--order", type=int, default=None, help="override hparams.order")
    parser.add_argument("--filter-size", type=int, default=None, help="override hparams.filter_size")
    parser.add_argument("--out-dim", type=int, default=None, help="override hparams.out_dim")
    parser.add_argument("--lr", type=float, default=None, help="override hparams.learning_rate")
    parser.add_argument("--batch-size", type=int, default=None, help="per GPU; override hparams.c3nn_batch_size")
    parser.add_argument("--tile", type=int, default=16)
    parser.add_argument("--tf32", action="store_true", help="TF32 as in train_c3nn_ddp_2nodes.py "
                                                            "(faster; C3/C4 features only accurate to ~1e-3)")
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=10, help="early-stopping patience in epochs")
    parser.add_argument("--lr-patience", type=int, default=20,
                        help="ReduceLROnPlateau patience in epochs (halves the LR; only acts if < --patience)")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1750)
    parser.add_argument("--workers", type=int, default=12, help="data-loader workers per GPU")
    parser.add_argument("--model-dir", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method",
                                                            "C3NN_Models"))
    parser.add_argument("--stop-after-s", type=float, default=None,
                        help="stop cleanly after the epoch in which this much wall time has passed")
    parser.add_argument("--resume-marker", default=None, help="file created when stopping on --stop-after-s")
    args = parser.parse_args()

    # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE; plain srun sets SLURM_* (use --gpu-bind=none, see slurm/)
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", args.master_port)
    cuda = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if cuda else "gloo", rank=rank, world_size=world_size,
                            timeout=datetime.timedelta(hours=2))
    if cuda:
        torch.cuda.set_device(local_rank)

    hp = configure_hparams(hparams, num_filts=args.num_filts, order=args.order, filter_size=args.filter_size,
                           out_dim=args.out_dim, learning_rate=args.lr, c3nn_batch_size=args.batch_size,
                           model=f"fast_{args.basis}")
    torch.manual_seed(args.seed)      # same initial weights on every rank
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cuda.matmul.allow_tf32 = args.tf32

    model_dir = os.path.join(args.model_dir, "codetesting") if args.test else args.model_dir
    tag = f"{hp.name_model()}_outdim_{hp.out_dim}_bs_{world_size}x{hp.c3nn_batch_size}_pat_{args.patience}" \
          f"_lrpat_{args.lr_patience}_seed_{args.seed}" \
          f"_2pcf_{args.twopt}{'_tf32' if args.tf32 else ''}_fast_{args.basis}_c3nn_stage1"
    suffix = mode_suffix(args.compression_mode)
    checkpoint_dir = os.path.join(model_dir, "checkpoints", tag + suffix)
    limit = 3200 if args.test else None
    time_ini = time.time()

    if rank == 0:
        print("Loading mmaps ...")
    c3nn_maps = open_maps("c3nn")[:limit]
    c3nn_params, c3nn_2pt = (a[:limit] for a in load_targets("c3nn", args.twopt))

    if rank == 0:
        print("=" * 60)
        print(f"STAGE 1: C3NN (fast, {args.basis} rings) + MDN-VMIM  [world_size={world_size}]")
        print(f"  Compression mode : {args.compression_mode}")
        print("=" * 60)
        os.makedirs(model_dir, exist_ok=True)
    compressor, best_val_loss, finished = train_c3nn_fast_ddp(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        hparams=hp,
        maps_mmap=c3nn_maps,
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
        basis=args.basis,
        tile=args.tile,
        num_workers=args.workers,
        seed=args.seed,
        stop_after_s=args.stop_after_s,
        history_path=os.path.join(model_dir, f"{tag}{suffix}_history.json"),
        lr_patience=args.lr_patience,
    )
    if not finished:
        if rank == 0 and args.resume_marker:
            open(args.resume_marker, "w").close()
        dist.destroy_process_group()
        sys.exit(0)

    nle_maps = open_maps("nle")[:limit]
    nle_params, nle_2pt = (a[:limit] for a in load_targets("nle", args.twopt))
    summaries, saved_params = extract_summaries_distributed(
        compressor, nle_maps, nle_params, nle_2pt, rank, local_rank, world_size,
        out_dim=summary_dim(hp, args.compression_mode), batch_size=hp.c3nn_batch_size,
        num_workers=min(args.workers, 8))

    if rank == 0 and hp.save:
        compressor_path = os.path.join(model_dir, f"{tag}{suffix}_compressor.pkl")
        with open(compressor_path, "wb") as fh:
            cpk.dump(compressor, fh)
        summaries_path = os.path.join(model_dir, f"{tag}_nle{suffix}_summaries.npy")
        params_path = os.path.join(model_dir, f"{tag}_nle{suffix}_params.npy")
        np.save(summaries_path, summaries)
        np.save(params_path, saved_params)
        print(f"Compressor saved  → {compressor_path}")
        print(f"NLE summaries     → {summaries_path}")
        print(f"NLE params        → {params_path}")
        print("Pass these paths to train_nle.py via --summaries and --params.")
    elif rank == 0:
        print("hparams.save=False — skipping file output.")

    dist.destroy_process_group()
    if rank == 0:
        print(f"Stage 1 finished. Elapsed: {datetime.timedelta(seconds=time.time() - time_ini)}")
