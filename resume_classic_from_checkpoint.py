"""Continue a classic Stage-1 run with the unmodified training loop of train_c3nn_ddp_2nodes.py.

`train_c3nn_ddp` from the old script is called as is (classic backbone, HybridMmapDataset,
TF32, SyncBatchNorm, its own checkpointing and early stopping).  Only these things are
done around it, because the old `__main__` cannot run under another account:
  * escnn is not installed: the backbone's R2Conv is replaced by RingBasisConv, which
    expands the same sampled basis (escnn_compat.classic_backbone);
  * checkpoints go to $PSCRATCH instead of the collaborator's directory; the start
    checkpoint is copied there with the escnn buffer renamed (--prepare);
  * the validation NLL of every epoch is logged (the old loop prints every 10th);
  * the 2PCF input is the one the continued run was trained with (the five coefficients
    w.r.t. the inferred parameters), not the first five of 17 that load_partitioned_mmap
    returns: only with it the start checkpoint reproduces its stored validation NLL.

  python resume_classic_from_checkpoint.py --prepare --from-ckpt <c3nn_epoch_XXXX.pt>
  srun -n 8 --gpus-per-node=4 --gpu-bind=none ... python resume_classic_from_checkpoint.py   # rank = $SLURM_PROCID
"""
import argparse
import datetime
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from escnn_compat import classic_backbone, ensure_importable  # noqa: E402

REAL_ESCNN = ensure_importable()
import train_c3nn_ddp_2nodes as old  # noqa: E402
from hyperparameters import hparams  # noqa: E402
from stage1_utils import DATA, MAP_FILES, TWOPT_FILES, configure_hparams  # noqa: E402

BASIS_KEY = "backbone.corr_conv.conv.basis"


def convert_state(sd):
    """State dict of a model built with escnn's R2Conv -> the same model with RingBasisConv."""
    out = {}
    for k, v in sd.items():
        if "_basisexpansion" in k:
            if k.endswith("sampled_basis"):
                J = v.shape[0]
                s = int(round(v.shape[-1] ** 0.5))
                out[BASIS_KEY] = v.reshape(J, s, s).clone()
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method", "runs",
                                                  "classic_oldscript_resumed_order4_filters50_size15_outdim10_bs8x8"))
    ap.add_argument("--prepare", action="store_true", help="copy --from-ckpt into --out (converted), then exit")
    ap.add_argument("--from-ckpt", default=None)
    ap.add_argument("--filter-size", type=int, default=15)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--num-filts", type=int, default=50)
    ap.add_argument("--out-dim", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8, help="per GPU, as in the run that is continued")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--twopt", choices=list(TWOPT_FILES), default="inferred5")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N samples (testing)")
    args = ap.parse_args()
    ckpt_dir = os.path.join(args.out, "checkpoints")

    if args.prepare:
        os.makedirs(ckpt_dir, exist_ok=True)
        if glob.glob(f"{ckpt_dir}/c3nn_epoch_*.pt"):
            print("checkpoints already present in", ckpt_dir, "- nothing to prepare")
            return
        ck = torch.load(args.from_ckpt, map_location="cpu", weights_only=True)
        if not REAL_ESCNN:
            ck["model_state_dict"] = convert_state(ck["model_state_dict"])
            if ck.get("best_state") is not None:
                ck["best_state"] = convert_state(ck["best_state"])
        dst = os.path.join(ckpt_dir, os.path.basename(args.from_ckpt))
        torch.save(ck, dst)
        with open(f"{args.out}/start.json", "w") as f:
            json.dump({"from": args.from_ckpt, "epoch": ck["epoch"], "best_val_loss": ck["best_val_loss"],
                       "patience_ctr": ck["patience_ctr"]}, f, indent=1)
        print(f"prepared {dst}: epoch {ck['epoch']}, best val NLL {ck['best_val_loss']:.4f}, "
              f"patience counter {ck['patience_ctr']}")
        return

    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    # srun --gpu-bind=none: every task sees all GPUs of its node (NCCL needs that), pick by local id
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world, timeout=datetime.timedelta(hours=2))
    torch.cuda.set_device(local_rank)

    # settings of the old __main__
    seed = 1750
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    if not REAL_ESCNN:
        old.C3NN_hybrid_highorder = lambda hp, n_2pcf: classic_backbone(hp, n_2pcf, "escnn")

    hist_path = f"{args.out}/history.json"
    hist = json.load(open(hist_path))["history"] if os.path.exists(hist_path) else []

    class LoggingPlateau(torch.optim.lr_scheduler.ReduceLROnPlateau):
        """Unchanged scheduler; additionally records the validation NLL it is stepped with."""
        _t = time.time()

        def step(self, metrics, *a, **k):
            super().step(metrics, *a, **k)
            if rank != 0:
                return
            now = time.time()
            epoch = self.last_epoch - 1
            hist[:] = [h for h in hist if h["epoch"] < epoch]      # epochs redone after a restart
            hist.append({"epoch": epoch, "val_nll": float(metrics), "t_epoch_s": now - LoggingPlateau._t,
                         "lr": self.optimizer.param_groups[0]["lr"]})
            LoggingPlateau._t = now
            print(f"epoch {epoch:4d} | val NLL {float(metrics):.4f} | {hist[-1]['t_epoch_s']:.0f} s "
                  f"(first epoch after a start includes start-up)", flush=True)
            with open(hist_path + ".tmp", "w") as f:
                json.dump({"args": vars(args), "world_size": world, "real_escnn": REAL_ESCNN,
                           "best_val_nll": min(h["val_nll"] for h in hist), "history": hist}, f, indent=1)
            os.replace(hist_path + ".tmp", hist_path)

    torch.optim.lr_scheduler.ReduceLROnPlateau = LoggingPlateau

    hp = configure_hparams(hparams, learning_rate=args.lr, num_filts=args.num_filts, filter_size=args.filter_size,
                           order=args.order, out_dim=args.out_dim, c3nn_batch_size=args.batch_size, model="hybrid")
    idx = np.load(os.path.join(DATA, "c3nn_training_data_param_indices.npy"))
    maps, params, twopt = old.load_partitioned_mmap(os.path.join(DATA, MAP_FILES["c3nn"]), idx)
    twopt = np.load(os.path.join(DATA, TWOPT_FILES[args.twopt]))[idx].astype(twopt.dtype)
    if args.limit:
        maps, params, twopt = maps[:args.limit], params[:args.limit], twopt[:args.limit]
    if rank == 0:
        print(f"old training loop, {world} GPUs x batch {args.batch_size}, real escnn: {REAL_ESCNN}, "
              f"checkpoints in {ckpt_dir}", flush=True)
    module, best = old.train_c3nn_ddp(
        rank=rank, local_rank=local_rank, world_size=world, hparams=hp, maps_mmap=maps,
        training_parameters=params, training_2pt=twopt, checkpoint_dir=ckpt_dir,
        n_components=8, max_epochs=args.max_epochs, checkpoint_every=1, resume=True,
        compression_mode="separate")
    if rank == 0:
        torch.save({"model_state_dict": module.state_dict(), "best_val_nll": best, "args": vars(args)},
                   f"{args.out}/best.pt")
        open(f"{args.out}/FINISHED", "w").close()
        print(f"done: best val NLL {best:.4f} -> {args.out}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
