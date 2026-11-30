"""Tensor method, step 1: ring-binned n-point tensors Z for every map (one-time precompute).

Output directory (default $PSCRATCH/C3NN/tensor_method/ring_tensors_fs{filter size}_order{order}):
  {set}_Z{n}.npy   float32 [N, n_patches, U_n] for n in --orders (default 1..order): mean over
                   the valid anchors of each patch; set = c3nn | nle | obs, rows in the order
                   of the map file
  {set}_Z{n}_patchmean.npy  float32 [N, U_n], with --patch-mean instead of {set}_Z{n}.npy: only the
                   average over patches, which is all training needs (Z5: 53 GB instead of 158 GB)
  {set}_done.npy   uint8 [N], 1 where the row has been written (the run is resumable)
  meta.json        filter size, label convention, annulus sizes, valid-anchor counts, sources

The C3NN features with unit-norm boxcar annuli are then (src/ring_tensors.py)
    <C_n>_f = Z_n.mean(patches) @ prod_i b[f, tuples_n[:, i]]
Training on them: train_tensor.py (sbikit).  This script needs torch only.

Usage (one node, G GPUs):
  python precompute_ring_tensors.py --init                          # create files, self-check
  srun -n G ... python precompute_ring_tensors.py --nshards G       # shard = $SLURM_PROCID
  # Z5 only, next to an existing order-4 precompute (written to ring_tensors_fs15_order5):
  ... precompute_ring_tensors.py --orders 5 --patch-mean [--init | --nshards G]
Redo only if the filter size, annulus definition, smoothing, mask or valid threshold change,
not for filter counts, head, seeds or the 2PCF input.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from ring_tensors import (RingContraction, RingTensorPrecompute, annulus_kernels,  # noqa: E402
                          correlator_means_from_maps, valid_anchor_masks)

# Inputs; override the directory with $C3NN_DATA (e.g. for tests on synthetic data).
DATA = os.environ.get("C3NN_DATA", "/pscratch/sd/l/lgong/C3NN_inference/data")
MAP_FILES = {
    "c3nn": "c3nn_training_maps_mmap_smoothed.npy",
    "nle": "nle_training_maps_mmap_smoothed.npy",
    "obs": "DES_Y3_mass_map/DES_Y3_real_obs_3patches_4zbins_512by512_smoothed.npy",
}


def default_z_dir(filter_size, order):
    return os.path.join(os.environ.get("PSCRATCH", "."), "C3NN", "tensor_method",
                        f"ring_tensors_fs{filter_size}_order{order}")


def open_maps(name):
    """Memory-mapped smoothed maps [N, n_maps, 4, H, W]; the observation gets N = 1."""
    m = np.load(os.path.join(DATA, MAP_FILES[name]), mmap_mode="r")
    return m[None] if m.ndim == 4 else m


def z_path(out, name, n, patch_mean=False):
    return os.path.join(out, f"{name}_Z{n}_patchmean.npy" if patch_mean else f"{name}_Z{n}.npy")


def write_rows(path, start, arr):
    """Write rows [start, start + len(arr)) of an existing .npy file in place."""
    mm = np.load(path, mmap_mode="r")
    offset, row_bytes = mm.offset, int(np.prod(mm.shape[1:])) * mm.dtype.itemsize
    assert arr.dtype == mm.dtype and arr.shape[1:] == mm.shape[1:]
    del mm
    with open(path, "r+b") as f:
        f.seek(offset + start * row_bytes)
        f.write(np.ascontiguousarray(arr).tobytes())


class Chunks(torch.utils.data.Dataset):
    """Contiguous blocks of maps [b - a, n_maps, C, H, W], read in loader workers."""

    def __init__(self, name, bounds):
        self.name, self.bounds, self.maps = name, bounds, None

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self, i):
        if self.maps is None:
            self.maps = open_maps(self.name)
        a, b = self.bounds[i]
        return a, b, torch.from_numpy(np.array(self.maps[a:b], dtype=np.float32))


def self_check(pre, valid, args, device):
    """Contraction of Z against the map-level correlators (the classic C3NN operation) with the same
    annulus filters, in float64 on two real samples."""
    lo, hi, n_filts = min(pre.orders), max(pre.orders), 6
    assert pre.orders == list(range(lo, hi + 1)), "self-check needs contiguous orders"
    maps = open_maps("c3nn")
    maps = torch.from_numpy(np.array(maps[[0, maps.shape[0] // 2]], dtype=np.float64)).to(device)
    ring = RingContraction(n_filts, hi, lo, args.filter_size, args.in_channels).double().to(device)
    with torch.no_grad():
        ref = correlator_means_from_maps(maps, ring.filters(), valid, hi)[:, (lo - 1) * n_filts:]
        Z = pre(maps)
        out = ring(torch.cat([z.mean(1) for z in Z], 1))
        out32 = ring(torch.cat([z.float().double().mean(1) for z in Z], 1))

    def rel_err(o):
        return [((o - ref)[:, n * n_filts:(n + 1) * n_filts].abs().max()
                 / ref[:, n * n_filts:(n + 1) * n_filts].abs().max()).item() for n in range(len(pre.orders))]

    err, err32 = rel_err(out), rel_err(out32)
    print(f"self-check on real maps, max rel err of <C_n> (n = {pre.orders}):", " ".join(f"{e:.1e}" for e in err))
    print("  same with Z rounded to float32 (as stored):           ", " ".join(f"{e:.1e}" for e in err32))
    if max(err) > 1e-9:
        sys.exit("self-check FAILED: Z does not reproduce the map-level correlators")
    return err, err32


def init_output(out, pre, valid, args, device):
    os.makedirs(out, exist_ok=True)
    err, err32 = self_check(pre, valid, args, device)
    K = annulus_kernels(args.filter_size)
    meta = {
        "filter_size": args.filter_size, "orders": pre.orders, "patch_mean_only": args.patch_mean,
        "in_channels": args.in_channels,
        "n_annuli": K.shape[0], "annulus_pixels": K.flatten(1).sum(1).int().tolist(),
        "annulus_definition": "round(|offset|) = j, 0/1 kernels (no normalisation in Z)",
        "labels": "m = z_bin * n_annuli + annulus; entries ordered like "
                  "itertools.combinations_with_replacement(range(M), n)",
        "entry": "coefficient of b[m1]*...*b[mn] in the mean of C_n over the valid anchors of the patch",
        "valid_threshold": 0.90, "valid_anchors_per_patch": valid.sum((1, 2)).tolist(),
        "U": dict(zip(pre.orders, pre.U)), "dtype": "float32 (computed in float64)",
        "sources": {k: os.path.join(DATA, v) for k, v in MAP_FILES.items()},
        "self_check_rel_err": err, "self_check_rel_err_float32": err32,
    }
    for name in args.sets:
        N = open_maps(name).shape[0]
        meta[f"n_{name}"] = N
        for n, U in zip(pre.orders, pre.U):
            path = z_path(out, name, n, args.patch_mean)
            if not os.path.exists(path):
                shape = (N, U) if args.patch_mean else (N, pre.n_maps, U)
                mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
                del mm
        if not os.path.exists(os.path.join(out, f"{name}_done.npy")):
            np.save(os.path.join(out, f"{name}_done.npy"), np.zeros(N, dtype=np.uint8))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("initialised", out)


def run_shard(out, pre, args, device):
    for name in args.sets:
        N = open_maps(name).shape[0]
        mine = np.array_split(np.arange(N if args.limit is None else min(N, args.limit)), args.nshards)[args.shard]
        done = np.load(os.path.join(out, f"{name}_done.npy"), mmap_mode="r")
        bounds = [(int(c[0]), int(c[-1]) + 1) for c in np.array_split(mine, max(1, len(mine) // args.batch))
                  if len(c) and not done[c[0]:c[-1] + 1].all()]
        del done
        if not bounds:
            print(f"[{name} shard {args.shard}] nothing to do", flush=True)
            continue
        loader = torch.utils.data.DataLoader(Chunks(name, bounds), batch_size=None, shuffle=False,
                                             num_workers=min(args.workers, len(bounds)), prefetch_factor=2)
        t0, n_done, t_gpu = time.time(), 0, 0.0
        for i, (a, b, maps) in enumerate(loader):
            t1 = time.time()
            Z = [z.cpu().numpy() for z in pre(maps.to(device, non_blocking=True))]      # float64
            if args.patch_mean:
                Z = [z.mean(1, keepdims=True) for z in Z]
            Z = [z.astype(np.float32) for z in Z]
            t_gpu += time.time() - t1
            if not all(np.isfinite(z).all() for z in Z):
                sys.exit(f"non-finite Z in {name}[{a}:{b}]")
            for n, z in zip(pre.orders, Z):
                write_rows(z_path(out, name, n, args.patch_mean), a, z[:, 0] if args.patch_mean else z)
            write_rows(os.path.join(out, f"{name}_done.npy"), a, np.ones(b - a, dtype=np.uint8))
            n_done += b - a
            if i % 100 == 0 or i == len(bounds) - 1:
                dt = time.time() - t0
                print(f"[{name} shard {args.shard}] {n_done}/{len(mine)} samples, {1e3 * dt / n_done:.0f} ms/sample "
                      f"wall, {1e3 * t_gpu / n_done:.0f} ms/sample compute+copy", flush=True)
    if device.type == "cuda":
        print(f"[shard {args.shard}] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--z-dir", default=None, help="output directory (default: see above)")
    ap.add_argument("--sets", nargs="+", default=["obs", "c3nn", "nle"], choices=list(MAP_FILES))
    ap.add_argument("--filter-size", type=int, default=15)
    ap.add_argument("--order", type=int, default=4, help="compute Z_1 .. Z_order")
    ap.add_argument("--orders", type=int, nargs="+", default=None, help="compute only these orders (overrides --order)")
    ap.add_argument("--patch-mean", action="store_true", help="store only the average over patches")
    ap.add_argument("--chunk", type=int, default=4096, help="anchors per accumulation step (memory)")
    ap.add_argument("--in-channels", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8, help="samples per GPU batch (float64; 8 needs ~29 GiB)")
    ap.add_argument("--init", action="store_true", help="create the output files and run the self-check")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples of each set (testing)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    orders = args.orders or list(range(1, args.order + 1))
    out = args.z_dir or default_z_dir(args.filter_size, max(orders))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep = torch.from_numpy(np.array(open_maps("c3nn")[0, :, 0])).float()
    valid = valid_anchor_masks(rep, args.filter_size)
    pre = RingTensorPrecompute(valid, args.filter_size, args.in_channels, orders=orders, chunk=args.chunk).to(device)
    if args.init:
        init_output(out, pre, valid.to(device), args, device)
    else:
        run_shard(out, pre, args, device)


if __name__ == "__main__":
    main()
