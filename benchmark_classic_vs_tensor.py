"""Benchmark on one GPU: classic C3NN (repo code), optimised classic (C3NN_fast) and the
tensor method (ring_tensors), on the real smoothed maps.

  1. accuracy   high-order features of each implementation against a float64 reference
  2. speed      Stage-1 training step (forward + backward + Adam), evaluation step,
                data loading, tensor precompute; peak VRAM
Defaults: order 4, 50 filters, 15 x 15, batch 8 (the configuration of the Nov 2026 classic runs).
Results are printed and written to --out as JSON.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from escnn_compat import classic_backbone, ensure_importable, have_escnn  # noqa: E402

ensure_importable()
from C3NN_MDN_compressor import compute_valid_masks, mdn_nll_loss  # noqa: E402
from C3NN_fast import C3NN_hybrid_highorder_fast, MapsDataset  # noqa: E402
from hyperparameters import hparams  # noqa: E402
from ring_tensors import RingTensorBackbone, RingTensorPrecompute  # noqa: E402
from stage1_utils import N_2PCF, build_compressor, configure_hparams, load_targets, open_maps  # noqa: E402

dev = torch.device("cuda")


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def five_channel(maps, twopt):
    """The classic input layout: 2PCF coefficients in a zero-padded fifth channel."""
    B, n_maps, C, H, W = maps.shape
    pad = torch.zeros(B, n_maps, 1, H * W, dtype=maps.dtype, device=maps.device)
    pad[:, :, 0, :twopt.shape[1]] = twopt[:, None]
    return torch.cat([maps, pad.view(B, n_maps, 1, H, W)], 2)


def fast_backbone(hp, valid, **kw):
    bb = C3NN_hybrid_highorder_fast(hp, n_2pcf=N_2PCF, **kw).to(dev)
    bb.set_valid_masks(valid)
    return bb


def time_steps(model, make_input, theta, n_warm=3, n_iter=12, train=True):
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train(train)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(n_warm + n_iter):
        t0 = sync_time()
        if train:
            opt.zero_grad(set_to_none=True)
            loss = mdn_nll_loss(*model(make_input()), theta)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
        else:
            with torch.no_grad():
                mdn_nll_loss(*model(make_input()), theta)
        ts.append(sync_time() - t0)
    return float(np.median(ts[n_warm:])), torch.cuda.max_memory_allocated() / 2**30


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.environ.get("PSCRATCH", "."), "C3NN/tensor_method/bench"))
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--num-filts", type=int, default=50)
    ap.add_argument("--filter-size", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=28000)
    ap.add_argument("--n-val", type=int, default=7000)
    ap.add_argument("--skip-loader", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {"config": vars(args), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "real_escnn": have_escnn(), "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30}
    print(res, flush=True)
    torch.backends.cudnn.benchmark = True

    def tf32(on):
        torch.backends.cudnn.allow_tf32 = on
        torch.backends.cuda.matmul.allow_tf32 = on

    maps_mm = open_maps("c3nn")
    params, twopt = load_targets("c3nn")
    B = args.batch
    sel = np.sort(np.random.default_rng(0).choice(min(28000, len(params)), B, replace=False))
    maps = torch.from_numpy(np.array(maps_mm[sel], dtype=np.float32)).to(dev)
    c2 = torch.tensor(twopt[sel], device=dev)
    theta = torch.tensor(params[sel], device=dev)
    valid = compute_valid_masks(maps[0, :, 0].cpu(), args.filter_size).to(dev)
    hp = configure_hparams(hparams, learning_rate=1e-4, num_filts=args.num_filts, filter_size=args.filter_size,
                           order=args.order, out_dim=10, c3nn_batch_size=B)
    res["valid_anchors"] = valid.sum((1, 2)).tolist()
    res["valid_fraction"] = valid.float().mean().item()

    def compressor(backbone):
        return build_compressor(backbone, hp).to(dev)

    # ------------------------------------------------------------------ accuracy
    print("\n== accuracy of the high-order features (C3, C4) on real maps ==", flush=True)
    hp_s = configure_hparams(hp, num_filts=8)
    F_ = hp_s.num_filts
    acc = {}

    def split_err(out, ref):
        return {f"C{n + 3}": ((out - ref)[:, n * F_:(n + 1) * F_].abs().max()
                              / ref[:, n * F_:(n + 1) * F_].abs().max()).item() for n in range(args.order - 2)}

    for basis in ["escnn", "annulus"]:
        tf32(False)
        ref_bb = classic_backbone(hp_s, N_2PCF, basis).to(dev)
        ref_bb.set_valid_masks(valid)
        ref_bb.bn = nn.Identity()
        fast = fast_backbone(hp_s, valid, basis=basis, tile=32)
        fast.bn = nn.Identity()
        with torch.no_grad():
            fast.corr_conv.conv.weights.copy_(ref_bb.corr_conv.conv.weights)
            m2, x5 = maps[:2], five_channel(maps[:2], c2[:2])
            truth = ref_bb.double()(x5.double())[:, :-N_2PCF]
            ref_bb.float()
            acc[f"classic_fp32_{basis}"] = split_err(ref_bb(x5)[:, :-N_2PCF].double(), truth)
            acc[f"fast_fp32_{basis}"] = split_err(fast((m2, c2[:2]))[:, :-N_2PCF].double(), truth)
            acc[f"fast_fp64_{basis}"] = split_err(fast.double()((m2.double(), c2[:2].double()))[:, :-N_2PCF], truth)
            fast.float()
            tf32(True)
            acc[f"classic_tf32_{basis}"] = split_err(ref_bb(x5)[:, :-N_2PCF].double(), truth)
            acc[f"fast_tf32_{basis}"] = split_err(fast((m2, c2[:2]))[:, :-N_2PCF].double(), truth)
            tf32(False)
            if basis == "annulus":
                pre = RingTensorPrecompute(valid, args.filter_size, hp.in_channels, args.order).to(dev)
                Z = [z.mean(1) for z in pre(m2)]
                tb = RingTensorBackbone(hp_s, n_2pcf=N_2PCF).to(dev)
                tb.corr_conv.conv.weights.copy_(ref_bb.corr_conv.conv.weights)
                acc["tensor_fp64"] = split_err(tb.double().features(Z[2:]), truth)
                acc["tensor_fp32_storage_and_contraction"] = split_err(
                    tb.float().features([z.float() for z in Z[2:]]).double(), truth)
                del pre, tb
        del ref_bb, fast
    for k, v in acc.items():
        print(f"  {k:40s} max rel err vs float64 classic: " + "  ".join(f"{a} {b:.1e}" for a, b in v.items()))
    res["accuracy"] = acc

    # ------------------------------------------------------------------ speed: classic
    print(f"\n== Stage-1 step, order {args.order}, {args.num_filts} filters, {args.filter_size}x{args.filter_size}, "
          f"batch {B}, data already on the GPU ==", flush=True)
    tf32(True)        # as in train_c3nn_ddp_2nodes.py
    speed = {}

    def record(name, model, make_input, th=theta, bsz=B, **extra):
        try:
            t_tr, mem = time_steps(model, make_input, th, train=True)
            t_ev, _ = time_steps(model, make_input, th, n_iter=6, train=False)
        except torch.OutOfMemoryError:
            print(f"  {name:34s} out of memory", flush=True)
            speed[name] = {"oom": True, **extra}
            torch.cuda.empty_cache()
            return
        speed[name] = {"train_ms_per_step": 1e3 * t_tr, "train_samples_per_s": bsz / t_tr,
                       "eval_samples_per_s": bsz / t_ev, "peak_vram_gib": mem, "batch": bsz, **extra}
        print(f"  {name:34s} train {1e3 * t_tr:8.1f} ms/step = {bsz / t_tr:9.1f} samples/s | eval "
              f"{bsz / t_ev:9.1f} samples/s | peak {mem:5.1f} GiB", flush=True)

    bb = classic_backbone(hp, N_2PCF).to(dev)
    bb.set_valid_masks(valid)
    x5 = five_channel(maps, c2)
    record("classic (repo code)", compressor(bb), lambda: x5)
    del bb, x5
    for tile in [64, 32, 16]:
        fast = fast_backbone(hp, valid, tile=tile)
        record(f"optimised tile={tile}", compressor(fast), lambda: (maps, c2), tile=tile,
               conv_fraction=fast.geom.conv_fraction)
        del fast
    best = min((k for k in speed if k.startswith("optimised") and "oom" not in speed[k]),
               key=lambda k: speed[k]["train_ms_per_step"])
    res["best_optimised"] = best
    for mult in [2, 3, 4]:            # how far the freed memory lets the batch grow
        idx = torch.arange(B * mult, device=dev) % B
        fast = fast_backbone(hp, valid, tile=speed[best]["tile"])
        record(f"optimised best, batch {B * mult}", compressor(fast), lambda: (maps[idx], c2[idx]),
               th=theta[idx], bsz=B * mult)
        del fast

    # ------------------------------------------------------------------ speed: data loading
    if not args.skip_loader:
        print(f"\n== data loading from Lustre (16 workers, batch {B}) ==", flush=True)
        from torch.utils.data import DataLoader
        from train_c3nn_ddp_2nodes import HybridMmapDataset
        n_w = min(16, len(os.sched_getaffinity(0)))
        n = min(28000, len(params))
        for name, ds in [("classic HybridMmapDataset", HybridMmapDataset(maps_mm[:n], params[:n], twopt[:n])),
                         ("MapsDataset", MapsDataset(maps_mm[:n], params[:n], twopt[:n]))]:
            dl = DataLoader(ds, batch_size=B, shuffle=True, pin_memory=True, num_workers=n_w)
            it = iter(dl)
            for _ in range(n_w):          # let every worker deliver once
                next(it)
            t0, n_s = time.perf_counter(), 0
            for _ in range(60):
                xb, _ = next(it)
                [t.to(dev, non_blocking=True) for t in (xb if isinstance(xb, (list, tuple)) else [xb])]
                n_s += B
            dt = sync_time() - t0
            speed[f"loader: {name}"] = {"samples_per_s": n_s / dt, "workers": n_w}
            print(f"  {name:34s} {n_s / dt:8.1f} samples/s to the GPU", flush=True)
            del it, dl

    # ------------------------------------------------------------------ speed: tensor method
    print("\n== tensor method ==", flush=True)
    tf32(False)
    pre = RingTensorPrecompute(valid, args.filter_size, hp.in_channels, args.order).to(dev)
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(5):
        t0 = sync_time()
        Z = pre(maps)
        [z.float().cpu() for z in Z]
        ts.append(sync_time() - t0)
    t_pre = float(np.median(ts[1:])) / B
    n_all = 69501
    speed["tensor precompute"] = {"ms_per_sample": 1e3 * t_pre, "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
                                  "batch": B, "entries_per_patch": pre.U, "gpu_h_for_all_maps": n_all * t_pre / 3600}
    print(f"  precompute Z1..Z{args.order}: {1e3 * t_pre:.0f} ms/sample (float64, batch {B}), peak "
          f"{speed['tensor precompute']['peak_vram_gib']:.1f} GiB -> {n_all * t_pre / 3600:.2f} GPU-h for "
          f"{n_all} maps", flush=True)
    del pre
    Zm = [z.mean(1).float() for z in Z[2:]]       # real Z of the batch, repeated to larger batches
    for bs in [8, 64, 128, 512]:
        idx = torch.arange(bs, device=dev) % B
        record(f"tensor method, batch {bs}", compressor(RingTensorBackbone(hp, n_2pcf=N_2PCF)),
               lambda: (*[z[idx] for z in Zm], c2[idx]), th=theta[idx], bsz=bs)

    # ------------------------------------------------------------------ per epoch
    print(f"\n== one epoch on one GPU ({args.n_train} train + {args.n_val} validation samples), compute only ==")
    epoch = {}
    for k, v in speed.items():
        if "train_samples_per_s" in v:
            epoch[k] = args.n_train / v["train_samples_per_s"] + args.n_val / v["eval_samples_per_s"]
            print(f"  {k:34s} {epoch[k]:10.1f} s")
    res["speed"], res["epoch_s"] = speed, epoch
    path = os.path.join(args.out, f"benchmark_order{args.order}_filters{args.num_filts}_"
                                  f"{os.environ.get('SLURM_JOB_ID', 'local')}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("written", path)


if __name__ == "__main__":
    main()
