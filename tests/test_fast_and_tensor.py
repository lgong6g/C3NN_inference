"""Equivalence and API checks on small random maps (CPU, float64 unless noted).

  * C3NN_hybrid_highorder_fast == classic C3NN_hybrid_highorder with the classic state dict
    loaded strictly (escnn and annulus filters), for the classic 5-channel input and the
    (maps, 2pcf) tuple, with and without valid masks
  * RingTensorBackbone(Z) == classic backbone with unit-norm annulus filters, incl. gradients
  * Z_3 against a brute-force sum over distinct (z-bin, pixel) triples
  * weights trained with the tensor method give the same features from the maps
  * compressor construction, old checkpoint keys, train_tensor smoke run

Run:  python -m pytest tests/            (or python tests/test_fast_and_tensor.py)
"""
import itertools
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
from C3NN_MDN_compressor import compute_valid_masks  # noqa: E402
from C3NN_fast import C3NN_hybrid_highorder_fast, annulus_kernels, classic_backbone  # noqa: E402
from hyperparameters import hparams  # noqa: E402
from ring_tensors import RingTensorBackbone, RingTensorPrecompute, n_unique, sorted_tuples  # noqa: E402
from stage1_utils import build_compressor, configure_hparams  # noqa: E402

D = torch.float64
N2 = 5
CASES = [(15, 4, 5), (7, 4, 3), (7, 3, 4), (7, 5, 3), (15, 5, 2)]      # filter size, order, filters


def make(fs, order, n_filts, C=4, H=64, n_maps=3, B=2, seed=1):
    torch.manual_seed(seed)
    hp = configure_hparams(hparams, in_channels=C, num_filts=n_filts, filter_size=fs, order=order, out_dim=6)
    maps = torch.randn(B, n_maps, C, H, H, dtype=D) * 0.3
    yy, xx = np.mgrid[:H, :H]
    foot = np.stack([(yy + xx < 100), (np.abs(yy - 30) < 18) & (xx > 5), ((yy - 40)**2 + (xx - 20)**2 < 500)])
    maps = maps * torch.from_numpy(foot)[None, :, None]
    maps[:, :, :, 20:23, 30:34] = 0.0     # masked hole inside the footprint
    valid = compute_valid_masks(maps[0, :, 0].float(), fs)
    assert all(v.sum() > 50 for v in valid)
    return hp, maps, valid, torch.randn(B, N2, dtype=D)


def five_channel(maps, twopcf):
    B, n_maps, C, H, W = maps.shape
    pad = torch.zeros(B, n_maps, 1, H, W, dtype=maps.dtype)
    pad[:, :, 0, 0, :twopcf.shape[1]] = twopcf[:, None]
    return torch.cat([maps, pad], 2)


def classic(hp, valid, weights, basis):
    bb = classic_backbone(hp, N2, basis).double()
    if valid is not None:
        bb.set_valid_masks(valid)
    bb.bn = torch.nn.Identity()
    with torch.no_grad():
        bb.corr_conv.conv.weights.copy_(weights)
    return bb


def fast(hp, valid, basis, tile=16):
    bb = C3NN_hybrid_highorder_fast(hp, n_2pcf=N2, basis=basis, tile=tile).double()
    if valid is not None:
        bb.set_valid_masks(valid)
    bb.bn = torch.nn.Identity()
    return bb


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


@pytest.mark.parametrize("fs,order,n_filts", CASES)
@pytest.mark.parametrize("basis", ["escnn", "annulus"])
@pytest.mark.parametrize("tile", [16, 64])
def test_fast_equals_classic(fs, order, n_filts, basis, tile):
    hp, maps, valid, twopcf = make(fs, order, n_filts)
    cb = classic_backbone(hp, N2, basis).double()
    cb.set_valid_masks(valid)
    cb.bn = torch.nn.Identity()
    fb = fast(hp, valid, basis, tile)
    fb.load_state_dict(cb.state_dict())          # classic checkpoints load unchanged (strict)
    x5 = five_channel(maps, twopcf)
    ref = cb(x5)
    out_tuple, out_5ch = fb((maps, twopcf)), fb(x5)
    assert rel(out_tuple, ref) < 1e-12 and rel(out_5ch, ref) < 1e-12
    g_f = torch.autograd.grad(out_tuple[:, :-N2].sum(), fb.corr_conv.conv.weights)[0]
    g_c = torch.autograd.grad(ref[:, :-N2].sum(), cb.corr_conv.conv.weights)[0]
    assert rel(g_f, g_c) < 1e-12


def test_fast_without_masks_equals_classic_full_mean():
    hp, maps, _, twopcf = make(7, 4, 3)
    fb = fast(hp, None, "annulus")
    cb = classic(hp, None, fb.corr_conv.conv.weights.detach(), "annulus")
    assert rel(fb((maps, twopcf)), cb(five_channel(maps, twopcf))) < 1e-12


@pytest.mark.parametrize("fs,order,n_filts", CASES)
def test_tensor_equals_classic_annulus(fs, order, n_filts):
    hp, maps, valid, twopcf = make(fs, order, n_filts)
    pre = RingTensorPrecompute(valid, fs, in_channels=hp.in_channels, order=order)
    Z = [z.mean(1) for z in pre(maps)]
    assert pre.U == [n_unique(pre.M, n) for n in range(1, order + 1)]
    tb = RingTensorBackbone(hp, n_2pcf=N2).double()
    tb.bn = torch.nn.Identity()
    cb = classic(hp, valid, tb.corr_conv.conv.weights.detach(), "annulus")
    out, ref = tb((*Z[2:], twopcf)), cb(five_channel(maps, twopcf))
    assert rel(out, ref) < 1e-12
    g_t = torch.autograd.grad(out[:, :-N2].sum(), tb.corr_conv.conv.weights)[0]
    g_c = torch.autograd.grad(ref[:, :-N2].sum(), cb.corr_conv.conv.weights)[0]
    assert rel(g_t, g_c) < 1e-12
    # all orders incl. C1, C2 through a backbone that starts at order 1
    tb1 = RingTensorBackbone(hp, n_2pcf=N2, min_order=1).double()
    with torch.no_grad():
        tb1.corr_conv.conv.weights.copy_(tb.corr_conv.conv.weights)
        full = cb.corr_conv(maps.flatten(0, 1)).unflatten(0, maps.shape[:2])
        cm = torch.stack([full[:, m][:, :, valid[m]].mean(-1) for m in range(maps.shape[1])], 1).mean(1)
        assert rel(tb1.features(Z), cm) < 1e-12


def test_partial_orders_match_full_precompute():
    """Computing only Z_5 (as for the order-5 precompute) gives the same Z_5 as computing all orders."""
    hp, maps, valid, _ = make(7, 5, 2)
    full = RingTensorPrecompute(valid, 7, order=5, chunk=1000)(maps)
    only5 = RingTensorPrecompute(valid, 7, orders=[5], chunk=333)(maps)
    assert len(only5) == 1 and rel(only5[0], full[4]) < 1e-13


def test_newton_coefficients():
    from ring_tensors import integer_partitions, newton_coefficient
    assert [newton_coefficient(l) * 24 for l in integer_partitions(4)] == [-6, 8, 3, -6, 1]
    assert abs(sum(newton_coefficient(l) for l in integer_partitions(5) if l == (1,) * 5) - 1 / 120) < 1e-15


def test_tensor_weights_transfer_to_maps():
    """Weights trained on Z give the same features from the maps with the fast annulus backbone."""
    hp, maps, valid, twopcf = make(15, 4, 4)
    tb = RingTensorBackbone(hp, n_2pcf=N2).double()
    fb = fast(hp, valid, "annulus")
    tb.bn = torch.nn.Identity()
    fb.load_state_dict({k: v for k, v in tb.state_dict().items()}, strict=False)
    Z = [z.mean(1) for z in RingTensorPrecompute(valid, 15, order=4)(maps)]
    assert rel(fb((maps, twopcf)), tb((*Z[2:], twopcf))) < 1e-12


def test_z3_brute_force():
    fs, C = 5, 2
    torch.manual_seed(3)
    maps = torch.randn(1, 1, C, 20, 20, dtype=D)
    maps[:, :, :, 6:8, 7:9] = 0.0
    valid = torch.zeros(1, 20, 20, dtype=torch.bool)
    valid[0, 1:9, 5:11] = True        # anchors next to the border too
    Z3 = RingTensorPrecompute(valid, fs, in_channels=C, order=3)(maps)[2][0, 0]
    K = annulus_kernels(fs).numpy()
    J, p = K.shape[0], (fs - 1) // 2
    x = np.pad(maps[0, 0].numpy(), ((0, 0), (p, p), (p, p)))
    tuples = {tuple(t): i for i, t in enumerate(sorted_tuples(C * J, 3))}
    brute = np.zeros(len(tuples))
    anchors = np.argwhere(valid[0].numpy())
    for y0, x0 in anchors:
        items = [(c * J + j, x[c, y0 + dy, x0 + dx]) for c in range(C) for j in range(J)
                 for dy, dx in np.argwhere(K[j] > 0)]
        for (la, va), (lb, vb), (lc, vc) in itertools.combinations(items, 3):
            brute[tuples[tuple(sorted((la, lb, lc)))]] += va * vb * vc
    brute /= len(anchors)
    assert np.abs(Z3.numpy() - brute).max() / np.abs(brute).max() < 1e-12


@pytest.mark.parametrize("mode", ["separate", "joint"])
def test_compressor_dimensions(mode):
    hp, maps, valid, twopcf = make(7, 4, 3)
    Z = [z.mean(1).float() for z in RingTensorPrecompute(valid, 7, order=4)(maps)]
    tb = build_compressor(RingTensorBackbone(hp, n_2pcf=N2), hp, compression_mode=mode)
    fb_bb = C3NN_hybrid_highorder_fast(hp, n_2pcf=N2, basis="annulus")
    fb_bb.set_valid_masks(valid)
    fb = build_compressor(fb_bb, hp, compression_mode=mode)
    dim = hp.out_dim + (N2 if mode == "separate" else 0)
    for model, x in [(tb, (*Z[2:], twopcf.float())), (fb, (maps.float(), twopcf.float()))]:
        model.eval()
        pi, mu, ls = model(x)
        assert pi.shape == (2, 8) and mu.shape == ls.shape == (2, 8, 5)
        assert model.compress(x).shape == (2, dim)


def test_old_fast_checkpoint_keys():
    """Fast-backbone checkpoints of 2026-11-26 (escnn stand-in with a `basis` buffer) still load."""
    hp, maps, valid, twopcf = make(15, 4, 4)
    ref = fast(hp, valid, "escnn")
    old = {k: v for k, v in ref.state_dict().items() if "_basisexpansion" not in k and not k.endswith("conv.filter")}
    old["corr_conv.conv.basis"] = torch.zeros(8, 15, 15)
    fb = fast(hp, valid, "escnn")
    fb.load_state_dict(old)
    assert rel(fb((maps, twopcf)), ref((maps, twopcf))) == 0


def test_old_tensor_checkpoint_keys():
    hp, *_ = make(15, 4, 4)
    tb = RingTensorBackbone(hp, n_2pcf=N2)
    w = torch.randn_like(tb.corr_conv.conv.weights)
    old = {"weights": w, "ring_norm": tb.ring_norm.clone(), **{k: v for k, v in tb.state_dict().items()
                                                               if not k.startswith("corr_conv")}}
    tb.load_state_dict(old)
    assert torch.equal(tb.corr_conv.conv.weights.detach(), w)


def test_train_tensor_smoke(tmp_path):
    from train_tensor import extract_summaries, train_tensor
    hp = configure_hparams(hparams, num_filts=3, filter_size=7, order=4, out_dim=4, learning_rate=1e-3)
    M = hp.in_channels * 4
    N = 160
    rng = np.random.default_rng(0)
    Z = [rng.normal(size=(N, n_unique(M, n))).astype(np.float32) for n in (3, 4)]
    theta = rng.normal(size=(N, 5)).astype(np.float32)
    c2 = rng.normal(size=(N, 5)).astype(np.float32)
    kw = dict(hparams=hp, ring_tensors=Z, training_parameters=theta, training_2pt=c2,
              checkpoint_dir=str(tmp_path), checkpoint_every=1, batch_size=32, device="cpu", verbose=False)
    model, best, hist = train_tensor(max_epochs=2, **kw)
    assert len(hist) == 2 and np.isfinite(best)
    assert sorted(os.listdir(tmp_path)) == ["c3nn_epoch_0000.pt", "c3nn_epoch_0001.pt"]
    _, _, hist2 = train_tensor(max_epochs=3, resume=True, **kw)
    assert [h["epoch"] for h in hist2] == [0, 1, 2]
    assert extract_summaries(model, Z, c2, batch_size=50, device="cpu").shape == (N, hp.out_dim + 5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
