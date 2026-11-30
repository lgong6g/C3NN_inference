"""Checks of the tensor method on small random maps (CPU, float64 unless noted).

  * RingTensorPrecompute + RingContraction == the map-level correlators (correlator_means_from_maps),
    orders 3 to 5, including gradients; Z_3 against a brute-force sum over distinct triples
  * the map-level reference and the valid masks agree with the repo's classic C3NN code (needs escnn)
  * C3NNTensorNet inside sbikit: training on the device and from lazy files on the host, saving,
    the MDN posterior

Run:  python -m pytest tests/
"""
import itertools
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# the repo root holds an old vendored sbi (0.21); sbikit needs the installed one
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != ROOT]
sys.path.insert(0, os.path.join(ROOT, "src"))
try:                # import the installed sbi before the classic-code test appends the repo root
    import sbikit as sk
except ImportError:
    sk = None

from ring_tensors import (C3NNTensorNet, RingContraction, RingTensorPrecompute, annulus_kernels,  # noqa: E402
                          correlator_means_from_maps, integer_partitions, n_unique, newton_coefficient,
                          sorted_tuples, valid_anchor_masks)

D = torch.float64
CASES = [(15, 4, 5), (7, 4, 3), (7, 3, 4), (7, 5, 3), (15, 5, 2)]      # filter size, order, filters


def make(fs, C=4, H=64, n_maps=3, B=2, seed=1):
    torch.manual_seed(seed)
    maps = torch.randn(B, n_maps, C, H, H, dtype=D) * 0.3
    yy, xx = np.mgrid[:H, :H]
    foot = np.stack([(yy + xx < 100), (np.abs(yy - 30) < 18) & (xx > 5), ((yy - 40)**2 + (xx - 20)**2 < 500)])
    maps = maps * torch.from_numpy(foot)[None, :, None]
    maps[:, :, :, 20:23, 30:34] = 0.0     # masked hole inside the footprint
    valid = valid_anchor_masks(maps[0, :, 0].float(), fs)
    assert all(v.sum() > 50 for v in valid)
    return maps, valid


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


@pytest.mark.parametrize("fs,order,n_filts", CASES)
def test_contraction_equals_map_level_correlators(fs, order, n_filts):
    maps, valid = make(fs)
    Z = [z.mean(1) for z in RingTensorPrecompute(valid, fs, order=order)(maps)]
    ring = RingContraction(n_filts, order, 1, fs).double()
    out = ring(torch.cat(Z, 1))
    ref = correlator_means_from_maps(maps, ring.filters(), valid, order)
    assert rel(out, ref) < 1e-12
    g_out = torch.autograd.grad(out.sum(), ring.weights, retain_graph=True)[0]
    g_ref = torch.autograd.grad(ref.sum(), ring.weights)[0]
    assert rel(g_out, g_ref) < 1e-11
    high = RingContraction(n_filts, order, 3, fs).double()             # the network's C_3.. blocks
    with torch.no_grad():
        high.weights.copy_(ring.weights)
    assert rel(high(torch.cat(Z[2:], 1)), ref[:, 2 * n_filts:]) < 1e-12


def test_partial_orders_match_full_precompute():
    maps, valid = make(7)
    full = RingTensorPrecompute(valid, 7, order=5, chunk=1000)(maps)
    only5 = RingTensorPrecompute(valid, 7, orders=[5], chunk=333)(maps)
    assert len(only5) == 1 and rel(only5[0], full[4]) < 1e-13


def test_newton_coefficients():
    assert [newton_coefficient(lam) * 24 for lam in integer_partitions(4)] == [-6, 8, 3, -6, 1]
    assert abs(newton_coefficient((1,) * 5) - 1 / 120) < 1e-15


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


def test_reference_matches_classic_c3nn_code():
    """correlator_means_from_maps and valid_anchor_masks against C3NN_MDN_compressor (needs escnn)."""
    pytest.importorskip("escnn")
    sys.path.append(ROOT)             # hyperparameters.py
    from C3NN_MDN_compressor import C3NN_hybrid_highorder, compute_valid_masks
    from hyperparameters import hparams
    import copy
    hp = copy.deepcopy(hparams)
    hp.num_filts, hp.filter_size, hp.order = 3, 15, 4
    maps, valid = make(15)
    assert torch.equal(valid, compute_valid_masks(maps[0, :, 0].float(), 15))
    classic = C3NN_hybrid_highorder(hp, n_2pcf=5).double()
    classic.set_valid_masks(valid)
    classic.bn = torch.nn.Identity()
    x5 = torch.cat([maps, torch.zeros(2, 3, 1, 64, 64, dtype=D)], 2)
    with torch.no_grad():
        filters = classic.corr_conv.conv.expand_parameters()[0]
        ref = correlator_means_from_maps(maps, filters, valid, 4)[:, 2 * hp.num_filts:]
        assert rel(classic(x5)[:, :-5], ref) < 1e-12


def test_network_layouts():
    net = C3NNTensorNet(15, num_filts=3, order=4, filter_size=7).double().eval()
    U3, U4 = n_unique(16, 3), n_unique(16, 4)
    assert net.n_in == U3 + U4 + 5
    x = torch.randn(4, net.n_in, dtype=D)
    out = net(x)
    assert out.shape == (4, 15) and torch.equal(out[:, 10:], x[:, -5:])          # 2PCF passed through
    assert net.features(x).shape == (4, 6)
    joint = C3NNTensorNet(10, num_filts=3, order=4, filter_size=7, compression="joint").double().eval()
    assert joint(x).shape == (4, 10) and joint.fc_compress.in_features == 11
    with pytest.raises(ValueError):
        net(x[:, :-1])


def test_sbikit_pipeline(tmp_path):
    if sk is None:
        pytest.skip("sbikit is not installed")
    import c3nn_sbikit as c3
    from sbikit.compress import VMIMCompressor
    rng = np.random.default_rng(0)
    n, order, fs = 240, 4, 7
    theta = rng.uniform(-1, 1, size=(n, 5))
    sizes = [n_unique(16, 3), n_unique(16, 4)]
    files = []
    for i, u in enumerate(sizes):                 # Z "files" whose first columns carry the signal
        z = rng.normal(size=(n, u)).astype(np.float32) * 0.1
        z[:, :5] += theta.astype(np.float32)
        np.save(tmp_path / f"z{i}.npy", z)
        files.append(np.load(tmp_path / f"z{i}.npy", mmap_mode="r"))
    c2 = (theta + 0.3 * rng.normal(size=theta.shape)).astype(np.float32)
    x = sk.LazyColumns(files + [c2])
    tr, va = np.arange(200), np.arange(200, 240)
    cfg = c3.vmim_config(order=order, num_filts=3, filter_size=fs, lr=3e-3, batch_size=32, epochs=6, patience=6)
    assert cfg["mdn_layers"] == 0 and cfg["input_scaling"] == "identity" and cfg["keep_mdn"]

    host = VMIMCompressor(c3.n_summaries(4), {**cfg, "data_location": "host"}, seed=1)
    host.fit(sk.LazyRows(x, tr), theta[tr], sk.LazyRows(x, va), theta[va])
    dev = VMIMCompressor(c3.n_summaries(4), cfg, seed=1)
    dev.fit(np.asarray(x[tr]), theta[tr], np.asarray(x[va]), theta[va])
    assert len(host.history) == 6 and host.history[-1] < host.history[0]
    np.testing.assert_allclose(host.history, dev.history, rtol=2e-2)          # same model, batches in another row order
    s = host(x)
    assert s.shape == (n, 9) and np.allclose(s[:, 4:], c2)

    sk.save(host, tmp_path / "compressor.pt", meta={"args": {"twopt": "inferred5"}})
    loaded = sk.load(tmp_path / "compressor.pt")
    assert isinstance(loaded.net, C3NNTensorNet) and np.allclose(loaded(x), s, atol=1e-6)
    draws = loaded.mdn_sample(sk.LazyRows(x, va[:3]), 50, seed=0)
    assert draws.shape == (3, 50, 5) and np.isfinite(draws).all()
    with pytest.raises(ValueError, match="columns"):
        VMIMCompressor(9, {**cfg, "network_kwargs": {**cfg["network_kwargs"], "order": 3}}).fit(
            np.asarray(x[tr]), theta[tr], np.asarray(x[va]), theta[va])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
