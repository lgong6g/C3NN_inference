"""Tensor method: ring-binned n-point tensors Z and the backbone that contracts them.

With an isotropic filter that is piecewise constant on disjoint annuli,
    w_c(a) = b[c, j]  for round(|a|) = j,     label m = c * J + j,  M = C * J,
the masked spatial mean of the C3NN correlator C_n is exactly a polynomial in b,

    <C_n>_f = sum_{m1 <= ... <= mn}  Z_n[m1..mn] * b[f, m1] * ... * b[f, mn],

where Z_n depends only on the map: the n-point function summed over all sets of n
distinct (z-bin, pixel) items with one item per labelled annulus around a common
anchor, averaged over the valid anchors.  Z_n is stored as one coefficient per sorted
index tuple (M = 32: 32, 528, 5984, 52360 entries for n = 1..4).  Computing Z once per
map (precompute_ring_tensors.py) replaces the convolutions over the maps in every
training step; only the ring weights b are learned.

  * RingTensorPrecompute  maps -> Z_1 .. Z_order per patch (no learnable parameters)
  * RingTensorBackbone    Z -> the features of C3NN_hybrid_highorder with annulus filters
  * load_patch_mean       Z files of the precompute -> patch-averaged arrays for training

Power sums of the items are p_k = sum_m b_m^k R_k[m] with the ring maps
R_k[m] = conv(kappa_c^k, annulus_j), and C_n follows from Newton's identities:
    C_2 = (p1^2 - p2) / 2
    C_3 = (p1^3 - 3 p1 p2 + 2 p3) / 6
    C_4 = (p1^4 - 6 p1^2 p2 + 3 p2^2 + 8 p1 p3 - 6 p4) / 24
"""
import os
from itertools import combinations_with_replacement
from math import comb, factorial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from C3NN_fast import RingBasisConv, annulus_kernels

MAX_ORDER = 4


def sorted_tuples(M: int, n: int) -> np.ndarray:
    """All index tuples m1 <= ... <= mn, shape [U_n, n], in the order Z_n is stored."""
    return np.array(list(combinations_with_replacement(range(M), n)), dtype=np.int64)


def n_unique(M: int, n: int) -> int:
    """Number of entries U_n of Z_n."""
    return comb(M + n - 1, n)


# ---------------------------------------------------------------------------
# Precompute
# ---------------------------------------------------------------------------

def _assembly(M: int, order: int):
    """Assembly tables: for each order n and source, (tuple index, flat source index, coefficient).

    Sources are means over the valid anchors (Q = pair products R1[i] * R1[j], i <= j):
      m1..m4 [M]   <R_k>          q1  [P]    <Q>
      r12 [M, M]   <R1_a R2_b>    r13 [M, M] <R1_a R3_b>    r22 [M, M] <R2_a R2_b>
      qr1 [P, M]   <Q_p R1_a>     qr2 [P, M] <Q_p R2_a>     qq  [P, P] <Q_p Q_q>
    """
    iu = np.triu_indices(M)
    pair = np.zeros((M, M), dtype=np.int64)
    pair[iu] = np.arange(len(iu[0]))
    pair = np.maximum(pair, pair.T)
    P = len(iu[0])

    def perms(t):        # distinct orderings of the tuple t
        c = factorial(len(t))
        for v in set(t):
            c //= factorial(t.count(v))
        return c

    out = {}
    for n in range(1, order + 1):
        terms = {}

        def add(name, u, src, coef):
            terms.setdefault(name, []).append((u, src, coef))

        for u, t in enumerate(combinations_with_replacement(range(M), n)):
            mult = {v: t.count(v) for v in set(t)}
            if n == 1:
                add("m1", u, t[0], 1.0)
            elif n == 2:
                add("q1", u, pair[t[0], t[1]], perms(t) / 2)
                if t[0] == t[1]:
                    add("m2", u, t[0], -1 / 2)
            elif n == 3:
                add("qr1", u, pair[t[0], t[1]] * M + t[2], perms(t) / 6)
                for o, c in mult.items():                      # -3 p1 p2: b_a * b_o^2
                    if c >= 2:
                        rest = list(t)
                        rest.remove(o)
                        rest.remove(o)
                        add("r12", u, rest[0] * M + o, -3 / 6)
                if len(mult) == 1:                             # +2 p3
                    add("m3", u, t[0], 2 / 6)
            elif n == 4:
                add("qq", u, pair[t[0], t[1]] * P + pair[t[2], t[3]], perms(t) / 24)
                for o, c in mult.items():
                    if c >= 2:                                 # -6 p1^2 p2: b_a b_b * b_o^2
                        rest = list(t)
                        rest.remove(o)
                        rest.remove(o)
                        add("qr2", u, pair[rest[0], rest[1]] * M + o,
                            -6 / 24 * (1 if rest[0] == rest[1] else 2))
                    if c >= 3:                                 # +8 p1 p3: b_a * b_o^3
                        rest = [v for v in t if v != o] or [o]
                        add("r13", u, rest[0] * M + o, 8 / 24)
                vals = sorted(mult)
                if len(vals) == 1:                             # +3 p2^2 and -6 p4
                    add("r22", u, vals[0] * M + vals[0], 3 / 24)
                    add("m4", u, vals[0], -6 / 24)
                elif len(vals) == 2 and mult[vals[0]] == 2:
                    add("r22", u, vals[0] * M + vals[1], 2 * 3 / 24)
        out[n] = {k: tuple(np.array(col) for col in zip(*v)) for k, v in terms.items()}
    return out, iu


class RingTensorPrecompute(nn.Module):
    """maps [S, n_maps, C, H, W] -> [Z_1, ..., Z_order], each [S, n_maps, U_n] in float64.

    valid_masks [n_maps, H, W]: the anchors the classic backbone averages over
    (compute_valid_masks); each Z is the mean over the valid anchors of its patch.
    The patch mean of Z gives the features of the classic reduction (patch mean of the
    per-patch means), since the features are linear in Z.
    """

    def __init__(self, valid_masks, filter_size, in_channels=4, order=4):
        super().__init__()
        if not 1 <= order <= MAX_ORDER:
            raise ValueError(f"orders 1..{MAX_ORDER} are implemented, got {order}")
        K = annulus_kernels(filter_size)
        self.order, self.C, self.J, self.pad = order, in_channels, K.shape[0], (filter_size - 1) // 2
        self.M = self.C * self.J
        self.n_maps = valid_masks.shape[0]
        self.U = [n_unique(self.M, n) for n in range(1, order + 1)]
        self.register_buffer("kernels", K[:, None])
        for m in range(self.n_maps):
            self.register_buffer(f"valid_{m}", valid_masks[m].flatten().nonzero()[:, 0])
        tables, iu = _assembly(self.M, order)
        self.register_buffer("pi", torch.from_numpy(iu[0]))
        self.register_buffer("pj", torch.from_numpy(iu[1]))
        self.terms = {n: list(t) for n, t in tables.items()}
        for n, t in tables.items():
            for name, (u, src, coef) in t.items():
                self.register_buffer(f"t{n}_{name}_u", torch.from_numpy(u))
                self.register_buffer(f"t{n}_{name}_s", torch.from_numpy(src))
                self.register_buffer(f"t{n}_{name}_c", torch.from_numpy(coef.astype(np.float64)))

    @torch.no_grad()
    def forward(self, maps):
        S, n_maps, C, H, W = maps.shape
        x = maps.double().reshape(S * n_maps * C, 1, H, W)
        ring, xp = [], x
        for k in range(self.order):                       # R_k: [S, n_maps, M, H*W]
            ring.append(F.conv2d(xp, self.kernels, padding=self.pad).view(S, n_maps, self.M, H * W))
            if k < self.order - 1:
                xp = xp * x
        Z = [maps.new_zeros((S, n_maps, U), dtype=torch.float64) for U in self.U]
        for m in range(n_maps):
            idx = getattr(self, f"valid_{m}")
            R = [r[:, m].index_select(-1, idx) for r in ring]       # [S, M, V]
            V = idx.numel()
            src = {f"m{k + 1}": R[k].mean(-1) for k in range(self.order)}
            if self.order >= 2:
                Q = R[0][:, self.pi] * R[0][:, self.pj]              # [S, P, V]
                src["q1"] = Q.mean(-1)
            if self.order >= 3:
                src["qr1"] = torch.bmm(Q, R[0].transpose(1, 2)) / V
                src["r12"] = torch.bmm(R[0], R[1].transpose(1, 2)) / V
            if self.order >= 4:
                src["qq"] = torch.bmm(Q, Q.transpose(1, 2)) / V
                src["qr2"] = torch.bmm(Q, R[1].transpose(1, 2)) / V
                src["r13"] = torch.bmm(R[0], R[2].transpose(1, 2)) / V
                src["r22"] = torch.bmm(R[1], R[1].transpose(1, 2)) / V
            for n in range(1, self.order + 1):
                for name in self.terms[n]:
                    u, s, c = (getattr(self, f"t{n}_{name}_{a}") for a in "usc")
                    Z[n - 1][:, m].index_add_(1, u, src[name].flatten(1).index_select(1, s) * c)
        return Z


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------

class RingTensorBackbone(nn.Module):
    """Tensor-method counterpart of C3NN_hybrid_highorder.

    Input: a tuple (Z_min_order, ..., Z_order, twopcf) with Z_n [B, U_n] already averaged
    over patches and twopcf [B, >= n_2pcf].  Output: [B, (order - min_order + 1) * num_filts
    + n_2pcf], laid out like the classic backbone (C3 block, C4 block, ..., 2PCF).

    The filters are `corr_conv.conv`, a RingBasisConv with unit-norm boxcar annuli, i.e.
    b = |weights| / sqrt(pixels in the annulus).  The same weights in
    C3NN_hybrid_highorder_fast(hparams, basis='annulus') give the same features from the maps.
    """

    def __init__(self, hparams, n_2pcf: int = 17, min_order: int = 3):
        super().__init__()
        self.in_channels = hparams.in_channels
        self.num_filts = hparams.num_filts
        self.filter_size = hparams.filter_size
        self.order = hparams.order
        self.n_2pcf = n_2pcf
        self.min_order = min_order

        K = annulus_kernels(self.filter_size)
        self.J = K.shape[0]
        self.M = self.in_channels * self.J
        self.highorder_dim = (self.order - min_order + 1) * self.num_filts
        self.output_dim = self.highorder_dim + n_2pcf

        self.corr_conv = nn.Module()
        self.corr_conv.conv = RingBasisConv(self.in_channels, self.num_filts, self.filter_size, basis="annulus")
        ring_norm = (1.0 / K.flatten(1).sum(1).sqrt()).repeat(self.in_channels).float()
        self.register_buffer("ring_norm", ring_norm, persistent=False)
        for n in range(min_order, self.order + 1):
            self.register_buffer(f"tuples_{n}", torch.from_numpy(sorted_tuples(self.M, n)), persistent=False)

        # Replaced by nn.Identity() inside C3NN_MDN_Compressor, as for the classic backbone.
        self.bn = nn.BatchNorm1d(self.highorder_dim, affine=False, eps=1e-5, dtype=torch.float32)
        self._bn_ready = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints written before 2026-11-30 stored the weights as `weights` (+ `ring_norm`)
        old = prefix + "weights"
        if old in state_dict:
            state_dict[prefix + "corr_conv.conv.weights"] = state_dict.pop(old)
            state_dict.setdefault(prefix + "corr_conv.conv.basis", self.corr_conv.conv.basis.clone())
            state_dict.pop(prefix + "ring_norm", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def monomials(self, n):
        """Phi_n [num_filts, U_n]: products of b over each sorted index tuple."""
        w = self.corr_conv.conv.weights
        b = w.view(self.num_filts, self.M).abs() * self.ring_norm.to(w.dtype)
        return b[:, getattr(self, f"tuples_{n}")].prod(-1)

    def features(self, Z):
        """[Z_min_order, ..., Z_order] -> [B, highorder_dim] (no BatchNorm)."""
        return torch.cat([z @ self.monomials(n).T for n, z in zip(range(self.min_order, self.order + 1), Z)], dim=1)

    def forward(self, x, chop: bool = False):
        *Z, twopcf = x
        highorder = self.features(Z)
        if self._bn_ready and not chop:
            highorder = self.bn(highorder)
        self._bn_ready = True
        return torch.cat((highorder, twopcf[:, :self.n_2pcf].to(highorder.dtype)), dim=1)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_patch_mean(z_dir, name, n, limit=None):
    """Z_n of set `name` averaged over patches, float32 [N, U_n].

    For the full set the result is cached as {name}_Z{n}_patchmean.npy next to the
    per-patch file written by precompute_ring_tensors.py.
    """
    cache = os.path.join(z_dir, f"{name}_Z{n}_patchmean.npy")
    if os.path.exists(cache):
        return np.load(cache, mmap_mode="r")[:limit]
    done = np.load(os.path.join(z_dir, f"{name}_done.npy"))[:limit]
    if not done.all():
        raise RuntimeError(f"{name}: precompute incomplete ({int(done.sum())}/{len(done)} rows)")
    Z = np.load(os.path.join(z_dir, f"{name}_Z{n}.npy"), mmap_mode="r")[:limit]
    out = np.empty((Z.shape[0], Z.shape[2]), dtype=np.float32)
    for a in range(0, Z.shape[0], 2000):
        out[a:a + 2000] = np.asarray(Z[a:a + 2000], dtype=np.float64).mean(1)
    if limit is None:
        np.save(cache, out)
    return out
