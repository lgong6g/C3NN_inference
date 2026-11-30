"""Tensor method: ring-binned n-point tensors Z and the backbone that contracts them.

With an isotropic filter that is piecewise constant on disjoint annuli,
    w_c(a) = b[c, j]  for round(|a|) = j,     label m = c * J + j,  M = C * J,
the masked spatial mean of the C3NN correlator C_n is exactly a polynomial in b,

    <C_n>_f = sum_{m1 <= ... <= mn}  Z_n[m1..mn] * b[f, m1] * ... * b[f, mn],

where Z_n depends only on the map: the n-point function summed over all sets of n
distinct (z-bin, pixel) items with one item per labelled annulus around a common
anchor, averaged over the valid anchors.  Z_n is stored as one coefficient per sorted
index tuple (M = 32: 32, 528, 5984, 52360, 376992 entries for n = 1..5).  Computing Z once per
map (precompute_ring_tensors.py) replaces the convolutions over the maps in every
training step; only the ring weights b are learned.

  * RingTensorPrecompute  maps -> Z_n per patch for n <= 5 (no learnable parameters)
  * RingTensorBackbone    Z -> the features of C3NN_hybrid_highorder with annulus filters
  * load_patch_mean       Z files of the precompute -> patch-averaged arrays for training

Power sums of the items are p_k = sum_m b_m^k R_k[m] with the ring maps
R_k[m] = conv(kappa_c^k, annulus_j), and C_n follows from Newton's identities:
    C_2 = (p1^2 - p2) / 2
    C_3 = (p1^3 - 3 p1 p2 + 2 p3) / 6
    C_4 = (p1^4 - 6 p1^2 p2 + 3 p2^2 + 8 p1 p3 - 6 p4) / 24
    C_n = sum over integer partitions lam of n: (-1)^(n - len(lam)) / z_lam * prod_{k in lam} p_k
"""
import os
from itertools import combinations_with_replacement, product
from math import comb, factorial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from C3NN_fast import RingBasisConv, annulus_kernels

MAX_ORDER = 5


def sorted_tuples(M: int, n: int) -> np.ndarray:
    """All index tuples m1 <= ... <= mn, shape [U_n, n], in the order Z_n is stored."""
    return np.array(list(combinations_with_replacement(range(M), n)), dtype=np.int64)


def n_unique(M: int, n: int) -> int:
    """Number of entries U_n of Z_n."""
    return comb(M + n - 1, n)


# ---------------------------------------------------------------------------
# Precompute
# ---------------------------------------------------------------------------

def integer_partitions(n: int, max_part: int | None = None):
    """Partitions of n as non-increasing tuples, e.g. 3 -> (3,), (2, 1), (1, 1, 1)."""
    max_part = n if max_part is None else max_part
    if n == 0:
        yield ()
        return
    for k in range(min(n, max_part), 0, -1):
        for rest in integer_partitions(n - k, k):
            yield (k,) + rest


def newton_coefficient(lam) -> float:
    """Coefficient of prod_{k in lam} p_k in e_n (Newton's identities): (-1)^(n - len) / z_lam."""
    z = 1
    for k in set(lam):
        m = lam.count(k)
        z *= k**m * factorial(m)
    return (-1) ** (sum(lam) - len(lam)) / z


def _perms(t) -> int:
    """Number of distinct orderings of the tuple t."""
    c = factorial(len(t))
    for v in set(t):
        c //= factorial(t.count(v))
    return c


class _PartitionTerm:
    """Assembly table of one Newton term prod_{k in lam} p_k for Z_n.

    The mean over anchors of the term is sum over label choices of prod b^k * S, with
    S = <prod R_k[m]>.  S is computed as a matrix product of two row tables over the
    anchors: A rows (products of the first r // 2 factors) and B rows (the rest);
    entry (a, b) adds coef * S[a, b] to Z_n[u].
    """

    def __init__(self, M, lam, rank):
        groups = sorted({k: lam.count(k) for k in lam}.items(), reverse=True)    # [(k, m_k)], k descending
        h = len(lam) // 2
        c_lam = newton_coefficient(lam)
        A, B, rows = {}, {}, []
        group_choices = [list(combinations_with_replacement(range(M), m)) for _, m in groups]
        for choice in product(*group_choices):
            factors = [(k - 1) * M + lab for (k, _), g in zip(groups, choice) for lab in g]
            t = tuple(sorted(lab for (k, _), g in zip(groups, choice) for lab in g for _ in range(k)))
            coef = c_lam
            for g in choice:
                coef *= _perms(g)
            a = A.setdefault(tuple(factors[:h]), len(A))
            b = B.setdefault(tuple(factors[h:]), len(B))
            rows.append((rank[t], a, b, coef))
        u, a, b, c = (np.array(col) for col in zip(*rows))
        self.lam = lam
        self.A_rows = np.array(list(A), dtype=np.int64).reshape(len(A), h)
        self.B_rows = np.array(list(B), dtype=np.int64).reshape(len(B), len(lam) - h)
        self.u, self.flat, self.coef = u.astype(np.int64), (a * len(B) + b).astype(np.int64), c.astype(np.float64)


class RingTensorPrecompute(nn.Module):
    """maps [S, n_maps, C, H, W] -> [Z_n for n in orders], each [S, n_maps, U_n] in float64.

    valid_masks [n_maps, H, W]: the anchors the classic backbone averages over
    (compute_valid_masks); each Z is the mean over the valid anchors of its patch.
    The patch mean of Z gives the features of the classic reduction (patch mean of the
    per-patch means), since the features are linear in Z.

    The assembly is generated from Newton's identities for any order (one matrix product
    over the anchors per integer partition of n); anchors are processed in chunks of
    `chunk` to bound memory.  Cost is dominated by the all-ones partition: for n = 5 a
    [P, U_3] = [528, 5984] product per anchor.
    """

    def __init__(self, valid_masks, filter_size, in_channels=4, order=4, orders=None, chunk=4096):
        super().__init__()
        self.orders = sorted(orders) if orders is not None else list(range(1, order + 1))
        if not 1 <= min(self.orders) <= max(self.orders) <= MAX_ORDER:
            raise ValueError(f"orders 1..{MAX_ORDER} are implemented, got {self.orders}")
        K = annulus_kernels(filter_size)
        self.order, self.C, self.J, self.pad = max(self.orders), in_channels, K.shape[0], (filter_size - 1) // 2
        self.M = self.C * self.J
        self.n_maps = valid_masks.shape[0]
        self.chunk = chunk
        self.U = [n_unique(self.M, n) for n in self.orders]
        self.register_buffer("kernels", K[:, None])
        for m in range(self.n_maps):
            self.register_buffer(f"valid_{m}", valid_masks[m].flatten().nonzero()[:, 0])
        self.terms = []                                  # (index into self.orders, term name)
        for i, n in enumerate(self.orders):
            rank = {t: u for u, t in enumerate(combinations_with_replacement(range(self.M), n))}
            for lam in integer_partitions(n):
                term = _PartitionTerm(self.M, lam, rank)
                name = f"t{n}_" + "_".join(map(str, lam))
                for attr in ("A_rows", "B_rows", "u", "flat", "coef"):
                    self.register_buffer(f"{name}_{attr}", torch.from_numpy(getattr(term, attr)))
                self.terms.append((i, name, len(term.A_rows), len(term.B_rows)))

    def _rows(self, R, rows):
        """Products of ring maps over the factors of each row: R [S, K*M, V], rows [n, h] -> [S, n, V]."""
        if rows.shape[1] == 0:
            return R.new_ones(R.shape[0], 1, R.shape[2])
        out = R[:, rows[:, 0]]
        for i in range(1, rows.shape[1]):
            out = out * R[:, rows[:, i]]
        return out

    @torch.no_grad()
    def forward(self, maps):
        S, n_maps, C, H, W = maps.shape
        x = maps.double().reshape(S * n_maps * C, 1, H, W)
        ring, xp = [], x                                 # R_k for k = 1..order: [S, n_maps, M, H*W]
        for k in range(self.order):
            ring.append(F.conv2d(xp, self.kernels, padding=self.pad).view(S, n_maps, self.M, H * W))
            if k < self.order - 1:
                xp = xp * x
        Z = [maps.new_zeros((S, n_maps, U), dtype=torch.float64) for U in self.U]
        for m in range(n_maps):
            idx = getattr(self, f"valid_{m}")
            acc = {name: maps.new_zeros((S, nA, nB), dtype=torch.float64) for _, name, nA, nB in self.terms}
            for a in range(0, idx.numel(), self.chunk):
                sel = idx[a:a + self.chunk]
                R = torch.cat([r[:, m].index_select(-1, sel) for r in ring], dim=1)     # [S, order*M, Vc]
                for _, name, _, _ in self.terms:
                    A = self._rows(R, getattr(self, f"{name}_A_rows"))
                    B = self._rows(R, getattr(self, f"{name}_B_rows"))
                    acc[name].baddbmm_(A, B.transpose(1, 2))
            V = idx.numel()
            for i, name, _, _ in self.terms:
                u, flat, coef = (getattr(self, f"{name}_{attr}") for attr in ("u", "flat", "coef"))
                Z[i][:, m].index_add_(1, u, acc[name].flatten(1).index_select(1, flat) * (coef / V))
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

def load_patch_mean(z_dirs, name, n, limit=None):
    """Z_n of set `name` averaged over patches, float32 [N, U_n] (memory-mapped where possible).

    z_dirs: one precompute directory or a list, searched in order.  A directory may hold the
    patch mean directly ({name}_Z{n}_patchmean.npy, written by --patch-mean or cached here
    before) or the per-patch file, whose patch mean is then computed and, for the full set,
    cached next to it.  Raises if the rows needed are not all flagged in {name}_done.npy.
    """
    for d in [z_dirs] if isinstance(z_dirs, str) else z_dirs:
        cache = os.path.join(d, f"{name}_Z{n}_patchmean.npy")
        per_patch = os.path.join(d, f"{name}_Z{n}.npy")
        if not (os.path.exists(cache) or os.path.exists(per_patch)):
            continue
        done_path = os.path.join(d, f"{name}_done.npy")
        if os.path.exists(done_path):
            done = np.load(done_path)[:limit]
            if not done.all():
                raise RuntimeError(f"{d}: {name} precompute incomplete ({int(done.sum())}/{len(done)} rows)")
        if os.path.exists(cache):
            return np.load(cache, mmap_mode="r")[:limit]
        Z = np.load(per_patch, mmap_mode="r")[:limit]
        out = np.empty((Z.shape[0], Z.shape[2]), dtype=np.float32)
        for a in range(0, Z.shape[0], 2000):
            out[a:a + 2000] = np.asarray(Z[a:a + 2000], dtype=np.float64).mean(1)
        if limit is None:
            np.save(cache + ".tmp.npy", out)
            os.replace(cache + ".tmp.npy", cache)
        return out
    raise FileNotFoundError(f"no Z{n} for {name} in {z_dirs}")


def to_device_chunked(z, device, rows=2000):
    """Copy a (memory-mapped) array [N, U] to a float32 tensor on `device` without a full host copy."""
    out = torch.empty(z.shape, dtype=torch.float32, device=device)
    for a in range(0, z.shape[0], rows):
        out[a:a + rows] = torch.from_numpy(np.ascontiguousarray(z[a:a + rows], dtype=np.float32))
    return out
