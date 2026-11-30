"""Faster, output-identical evaluation of the classic C3NN high-order backbone.

The classic backbone (C3NN_MDN_compressor.C3NN_hybrid_highorder) convolves all
n_maps x 512 x 512 positions, runs the correlator recursion on all of them and then
keeps only the valid anchors (38 % of the positions at filter size 15).  The
recursion is pointwise, so everything after the convolution only has to be done
at the valid anchors, and the convolution only on tiles that contain one.
On an A100 this is 4x faster per sample and needs 3x less memory (order 4, 50 filters).

  * C3NN_hybrid_highorder_fast  drop-in for C3NN_hybrid_highorder (same constructor,
                                set_valid_masks, input, output and escnn filters: state
                                dicts and checkpoints are interchangeable)
  * RingBasisConv               isotropic filters on boxcar annuli (the tensor method's model)
  * annulus_kernels             the 0/1 annuli of the tensor method (ring_tensors.py)
  * ValidTiles                  tile bookkeeping for fixed per-patch valid masks
  * MapsDataset                 mmap dataset without the zero-padded 2PCF image channel
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from C3NN_extensions_modified import NonlinearConv


# ---------------------------------------------------------------------------
# Radial filter bases
# ---------------------------------------------------------------------------

def annulus_kernels(filter_size: int) -> torch.Tensor:
    """0/1 kernels [J, k, k], J = (k+1)/2: pixel a belongs to annulus j = round(|a|).

    Pixels with round(|a|) > (k-1)/2 (the corners) belong to no annulus.
    For k = 15 the annuli hold 1, 8, 12, 16, 32, 28, 40, 40 pixels.
    """
    p = (filter_size - 1) // 2
    y, x = np.mgrid[-p:p + 1, -p:p + 1]
    j = np.floor(np.sqrt(x**2 + y**2) + 0.5).astype(int)
    return torch.from_numpy(np.stack([(j == r) for r in range(p + 1)]).astype(np.float64))


class RingBasisConv(nn.Module):
    """Isotropic filter bank on unit-norm boxcar annuli: filter[f, c] = sum_j weights[f, c, j] * annulus[j].

    The filter of the tensor method.  Provides the two members of escnn.nn.R2Conv that the
    C3NN code uses: `weights`, with the same flat layout [num_filts * in_channels * J] as
    escnn's SO(2) trivial -> trivial R2Conv (one weight per ring and channel pair), and
    `expand_parameters()`.  `basis` may also be a tensor [J, k, k] of other ring functions.
    """

    def __init__(self, in_channels, num_filts, filter_size, basis="annulus"):
        super().__init__()
        if isinstance(basis, str):
            if basis != "annulus":
                raise ValueError(f"unknown basis {basis!r}")
            basis = annulus_kernels(filter_size)
            basis = basis / basis.flatten(1).norm(dim=1)[:, None, None]
        self.in_channels, self.num_filts, self.filter_size = in_channels, num_filts, filter_size
        self.register_buffer("basis", basis.float())
        J = basis.shape[0]
        # same variance as escnn's generalised He init for this layer: 1 / (in_channels * J)
        self.weights = nn.Parameter(torch.randn(num_filts * in_channels * J) / np.sqrt(in_channels * J))

    def expand_parameters(self):
        w = self.weights.view(self.num_filts, self.in_channels, -1)
        return torch.einsum("fcj,jyx->fcyx", w, self.basis), None


# ---------------------------------------------------------------------------
# Tiles
# ---------------------------------------------------------------------------

class ValidTiles(nn.Module):
    """Index tables to convolve only the tiles that contain a valid anchor.

    valid_masks: [n_maps, H, W] bool (C3NN_MDN_compressor.compute_valid_masks).
    The anchor weights reproduce the classic reduction: mean over the valid anchors
    of each patch, then mean over patches.
    """

    def __init__(self, valid_masks: torch.Tensor, filter_size: int, tile: int = 16):
        super().__init__()
        valid = valid_masks.bool().cpu().numpy()
        n_maps, H, W = valid.shape
        if H % tile or W % tile:
            raise ValueError(f"tile size {tile} must divide the map size {H} x {W}")
        p = (filter_size - 1) // 2
        Hp, Wp, Tp = H + 2 * p, W + 2 * p, tile + 2 * p
        win = np.arange(Tp)[:, None] * Wp + np.arange(Tp)[None, :]    # offsets inside one padded map

        in_idx, a_tile, a_pos, a_w = [], [], [], []
        for m in range(n_maps):
            n_valid = valid[m].sum()
            for ty in range(0, H, tile):
                for tx in range(0, W, tile):
                    v = valid[m, ty:ty + tile, tx:tx + tile]
                    if not v.any():
                        continue
                    yy, xx = np.nonzero(v)
                    a_tile.append(np.full(len(yy), len(in_idx)))
                    a_pos.append(yy * tile + xx)
                    a_w.append(np.full(len(yy), 1.0 / (n_maps * n_valid)))
                    in_idx.append(m * Hp * Wp + ty * Wp + tx + win)
        self.n_maps, self.H, self.W, self.pad, self.tile, self.Tp = n_maps, H, W, p, tile, Tp
        self.n_tiles = len(in_idx)
        self.register_buffer("in_idx", torch.from_numpy(np.stack(in_idx)).long().flatten(), persistent=False)
        self.register_buffer("a_tile", torch.from_numpy(np.concatenate(a_tile)).long(), persistent=False)
        self.register_buffer("a_pos", torch.from_numpy(np.concatenate(a_pos)).long(), persistent=False)
        self.register_buffer("a_w", torch.from_numpy(np.concatenate(a_w)), persistent=False)

    @property
    def conv_fraction(self):
        """Convolved positions relative to convolving every position of every map."""
        return self.n_tiles * self.tile**2 / (self.n_maps * self.H * self.W)

    def tiles(self, maps: torch.Tensor) -> torch.Tensor:
        """[B, n_maps, C, H, W] -> [B * n_tiles, C, tile + 2 pad, tile + 2 pad] (zero padded)."""
        B, C = maps.shape[0], maps.shape[2]
        p = self.pad
        x = F.pad(maps, (p, p, p, p)).transpose(1, 2).reshape(B, C, -1)
        x = x.index_select(2, self.in_idx).view(B, C, self.n_tiles, self.Tp, self.Tp)
        return x.transpose(1, 2).reshape(B * self.n_tiles, C, self.Tp, self.Tp)

    def anchors(self, out: torch.Tensor, B: int) -> torch.Tensor:
        """[B * n_tiles, F, tile, tile] -> values at the valid anchors, [V, B, F]."""
        out = out.view(B, self.n_tiles, out.shape[1], self.tile * self.tile)
        return out[:, self.a_tile, :, self.a_pos]


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------

def correlators_from_power_sums(p):
    """Newton's identities, pointwise: power sums [p_1 .. p_N] -> correlators [C_1 .. C_N]."""
    corrs = [None]
    for n in range(1, len(p) + 1):
        Cn = p[n - 1] * (1.0 if n % 2 else -1.0)             # k = n term: (-1)^(n-1) p_n C_0
        for k in range(1, n):
            Cn = Cn + p[k - 1] * corrs[n - k] * (1.0 if k % 2 else -1.0)
        corrs.append(Cn / n)
    return corrs[1:]


class C3NN_hybrid_highorder_fast(nn.Module):
    """C3NN_hybrid_highorder with the work restricted to valid tiles and anchors.

    Same constructor, `set_valid_masks`, input, output and filter parameters
    (`corr_conv.conv.weights`) as the classic backbone; the features agree to float
    rounding (tests/test_fast_and_tensor.py).

    Input: the classic layout [B, n_maps, in_channels + 1, H, W] with the 2PCF in the
    first row of the last channel (HybridMmapDataset), or a tuple (maps [B, n_maps,
    in_channels, H, W], twopcf [B, >= n_2pcf]) as returned by MapsDataset, which avoids
    loading the padded fifth channel.
    Output: [B, (order - 2) * num_filts + n_2pcf].

    basis: 'escnn' (the classic model: `corr_conv` is the same NonlinearConv with escnn's
    R2Conv, so classic state dicts load unchanged) or 'annulus' (boxcar annuli, RingBasisConv:
    the model of the tensor method, whose `corr_conv.conv.weights` can be loaded directly).
    tile: tile edge in pixels; must divide H and W (16 was 3 % faster than 32 on an A100).
    """

    def __init__(self, hparams, n_2pcf: int = 17, basis="escnn", tile: int = 16):
        super().__init__()
        self.in_channels = hparams.in_channels
        self.num_filts = hparams.num_filts
        self.filter_size = hparams.filter_size
        self.order = hparams.order
        self.n_2pcf = n_2pcf
        self.tile = tile

        self.highorder_start = 2 * self.num_filts
        self.highorder_dim = (self.order - 2) * self.num_filts
        self.output_dim = self.highorder_dim + n_2pcf

        if basis == "escnn":
            # only corr_conv.conv.expand_parameters() is used, the convolution itself is done here
            self.corr_conv = NonlinearConv(self.in_channels, self.num_filts, self.filter_size, self.order)
            # drop escnn's cached `filter` buffer as its train() does (NonlinearConv keeps the conv in
            # train mode), so the keys match checkpoints written during training
            self.corr_conv.conv.train(True)
        elif basis == "annulus":
            self.corr_conv = nn.Module()
            self.corr_conv.conv = RingBasisConv(self.in_channels, self.num_filts, self.filter_size)
        else:
            raise ValueError(f"unknown basis {basis!r}")
        self.basis = basis

        # [n_maps, H, W] bool, set via set_valid_masks(); without it all positions are used
        # (the classic full spatial mean).
        self.register_buffer("valid_masks", None)
        self.geom = None

        # Replaced by nn.Identity() inside C3NN_MDN_Compressor, as for the classic backbone.
        self.bn = nn.BatchNorm1d(self.highorder_dim, affine=False, eps=1e-5, dtype=torch.float32)
        self._bn_ready = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.basis == "escnn":
            # escnn's cached expanded filter (present in freshly built models) is never used here
            state_dict.pop(prefix + "corr_conv.conv.filter", None)
            # runs of 2026-11-26 replaced escnn by a stand-in that stored the ring basis as a buffer
            # (same sampled basis to 1.5e-8); same weight layout, escnn's basis buffer is rebuilt
            if state_dict.pop(prefix + "corr_conv.conv.basis", None) is not None:
                for k, v in self.corr_conv.conv.state_dict().items():
                    state_dict.setdefault(prefix + "corr_conv.conv." + k, v)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def set_valid_masks(self, masks: torch.Tensor) -> None:
        """Register per-cutout valid-position masks [n_maps, H, W] (compute_valid_masks)."""
        self.valid_masks = masks.bool()
        self.geom = ValidTiles(self.valid_masks, self.filter_size, self.tile).to(masks.device)

    def split_input(self, x):
        """-> (maps [B, n_maps, in_channels, H, W], twopcf [B, n_2pcf])."""
        if isinstance(x, (tuple, list)):
            maps, twopcf = x
        else:     # classic layout: realisation mean of the last channel, first row
            maps, twopcf = x[:, :, :-1], x[:, :, -1].mean(dim=1)[:, 0]
        return maps, twopcf[:, :self.n_2pcf]

    def correlator_means(self, maps):
        """Masked spatial mean of C_1 .. C_order, averaged over patches: [B, order * num_filts]."""
        if self.geom is None:
            self.set_valid_masks(torch.ones(maps.shape[1], *maps.shape[-2:], dtype=torch.bool, device=maps.device))
        B = maps.shape[0]
        w = self.corr_conv.conv.expand_parameters()[0].abs()
        x = self.geom.tiles(maps)
        p, x_pow, w_pow = [], x, w
        for k in range(self.order):
            p.append(self.geom.anchors(F.conv2d(x_pow, w_pow), B))       # [V, B, F]
            if k < self.order - 1:
                x_pow, w_pow = x_pow * x, w_pow * w
        a_w = self.geom.a_w.to(maps.dtype)[:, None, None]
        return torch.cat([(c * a_w).sum(0) for c in correlators_from_power_sums(p)], dim=1)

    def forward(self, x, chop: bool = False):
        maps, twopcf = self.split_input(x)
        highorder = self.correlator_means(maps)[:, self.highorder_start:]
        if self._bn_ready and not chop:
            highorder = self.bn(highorder)
        self._bn_ready = True
        return torch.cat((highorder, twopcf.to(highorder.dtype)), dim=1)


def classic_backbone(hparams, n_2pcf=17, basis="escnn"):
    """The unmodified C3NN_hybrid_highorder; basis='annulus' swaps its R2Conv for RingBasisConv.

    Reference implementation for the checks of the fast backbone and the tensor method.
    """
    from C3NN_MDN_compressor import C3NN_hybrid_highorder
    backbone = C3NN_hybrid_highorder(hparams, n_2pcf=n_2pcf)
    if basis == "annulus":
        backbone.corr_conv.conv = RingBasisConv(hparams.in_channels, hparams.num_filts, hparams.filter_size)
    elif basis != "escnn":
        raise ValueError(f"unknown basis {basis!r}")
    return backbone


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class MapsDataset(Dataset):
    """mmap-backed samples ((maps [n_maps, C, H, W], 2pcf [n]), params).

    Same samples as train_c3nn_ddp_2nodes.HybridMmapDataset, but the 2PCF coefficients
    travel as a vector instead of a zero-padded 512 x 512 fifth channel per patch.
    """

    def __init__(self, maps_mmap, params, compressed_2pt):
        self.maps_mmap = maps_mmap
        self.params = torch.as_tensor(np.asarray(params), dtype=torch.float32)
        self.compressed_2pt = torch.as_tensor(np.asarray(compressed_2pt), dtype=torch.float32)

    def __len__(self):
        return self.maps_mmap.shape[0]

    def __getitem__(self, idx):
        maps = torch.from_numpy(np.array(self.maps_mmap[idx], dtype=np.float32))
        return (maps, self.compressed_2pt[idx]), self.params[idx]
