"""Use the classic C3NN modules on machines without escnn.

`C3NN_extensions_modified` imports escnn at module level and builds its filters with
`escnn.nn.R2Conv`, so `C3NN_MDN_compressor` (which also holds compute_valid_masks,
C3NN_MDN_Compressor and mdn_nll_loss) cannot be imported without escnn.

  ensure_importable()   call before importing C3NN_MDN_compressor: stubs escnn if it is
                        missing (the stub is never used to compute anything)
  classic_backbone()    the unmodified C3NN_hybrid_highorder; without escnn its R2Conv is
                        replaced by C3NN_fast.RingBasisConv, which expands the same sampled
                        basis (src/escnn_ring_basis_k15.npy)

With escnn installed nothing is stubbed and the real R2Conv is kept.
"""
import sys


def have_escnn() -> bool:
    try:
        import escnn  # noqa: F401
    except ImportError:
        return False
    return not getattr(sys.modules["escnn"], "_is_stub", False)


def ensure_importable() -> bool:
    """Make `import C3NN_MDN_compressor` work; returns True if the real escnn is used."""
    if have_escnn():
        return True
    if "escnn" not in sys.modules:
        from unittest.mock import MagicMock
        stub = MagicMock()
        stub._is_stub = True
        sys.modules.update({"escnn": stub, "escnn.gspaces": stub.gspaces, "escnn.nn": stub.nn})
    return False


def classic_backbone(hparams, n_2pcf, basis="escnn"):
    """Unmodified C3NN_hybrid_highorder; filters from escnn if present, else RingBasisConv."""
    real = ensure_importable()
    from C3NN_MDN_compressor import C3NN_hybrid_highorder
    from C3NN_fast import RingBasisConv
    backbone = C3NN_hybrid_highorder(hparams, n_2pcf=n_2pcf)
    if not real or basis != "escnn":
        backbone.corr_conv.conv = RingBasisConv(hparams.in_channels, hparams.num_filts, hparams.filter_size, basis)
    return backbone
