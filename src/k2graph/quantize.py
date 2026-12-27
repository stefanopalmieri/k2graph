"""Post-hoc weight quantization.

:func:`quantize_rtn` rounds a weight matrix to signed integer codes of a few
bits. :func:`k2graph.decode.decode` applies it to a genome's composed pattern
when asked (``weight_bits``), so a genome evolved in floats can be scored
again at reduced weight precision; nothing is retrained and the genome is
untouched.
"""

from __future__ import annotations

import numpy as np

__all__ = ["quantize_rtn"]


def quantize_rtn(
    weights: np.ndarray, bits: int, *, scale_per: str = "tensor"
) -> tuple[np.ndarray, np.ndarray]:
    """Round-to-nearest symmetric quantization of a weight matrix.

    Each weight becomes a signed ``bits``-bit integer ``q`` in
    ``[-(2**(bits-1) - 1), 2**(bits-1) - 1]`` with ``w ~= q * scale``, the
    scale set so the largest magnitude lands on the top code. No calibration
    data is used.

    Args:
        weights: ``weights[i, j]`` is the weight from neuron i to neuron j.
        bits: Width of the integer code, 2..16 (2 is ternary).
        scale_per: ``"tensor"`` for one scale for the whole matrix;
            ``"neuron"`` for one per receiving neuron (per column), which
            costs one float per neuron and keeps a neuron with small incoming
            weights from rounding to zero.

    Returns:
        ``(codes, scale)``: integer codes shaped like ``weights``, and the
        scale as an array broadcastable against them.
    """
    if not 2 <= bits <= 16:
        raise ValueError(f"weight bits must be 2..16, got {bits}")
    top = (1 << (bits - 1)) - 1
    if scale_per == "tensor":
        peak = np.abs(weights).max(initial=0.0, keepdims=True).reshape(1, 1)
    elif scale_per == "neuron":
        peak = np.abs(weights).max(axis=0, initial=0.0, keepdims=True)
    else:
        raise ValueError(f"scale_per must be 'tensor' or 'neuron', got {scale_per!r}")
    scale = np.where(peak > 0.0, peak, 1.0) / top
    codes = np.clip(np.rint(weights / scale), -top, top).astype(np.int32)
    return codes, scale
