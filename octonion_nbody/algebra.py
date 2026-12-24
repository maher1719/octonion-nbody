"""Cayley-Dickson basis multiplication and the octonion algebra built on it."""

from __future__ import annotations

import warnings

import numpy as np

_bit_length = int.bit_length
_bit_count = int.bit_count  # Python >= 3.10


def cd_multiply_indices(i: int, j: int) -> tuple[int, int]:
    """Closed-form product of standard Cayley-Dickson basis elements ``e_i * e_j``.

    Returns ``(sign, i ^ j)`` for non-negative indices, with
    ``(a1, a2)(b1, b2) = (a1 b1 - b2* a2, b2 a1 + a2 b1*)``.

    The result index is the XOR of the indices. The sign is decided by the lowest
    set bits of ``i`` and ``j`` and one popcount parity, so the cost is a fixed
    number of word operations: no recursion and no caches (independent of the
    algebra's dimension for indices that fit a machine word).

    The closed form is due to Maher Ben Abdessalem (FastStandard multiplier). It
    was verified against an independent recursive implementation for every basis
    pair up to dimension 512 and on random pairs up to dimension 2**40.
    """
    i = int(i)
    j = int(j)
    if i < 0 or j < 0:
        raise ValueError("indices must be >= 0")

    idx = i ^ j
    if not (i and j):  # e_0 is the identity
        return (1, idx)
    if i == j:  # e_i^2 = -e_0 for i > 0
        return (-1, 0)

    ti = _bit_length(i & -i) - 1  # 2-adic valuations: index of the lowest set bit
    tj = _bit_length(j & -j) - 1

    if ti < tj:  # j-axis break
        k = tj + 1
        s = 1 - 2 * ((i >> tj) & 1)
    elif ti > tj:  # i-axis break
        k = ti + 1
        s = 2 * ((j >> ti) & 1) - 1
    else:  # diagonal break: the only case that needs t = nu2(i ^ j)
        t = _bit_length(idx & -idx) - 1
        k = t + 1
        s = 2 * ((i >> t) & 1) - 1

    if _bit_count((i | j) >> k) & 1:
        s = -s
    return (s, idx)


class HolographicMultiplier:
    """Signed basis-element multiplier (``(sign, index)`` convention).

    Backed by :func:`cd_multiply_indices`. Negative indices denote negated basis
    elements. ``cache_size`` and ``mode`` are accepted for backward compatibility
    but no longer have any effect (the closed form needs no cache).
    """

    def __init__(self, cache_size: int = 10000, mode: str = "recursive") -> None:
        if cache_size != 10000 or mode != "recursive":
            warnings.warn(
                "HolographicMultiplier(cache_size=..., mode=...) no longer has any effect: "
                "multiplication uses a closed form without caches.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.cache_size = cache_size
        self.mode = mode

    def multiply(self, i: int, j: int) -> tuple[int, int]:
        outside_sign = -1 if (i < 0) ^ (j < 0) else 1
        sign, idx = cd_multiply_indices(abs(i), abs(j))
        return (outside_sign * sign, idx)

    def get_cell_holographic_cached(self, n: int, i: int, j: int) -> tuple[int, int]:
        """Deprecated alias: cell ``(i, j)`` of the ``2**n x 2**n`` multiplication table."""
        if i >= (1 << n) or j >= (1 << n):
            raise ValueError("indices must be < 2**n")
        return cd_multiply_indices(i, j)


class OctonionAlgebra:
    """Octonion product and associator operator from a precomputed structure tensor."""

    def __init__(self, multiplier: HolographicMultiplier | None = None) -> None:
        self.multiplier = multiplier or HolographicMultiplier()
        structure = np.zeros((8, 8, 8), dtype=float)
        for i in range(8):
            for j in range(8):
                sign, idx = self.multiplier.multiply(i, j)
                if idx < 8:
                    structure[i, j, idx] = sign
        self._structure = structure

    def multiply(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.einsum(
            "i,j,ijk->k",
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            self._structure,
        )

    def associator(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return self.multiply(self.multiply(x, y), z) - self.multiply(
            x, self.multiply(y, z)
        )

    def associator_matrix(self, u: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Return 8x8 matrix A such that A @ E == associator(E, u, q)."""
        matrix = np.zeros((8, 8), dtype=float)
        for k in range(8):
            basis = np.zeros(8, dtype=float)
            basis[k] = 1.0
            matrix[:, k] = self.associator(basis, u, q)
        return matrix
