from functools import lru_cache
import math
from typing import Literal

import numpy as np


class HolographicMultiplier:
    def __init__(
        self,
        cache_size: int = 10000,
        mode: Literal["recursive", "iterative"] = "recursive",
    ):
        self.cache_size = cache_size
        self.mode = mode
        self._clear_cache()

    def _clear_cache(self) -> None:
        self.get_cell_holographic_cached.cache_clear()

    @lru_cache(maxsize=None)
    def get_cell_holographic_cached(self, n: int, i: int, j: int) -> tuple[int, int]:
        if n == 0:
            return (1, 0)
        half = 1 << (n - 1)
        quadrant = ""
        i_loc, j_loc = i, j
        if i < half and j < half:
            return self.get_cell_holographic_cached(n - 1, i, j)
        elif i < half and j >= half:
            quadrant = "b"
            j_loc = j % half
        elif i >= half and j < half:
            quadrant = "c"
            i_loc = i % half
        else:
            quadrant = "d"
            i_loc = i % half
            j_loc = j % half

        ancestor_sign, ancestor_val = self.get_cell_holographic_cached(
            n - 1, i_loc, j_loc
        )
        final_val = (ancestor_val + half) if quadrant in ("b", "c") else ancestor_val

        if self._is_structural(n, i, j, quadrant):
            final_sign = self._assign_sign_structural(n, i, j, quadrant)
        else:
            final_sign = -ancestor_sign
        return (final_sign, final_val)

    def _is_structural(self, n: int, i: int, j: int, quadrant: str) -> bool:
        half = 1 << (n - 1)
        i_loc, j_loc = i % half, j % half
        if i == 0 or j == 0 or i == j:
            return True
        if quadrant == "b":
            return j_loc == 0 or i_loc == j_loc
        elif quadrant == "c":
            return i_loc == 0 or i_loc == j_loc
        elif quadrant == "d":
            return i_loc == 0 or j_loc == 0 or i_loc == j_loc
        return False

    def _assign_sign_structural(self, n: int, i: int, j: int, quadrant: str) -> int:
        half = 1 << (n - 1)
        i_loc, j_loc = i % half, j % half
        if i == 0 or j == 0:
            return +1
        if i == j:
            return -1
        if quadrant == "b":
            if j_loc == 0:
                return +1
            if i_loc == j_loc:
                return -1
        elif quadrant == "c":
            if i_loc == 0:
                return +1 if j_loc == 0 else -1
            if i_loc == j_loc:
                return +1
        elif quadrant == "d":
            if i_loc == 0:
                return +1
            if j_loc == 0:
                return -1
            if i_loc == j_loc:
                return -1
        raise ValueError("Invalid structural position.")

    def _calculate_dimension_level(self, max_index: int) -> int:
        if max_index == 0:
            return 0
        return math.floor(math.log2(max_index)) + 1

    def multiply(self, i: int, j: int) -> tuple[int, int]:
        outside_sign = -1 if (i < 0) ^ (j < 0) else 1
        i_abs, j_abs = abs(i), abs(j)
        if i_abs == 0 and j_abs == 0:
            return (outside_sign, 0)
        n = self._calculate_dimension_level(max(i_abs, j_abs))
        final_sign, final_val = self.get_cell_holographic_cached(n, i_abs, j_abs)
        return (outside_sign * final_sign, final_val)


class OctonionAlgebra:
    """Thin octonion product and associator operator backed by HolographicMultiplier."""

    def __init__(self, multiplier: HolographicMultiplier | None = None) -> None:
        self.multiplier = multiplier or HolographicMultiplier(mode="recursive")

    def multiply(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        result = np.zeros(8, dtype=float)
        for i in range(8):
            if abs(x[i]) < 1e-15:
                continue
            for j in range(8):
                if abs(y[j]) < 1e-15:
                    continue
                sign, idx = self.multiplier.multiply(i, j)
                if idx < 8:
                    result[idx] += sign * x[i] * y[j]
        return result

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
