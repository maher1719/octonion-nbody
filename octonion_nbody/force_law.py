import numpy as np

from .algebra import OctonionAlgebra


class NonAssociativeGravityLaw:
    """Exact pairwise potential and gradient induced by octonionic associator norm."""

    SPATIAL_INDICES = (6, 5, 7)

    def __init__(
        self,
        gravitational_constant: float,
        softening_length: float,
        u_state: tuple[float, ...],
        q_state: tuple[float, ...],
        calibrate_isotropy: bool = True,
        algebra: OctonionAlgebra | None = None,
    ) -> None:
        self.gravitational_constant = gravitational_constant
        self.softening_sq = softening_length**2
        self.algebra = algebra or OctonionAlgebra()

        u = np.array(u_state, dtype=float)
        u /= np.linalg.norm(u)
        q = np.array(q_state, dtype=float)
        q /= np.linalg.norm(q)

        operator = self.algebra.associator_matrix(u, q)
        base_unit = np.zeros(8, dtype=float)
        base_unit[3] = 1.0

        self._offset = operator @ base_unit
        self._spatial_map = operator[:, list(self.SPATIAL_INDICES)]

        if calibrate_isotropy:
            singular_values = np.linalg.svd(self._spatial_map, compute_uv=False)
            self.norm_scale = 1.0 / float(np.mean(singular_values))
        else:
            self.norm_scale = 1.0

    def pair_leakage_and_gradient(
        self, rel: np.ndarray, mass_i: float, mass_j: float
    ) -> tuple[float, np.ndarray]:
        r_sq_raw = float(np.dot(rel, rel))
        softened = r_sq_raw < self.softening_sq
        r_sq = self.softening_sq if softened else r_sq_raw

        tension = self.gravitational_constant * mass_i * mass_j * self.norm_scale
        vec = self._offset + (tension / r_sq) * (self._spatial_map @ rel)
        leakage = float(np.linalg.norm(vec))
        if leakage < 1e-30:
            return 0.0, np.zeros(3, dtype=float)

        mapped = self._spatial_map.T @ vec
        if softened:
            grad = (tension / (r_sq * leakage)) * mapped
        else:
            radial_proj = float(np.dot(rel, mapped))
            grad = (tension / (r_sq * leakage)) * (
                mapped - (2.0 / r_sq) * radial_proj * rel
            )
        return leakage, grad
    def all_pairs_accelerations_and_potential_old(
        self, positions: np.ndarray, masses: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Compute exact accelerations (N, 3) and total potential energy in one pass."""
        n = positions.shape[0]
        # rel[i, j] = positions[i] - positions[j]
        rel = positions[:, None, :] - positions[None, :, :]
        r_sq_raw = np.einsum("ijk,ijk->ij", rel, rel)

        diag_mask = np.eye(n, dtype=bool)
        softened = (r_sq_raw < self.softening_sq) & (~diag_mask)
        r_sq = np.where(diag_mask | softened, self.softening_sq, r_sq_raw)

        tension = self.gravitational_constant * (masses[:, None] * masses[None, :]) * self.norm_scale
        np.fill_diagonal(tension, 0.0)

        # Map rel (N, N, 3) through _spatial_map (8, 3) -> vec (N, N, 8)
        scale = tension / r_sq
        vec = self._offset[None, None, :] + scale[:, :, None] * np.einsum(
            "ab,ijb->ija", self._spatial_map, rel
        )
        leakage = np.linalg.norm(vec, axis=-1)

        # Upper triangle gives unique unordered pairs (i < j) for total potential
        upper = np.triu_indices(n, k=1)
        potential = -float(np.sum(leakage[upper]))

        safe_leakage = np.where(diag_mask | (leakage < 1e-30), 1.0, leakage)
        coeff = np.where(diag_mask | (leakage < 1e-30), 0.0, scale / safe_leakage)

        mapped = np.einsum("ab,ija->ijb", self._spatial_map, vec)
        radial_proj = np.einsum("ijb,ijb->ij", rel, mapped)
        radial_term = np.where(softened, 0.0, (2.0 / r_sq) * radial_proj)

        pair_forces = coeff[:, :, None] * (mapped - radial_term[:, :, None] * rel)
        accelerations = np.sum(pair_forces, axis=1) / masses[:, None]
        return accelerations, potential
    def all_pairs_accelerations_and_potential(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        chunk_size: int = 64,
    ) -> tuple[np.ndarray, float]:
        """Compute exact accelerations (N, 3) and total potential using row-tiled chunks."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")

        n = positions.shape[0]
        accelerations = np.zeros((n, 3), dtype=float)
        potential = 0.0
        col_indices = np.arange(n)

        for row_start in range(0, n, chunk_size):
            row_end = min(row_start + chunk_size, n)
            row_indices = np.arange(row_start, row_end)[:, None]

            rel = positions[row_start:row_end, None, :] - positions[None, :, :]
            r_sq_raw = np.einsum("ijk,ijk->ij", rel, rel)

            diag_mask = row_indices == col_indices[None, :]
            softened = (r_sq_raw < self.softening_sq) & (~diag_mask)
            r_sq = np.where(diag_mask | softened, self.softening_sq, r_sq_raw)

            tension = (
                self.gravitational_constant
                * (masses[row_start:row_end, None] * masses[None, :])
                * self.norm_scale
            )
            tension = np.where(diag_mask, 0.0, tension)

            scale = tension / r_sq
            vec = self._offset[None, None, :] + scale[:, :, None] * np.einsum(
                "ab,ijb->ija", self._spatial_map, rel
            )
            leakage = np.linalg.norm(vec, axis=-1)

            upper_mask = col_indices[None, :] > row_indices
            potential -= float(np.sum(leakage[upper_mask]))

            zero_mask = diag_mask | (leakage < 1e-30)
            safe_leakage = np.where(zero_mask, 1.0, leakage)
            coeff = np.where(zero_mask, 0.0, scale / safe_leakage)

            mapped = np.einsum("ab,ija->ijb", self._spatial_map, vec)
            radial_proj = np.einsum("ijb,ijb->ij", rel, mapped)
            radial_term = np.where(softened, 0.0, (2.0 / r_sq) * radial_proj)

            pair_forces = coeff[:, :, None] * (mapped - radial_term[:, :, None] * rel)
            accelerations[row_start:row_end] = (
                np.sum(pair_forces, axis=1) / masses[row_start:row_end, None]
            )

        return accelerations, potential

