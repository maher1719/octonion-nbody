from decimal import Decimal, localcontext

import numpy as np

from .algebra import OctonionAlgebra


GRAM_CANCELLATION_RTOL = 1.0e-8
DECIMAL_FALLBACK_PRECISION = 80


class NonAssociativeGravityLaw:
    r"""Pairwise potential induced by the norm of an octonionic associator.

    For a pair with separation ``rel = x_i - x_j`` the model defines

        s(rel) = (tension / r^2) * M @ rel,          tension = G m_i m_j * norm_scale
        U(rel) = (|o + s| + |o - s|) / 2             (symmetrised, even in rel)

    where ``M`` is the 8x3 spatial map and ``o`` the constant *offset* ``[E3, u, q]``.
    The potential energy is ``-U``; the force on body i is ``+grad U`` and on body j
    ``-grad U`` (exactly equal and opposite, so momentum is conserved).

    Physics notes
    -------------
    * ``o == 0`` (e.g. any quaternionic ``u, q``): ``U = G m_i m_j / r``, exactly
      Newtonian gravity.
    * ``o != 0`` changes the long-range behaviour. For ``|s| << |o|`` the
      position-dependent part of ``U`` falls like ``1 / r^2``, so the force falls
      like ``1 / r^3`` instead of ``1 / r^2``.
    * **Default offset (``offset_length_scale=None``)**: ``o`` is an absolute energy
      in the chosen unit system (AU, yr, M_sun by default) while ``s`` scales with
      ``G m_i m_j``. The crossover radius therefore depends on the masses (light
      pairs leave the Newtonian regime first) and the results depend on the units.
    * **``offset_length_scale=ell``**: the offset becomes ``(tension / ell) * o``, so
      ``U = tension * |o/ell + M rel/r^2|`` and the force is proportional to
      ``m_i m_j`` for every pair, independent of the unit system. The crossover
      radius is then a property of the vacuum only.
    * ``calibrate_isotropy`` only rescales ``M`` so that the *mean* singular value is 1.
      It does **not** make an anisotropic map isotropic; see ``anisotropy_ratio``.
    * The softening is a repulsive core: inside ``softening_length`` the force has
      constant magnitude and points away from the partner.

    Implementation: ``|o +- s|^2`` and ``M^T (o +- s)`` depend only on 3-vectors via
    ``K = M^T M`` and ``c = M^T o``, so the hot loop never builds 8-component arrays.
    """

    SPATIAL_INDICES = (6, 5, 7)

    def __init__(
        self,
        gravitational_constant: float,
        softening_length: float,
        u_state: tuple[float, ...],
        q_state: tuple[float, ...],
        calibrate_isotropy: bool = True,
        algebra: OctonionAlgebra | None = None,
        offset_length_scale: float | None = None,
    ) -> None:
        if not np.isfinite(softening_length) or softening_length <= 0.0:
            raise ValueError("softening_length must be a finite, strictly positive number.")
        if offset_length_scale is not None and (
            not np.isfinite(offset_length_scale) or offset_length_scale <= 0.0
        ):
            raise ValueError("offset_length_scale must be None or a finite, strictly positive number.")
        self.gravitational_constant = gravitational_constant
        self.softening_sq = softening_length**2
        self.offset_length_scale = (
            None if offset_length_scale is None else float(offset_length_scale)
        )
        self.algebra = algebra or OctonionAlgebra()

        u = self._unit_octonion(u_state, "u_state")
        q = self._unit_octonion(q_state, "q_state")

        operator = self.algebra.associator_matrix(u, q)
        base_unit = np.zeros(8, dtype=float)
        base_unit[3] = 1.0

        self._offset = operator @ base_unit
        self._spatial_map = operator[:, list(self.SPATIAL_INDICES)]

        singular_values = np.linalg.svd(self._spatial_map, compute_uv=False)
        if float(np.max(singular_values)) < 1e-12:
            raise ValueError(
                "Degenerate vacuum: the associator [E, u, q] vanishes on the spatial directions "
                "(u and q generate an associative subalgebra, e.g. commuting quaternions), so there "
                "would be no gravity. Choose u and q with non-commuting components."
            )

        if calibrate_isotropy:
            self.norm_scale = 1.0 / float(np.mean(singular_values))
        else:
            self.norm_scale = 1.0

        # 3-vector reduction (exact): |o +- s|^2 and M^T(o +- s) only need K, c, |o|^2.
        self._gram = self._spatial_map.T @ self._spatial_map
        self._offset_proj = self._spatial_map.T @ self._offset
        self._offset_sq = float(self._offset @ self._offset)

    @property
    def singular_values(self) -> np.ndarray:
        """Singular values of the (uncalibrated) 8x3 spatial map, descending."""
        return np.linalg.svd(self._spatial_map, compute_uv=False)

    @property
    def anisotropy_ratio(self) -> float:
        """sigma_max / sigma_min of the spatial map (1.0 means isotropic)."""
        sv = self.singular_values
        return float("inf") if sv[-1] == 0.0 else float(sv[0] / sv[-1])

    def is_isotropic(self, rtol: float = 1e-9) -> bool:
        sv = self.singular_values
        return bool(sv[0] - sv[-1] <= rtol * sv[0])

    @staticmethod
    def _unit_octonion(state: tuple[float, ...], label: str) -> np.ndarray:
        arr = np.asarray(state, dtype=float)
        if arr.shape != (8,):
            raise ValueError(f"{label} must have exactly 8 components.")
        norm = float(np.linalg.norm(arr))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError(f"{label} must be finite with nonzero norm (got a zero or non-finite vector).")
        return arr / norm

    def _offset_gain(self, tension):
        """Multiplier applied to the offset ``o`` for a pair (scalar or array)."""
        if self.offset_length_scale is None:
            return 1.0
        return tension / self.offset_length_scale

    def _pair_leakage_and_gradient_decimal(
        self, rel: np.ndarray, mass_i: float, mass_j: float
    ) -> tuple[float, np.ndarray]:
        """Evaluate one pair in Decimal when float64 cancellation is severe.

        Decimal.from_float preserves the exact binary64 inputs defining the model;
        the subsequent pair evaluation is performed at 80 decimal digits.
        """
        with localcontext() as context:
            context.prec = DECIMAL_FALLBACK_PRECISION
            D = Decimal.from_float

            rel_d = [D(float(value)) for value in rel]
            map_d = [
                [D(float(self._spatial_map[k, j])) for j in range(3)]
                for k in range(8)
            ]
            offset_d = [D(float(value)) for value in self._offset]

            r_sq_raw = sum(value * value for value in rel_d)
            softened = r_sq_raw < D(float(self.softening_sq))
            r_sq = D(float(self.softening_sq)) if softened else r_sq_raw

            tension = (
                D(float(self.gravitational_constant))
                * D(float(mass_i))
                * D(float(mass_j))
                * D(float(self.norm_scale))
            )
            scale = tension / r_sq
            if self.offset_length_scale is None:
                gain = D(1)
            else:
                gain = tension / D(float(self.offset_length_scale))

            shift = [
                scale * sum(map_d[k][j] * rel_d[j] for j in range(3))
                for k in range(8)
            ]
            offset = [gain * value for value in offset_d]

            leakage = D(0)
            gradient = [D(0), D(0), D(0)]
            zero_norm = Decimal("1e-30")

            for sign in (1, -1):
                vec = [offset[k] + sign * shift[k] for k in range(8)]
                norm_sq = sum(value * value for value in vec)
                norm = norm_sq.sqrt()
                leakage += norm / D(2)

                if norm < zero_norm:
                    continue

                mapped = [
                    sum(map_d[k][j] * vec[k] for k in range(8))
                    for j in range(3)
                ]
                if softened:
                    part = [scale * value / norm for value in mapped]
                else:
                    radial_proj = sum(
                        rel_d[j] * mapped[j] for j in range(3)
                    )
                    radial_factor = D(2) * radial_proj / r_sq
                    part = [
                        (scale / norm)
                        * (mapped[j] - radial_factor * rel_d[j])
                        for j in range(3)
                    ]

                for j in range(3):
                    gradient[j] += D(sign) * part[j] / D(2)

            return (
                float(leakage),
                np.asarray([float(value) for value in gradient], dtype=float),
            )

    def pair_leakage_and_gradient(
        self, rel: np.ndarray, mass_i: float, mass_j: float
    ) -> tuple[float, np.ndarray]:
        """Symmetrised pair potential U and its gradient with respect to ``rel``.

        Reference implementation with explicit 8-component vectors (the vectorised
        ``all_pairs_accelerations_and_potential`` is validated against it). The force
        on body i is ``+grad`` and on body j is ``-grad``.
        """
        r_sq_raw = float(np.dot(rel, rel))
        softened = r_sq_raw < self.softening_sq
        r_sq = self.softening_sq if softened else r_sq_raw

        tension = self.gravitational_constant * mass_i * mass_j * self.norm_scale
        scale = tension / r_sq
        shift = scale * (self._spatial_map @ rel)
        offset = self._offset * self._offset_gain(tension)

        # Detect cancellation in the original 8D residual before trusting its
        # float64 norm or mapped gradient.  Re-evaluate the complete pair in Decimal.
        offset_shift_scale = float(np.dot(offset, offset) + np.dot(shift, shift))
        if offset_shift_scale > 0.0:
            for sign in (1.0, -1.0):
                vec = offset + sign * shift
                residual_sq = float(np.dot(vec, vec))
                if residual_sq <= GRAM_CANCELLATION_RTOL * offset_shift_scale:
                    return self._pair_leakage_and_gradient_decimal(
                        rel, mass_i, mass_j
                    )

        leakage = 0.0
        grad = np.zeros(3, dtype=float)
        for sign in (1.0, -1.0):
            vec = offset + sign * shift
            norm = float(np.linalg.norm(vec))
            leakage += 0.5 * norm
            if norm < 1e-30:
                continue
            mapped = self._spatial_map.T @ vec
            if softened:
                part = (scale / norm) * mapped
            else:
                radial_proj = float(np.dot(rel, mapped))
                part = (scale / norm) * (mapped - (2.0 / r_sq) * radial_proj * rel)
            grad += 0.5 * sign * part
        return leakage, grad

    def all_pairs_accelerations_and_potential(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        chunk_size: int = 64,
    ) -> tuple[np.ndarray, float]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")

        n = positions.shape[0]
        accelerations = np.zeros_like(positions)
        potential = 0.0
        col_indices = np.arange(n)
        gram, cvec, o_sq = self._gram, self._offset_proj, self._offset_sq

        for row_start in range(0, n, chunk_size):
            row_end = min(row_start + chunk_size, n)
            row_indices = np.arange(row_start, row_end)[:, None]

            rel = positions[row_start:row_end, None, :] - positions[None, :, :]
            r_sq_raw = np.einsum("ijk,ijk->ij", rel, rel)
            softened = r_sq_raw < self.softening_sq
            r_sq = np.where(softened, self.softening_sq, r_sq_raw)

            diag_mask = col_indices[None, :] == row_indices
            r_sq = np.where(diag_mask, 1.0, r_sq)

            tension = (
                self.gravitational_constant
                * masses[row_start:row_end, None]
                * masses[None, :]
                * self.norm_scale
            )
            tension = np.where(diag_mask, 0.0, tension)
            scale = tension / r_sq
            gain = self._offset_gain(tension)

            gram_rel = rel @ gram  # (K is symmetric)
            offset_term = gain * gain * o_sq
            cross = 2.0 * gain * scale * (rel @ cvec)
            spatial_term = scale * scale * np.einsum(
                "ijk,ijk->ij", rel, gram_rel
            )
            base = offset_term + spatial_term
            cancellation_scale = (
                np.abs(offset_term) + np.abs(cross) + np.abs(spatial_term)
            )
            gram_l2_plus = base + cross
            gram_l2_minus = base - cross
            fallback_pair_mask = (~diag_mask) & (cancellation_scale > 0.0) & (
                (gram_l2_plus <= GRAM_CANCELLATION_RTOL * cancellation_scale)
                | (gram_l2_minus <= GRAM_CANCELLATION_RTOL * cancellation_scale)
            )

            pair_forces = np.zeros_like(rel)
            pair_potential = np.zeros_like(r_sq)
            for sign in (1.0, -1.0):
                leakage = np.sqrt(np.maximum(base + sign * cross, 0.0))
                pair_potential += 0.5 * np.where(
                    fallback_pair_mask, 0.0, leakage
                )

                zero_mask = (
                    diag_mask | fallback_pair_mask | (leakage < 1e-30)
                )
                safe_leakage = np.where(zero_mask, 1.0, leakage)
                coeff = np.where(zero_mask, 0.0, scale / safe_leakage)

                # M^T (o +- s) = gain * c +- scale * K rel
                mapped = (gain * cvec if np.ndim(gain) == 0 else gain[:, :, None] * cvec) \
                    + sign * scale[:, :, None] * gram_rel
                radial_proj = np.einsum("ijk,ijk->ij", rel, mapped)
                radial_term = np.where(softened, 0.0, (2.0 / r_sq) * radial_proj)
                pair_forces += (0.5 * sign) * coeff[:, :, None] * (
                    mapped - radial_term[:, :, None] * rel
                )

            # Replace both signed contributions together.  This avoids first
            # forming large float64 forces and then subtracting them.
            for local_i, j in zip(*np.nonzero(fallback_pair_mask)):
                global_i = row_start + int(local_i)
                leakage_hp, gradient_hp = self._pair_leakage_and_gradient_decimal(
                    rel[local_i, j], masses[global_i], masses[j]
                )
                pair_potential[local_i, j] = leakage_hp
                pair_forces[local_i, j] = gradient_hp

            upper_mask = col_indices[None, :] > row_indices
            potential -= float(np.sum(pair_potential[upper_mask]))
            accelerations[row_start:row_end] = (
                np.sum(pair_forces, axis=1) / masses[row_start:row_end, None]
            )

        return accelerations, potential
