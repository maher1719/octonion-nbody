from decimal import Decimal, localcontext

import numpy as np
import pytest

from octonion_nbody import (
    G_ASTRONOMICAL,
    CudaNonAssociativeGravityLaw,
    NonAssociativeGravityLaw,
    SimulationConfig,
    cuda_available,
)


G = G_ASTRONOMICAL
CFG = SimulationConfig()
SOFT = CFG.softening_length
U_BIG = (1, 10, 0, 10, 0, 0, 0, 15)
Q_BIG = (0, 1, 0.5, 0, 0, 0, 0, 0)


def _near_cancelling_positions(law, epsilon=1e-6):
    direction = np.linalg.lstsq(law._spatial_map, law._offset, rcond=None)[0]
    direction /= np.linalg.norm(direction)
    mapped_direction = law._spatial_map @ direction
    if float(mapped_direction @ law._offset) < 0.0:
        direction = -direction
        mapped_direction = -mapped_direction

    tension = law.gravitational_constant * law.norm_scale
    gain = float(law._offset_gain(tension))
    radius = (
        tension * float(np.linalg.norm(mapped_direction))
        / (gain * float(np.linalg.norm(law._offset)))
    )
    return np.array(
        [[0.0, 0.0, 0.0], (1.0 + epsilon) * radius * direction],
        dtype=float,
    )


def _decimal_pair_reference(law, rel, mass_i, mass_j):
    """Independent 80-digit pair reference built from the exact float inputs."""
    with localcontext() as context:
        context.prec = 80
        D = Decimal.from_float
        r = [D(float(x)) for x in rel]
        matrix = [
            [D(float(law._spatial_map[k, j])) for j in range(3)]
            for k in range(8)
        ]
        offset0 = [D(float(x)) for x in law._offset]
        r_sq_raw = sum(x * x for x in r)
        softened = r_sq_raw < D(float(law.softening_sq))
        r_sq = D(float(law.softening_sq)) if softened else r_sq_raw
        tension = (
            D(float(law.gravitational_constant))
            * D(float(mass_i))
            * D(float(mass_j))
            * D(float(law.norm_scale))
        )
        scale = tension / r_sq
        gain = (
            D(1)
            if law.offset_length_scale is None
            else tension / D(float(law.offset_length_scale))
        )
        offset = [gain * x for x in offset0]
        shift = [
            scale * sum(matrix[k][j] * r[j] for j in range(3))
            for k in range(8)
        ]
        leakage = D(0)
        gradient = [D(0), D(0), D(0)]

        for sign in (1, -1):
            vec = [offset[k] + sign * shift[k] for k in range(8)]
            norm = sum(x * x for x in vec).sqrt()
            leakage += norm / D(2)
            if norm < Decimal("1e-30"):
                continue
            mapped = [
                sum(matrix[k][j] * vec[k] for k in range(8))
                for j in range(3)
            ]
            if softened:
                part = [scale * x / norm for x in mapped]
            else:
                radial = sum(r[j] * mapped[j] for j in range(3))
                radial_factor = D(2) * radial / r_sq
                part = [
                    (scale / norm) * (mapped[j] - radial_factor * r[j])
                    for j in range(3)
                ]
            for j in range(3):
                gradient[j] += D(sign) * part[j] / D(2)

        return float(leakage), np.asarray([float(x) for x in gradient])


@pytest.mark.parametrize("ell", [None, 0.05])
def test_cpu_near_cancellation_matches_independent_decimal_reference(ell):
    law = NonAssociativeGravityLaw(
        G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=ell
    )
    positions = _near_cancelling_positions(law)
    masses = np.ones(2, dtype=float)
    expected_potential_pair, expected_gradient = _decimal_pair_reference(
        law, positions[0] - positions[1], 1.0, 1.0
    )

    actual_acc, actual_potential = law.all_pairs_accelerations_and_potential(
        positions, masses
    )
    np.testing.assert_allclose(
        actual_acc,
        np.stack((expected_gradient, -expected_gradient)),
        rtol=2e-8,
        atol=1e-12,
    )
    assert actual_potential == pytest.approx(
        -expected_potential_pair, rel=2e-12, abs=1e-12
    )


@pytest.mark.parametrize("ell", [None, 0.05])
def test_scalar_near_cancellation_matches_independent_decimal_reference(ell):
    law = NonAssociativeGravityLaw(
        G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=ell
    )
    positions = _near_cancelling_positions(law)
    expected_potential, expected_gradient = _decimal_pair_reference(
        law, positions[0] - positions[1], 1.0, 1.0
    )
    actual_potential, actual_gradient = law.pair_leakage_and_gradient(
        positions[0] - positions[1], 1.0, 1.0
    )
    np.testing.assert_allclose(
        actual_gradient, expected_gradient, rtol=2e-8, atol=1e-12
    )
    assert actual_potential == pytest.approx(
        expected_potential, rel=2e-12, abs=1e-12
    )


@pytest.mark.skipif(not cuda_available(), reason="no CUDA GPU / CuPy available")
@pytest.mark.parametrize("ell", [None, 0.05])
def test_cuda_near_cancellation_uses_high_precision_cpu_fallback(ell):
    cpu = NonAssociativeGravityLaw(
        G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=ell
    )
    gpu = CudaNonAssociativeGravityLaw(
        G, SOFT, U_BIG, Q_BIG, True,
        fallback_to_cpu=False,
        offset_length_scale=ell,
    )
    positions = _near_cancelling_positions(cpu)
    masses = np.ones(2, dtype=float)
    expected_potential_pair, expected_gradient = _decimal_pair_reference(
        cpu, positions[0] - positions[1], 1.0, 1.0
    )

    actual_acc, actual_potential = gpu.all_pairs_accelerations_and_potential(
        positions, masses
    )
    np.testing.assert_allclose(
        actual_acc,
        np.stack((expected_gradient, -expected_gradient)),
        rtol=2e-8,
        atol=1e-12,
    )
    assert actual_potential == pytest.approx(
        -expected_potential_pair, rel=2e-12, abs=1e-12
    )


def test_well_conditioned_cpu_path_does_not_call_decimal_fallback(monkeypatch):
    law = NonAssociativeGravityLaw(G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=0.05)

    def unexpected_decimal(*args, **kwargs):
        raise AssertionError("Decimal fallback should not be used for this well-conditioned system")

    monkeypatch.setattr(law, "_pair_leakage_and_gradient_decimal", unexpected_decimal)
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.3, -0.2], [-0.4, 1.2, 0.7]])
    law.all_pairs_accelerations_and_potential(positions, np.array([1.0, 0.7, 1.3]))
