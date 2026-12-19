"""
Correctness checks for octonion-nbody.

Put this file in the repo's tests/ folder (or anywhere), then:

    pip install -e ".[dev]"
    pytest tests/test_octonion_nbody_correctness.py -v      # pass/fail tests
    python tests/test_octonion_nbody_correctness.py          # numeric diagnostic report

Tests marked [BUG] are EXPECTED TO FAIL on the current code: they expose the
pair-force asymmetry that appears when the vacuum offset [E3, u, q] is non-zero.
They should pass after the pair potential is symmetrized (see
`symmetrized_accelerations` below for a reference implementation).
"""
import numpy as np
import pytest

from octonion_nbody import (
    CelestialBody,
    NBodySimulator,
    NonAssociativeGravityLaw,
    OctonionAlgebra,
    SimulationConfig,
    CudaNonAssociativeGravityLaw,
    cuda_available,
)

G = SimulationConfig().gravitational_constant
SOFT = SimulationConfig().softening_length

# Default quaternionic vacuum -> offset == 0 (Newtonian limit).
U_DEFAULT, Q_DEFAULT = SimulationConfig().u_state, SimulationConfig().q_state
# Large octonionic offset (the parameters from the two-body figure).
U_BIG = (1, 10, 0, 10, 0, 0, 0, 15)
Q_BIG = (0, 1, 0.5, 0, 0, 0, 0, 0)
# Small octonionic perturbation (README-style EPS_OCT cases).
EPS = 3e-6
U_SMALL = (1, 10, 0, 0, EPS, 0, 0, 0)
Q_SMALL = (0, 1, 0.5, 0, 0, EPS, 0, -EPS)

VACUA = {"big_offset": (U_BIG, Q_BIG), "small_offset": (U_SMALL, Q_SMALL)}


def make_law(u, q, calibrate=True):
    return NonAssociativeGravityLaw(G, SOFT, u, q, calibrate)


def random_system(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)) * 2.0, rng.uniform(0.1, 1.0, n)


def newtonian(pos, m):
    n = len(m)
    a = np.zeros_like(pos)
    U = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            r = np.linalg.norm(d)
            a[i] += G * m[j] * d / r**3
            if i < j:
                U -= G * m[i] * m[j] / r
    return a, U


def symmetrized_accelerations(law, pos, m):
    """Reference fix: U_s(rel) = 0.5*(U(rel)+U(-rel)); equal and opposite forces."""
    n = len(m)
    a = np.zeros_like(pos)
    phi = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            rel = pos[i] - pos[j]
            u1, g1 = law.pair_leakage_and_gradient(rel, m[i], m[j])
            u2, g2 = law.pair_leakage_and_gradient(-rel, m[j], m[i])
            f_i = 0.5 * (g1 - g2)            # force on i; force on j is -f_i
            a[i] += f_i / m[i]
            a[j] -= f_i / m[j]
            phi -= 0.5 * (u1 + u2)
    return a, phi


# ----------------------------------------------------------------------------
# 1. Algebra
# ----------------------------------------------------------------------------
def test_octonion_algebra_properties():
    alg = OctonionAlgebra()
    rng = np.random.default_rng(0)
    eye = np.eye(8)
    for i in range(1, 8):
        assert np.allclose(alg.multiply(eye[i], eye[i]), -eye[0]), f"e{i}^2 != -1"
    for _ in range(200):
        x, y = rng.normal(size=8), rng.normal(size=8)
        assert abs(np.linalg.norm(alg.multiply(x, y)) - np.linalg.norm(x) * np.linalg.norm(y)) < 1e-9
        assert np.allclose(alg.multiply(alg.multiply(x, x), y), alg.multiply(x, alg.multiply(x, y)), atol=1e-9)
        assert np.allclose(alg.multiply(alg.multiply(y, x), x), alg.multiply(y, alg.multiply(x, x)), atol=1e-9)


def test_algebra_is_not_associative():
    alg = OctonionAlgebra()
    eye = np.eye(8)
    # classic non-associative triple e1, e2, e4 (some triple must fail)
    worst = max(
        np.linalg.norm(alg.associator(eye[i], eye[j], eye[k]))
        for i in range(1, 8) for j in range(1, 8) for k in range(1, 8)
    )
    assert worst > 1.0


def test_associator_operator_matches_direct():
    alg = OctonionAlgebra()
    rng = np.random.default_rng(1)
    u, q, e = rng.normal(size=8), rng.normal(size=8), rng.normal(size=8)
    assert np.allclose(alg.associator_matrix(u, q) @ e, alg.associator(e, u, q))


# ----------------------------------------------------------------------------
# 2. Newtonian limit (offset == 0)
# ----------------------------------------------------------------------------
def test_default_vacuum_has_zero_offset():
    assert np.linalg.norm(make_law(U_DEFAULT, Q_DEFAULT)._offset) < 1e-14


def test_default_vacuum_reduces_exactly_to_newtonian_gravity():
    law = make_law(U_DEFAULT, Q_DEFAULT)
    pos, m = random_system()
    a, U = law.all_pairs_accelerations_and_potential(pos, m)
    a_n, U_n = newtonian(pos, m)
    assert np.allclose(a, a_n, rtol=1e-12, atol=1e-12)
    assert U == pytest.approx(U_n, rel=1e-12)


# ----------------------------------------------------------------------------
# 3. Third law / momentum / gradient consistency  ([BUG] when offset != 0)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", VACUA)
def test_BUG_pair_potential_is_symmetric(name):
    u, q = VACUA[name]
    law = make_law(u, q)
    rel = np.array([1.0, 2.0, 0.5])
    u1, _ = law.pair_leakage_and_gradient(rel, 1.0, 1.0)
    u2, _ = law.pair_leakage_and_gradient(-rel, 1.0, 1.0)
    assert abs(u1 - u2) / abs(u1) < 1e-12, f"U(rel)={u1!r} vs U(-rel)={u2!r}"


@pytest.mark.parametrize("name", VACUA)
def test_BUG_total_force_is_zero(name):
    u, q = VACUA[name]
    law = make_law(u, q)
    pos, m = random_system(seed=2)
    a, _ = law.all_pairs_accelerations_and_potential(pos, m)
    F = m[:, None] * a
    rel_err = np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1))
    assert rel_err < 1e-12, f"sum F / max|F| = {rel_err:.3e}"


@pytest.mark.parametrize("name", ["big_offset", "small_offset"])
def test_BUG_force_equals_minus_gradient_of_potential(name):
    u, q = VACUA[name]
    law = make_law(u, q)
    pos, m = random_system(n=3, seed=3)
    a, _ = law.all_pairs_accelerations_and_potential(pos, m)
    F = a * m[:, None]
    num = np.zeros_like(pos)
    h = 1e-6
    for i in range(3):
        for k in range(3):
            p = pos.copy()
            p[i, k] += h
            up = law.all_pairs_accelerations_and_potential(p, m)[1]
            p[i, k] -= 2 * h
            um = law.all_pairs_accelerations_and_potential(p, m)[1]
            num[i, k] = -(up - um) / (2 * h)
    err = np.max(np.abs(F - num)) / np.max(np.abs(num))
    assert err < 1e-7, f"max rel error of F vs -grad(U) = {err:.3e}"


def two_body_bodies():
    return [
        CelestialBody("Center", 1000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        CelestialBody("Orbiter", 1.0, (2.0, 0.0, 0.0), (0.0, 0.5, 0.0)),
    ]


def total_momentum(sim):
    return (sim.masses[:, None] * sim.velocities).sum(0)


def test_BUG_two_body_total_momentum_is_conserved():
    cfg = SimulationConfig(years=0.2, dt=4e-4, u_state=U_BIG, q_state=Q_BIG)
    sim = NBodySimulator(two_body_bodies(), cfg)
    p0 = total_momentum(sim)
    for _ in range(int(cfg.years / cfg.dt)):
        sim.step(cfg.dt)
    dp = np.linalg.norm(total_momentum(sim) - p0)
    assert dp < 1e-8, f"|dP| = {dp:.3e} (|P0| = {np.linalg.norm(p0):.3f})"


# ----------------------------------------------------------------------------
# 4. The proposed fix behaves (reference implementation in this file)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", VACUA)
def test_symmetrized_reference_conserves_momentum(name):
    u, q = VACUA[name]
    law = make_law(u, q)
    pos, m = random_system(seed=4)
    a, _ = symmetrized_accelerations(law, pos, m)
    F = m[:, None] * a
    assert np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1)) < 1e-12


def test_symmetrized_reference_equals_current_code_at_zero_offset():
    law = make_law(U_DEFAULT, Q_DEFAULT)
    pos, m = random_system(seed=5)
    a_ref, phi_ref = symmetrized_accelerations(law, pos, m)
    a_cur, phi_cur = law.all_pairs_accelerations_and_potential(pos, m)
    assert np.allclose(a_ref, a_cur, rtol=1e-10, atol=1e-12)
    assert phi_ref == pytest.approx(phi_cur, rel=1e-12)


def test_symmetrized_reference_force_is_minus_gradient():
    law = make_law(U_BIG, Q_BIG)
    pos, m = random_system(n=3, seed=6)
    a, _ = symmetrized_accelerations(law, pos, m)
    F = a * m[:, None]
    num = np.zeros_like(pos)
    h = 1e-6
    for i in range(3):
        for k in range(3):
            p = pos.copy()
            p[i, k] += h
            up = symmetrized_accelerations(law, p, m)[1]
            p[i, k] -= 2 * h
            um = symmetrized_accelerations(law, p, m)[1]
            num[i, k] = -(up - um) / (2 * h)
    assert np.max(np.abs(F - num)) / np.max(np.abs(num)) < 1e-7


# ----------------------------------------------------------------------------
# 5. Integrator
# ----------------------------------------------------------------------------
def solar_like():
    return [
        CelestialBody("Sun", 1.0, (0, 0, 0), (0, 0, 0)),
        CelestialBody("Earth", 3e-6, (1.0, 0, 0), (0, 2 * np.pi, 0)),
        CelestialBody("Jupiter", 9.5e-4, (5.2, 0, 0), (0, 2 * np.pi / np.sqrt(5.2), 0)),
    ]


def test_verlet_is_time_reversible():
    sim = NBodySimulator(solar_like(), SimulationConfig())
    x0 = sim.positions.copy()
    for _ in range(1500):
        sim.step(1e-3)
    sim.velocities *= -1
    sim._accelerations = sim._compute_accelerations()
    for _ in range(1500):
        sim.step(1e-3)
    assert np.abs(sim.positions - x0).max() < 1e-10


def test_energy_error_scales_as_dt_squared():
    errs = []
    for dt in (1e-3, 5e-4, 2.5e-4):
        cfg = SimulationConfig(years=2.0, dt=dt, record_interval=1)
        e = NBodySimulator(solar_like(), cfg).run().energies
        errs.append((e.max() - e.min()) / abs(e.mean()))
    slopes = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(1.8 < s < 2.2 for s in slopes), f"slopes {slopes}"


# ----------------------------------------------------------------------------
# 6. CPU / CUDA parity (skipped without a GPU) -- run this on your RTX 2050
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not cuda_available(), reason="no CUDA GPU / CuPy")
@pytest.mark.parametrize("name", ["big_offset", "small_offset"])
def test_cuda_matches_cpu_with_octonionic_vacuum(name):
    u, q = VACUA[name]
    cpu = make_law(u, q)
    gpu = CudaNonAssociativeGravityLaw(G, SOFT, u, q, True, fallback_to_cpu=False)
    pos, m = random_system(n=300, seed=7)
    a_c, p_c = cpu.all_pairs_accelerations_and_potential(pos, m)
    a_g, p_g = gpu.all_pairs_accelerations_and_potential(pos, m)
    assert np.allclose(a_c, a_g, rtol=1e-9, atol=1e-12)
    assert p_g == pytest.approx(p_c, rel=1e-10)


# ----------------------------------------------------------------------------
# Diagnostic report: python this_file.py
# ----------------------------------------------------------------------------
def _report():
    print("=" * 72)
    print("octonion-nbody diagnostic report")
    print("=" * 72)
    for label, (u, q) in {"default (offset=0)": (U_DEFAULT, Q_DEFAULT), **VACUA}.items():
        law = make_law(u, q)
        sv = np.linalg.svd(law._spatial_map, compute_uv=False)
        pos, m = random_system(seed=2)
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        F = m[:, None] * a
        rel = np.array([1.0, 2.0, 0.5])
        u1, _ = law.pair_leakage_and_gradient(rel, 1, 1)
        u2, _ = law.pair_leakage_and_gradient(-rel, 1, 1)
        print(f"\n[{label}]")
        print(f"  |offset|                     = {np.linalg.norm(law._offset):.3e}")
        print(f"  singular values (anisotropy) = {np.round(sv, 4)}")
        print(f"  U(rel) vs U(-rel) rel diff   = {abs(u1 - u2) / abs(u1):.3e}")
        print(f"  |sum F| / max|F|             = {np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1)):.3e}")

    print("\nTwo-body run (center 1000, orbiter 1), big offset, 2 years")
    print(f"  {'dt':>8} | {'current: |dP|':>14} {'dE p2p/|E|':>11} | {'symmetrized: |dP|':>18} {'dE p2p/|E|':>11}")
    law = make_law(U_BIG, Q_BIG)
    mC, mO = 1000.0, 1.0
    for dt in (2e-4, 1e-4, 5e-5):
        cfg = SimulationConfig(years=2.0, dt=dt, record_interval=10, u_state=U_BIG, q_state=Q_BIG)
        sim = NBodySimulator(two_body_bodies(), cfg)
        p0 = total_momentum(sim)
        es = []
        for k in range(int(cfg.years / dt)):
            sim.step(dt)
            if k % 10 == 0:
                es.append(sim.total_energy())
        es = np.array(es)
        cur = (np.linalg.norm(total_momentum(sim) - p0), (es.max() - es.min()) / abs(es.mean()))

        x = np.array([[0.0, 0, 0], [2.0, 0, 0]])
        v = np.array([[0.0, 0, 0], [0, 0.5, 0]])
        m = np.array([mC, mO])
        a, phi = symmetrized_accelerations(law, x, m)
        p0 = (m[:, None] * v).sum(0)
        es = []
        for k in range(int(cfg.years / dt)):
            v += 0.5 * dt * a
            x = x + dt * v
            a, phi = symmetrized_accelerations(law, x, m)
            v += 0.5 * dt * a
            if k % 10 == 0:
                es.append(0.5 * (m * (v * v).sum(1)).sum() + phi)
        es = np.array(es)
        sym = (np.linalg.norm((m[:, None] * v).sum(0) - p0), (es.max() - es.min()) / abs(es.mean()))
        print(f"  {dt:8.0e} | {cur[0]:14.3e} {cur[1]:11.3e} | {sym[0]:18.3e} {sym[1]:11.3e}")
    print("\nReading it: energy error shrinks ~dt^2 in BOTH columns, so energy plots cannot reveal")
    print("the bug; momentum does. Current-code |dP| should be ~1e-12 like the symmetrized column.")


if __name__ == "__main__":
    _report()
