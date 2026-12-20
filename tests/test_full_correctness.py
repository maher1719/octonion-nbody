"""
Whole-project correctness suite for octonion-nbody (v0.2.3+).

Put this file in the repo's ``tests/`` folder and run:

    pip install -e ".[dev]"
    pytest tests/test_full_correctness.py -v          # everything
    pytest tests/test_full_correctness.py -v -rxs     # also show xfail/skip reasons

Layout
------
  1. Algebra            - HolographicMultiplier vs an independent Cayley-Dickson, octonion identities
  2. Vacuum/OctonionState/AlgebraicVacuum
  3. Force law          - Newtonian limit, symmetry, -grad U, softening, invariances, vectorised vs scalar
  4. Integrator/physics - Kepler vs analytic, reversibility, dt^2 order, conservation laws, run() bookkeeping
  5. Domain, builder, presets, scenario JSON
  6. Visualisation and video (smoke + exact index logic)
  7. CUDA               - skipped automatically when no GPU/CuPy; fallback path tested when absent
  8. Project metadata and shipped JSON examples
  9. VALIDATION & HYGIENE - input validation, degenerate vacua, CUDA block_size, dead-code and
                          metadata guards (these were xfail "known gaps" before they were fixed).
 10. v0.3.1 additions     - closed-form multiplier, offset_length_scale, anisotropy diagnostics,
                          cached potential energy, extra config validation.
"""
from __future__ import annotations

import inspect
import itertools
import json
import re
import shutil
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from octonion_nbody import (  # noqa: E402
    AlgebraicVacuum,
    CelestialBody,
    CudaNBodySimulator,
    CudaNonAssociativeGravityLaw,
    G_ASTRONOMICAL,
    HolographicMultiplier,
    NBodySimulator,
    NonAssociativeGravityLaw,
    OctonionAlgebra,
    OctonionState,
    SimulationConfig,
    SimulationResult,
    SimulationVideoExporter,
    SimulationVisualizer,
    SystemBuilder,
    build_solar_system,
    cuda_available,
    load_scenario_dict,
    load_scenario_json,
    make_rogue_star,
    save_scenario_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
G = G_ASTRONOMICAL
DEF = SimulationConfig()
SOFT = DEF.softening_length

U_BIG, Q_BIG = (1, 10, 0, 10, 0, 0, 0, 15), (0, 1, 0.5, 0, 0, 0, 0, 0)  # large offset
EPS = 3e-6
U_SMALL, Q_SMALL = (1, 10, 0, 0, EPS, 0, 0, 0), (0, 1, 0.5, 0, 0, EPS, 0, -EPS)  # weak octonionic
VACUA = {"default": (DEF.u_state, DEF.q_state), "big": (U_BIG, Q_BIG), "small": (U_SMALL, Q_SMALL)}
OCT_VACUA = {k: v for k, v in VACUA.items() if k != "default"}

needs_cuda = pytest.mark.skipif(not cuda_available(), reason="no CUDA GPU / CuPy available")
no_cuda_only = pytest.mark.skipif(cuda_available(), reason="only meaningful when CUDA is absent")


# =============================================================================
# Independent references and helpers (do not import any project internals)
# =============================================================================
def cd_basis(i: int, j: int, n: int) -> tuple[int, int]:
    """e_i * e_j in the n-dim Cayley-Dickson algebra, (a1,a2)(b1,b2)=(a1b1-b2*a2, b2a1+a2b1*)."""
    if n == 1:
        return 1, 0
    h = n // 2
    if i < h and j < h:
        return cd_basis(i, j, h)
    if i < h <= j:
        s, k = cd_basis(j - h, i, h)
        return s, k + h
    if j < h <= i:
        s, k = cd_basis(i - h, j, h)
        return (s if j == 0 else -s), k + h
    s, k = cd_basis(j - h, i - h, h)
    return (-s if (j - h) == 0 else s), k


def conj(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x[:1], -x[1:]])


def make_law(u=None, q=None, soft=SOFT, calibrate=True) -> NonAssociativeGravityLaw:
    u = DEF.u_state if u is None else u
    q = DEF.q_state if q is None else q
    return NonAssociativeGravityLaw(G, soft, u, q, calibrate)


def rand_system(n=5, seed=0, spread=2.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)) * spread, rng.uniform(0.1, 1.0, n)


def newtonian(pos, m):
    a = np.zeros_like(pos)
    U = 0.0
    for i in range(len(m)):
        for j in range(len(m)):
            if i == j:
                continue
            d = pos[j] - pos[i]
            r = np.linalg.norm(d)
            a[i] += G * m[j] * d / r**3
            if i < j:
                U -= G * m[i] * m[j] / r
    return a, U


def fd_force(law, pos, m, h=1e-6):
    num = np.zeros_like(pos)
    for i in range(len(m)):
        for k in range(3):
            p = pos.copy()
            p[i, k] += h
            up = law.all_pairs_accelerations_and_potential(p, m)[1]
            p[i, k] -= 2 * h
            um = law.all_pairs_accelerations_and_potential(p, m)[1]
            num[i, k] = -(up - um) / (2 * h)
    return num


def momentum(sim):
    return (sim.masses[:, None] * sim.velocities).sum(0)


def angular_momentum(sim):
    return (sim.masses[:, None] * np.cross(sim.positions, sim.velocities)).sum(0)


def com(sim):
    return (sim.masses[:, None] * sim.positions).sum(0) / sim.masses.sum()


def two_body(mc=1000.0, mo=1.0, r=2.0, v=0.5):
    return [
        CelestialBody("Center", mc, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        CelestialBody("Orbiter", mo, (r, 0.0, 0.0), (0.0, v, 0.0)),
    ]


def kepler_bodies(e=0.3, a=1.0, m=1e-9):
    rp = a * (1 - e)
    vp = np.sqrt(G * (1.0 + m) * (1 + e) / rp)
    return [
        CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0)),
        CelestialBody("P", m, (rp, 0, 0), (0, vp, 0)),
    ], np.sqrt(G * (1.0 + m) / a**3)


def kepler_radius(t, a, e, n):
    M = (n * t) % (2 * np.pi)
    E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return a * (1 - e * np.cos(E))


def solar_like():
    return [
        CelestialBody("Sun", 1.0, (0, 0, 0), (0, 0, 0)),
        CelestialBody("Earth", 3e-6, (1.0, 0, 0), (0, 2 * np.pi, 0)),
        CelestialBody("Jupiter", 9.5e-4, (5.2, 0, 0), (0, 2 * np.pi / np.sqrt(5.2), 0)),
    ]


@pytest.fixture(scope="module")
def small_result() -> SimulationResult:
    bodies = build_solar_system()[:4]
    return NBodySimulator(bodies, SimulationConfig(years=0.2, dt=1e-3, record_interval=5)).run()


# =============================================================================
# 1. ALGEBRA
# =============================================================================
class TestHolographicMultiplier:
    @pytest.mark.parametrize("n", [8, 16, 32, 64])
    def test_matches_independent_cayley_dickson_for_all_basis_pairs(self, n):
        hm = HolographicMultiplier()
        for i in range(n):
            for j in range(n):
                assert hm.multiply(i, j) == cd_basis(i, j, n), f"mismatch at e{i}*e{j} (dim {n})"

    def test_matches_independent_cayley_dickson_random_pairs_up_to_4096(self):
        hm = HolographicMultiplier()
        rng = np.random.default_rng(0)
        for i, j in rng.integers(0, 4096, size=(3000, 2)):
            assert hm.multiply(int(i), int(j)) == cd_basis(int(i), int(j), 4096)

    def test_negative_index_flips_sign(self):
        hm = HolographicMultiplier()
        for i, j in [(3, 5), (1, 2), (7, 6), (0, 4), (4, 0), (2, 2), (0, 0)]:
            s_, k = hm.multiply(i, j)
            assert hm.multiply(-i, j) == ((-s_ if i else s_), k)          # -0 == 0: no flip for index 0
            assert hm.multiply(i, -j) == ((-s_ if j else s_), k)
            assert hm.multiply(-i, -j) == ((s_ if (i and j) else (-s_ if (i or j) else s_)), k)

    def test_identity_and_square_of_imaginary_units(self):
        hm = HolographicMultiplier()
        for k in range(32):
            assert hm.multiply(0, k) == (1, k)
            assert hm.multiply(k, 0) == (1, k)
            if k:
                assert hm.multiply(k, k) == (-1, 0)

    def test_result_index_is_xor_of_indices(self):
        hm = HolographicMultiplier()
        rng = np.random.default_rng(1)
        for i, j in rng.integers(0, 1024, size=(500, 2)):
            assert hm.multiply(int(i), int(j))[1] == int(i) ^ int(j)

    def test_repeated_calls_are_deterministic_and_cache_is_consistent(self):
        a, b = HolographicMultiplier(), HolographicMultiplier()
        pairs = [(5, 9), (13, 2), (7, 7), (30, 17)]
        first = [a.multiply(*p) for p in pairs]
        assert first == [a.multiply(*p) for p in pairs] == [b.multiply(*p) for p in pairs]


class TestOctonionAlgebra:
    alg = OctonionAlgebra()
    E = np.eye(8)

    def rnd(self, seed, k=1):
        rng = np.random.default_rng(seed)
        return [rng.normal(size=8) for _ in range(k)]

    def test_basis_table_matches_independent_reference(self):
        for i in range(8):
            for j in range(8):
                s, k = cd_basis(i, j, 8)
                expect = np.zeros(8)
                expect[k] = s
                assert np.allclose(self.alg.multiply(self.E[i], self.E[j]), expect)

    def test_identity_and_imaginary_units_square_to_minus_one(self):
        x = self.rnd(0)[0]
        assert np.allclose(self.alg.multiply(self.E[0], x), x)
        assert np.allclose(self.alg.multiply(x, self.E[0]), x)
        for i in range(1, 8):
            assert np.allclose(self.alg.multiply(self.E[i], self.E[i]), -self.E[0])

    def test_distinct_imaginary_units_anticommute(self):
        for i in range(1, 8):
            for j in range(1, 8):
                if i != j:
                    assert np.allclose(
                        self.alg.multiply(self.E[i], self.E[j]),
                        -self.alg.multiply(self.E[j], self.E[i]),
                    )

    def test_exactly_seven_fano_lines(self):
        lines = set()
        for i, j in itertools.combinations(range(1, 8), 2):
            k = int(np.argmax(np.abs(self.alg.multiply(self.E[i], self.E[j]))))
            lines.add(tuple(sorted((i, j, k))))
        assert len(lines) == 7

    def test_bilinearity(self):
        x, y, z = self.rnd(1, 3)
        a, b = 1.7, -0.4
        assert np.allclose(
            self.alg.multiply(a * x + b * y, z),
            a * self.alg.multiply(x, z) + b * self.alg.multiply(y, z),
        )
        assert np.allclose(
            self.alg.multiply(z, a * x + b * y),
            a * self.alg.multiply(z, x) + b * self.alg.multiply(z, y),
        )

    @pytest.mark.parametrize("seed", range(5))
    def test_composition_property_norm_is_multiplicative(self, seed):
        x, y = self.rnd(seed, 2)
        assert np.linalg.norm(self.alg.multiply(x, y)) == pytest.approx(
            np.linalg.norm(x) * np.linalg.norm(y), rel=1e-12
        )

    @pytest.mark.parametrize("seed", range(5))
    def test_alternativity_flexibility_and_moufang(self, seed):
        x, y, z = self.rnd(seed, 3)
        m = self.alg.multiply
        assert np.allclose(m(m(x, x), y), m(x, m(x, y)))  # left alternative
        assert np.allclose(m(m(y, x), x), m(y, m(x, x)))  # right alternative
        assert np.allclose(m(m(x, y), x), m(x, m(y, x)))  # flexible
        assert np.allclose(m(z, m(x, m(z, y))), m(m(m(z, x), z), y))  # left Moufang
        assert np.allclose(m(m(m(y, z), y), x), m(y, m(z, m(y, x))))  # right-hand variant

    @pytest.mark.parametrize("seed", range(3))
    def test_conjugate_inverse_identity(self, seed):
        x = self.rnd(seed)[0]
        assert np.allclose(self.alg.multiply(x, conj(x)), np.linalg.norm(x) ** 2 * self.E[0])
        assert np.allclose(self.alg.multiply(conj(x), x), np.linalg.norm(x) ** 2 * self.E[0])

    def test_not_commutative_not_associative(self):
        x, y, z = self.rnd(3, 3)
        assert not np.allclose(self.alg.multiply(x, y), self.alg.multiply(y, x))
        assert np.linalg.norm(self.alg.associator(x, y, z)) > 1e-3
        worst = max(
            np.linalg.norm(self.alg.associator(self.E[i], self.E[j], self.E[k]))
            for i in range(1, 8) for j in range(1, 8) for k in range(1, 8)
        )
        assert worst == pytest.approx(2.0)  # basis associators are 0 or +-2 e_l

    def test_associator_is_alternating_and_trilinear(self):
        x, y, z = self.rnd(4, 3)
        a = self.alg.associator
        assert np.allclose(a(x, y, z), -a(y, x, z))
        assert np.allclose(a(x, y, z), -a(x, z, y))
        assert np.allclose(a(x, y, z), a(y, z, x))  # cyclic (even permutation)
        assert np.allclose(a(x, x, z), 0) and np.allclose(a(x, y, y), 0) and np.allclose(a(x, y, x), 0)
        assert np.allclose(a(2.5 * x, y, z), 2.5 * a(x, y, z))
        assert np.allclose(a(self.E[0], y, z), 0) and np.allclose(a(x, self.E[0], z), 0)

    def test_associator_vanishes_inside_quaternionic_subalgebra(self):
        rng = np.random.default_rng(5)
        x, y, z = (np.r_[rng.normal(size=4), np.zeros(4)] for _ in range(3))
        assert np.allclose(self.alg.associator(x, y, z), 0, atol=1e-12)

    @pytest.mark.parametrize("seed", range(4))
    def test_associator_matrix_matches_direct_and_has_expected_kernel(self, seed):
        u, q, e = self.rnd(seed, 3)
        A = self.alg.associator_matrix(u, q)
        assert A.shape == (8, 8)
        assert np.allclose(A @ e, self.alg.associator(e, u, q))
        assert np.allclose(A @ u, 0, atol=1e-12)   # [u,u,q] = 0
        assert np.allclose(A @ q, 0, atol=1e-12)   # [q,u,q] = 0
        assert np.allclose(A @ self.E[0], 0, atol=1e-12)  # real part never contributes


# =============================================================================
# 2. VACUUM
# =============================================================================
class TestOctonionState:
    def test_validation(self):
        with pytest.raises(ValueError, match="exactly 8"):
            OctonionState((1.0, 2.0))
        with pytest.raises(ValueError, match="nonzero norm"):
            OctonionState((0.0,) * 8)
        with pytest.raises(ValueError, match="finite"):
            OctonionState((1.0, np.nan) + (0.0,) * 6)
        with pytest.raises(ValueError, match="finite"):
            OctonionState((1.0, np.inf) + (0.0,) * 6)

    def test_constructors(self):
        s = OctonionState.from_quaternionic(e0=1, e1=2, e2=3, e3=4)
        assert s.components == (1, 2, 3, 4, 0, 0, 0, 0) and s.is_quaternionic
        sp = OctonionState.from_split((1, 2, 3, 4), (1, 0, -1, 2), octonionic_scale=0.5)
        assert sp.components == (1, 2, 3, 4, 0.5, 0.0, -0.5, 1.0) and not sp.is_quaternionic
        with pytest.raises(ValueError, match="length 4"):
            OctonionState.from_split((1, 2), (0, 0, 0, 0))

    def test_normalized_unit_norm_and_direction(self):
        s = OctonionState((3, 0, 4, 0, 0, 0, 0, 0))
        n = s.normalized().as_array()
        assert np.linalg.norm(n) == pytest.approx(1.0)
        assert np.allclose(n, s.as_array() / 5.0)

    def test_perturbation_is_immutable_and_only_touches_e4_to_e7(self):
        s = OctonionState.from_quaternionic(e0=1.0, e1=2.0)
        p = s.with_octonionic_perturbation((1, -1, 2, 0), scale=1e-3)
        assert s.is_quaternionic and p.components[:4] == s.components[:4]
        assert np.allclose(p.components[4:], [1e-3, -1e-3, 2e-3, 0.0])
        with pytest.raises(ValueError, match="length 4"):
            s.with_octonionic_perturbation((1, 2))

    def test_random_is_reproducible_and_scale_zero_is_quaternionic(self):
        a = OctonionState.random(seed=3, octonionic_scale=1e-4)
        assert a == OctonionState.random(seed=3, octonionic_scale=1e-4)
        assert a != OctonionState.random(seed=4, octonionic_scale=1e-4)
        assert OctonionState.random(seed=3, octonionic_scale=0.0).is_quaternionic

    def test_is_quaternionic_threshold(self):
        assert OctonionState((1, 0, 0, 0, 1e-16, 0, 0, 0)).is_quaternionic
        assert not OctonionState((1, 0, 0, 0, 1e-12, 0, 0, 0)).is_quaternionic

    def test_frozen_and_hashable(self):
        s = OctonionState.from_quaternionic(e0=1.0)
        with pytest.raises(Exception):
            s.components = (0,) * 8  # type: ignore[misc]
        assert hash(s) == hash(OctonionState.from_quaternionic(e0=1.0))


class TestAlgebraicVacuum:
    def test_quaternionic_default_equals_simulationconfig_default(self):
        v = AlgebraicVacuum.quaternionic_default()
        assert v.u.components == DEF.u_state and v.q.components == DEF.q_state
        assert v.u.is_quaternionic and v.q.is_quaternionic

    def test_weak_octonionic_perturbs_only_octonionic_slots(self):
        base = AlgebraicVacuum.quaternionic_default()
        w = AlgebraicVacuum.weak_octonionic(eps_oct=1e-5, u_oct_dir=(1, 0, 0, 0), q_oct_dir=(0, 0, 0, 2))
        assert w.u.components[:4] == base.u.components[:4] and w.q.components[:4] == base.q.components[:4]
        assert np.allclose(w.u.components[4:], [1e-5, 0, 0, 0])
        assert np.allclose(w.q.components[4:], [0, 0, 0, 2e-5])

    def test_json_dict_roundtrip_string_path_and_file(self, tmp_path):
        v = AlgebraicVacuum(OctonionState(U_SMALL), OctonionState(Q_SMALL), calibrate_isotropy=False)
        assert AlgebraicVacuum.from_dict(v.to_dict()) == v
        raw = v.to_json()
        assert AlgebraicVacuum.from_json(raw) == v
        p = tmp_path / "v.json"
        v.to_json(p)
        assert p.read_text().endswith("\n")
        assert AlgebraicVacuum.from_json(p) == v and AlgebraicVacuum.from_json(str(p)) == v

    def test_invalid_specs(self, tmp_path):
        with pytest.raises(ValueError, match="8-element"):
            AlgebraicVacuum.from_dict({"u": [1, 2], "q": [0] * 8})
        with pytest.raises(KeyError):
            AlgebraicVacuum.from_dict({"u": [1] * 8})
        with pytest.raises(ValueError, match="object"):
            AlgebraicVacuum.from_json(_write(tmp_path / "x.json", "[1, 2]"))

    def test_calibrate_flag_defaults_true_and_coerces_bool(self):
        spec = {"u": list(DEF.u_state), "q": list(DEF.q_state)}
        assert AlgebraicVacuum.from_dict(spec).calibrate_isotropy is True
        assert AlgebraicVacuum.from_dict({**spec, "calibrate_isotropy": 0}).calibrate_isotropy is False


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# =============================================================================
# 3. FORCE LAW
# =============================================================================
class TestForceLawStructure:
    def test_operator_columns_are_associators_of_normalised_u_q(self):
        alg = OctonionAlgebra()
        u, q = (np.array(v, float) / np.linalg.norm(v) for v in VACUA["big"])
        law = make_law(*VACUA["big"])
        e = np.eye(8)
        assert np.allclose(law._offset, alg.associator(e[3], u, q))
        for col, idx in enumerate(law.SPATIAL_INDICES):
            assert np.allclose(law._spatial_map[:, col], alg.associator(e[idx], u, q))

    def test_vacuum_scale_does_not_matter_only_direction(self):
        pos, m = rand_system()
        a1, U1 = make_law(*VACUA["big"]).all_pairs_accelerations_and_potential(pos, m)
        a2, U2 = make_law(tuple(7 * np.array(U_BIG)), tuple(0.3 * np.array(Q_BIG))).all_pairs_accelerations_and_potential(pos, m)
        assert np.allclose(a1, a2, rtol=1e-12) and U1 == pytest.approx(U2, rel=1e-12)

    @pytest.mark.parametrize("seed", range(10))
    def test_every_quaternionic_vacuum_is_exactly_isotropic_and_newtonian(self, seed):
        rng = np.random.default_rng(seed)
        u, q = (tuple(np.r_[rng.normal(size=4), np.zeros(4)]) for _ in range(2))
        law = make_law(u, q)
        sv = np.linalg.svd(law._spatial_map, compute_uv=False)
        assert np.ptp(sv) < 1e-9 * sv.max()
        assert np.linalg.norm(law._offset) < 1e-12
        pos, m = rand_system(seed=seed)
        a, U = law.all_pairs_accelerations_and_potential(pos, m)
        a_n, U_n = newtonian(pos, m)
        assert np.allclose(a, a_n, rtol=1e-10) and U == pytest.approx(U_n, rel=1e-10)

    def test_calibration_normalises_mean_singular_value_to_one(self):
        for name, (u, q) in VACUA.items():
            law = make_law(u, q)
            sv = np.linalg.svd(law._spatial_map, compute_uv=False)
            assert law.norm_scale * sv.mean() == pytest.approx(1.0), name

    def test_uncalibrated_potential_is_scaled_by_mean_singular_value(self):
        pos, m = rand_system(n=2)
        _, U_cal = make_law().all_pairs_accelerations_and_potential(pos, m)
        law = make_law(calibrate=False)
        _, U_raw = law.all_pairs_accelerations_and_potential(pos, m)
        sv = np.linalg.svd(law._spatial_map, compute_uv=False).mean()
        assert law.norm_scale == 1.0 and U_raw == pytest.approx(U_cal * sv, rel=1e-12)

    def test_big_vacuum_is_anisotropic_documented_behaviour(self):
        """calibrate_isotropy only fixes the MEAN singular value; it does not make the map isotropic."""
        sv = np.linalg.svd(make_law(*VACUA["big"])._spatial_map, compute_uv=False)
        assert np.ptp(sv) > 0.1


class TestForceLawPhysics:
    def test_default_vacuum_is_exactly_newtonian(self):
        pos, m = rand_system(n=7, seed=11)
        a, U = make_law().all_pairs_accelerations_and_potential(pos, m)
        a_n, U_n = newtonian(pos, m)
        assert np.allclose(a, a_n, rtol=1e-12, atol=1e-12) and U == pytest.approx(U_n, rel=1e-12)

    @pytest.mark.parametrize("name", list(VACUA))
    def test_third_law_total_force_zero(self, name):
        law = make_law(*VACUA[name])
        pos, m = rand_system(n=6, seed=2)
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        F = m[:, None] * a
        assert np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1)) < 1e-12

    @pytest.mark.parametrize("name", list(VACUA))
    def test_pair_potential_is_even_and_gradient_is_odd(self, name):
        law = make_law(*VACUA[name])
        rel = np.array([1.0, 2.0, 0.5])
        u1, g1 = law.pair_leakage_and_gradient(rel, 0.7, 1.3)
        u2, g2 = law.pair_leakage_and_gradient(-rel, 1.3, 0.7)
        assert u1 == pytest.approx(u2, rel=1e-13) and np.allclose(g1, -g2, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("name", list(VACUA))
    def test_force_equals_minus_gradient_of_potential(self, name):
        law = make_law(*VACUA[name])
        pos, m = rand_system(n=3, seed=3)
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        num = fd_force(law, pos, m)
        assert np.max(np.abs(a * m[:, None] - num)) / np.max(np.abs(num)) < 1e-7

    @pytest.mark.parametrize("name", list(VACUA))
    def test_translation_invariance(self, name):
        law = make_law(*VACUA[name])
        pos, m = rand_system(seed=4)
        a1, U1 = law.all_pairs_accelerations_and_potential(pos, m)
        a2, U2 = law.all_pairs_accelerations_and_potential(pos + np.array([3.0, -7.0, 1.5]), m)
        assert np.allclose(a1, a2, rtol=1e-9, atol=1e-9) and U1 == pytest.approx(U2, rel=1e-9)

    @pytest.mark.parametrize("name", list(VACUA))
    def test_permutation_invariance(self, name):
        law = make_law(*VACUA[name])
        pos, m = rand_system(n=6, seed=5)
        perm = np.random.default_rng(0).permutation(6)
        a1, U1 = law.all_pairs_accelerations_and_potential(pos, m)
        a2, U2 = law.all_pairs_accelerations_and_potential(pos[perm], m[perm])
        assert np.allclose(a1[perm], a2, rtol=1e-11, atol=1e-12) and U1 == pytest.approx(U2, rel=1e-12)

    def test_rotation_covariance_for_isotropic_vacuum_only(self):
        pos, m = rand_system(seed=6)
        th = 0.7
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
        iso = make_law()
        a, U = iso.all_pairs_accelerations_and_potential(pos, m)
        aR, UR = iso.all_pairs_accelerations_and_potential(pos @ R.T, m)
        assert np.allclose(a @ R.T, aR, rtol=1e-10, atol=1e-12) and U == pytest.approx(UR, rel=1e-12)
        aniso = make_law(*VACUA["big"])
        a, _ = aniso.all_pairs_accelerations_and_potential(pos, m)
        aR, _ = aniso.all_pairs_accelerations_and_potential(pos @ R.T, m)
        assert not np.allclose(a @ R.T, aR, rtol=1e-3)

    def test_isotropic_force_is_central_and_conserves_angular_momentum(self):
        law = make_law()
        pos, m = np.array([[0.0, 0, 0], [1.3, 0.2, -0.4]]), np.array([2.0, 0.5])
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        d = pos[1] - pos[0]
        assert np.linalg.norm(np.cross(a[0], d)) < 1e-12 * np.linalg.norm(a[0]) * np.linalg.norm(d)

    def test_newtonian_scaling_laws(self):
        pos, m = rand_system(n=4, seed=7)
        a, U = make_law().all_pairs_accelerations_and_potential(pos, m)
        a2, U2 = make_law().all_pairs_accelerations_and_potential(2.0 * pos, m)
        assert np.allclose(a2, a / 4.0, rtol=1e-12) and U2 == pytest.approx(U / 2.0, rel=1e-12)  # 1/r^2, 1/r
        a3, U3 = make_law().all_pairs_accelerations_and_potential(pos, 3.0 * m)
        assert np.allclose(a3, 3.0 * a, rtol=1e-12) and U3 == pytest.approx(9.0 * U, rel=1e-12)
        law_g = NonAssociativeGravityLaw(2.0 * G, SOFT, DEF.u_state, DEF.q_state, True)
        a4, U4 = law_g.all_pairs_accelerations_and_potential(pos, m)
        assert np.allclose(a4, 2.0 * a, rtol=1e-12) and U4 == pytest.approx(2.0 * U, rel=1e-12)

    @pytest.mark.parametrize("name", list(VACUA))
    @pytest.mark.parametrize("chunk", [1, 2, 5, 7, 64, 1000])
    def test_chunk_size_independence(self, name, chunk):
        law = make_law(*VACUA[name])
        pos, m = rand_system(n=19, seed=8)
        ref = law.all_pairs_accelerations_and_potential(pos, m, chunk_size=64)
        out = law.all_pairs_accelerations_and_potential(pos, m, chunk_size=chunk)
        assert np.allclose(ref[0], out[0], rtol=1e-12, atol=1e-13) and ref[1] == pytest.approx(out[1], rel=1e-12)

    def test_invalid_chunk_size_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            make_law().all_pairs_accelerations_and_potential(*rand_system(), chunk_size=0)

    @pytest.mark.parametrize("name", list(VACUA))
    def test_scalar_pair_loop_equals_vectorised_including_softened_pair(self, name):
        law = make_law(*VACUA[name])
        pos, m = rand_system(n=6, seed=9)
        pos[1] = pos[0] + np.array([2e-6, -1e-6, 1e-6])  # inside softening
        a_vec, U_vec = law.all_pairs_accelerations_and_potential(pos, m)
        a = np.zeros_like(pos)
        U = 0.0
        for i in range(6):
            for j in range(i + 1, 6):
                leak, g = law.pair_leakage_and_gradient(pos[i] - pos[j], m[i], m[j])
                U -= leak
                a[i] += g / m[i]
                a[j] -= g / m[j]
        assert np.allclose(a, a_vec, rtol=1e-10, atol=1e-10 * np.abs(a_vec).max()) and U == pytest.approx(U_vec, rel=1e-12)


class TestSoftening:
    @pytest.mark.parametrize("name", list(VACUA))
    def test_potential_and_force_magnitude_continuous_at_softening_radius(self, name):
        law = make_law(*VACUA[name])
        d = np.array([0.6, -0.48, 0.64])
        d /= np.linalg.norm(d)
        res = []
        for r in (SOFT * (1 - 1e-9), SOFT * (1 + 1e-9)):
            pos = np.array([[0.0, 0, 0], r * d])
            a, U = law.all_pairs_accelerations_and_potential(pos, np.array([1.0, 1.0]))
            res.append((np.linalg.norm(a[0]), U))
        assert res[0][0] == pytest.approx(res[1][0], rel=2e-2 if name == "big" else 1e-6)
        assert res[0][1] == pytest.approx(res[1][1], rel=1e-6)

    def test_softening_is_a_repulsive_core_not_plummer(self):
        """Characterisation: inside eps the force has CONSTANT magnitude and points AWAY from the partner
        (potential minimum at r = eps). Outside eps it is the usual attractive 1/r^2. If you switch to a
        Plummer-style softening, update this test deliberately."""
        law = make_law()
        d = np.array([1.0, 2.0, -2.0]) / 3.0
        outside = law.all_pairs_accelerations_and_potential(np.array([[0.0, 0, 0], 3 * SOFT * d]), np.array([1.0, 1.0]))[0][0]
        assert np.dot(outside, d) > 0  # attracted toward the partner
        mags = []
        for r in (SOFT * 0.2, SOFT * 0.5, SOFT * 0.9):
            a, _ = law.all_pairs_accelerations_and_potential(np.array([[0.0, 0, 0], r * d]), np.array([1.0, 1.0]))
            mags.append(np.linalg.norm(a[0]))
            assert np.dot(a[0], d) < 0  # pushed away
        assert np.allclose(mags, mags[0], rtol=1e-9)
        assert mags[0] == pytest.approx(G / SOFT**2 * 1.0, rel=1e-9)  # G m_j / eps^2

    def test_force_inside_softening_matches_gradient(self):
        law = make_law()
        pos = np.array([[0.0, 0, 0], [3e-6, 1e-6, -2e-6]])
        m = np.array([1.0, 0.5])
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        num = fd_force(law, pos, m, h=1e-10)
        assert np.max(np.abs(a * m[:, None] - num)) / np.max(np.abs(num)) < 1e-5

    @pytest.mark.parametrize("name", list(VACUA))
    def test_coincident_bodies_give_finite_results(self, name):
        law = make_law(*VACUA[name])
        pos = np.array([[0.0, 0, 0], [0.0, 0, 0], [1.0, 1.0, 1.0]])
        a, U = law.all_pairs_accelerations_and_potential(pos, np.array([1.0, 2.0, 3.0]))
        assert np.all(np.isfinite(a)) and np.isfinite(U)


# =============================================================================
# 4. INTEGRATOR / PHYSICS
# =============================================================================
class TestIntegrator:
    def test_kepler_orbit_matches_analytic_solution_and_converges_at_order_two(self):
        e, a = 0.3, 1.0
        bodies, n = kepler_bodies(e, a)
        errs = []
        for dt in (1e-3, 5e-4, 2.5e-4):
            res = NBodySimulator(bodies, SimulationConfig(years=3.0, dt=dt, record_interval=int(round(0.01 / dt)))).run()
            r = np.linalg.norm(res.relative_trajectory("P", "S"), axis=1)
            errs.append(np.max(np.abs(r - kepler_radius(res.times, a, e, n))))
            assert r.min() == pytest.approx(a * (1 - e), abs=1e-5) and r.max() == pytest.approx(a * (1 + e), abs=5e-4)
        assert errs[0] < 3e-4
        assert all(3.5 < errs[i] / errs[i + 1] < 4.5 for i in range(2)), errs

    def test_kepler_third_law(self):
        for a in (0.5, 2.0, 4.0):
            m = 1e-9
            bodies = [CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0)),
                      CelestialBody("P", m, (a, 0, 0), (0, np.sqrt(G * (1 + m) / a), 0))]
            T = a**1.5
            res = NBodySimulator(bodies, SimulationConfig(years=T, dt=T / 4000, record_interval=1)).run()
            rel = res.relative_trajectory("P", "S")
            assert np.linalg.norm(rel[-1] - rel[0]) < 2e-3 * a  # back at start after one period T = a^1.5

    def test_circular_orbit_with_massive_orbiter_keeps_constant_separation(self):
        parent = CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0))
        orb = CelestialBody.from_circular_orbit("O", 0.1, parent, 1.0)
        res = NBodySimulator([parent, orb], SimulationConfig(years=2.0, dt=5e-4, record_interval=10)).run()
        r = np.linalg.norm(res.relative_trajectory("O", "S"), axis=1)
        assert np.max(np.abs(r - 1.0)) < 2e-5

    def test_circular_orbit_period_uses_total_mass(self):
        parent = CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0))
        orb = CelestialBody.from_circular_orbit("O", 0.1, parent, 1.0)
        T = 2 * np.pi * np.sqrt(1.0 / (G * 1.1))
        res = NBodySimulator([parent, orb], SimulationConfig(years=T, dt=T / 4000, record_interval=1)).run()
        rel = res.relative_trajectory("O", "S")
        assert np.linalg.norm(rel[-1] - rel[0]) < 1e-3

    @pytest.mark.parametrize("name", list(VACUA))
    def test_time_reversibility(self, name):
        cfg = SimulationConfig(u_state=VACUA[name][0], q_state=VACUA[name][1])
        sim = NBodySimulator(two_body(1.0, 0.01, 1.0, 2 * np.pi), cfg)
        x0, v0 = sim.positions.copy(), sim.velocities.copy()
        for _ in range(1000):
            sim.step(1e-4)
        sim.velocities *= -1
        sim._accelerations = sim._compute_accelerations()
        for _ in range(1000):
            sim.step(1e-4)
        assert np.abs(sim.positions - x0).max() < 1e-9 and np.abs(-sim.velocities - v0).max() < 1e-8

    @pytest.mark.parametrize("name", list(VACUA))
    def test_energy_error_is_bounded_and_second_order(self, name):
        """Bound eccentric orbit (no close encounters): energy error must fall by 4x per dt halving."""
        errs = []
        for dt in (4e-4, 2e-4, 1e-4):
            bodies = [CelestialBody("C", 1.0, (0, 0, 0), (0, 0, 0)),
                      CelestialBody("O", 0.01, (1.0, 0, 0), (0, 2 * np.pi * 0.85, 0))]
            cfg = SimulationConfig(years=1.5, dt=dt, record_interval=10, u_state=VACUA[name][0], q_state=VACUA[name][1])
            e = NBodySimulator(bodies, cfg).run().energies
            errs.append((e.max() - e.min()) / abs(e.mean()))
        assert errs[0] < 1e-5
        assert all(3.6 < errs[i] / errs[i + 1] < 4.4 for i in range(2)), errs

    @pytest.mark.parametrize("name", list(VACUA))
    def test_total_momentum_and_center_of_mass_motion(self, name):
        cfg = SimulationConfig(u_state=VACUA[name][0], q_state=VACUA[name][1])
        bodies = two_body(1000.0, 1.0, 2.0, 0.5)
        bodies[0] = CelestialBody("Center", 1000.0, (0, 0, 0), (0.01, -0.02, 0.005))
        sim = NBodySimulator(bodies, cfg)
        p0, c0 = momentum(sim), com(sim)
        steps, dt = 3000, 2e-4
        for _ in range(steps):
            sim.step(dt)
        assert np.linalg.norm(momentum(sim) - p0) < 1e-9 * max(1.0, np.linalg.norm(p0))
        assert np.linalg.norm(com(sim) - (c0 + p0 / sim.masses.sum() * steps * dt)) < 1e-9

    def test_two_body_center_wobble_obeys_momentum_ratio_in_octonionic_vacuum(self):
        """P_total = 0  =>  COM stays put, so the heavy centre mirrors the light orbiter with ratio m_o/m_c."""
        bodies = [
            CelestialBody("Center", 1000.0, (0, 0, 0), (0.0, -0.0005, 0.0)),
            CelestialBody("Orbiter", 1.0, (2.0, 0.0, 0.0), (0.0, 0.5, 0.0)),
        ]
        sim = NBodySimulator(bodies, SimulationConfig(u_state=U_BIG, q_state=Q_BIG))
        c0 = com(sim)
        assert np.linalg.norm(momentum(sim)) < 1e-15
        for _ in range(4000):
            sim.step(2e-4)
        assert np.linalg.norm(com(sim) - c0) < 1e-9
        assert np.allclose(sim.positions[0] - c0, -(1.0 / 1000.0) * (sim.positions[1] - c0), atol=1e-9)

    def test_angular_momentum_conserved_for_isotropic_vacuum_only(self):
        sim = NBodySimulator(solar_like(), SimulationConfig())
        L0 = angular_momentum(sim)
        for _ in range(3000):
            sim.step(1e-3)
        assert np.linalg.norm(angular_momentum(sim) - L0) / np.linalg.norm(L0) < 1e-12
        sim2 = NBodySimulator(two_body(1.0, 0.01, 1.0, 2 * np.pi), SimulationConfig(u_state=U_BIG, q_state=Q_BIG))
        L0 = angular_momentum(sim2)
        for _ in range(3000):
            sim2.step(1e-4)
        assert np.linalg.norm(angular_momentum(sim2) - L0) / np.linalg.norm(L0) > 1e-6  # anisotropic: L not conserved

    def test_octonionic_vacuum_breaks_planar_symmetry_default_does_not(self):
        flat = [CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0)), CelestialBody("P", 1e-5, (1, 0, 0), (0, 2 * np.pi, 0))]
        z_def = NBodySimulator(flat, SimulationConfig(years=0.2, dt=1e-3)).run().trajectories["P"][:, 2]
        assert np.max(np.abs(z_def)) < 1e-14
        z_oct = NBodySimulator(flat, SimulationConfig(years=0.2, dt=1e-3, u_state=U_BIG, q_state=Q_BIG)).run().trajectories["P"][:, 2]
        assert np.max(np.abs(z_oct)) > 1e-6


class TestSimulatorBookkeeping:
    def test_run_shapes_times_and_initial_state(self):
        cfg = SimulationConfig(years=0.1, dt=1e-3, record_interval=7)
        bodies = solar_like()
        sim = NBodySimulator(bodies, cfg)
        e0 = sim.total_energy()
        res = sim.run()
        steps = int(round(0.1 / 1e-3))
        n_rec = 1 + steps // 7
        assert res.times.shape == (n_rec,) and res.energies.shape == (n_rec,)
        assert np.allclose(res.times, np.arange(n_rec) * 7 * 1e-3)
        assert res.energies[0] == pytest.approx(e0, rel=1e-14)
        for b in bodies:
            assert res.trajectories[b.name].shape == (n_rec, 3)
            assert np.allclose(res.trajectories[b.name][0], b.position)
        assert res.norm_scale == sim.force_law.norm_scale and res.body_names() == [b.name for b in bodies]

    def test_record_interval_does_not_change_the_trajectory(self):
        r1 = NBodySimulator(solar_like(), SimulationConfig(years=0.1, dt=1e-3, record_interval=1)).run()
        r5 = NBodySimulator(solar_like(), SimulationConfig(years=0.1, dt=1e-3, record_interval=5)).run()
        assert np.allclose(r1.trajectories["Earth"][::5], r5.trajectories["Earth"], rtol=0, atol=1e-14)
        assert np.allclose(r1.energies[::5], r5.energies, rtol=1e-13)

    def test_runs_are_deterministic_and_inputs_not_mutated(self):
        bodies = solar_like()
        snapshot = [(b.position, b.velocity, b.mass) for b in bodies]
        cfg = SimulationConfig(years=0.05, dt=1e-3)
        a = NBodySimulator(bodies, cfg).run()
        b = NBodySimulator(bodies, cfg).run()
        assert np.array_equal(a.trajectories["Earth"], b.trajectories["Earth"]) and np.array_equal(a.energies, b.energies)
        assert snapshot == [(x.position, x.velocity, x.mass) for x in bodies]

    def test_run_is_stateful_second_run_continues_from_end_state(self):
        """Characterisation: calling run() again resumes from the final state (time axis restarts at 0)."""
        sim = NBodySimulator(solar_like(), SimulationConfig(years=0.05, dt=1e-3))
        r1, r2 = sim.run(), sim.run()
        assert np.allclose(r2.trajectories["Earth"][0], r1.trajectories["Earth"][-1]) and r2.times[0] == 0.0

    def test_constructor_validation(self):
        b = solar_like()
        with pytest.raises(ValueError, match="at least 2"):
            NBodySimulator(b[:1])
        with pytest.raises(ValueError, match="unique"):
            NBodySimulator([b[0], b[0]])

    def test_custom_force_law_is_used(self):
        law = make_law(*VACUA["big"])
        sim = NBodySimulator(two_body(), SimulationConfig(), force_law=law)
        assert sim.force_law is law

    def test_total_energy_is_kinetic_plus_potential(self):
        sim = NBodySimulator(solar_like(), SimulationConfig())
        kin = 0.5 * np.sum(sim.masses * np.sum(sim.velocities**2, axis=1))
        _, pot = sim.force_law.all_pairs_accelerations_and_potential(sim.positions, sim.masses)
        assert sim.total_energy() == pytest.approx(kin + pot, rel=1e-13)

    def test_step_matches_manual_velocity_verlet(self):
        sim = NBodySimulator(solar_like(), SimulationConfig())
        x, v = sim.positions.copy(), sim.velocities.copy()
        a = sim._accelerations.copy()
        dt = 1e-3
        v_half = v + 0.5 * dt * a
        x_new = x + dt * v_half
        a_new, _ = sim.force_law.all_pairs_accelerations_and_potential(x_new, sim.masses)
        v_new = v_half + 0.5 * dt * a_new
        sim.step(dt)
        assert np.allclose(sim.positions, x_new, rtol=0, atol=1e-13) and np.allclose(sim.velocities, v_new, rtol=0, atol=1e-13)


class TestResultObject:
    def test_energy_drift_pct(self):
        bodies = tuple(solar_like())
        t = np.arange(3.0)
        mk = lambda e: SimulationResult(bodies, t, {b.name: np.zeros((3, 3)) for b in bodies}, np.array(e), 1.0)
        assert mk([-2.0, -2.0, -2.2]).energy_drift_pct == pytest.approx(10.0)
        assert mk([0.0, 1.0, 5.0]).energy_drift_pct == 0.0  # zero baseline guarded

    def test_relative_trajectory(self, small_result):
        rel = small_result.relative_trajectory("Earth", "Sun")
        assert np.allclose(rel, small_result.trajectories["Earth"] - small_result.trajectories["Sun"])
        assert np.allclose(small_result.relative_trajectory("Sun", "Sun"), 0.0)


# =============================================================================
# 5. DOMAIN / BUILDER / PRESETS / SCENARIO
# =============================================================================
class TestSimulationConfig:
    def test_defaults_and_frozen(self):
        assert (DEF.years, DEF.dt, DEF.record_interval, DEF.gravitational_constant) == (12.0, 0.0005, 10, 4 * np.pi**2)
        with pytest.raises(Exception):
            DEF.years = 3.0  # type: ignore[misc]

    @pytest.mark.parametrize("kw", [dict(years=0), dict(years=-1), dict(dt=0), dict(dt=-1),
                                    dict(record_interval=0), dict(u_state=(1, 2, 3)), dict(q_state=(1,) * 9)])
    def test_validation(self, kw):
        with pytest.raises(ValueError):
            SimulationConfig(**kw)

    def test_vacuum_overrides_state_fields(self):
        vac = AlgebraicVacuum(OctonionState(U_SMALL), OctonionState(Q_SMALL), calibrate_isotropy=False)
        cfg = SimulationConfig(vacuum=vac)
        assert cfg.u_state == vac.u.components and cfg.q_state == vac.q.components and cfg.calibrate_isotropy is False


class TestCelestialBody:
    def test_validation(self):
        with pytest.raises(ValueError, match="positive mass"):
            CelestialBody("x", 0.0, (0, 0, 0), (0, 0, 0))
        with pytest.raises(ValueError, match="positive mass"):
            CelestialBody("x", -1.0, (0, 0, 0), (0, 0, 0))
        with pytest.raises(ValueError, match="3D"):
            CelestialBody("x", 1.0, (0, 0), (0, 0, 0))
        with pytest.raises(ValueError, match="3D"):
            CelestialBody("x", 1.0, (0, 0, 0), (0, 0, 0, 0))

    @pytest.mark.parametrize("phase", [0.0, 0.9, 2.5])
    @pytest.mark.parametrize("incl", [0.0, 0.4, 1.3])
    def test_circular_orbit_geometry(self, phase, incl):
        parent = CelestialBody("P", 2.0, (1.0, -2.0, 0.5), (0.3, 0.1, -0.2))
        b = CelestialBody.from_circular_orbit("B", 0.05, parent, 1.7, phase_rad=phase, inclination_rad=incl)
        rp = np.array(b.position) - parent.position
        rv = np.array(b.velocity) - parent.velocity
        assert np.linalg.norm(rp) == pytest.approx(1.7)
        assert np.linalg.norm(rv) == pytest.approx(np.sqrt(G * 2.05 / 1.7))
        assert abs(np.dot(rp, rv)) < 1e-12
        L = np.cross(rp, rv)
        tilt = np.arccos(L[2] / np.linalg.norm(L))
        assert tilt == pytest.approx(incl, abs=1e-12)

    def test_retrograde_flips_angular_momentum(self):
        parent = CelestialBody("P", 1.0, (0, 0, 0), (0, 0, 0))
        pro = CelestialBody.from_circular_orbit("a", 1e-3, parent, 1.0)
        ret = CelestialBody.from_circular_orbit("b", 1e-3, parent, 1.0, retrograde=True)
        assert np.allclose(np.array(pro.velocity), -np.array(ret.velocity))
        assert np.cross(pro.position, pro.velocity)[2] > 0 > np.cross(ret.position, ret.velocity)[2]

    def test_circular_orbit_validation_and_flags(self):
        parent = CelestialBody("P", 1.0, (0, 0, 0), (0, 0, 0))
        with pytest.raises(ValueError, match="radius"):
            CelestialBody.from_circular_orbit("a", 1e-3, parent, 0.0)
        assert not CelestialBody.from_circular_orbit("a", 1e-3, parent, 1.0).is_intruder

    def test_flyby(self):
        b = CelestialBody.from_flyby("R", 5.0, (-10, 0, 0), (0, 0, 0), speed=3.0)
        assert b.is_intruder and np.allclose(b.velocity, (3.0, 0, 0)) and b.position == (-10, 0, 0)
        b2 = CelestialBody.from_flyby("R", 5.0, (1, 2, 3), (4, 6, 3), speed=10.0)
        assert np.linalg.norm(b2.velocity) == pytest.approx(10.0)
        assert np.allclose(np.array(b2.velocity) / 10.0, np.array([3, 4, 0]) / 5.0)
        with pytest.raises(ValueError, match="speed"):
            CelestialBody.from_flyby("R", 1.0, (0, 0, 0), (1, 0, 0), speed=0.0)
        with pytest.raises(ValueError, match="distinct"):
            CelestialBody.from_flyby("R", 1.0, (1, 1, 1), (1, 1, 1), speed=1.0)


class TestSystemBuilder:
    def base(self):
        return SystemBuilder().add_body("Sun", 1.0, (0, 0, 0), (0, 0, 0)).add_orbiter("Earth", 3e-6, "Sun", 1.0)

    def test_duplicates_missing_parent_and_min_bodies(self):
        b = self.base()
        with pytest.raises(ValueError, match="Duplicate"):
            b.add_body("Sun", 1.0, (0, 0, 0), (0, 0, 0))
        with pytest.raises(KeyError, match="Parent"):
            b.add_orbiter("X", 1e-6, "Nope", 1.0)
        with pytest.raises(ValueError, match="at least 2"):
            SystemBuilder().add_body("A", 1.0, (0, 0, 0), (0, 0, 0)).build()
        assert SystemBuilder().remove("ghost").shift_to_barycenter() is not None

    def test_chaining_order_and_remove(self):
        b = self.base().add_body("Mars", 3e-7, (1.5, 0, 0), (0, 5, 0)).remove("Earth")
        assert [x.name for x in b.build()] == ["Sun", "Mars"]

    def test_orbiter_speed_uses_builder_gravitational_constant(self):
        b = SystemBuilder(gravitational_constant=1.0).add_body("S", 1.0, (0, 0, 0), (0, 0, 0)).add_orbiter("P", 0.0 + 1e-9, "S", 2.0)
        assert np.linalg.norm(b.build()[1].velocity) == pytest.approx(np.sqrt(1.0 * (1 + 1e-9) / 2.0))

    def test_shift_to_barycenter(self):
        bodies = (SystemBuilder().add_body("A", 3.0, (1, 2, 3), (0.1, 0.2, 0.3), color="#111111", marker_size=9.0)
                  .add_body("B", 1.0, (5, -2, 0), (-0.3, 0.1, 0.0), is_intruder=True)
                  .add_body("C", 2.0, (-3, 3, 1), (0.0, 0.0, 0.5)))
        orig = bodies.build()
        shifted = bodies.shift_to_barycenter().build()
        m = np.array([b.mass for b in shifted])
        assert np.allclose((m[:, None] * np.array([b.position for b in shifted])).sum(0), 0, atol=1e-12)
        assert np.allclose((m[:, None] * np.array([b.velocity for b in shifted])).sum(0), 0, atol=1e-12)
        # relative geometry, identity and metadata unchanged
        for i in range(3):
            assert shifted[i].name == orig[i].name and shifted[i].mass == orig[i].mass
            assert shifted[i].color == orig[i].color and shifted[i].marker_size == orig[i].marker_size
            assert shifted[i].is_intruder == orig[i].is_intruder
        d0 = np.array(orig[0].position) - orig[1].position
        d1 = np.array(shifted[0].position) - shifted[1].position
        assert np.allclose(d0, d1)
        again = bodies.shift_to_barycenter().build()
        assert all(np.allclose(a.position, b.position, atol=1e-12) for a, b in zip(shifted, again))

    def test_dict_roundtrip_preserves_everything_and_resolves_orbiters(self):
        b = self.base().add(CelestialBody.from_flyby("R", 2.0, (-9, 0, 0), (0, 0, 0), speed=5.0))
        spec = b.to_dict()
        assert {x["kind"] for x in spec["bodies"]} == {"body"}
        again = SystemBuilder.from_dict(spec).build()
        assert again == b.build()

    def test_from_dict_kinds_json_sources_and_errors(self, tmp_path):
        spec = {
            "gravitational_constant": 39.0,
            "shift_to_barycenter": True,
            "bodies": [
                {"kind": "body", "name": "S", "mass": 1.0, "position": [0, 0, 0], "velocity": [0, 0, 0]},
                {"kind": "orbiter", "name": "P", "mass": 1e-5, "around": "S", "radius": 1.0, "phase_rad": 0.5},
                {"kind": "flyby", "name": "F", "mass": 1.0, "start_position": [-9, 0, 0], "target_point": [0, 0, 0], "speed": 2.0},
            ],
        }
        built = SystemBuilder.from_dict(spec)
        assert built.gravitational_constant == 39.0
        bodies = built.build()
        assert [b.name for b in bodies] == ["S", "P", "F"] and bodies[2].is_intruder
        m = np.array([b.mass for b in bodies])
        assert np.allclose((m[:, None] * np.array([b.velocity for b in bodies])).sum(0), 0, atol=1e-12)
        raw = json.dumps(spec)
        p = _write(tmp_path / "s.json", raw)
        for src in (raw, str(p), p):
            assert SystemBuilder.from_json(src).build() == bodies
        out = tmp_path / "o.json"
        built.to_json(out)
        assert json.loads(out.read_text())["gravitational_constant"] == 39.0
        for bad, exc in [({"bodies": []}, ValueError), ({}, ValueError), ({"bodies": [5]}, ValueError),
                         ({"bodies": [{"kind": "ufo", "name": "x", "mass": 1}]}, ValueError)]:
            with pytest.raises(exc):
                SystemBuilder.from_dict(bad)
        with pytest.raises(ValueError, match="object"):
            SystemBuilder.from_json(_write(tmp_path / "l.json", "[1,2]"))


class TestPresets:
    def test_solar_system_contents_and_kepler_consistency(self):
        s = build_solar_system()
        names = [b.name for b in s]
        assert names == ["Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
        assert s[3].velocity == (0.0, 2 * np.pi, 0.0)
        for b in s[1:4] + s[5:]:
            a = b.position[0]
            assert np.linalg.norm(b.velocity) == pytest.approx(np.sqrt(G / a), rel=0.012), b.name
        moon_rel = np.array(s[4].velocity) - np.array(s[3].velocity)
        assert np.linalg.norm(moon_rel) == pytest.approx(np.sqrt(G * s[3].mass / 0.00257), rel=0.02)

    def test_overrides_rogue_and_extras(self):
        rogue = make_rogue_star(mass=7.0)
        extra = CelestialBody("Probe", 1e-12, (3, 0, 0), (0, 3, 0))
        s = build_solar_system(rogue_star=rogue, mass_overrides={"Jupiter": 1.0}, extra_bodies=[extra])
        assert s[-2] is rogue and s[-1] is extra and rogue.is_intruder and rogue.mass == 7.0
        assert {b.name: b.mass for b in s}["Jupiter"] == 1.0
        assert {b.name: b.mass for b in s}["Saturn"] == pytest.approx(2.857e-4)
        assert len(s) == 12

    def test_solar_system_short_run_keeps_inner_planets_bound(self):
        res = NBodySimulator(build_solar_system(), SimulationConfig(years=1.0, dt=1e-3, record_interval=20)).run()
        for name, a in [("Mercury", 0.387), ("Venus", 0.723), ("Earth", 1.0), ("Mars", 1.524)]:
            r = np.linalg.norm(res.relative_trajectory(name, "Sun"), axis=1)
            assert 0.9 * a < r.min() and r.max() < 1.1 * a
        assert res.energy_drift_pct < 1e-4


SCENARIO_SPEC = {
    "shift_to_barycenter": True,
    "gravitational_constant": 39.5,
    "simulation": {"years": 0.3, "dt": 0.002, "record_interval": 3, "softening_length": 2e-5},
    "vacuum": {"u": list(U_SMALL), "q": list(Q_SMALL), "calibrate_isotropy": False},
    "bodies": [
        {"kind": "body", "name": "Star", "mass": 1.0, "position": [0, 0, 0], "velocity": [0, 0, 0]},
        {"kind": "orbiter", "name": "Planet", "mass": 1e-5, "around": "Star", "radius": 1.0},
    ],
}


class TestScenarioJSON:
    SPEC = SCENARIO_SPEC

    def test_load_dict_maps_every_field(self):
        bodies, cfg = load_scenario_dict(self.SPEC)
        assert cfg.years == 0.3 and cfg.dt == 0.002 and cfg.record_interval == 3
        assert cfg.softening_length == 2e-5 and cfg.gravitational_constant == 39.5
        assert cfg.u_state == tuple(float(x) for x in U_SMALL) and cfg.calibrate_isotropy is False
        m = np.array([b.mass for b in bodies])
        assert np.allclose((m[:, None] * np.array([b.velocity for b in bodies])).sum(0), 0, atol=1e-12)
        # orbiter speed must use the scenario's G
        rel_v = np.linalg.norm(np.array(bodies[1].velocity) - np.array(bodies[0].velocity))
        assert rel_v == pytest.approx(np.sqrt(39.5 * (1 + 1e-5) / 1.0), rel=1e-9)

    def test_defaults_when_sections_missing(self):
        _, cfg = load_scenario_dict({"bodies": self.SPEC["bodies"]})
        assert (cfg.years, cfg.dt, cfg.record_interval, cfg.softening_length) == (12.0, 0.0005, 10, 1e-5)
        assert cfg.vacuum is None and cfg.u_state == DEF.u_state

    def test_g_can_live_in_simulation_section(self):
        spec = {"simulation": {"gravitational_constant": 7.0}, "bodies": self.SPEC["bodies"]}
        assert load_scenario_dict(spec)[1].gravitational_constant == 7.0

    @pytest.mark.parametrize("bad", [[], "x", {"bodies": None}, {"bodies": []},
                                     {"simulation": 3, "bodies": SCENARIO_SPEC["bodies"]},
                                     {"vacuum": 3, "bodies": SCENARIO_SPEC["bodies"]}])
    def test_invalid_scenarios_raise_valueerror(self, bad):
        with pytest.raises(ValueError):
            load_scenario_dict(bad)  # type: ignore[arg-type]

    def test_save_load_roundtrip_is_exact_for_bodies_and_config(self, tmp_path):
        bodies, cfg = load_scenario_dict(self.SPEC)
        p = save_scenario_json(tmp_path / "deep" / "dir" / "s.json", bodies, cfg)
        assert p.exists()
        bodies2, cfg2 = load_scenario_json(p)
        assert bodies2 == bodies and cfg2 == cfg
        for src in (str(p), p, p.read_text()):
            assert load_scenario_json(src)[0] == bodies

    def test_save_without_vacuum_embeds_default_vacuum(self, tmp_path):
        bodies = two_body()
        cfg = SimulationConfig(years=0.1, dt=0.001)
        p = save_scenario_json(tmp_path / "s.json", bodies, cfg)
        data = json.loads(p.read_text())
        assert data["vacuum"]["u"] == list(DEF.u_state) and data["vacuum"]["calibrate_isotropy"] is True
        _, cfg2 = load_scenario_json(p)
        assert cfg2.u_state == cfg.u_state and cfg2.q_state == cfg.q_state and cfg2.dt == 0.001

    def test_loaded_scenario_actually_simulates_identically(self, tmp_path):
        bodies, cfg = load_scenario_dict({**self.SPEC, "simulation": {"years": 0.02, "dt": 0.001, "record_interval": 1}})
        r1 = NBodySimulator(bodies, cfg).run()
        b2, c2 = load_scenario_json(save_scenario_json(tmp_path / "s.json", bodies, cfg))
        r2 = NBodySimulator(b2, c2).run()
        assert np.array_equal(r1.trajectories["Planet"], r2.trajectories["Planet"])


# =============================================================================
# 6. VISUALISATION / VIDEO
# =============================================================================
class TestVisualisation:
    def teardown_method(self):
        plt.close("all")

    def test_dashboard_2d(self, small_result, tmp_path):
        out = tmp_path / "d.png"
        fig = SimulationVisualizer.plot_dashboard_2d(small_result, center_body="Sun", save_path=str(out))
        assert len(fig.axes) == 3 and out.stat().st_size > 1000
        assert len(SimulationVisualizer.plot_dashboard_2d(small_result, center_body="Nope").axes) == 3
        assert len(SimulationVisualizer.plot_dashboard_2d(small_result, center_body=None).axes) == 3

    def test_3d_matplotlib_and_plotly(self, small_result, tmp_path):
        out = tmp_path / "p.png"
        fig = SimulationVisualizer.plot_3d_matplotlib(small_result, save_path=str(out))
        assert out.stat().st_size > 1000 and len(fig.axes) == 1
        html = tmp_path / "p.html"
        pf = SimulationVisualizer.plot_3d_plotly(small_result, save_html=str(html))
        names = " ".join(t.name for t in pf.data if t.name)
        assert all(b.name in names for b in small_result.bodies)
        assert html.stat().st_size > 1000 and "plotly" in html.read_text().lower()

    def test_plotly_trace_data_equals_trajectories(self, small_result):
        pf = SimulationVisualizer.plot_3d_plotly(small_result)
        first = next(t for t in pf.data if t.name and t.name.startswith("Earth"))
        assert np.allclose(first.x, small_result.trajectories["Earth"][:, 0])
        assert np.allclose(first.z, small_result.trajectories["Earth"][:, 2])


class TestVideoExporter:
    def test_parameter_validation(self, small_result):
        with pytest.raises(ValueError):
            SimulationVideoExporter(small_result, fps=0)
        with pytest.raises(ValueError):
            SimulationVideoExporter(small_result, dpi=10)

    @pytest.mark.parametrize("total,mx", [(5, 10), (10, 10), (1000, 300), (1001, 7), (7, 3), (2, 2)])
    def test_sample_indices_properties(self, total, mx):
        idx = SimulationVideoExporter._sample_indices(total, mx)
        assert idx[0] == 0 and idx[-1] == total - 1
        assert (len(idx) <= mx) if total > mx else (len(idx) == total)
        assert np.all(np.diff(idx) > 0) and idx.dtype.kind == "i"

    def test_center_body_makes_center_stationary_at_origin(self, small_result):
        ex = SimulationVideoExporter(small_result)
        rel = ex._trajectories("Sun")
        assert np.allclose(rel["Sun"], 0.0)
        assert np.allclose(rel["Earth"], small_result.relative_trajectory("Earth", "Sun"))
        assert ex._trajectories("Unknown").keys() == small_result.trajectories.keys()
        assert np.array_equal(ex._trajectories(None)["Earth"], small_result.trajectories["Earth"])

    def test_missing_ffmpeg_raises_clear_error(self, small_result, monkeypatch, tmp_path):
        monkeypatch.setattr(shutil, "which", lambda *_: None)
        with pytest.raises(RuntimeError, match="ffmpeg"):
            SimulationVideoExporter(small_result, fps=5, dpi=60).export_2d_mp4(tmp_path / "a.mp4", max_frames=3)
        plt.close("all")

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    @pytest.mark.parametrize("kind", ["2d", "3d"])
    def test_real_mp4_export(self, small_result, tmp_path, kind):
        ex = SimulationVideoExporter(small_result, fps=5, dpi=60)
        out = tmp_path / f"{kind}.mp4"
        res = ex.export_2d_mp4(out, max_frames=4, center_body="Sun") if kind == "2d" else ex.export_3d_mp4(out, max_frames=4)
        assert Path(res) == out and out.stat().st_size > 500
        plt.close("all")


# =============================================================================
# 7. CUDA  (auto-skipped without GPU/CuPy; fallback path tested when absent)
# =============================================================================
@no_cuda_only
class TestCudaFallback:
    def test_strict_mode_raises_without_cuda(self):
        with pytest.raises(RuntimeError, match="CUDA"):
            CudaNBodySimulator(solar_like(), SimulationConfig(), fallback_to_cpu=False)

    def test_fallback_matches_cpu_exactly(self):
        cfg = SimulationConfig(years=0.05, dt=1e-3, record_interval=5, u_state=U_BIG, q_state=Q_BIG)
        a = CudaNBodySimulator(solar_like(), cfg).run()
        b = NBodySimulator(solar_like(), cfg).run()
        assert np.array_equal(a.energies, b.energies) and np.array_equal(a.trajectories["Earth"], b.trajectories["Earth"])

    def test_law_fallback_matches_cpu_law(self):
        pos, m = rand_system(n=40, seed=1)
        gpu = CudaNonAssociativeGravityLaw(G, SOFT, U_BIG, Q_BIG, True)
        a1, U1 = gpu.all_pairs_accelerations_and_potential(pos, m)
        a2, U2 = make_law(U_BIG, Q_BIG).all_pairs_accelerations_and_potential(pos, m)
        assert np.allclose(a1, a2, rtol=1e-13) and U1 == pytest.approx(U2, rel=1e-13)


@needs_cuda
class TestCudaParity:
    @pytest.mark.parametrize("name", list(VACUA))
    @pytest.mark.parametrize("block", [32, 64, 128, 256])
    @pytest.mark.parametrize("n", [2, 31, 129, 300])
    def test_law_matches_cpu(self, name, block, n):
        u, q = VACUA[name]
        gpu = CudaNonAssociativeGravityLaw(G, SOFT, u, q, True, block_size=block, fallback_to_cpu=False)
        pos, m = rand_system(n=n, seed=n)
        if n > 2:
            pos[1] = pos[0] + np.array([2e-6, -1e-6, 1e-6])  # softened pair
        a_c, p_c = make_law(u, q).all_pairs_accelerations_and_potential(pos, m)
        a_g, p_g = gpu.all_pairs_accelerations_and_potential(pos, m)
        assert np.allclose(a_c, a_g, rtol=1e-9, atol=1e-10 * np.abs(a_c).max()) and p_g == pytest.approx(p_c, rel=1e-10)

    @pytest.mark.parametrize("name", list(VACUA))
    def test_gpu_total_force_is_zero(self, name):
        u, q = VACUA[name]
        gpu = CudaNonAssociativeGravityLaw(G, SOFT, u, q, True, fallback_to_cpu=False)
        pos, m = rand_system(n=200, seed=3)
        a, _ = gpu.all_pairs_accelerations_and_potential(pos, m)
        F = m[:, None] * a
        assert np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1)) < 1e-10

    @pytest.mark.parametrize("name", list(VACUA))
    def test_simulator_matches_cpu_and_conserves_momentum(self, name):
        u, q = VACUA[name]
        cfg = SimulationConfig(years=0.2, dt=1e-3, record_interval=10, u_state=u, q_state=q)
        cpu = NBodySimulator(two_body(1000.0, 1.0, 2.0, 0.5), cfg).run()
        gpu_sim = CudaNBodySimulator(two_body(1000.0, 1.0, 2.0, 0.5), cfg, fallback_to_cpu=False)
        gpu = gpu_sim.run()
        assert np.allclose(gpu.energies, cpu.energies, rtol=1e-10, atol=1e-10)
        for k in cpu.trajectories:
            assert np.allclose(gpu.trajectories[k], cpu.trajectories[k], rtol=1e-10, atol=1e-10)
        v = gpu_sim.d_vel.get()
        mass = gpu_sim.d_mass.get()
        assert np.linalg.norm((mass[:, None] * v).sum(0) - np.array([0.0, 0.5, 0.0])) < 1e-9

    def test_gpu_energy_matches_cpu_energy_at_same_state(self):
        cfg = SimulationConfig(u_state=U_BIG, q_state=Q_BIG)
        cpu = NBodySimulator(solar_like(), cfg)
        gpu = CudaNBodySimulator(solar_like(), cfg, fallback_to_cpu=False)
        assert gpu.total_energy() == pytest.approx(cpu.total_energy(), rel=1e-11)
        for _ in range(50):
            cpu.step(1e-3)
            gpu.step(1e-3)
        assert gpu.total_energy() == pytest.approx(cpu.total_energy(), rel=1e-10)

    def test_validation_matches_cpu_simulator(self):
        with pytest.raises(ValueError):
            CudaNBodySimulator(solar_like()[:1], SimulationConfig())
        with pytest.raises(ValueError):
            CudaNBodySimulator([solar_like()[0]] * 2, SimulationConfig())


# =============================================================================
# 8. PROJECT METADATA / SHIPPED EXAMPLES
# =============================================================================
class TestProject:
    def test_all_exports_resolve(self):
        import octonion_nbody as pkg
        assert all(hasattr(pkg, n) for n in pkg.__all__)

    def test_version_consistent_between_pyproject_and_citation(self):
        py, cff = REPO_ROOT / "pyproject.toml", REPO_ROOT / "citation.cff"
        if not (py.exists() and cff.exists()):
            pytest.skip("metadata files not present")
        v1 = re.search(r'^version\s*=\s*"([^"]+)"', py.read_text(), re.M).group(1)
        v2 = re.search(r'^version:\s*"?([^"\n]+)"?', cff.read_text(), re.M).group(1)
        assert v1 == v2

    @pytest.mark.parametrize("path", ["systems/binary_flyby.json", "scenarios/custom_vacuum_rosette.json", "vacuums/my_rosette.json"])
    def test_shipped_json_examples_load(self, path):
        p = REPO_ROOT / path
        if not p.exists():
            pytest.skip(f"{path} not present")
        if path.startswith("systems"):
            assert len(SystemBuilder.from_json(p).build()) >= 2
        elif path.startswith("scenarios"):
            bodies, cfg = load_scenario_json(p)
            sim = NBodySimulator(bodies, SimulationConfig(years=0.01, dt=cfg.dt, vacuum=cfg.vacuum))
            for _ in range(20):
                sim.step(cfg.dt)
            assert np.all(np.isfinite(sim.positions))
        else:
            assert AlgebraicVacuum.from_json(p).u is not None


# =============================================================================
# 9. VALIDATION & HYGIENE
# =============================================================================
class TestValidationAndHygiene:
    def test_stale_old_pairs_method_removed(self):
        assert not hasattr(NonAssociativeGravityLaw, "all_pairs_accelerations_and_potential_old")

    @pytest.mark.parametrize("bad", [(0,) * 8, (1, 2, 3), (1, float("nan")) + (0,) * 6, (1, float("inf")) + (0,) * 6])
    @pytest.mark.parametrize("which", ["u", "q"])
    def test_bad_vacuum_vectors_give_clear_valueerror(self, bad, which):
        u, q = (bad, DEF.q_state) if which == "u" else (DEF.u_state, bad)
        with pytest.raises(ValueError, match=rf"{which}_state"):
            NonAssociativeGravityLaw(G, SOFT, u, q, True)

    @pytest.mark.parametrize("calibrate", [True, False])
    def test_degenerate_commuting_vacuum_is_rejected(self, calibrate):
        """u, q with commuting quaternionic parts make [E,u,q] vanish: that would silently mean no gravity."""
        with pytest.raises(ValueError, match="(?i)degenerate"):
            NonAssociativeGravityLaw(G, SOFT, (1, 1, 0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0, 0, 0), calibrate)

    @pytest.mark.parametrize("soft", [0.0, -1e-5, float("nan"), float("inf")])
    def test_bad_softening_rejected_everywhere(self, soft):
        with pytest.raises(ValueError, match="softening_length"):
            SimulationConfig(softening_length=soft)
        with pytest.raises(ValueError, match="softening_length"):
            NonAssociativeGravityLaw(G, soft, DEF.u_state, DEF.q_state, True)

    def test_tiny_positive_softening_is_still_accepted_and_finite(self):
        cfg = SimulationConfig(softening_length=1e-12)
        a, U = NonAssociativeGravityLaw(G, cfg.softening_length, cfg.u_state, cfg.q_state, True) \
            .all_pairs_accelerations_and_potential(np.array([[0, 0, 0], [1.0, 0, 0]]), np.array([1.0, 1.0]))
        assert np.all(np.isfinite(a)) and np.isfinite(U)

    @pytest.mark.parametrize("args", [(float("nan"), (0, 0, 0), (0, 0, 0)), (1.0, (0, 0, float("nan")), (0, 0, 0)),
                                      (1.0, (0, 0, 0), (float("inf"), 0, 0)), (float("inf"), (0, 0, 0), (0, 0, 0))])
    def test_celestial_body_rejects_non_finite_values(self, args):
        with pytest.raises(ValueError, match="non-finite"):
            CelestialBody("x", *args)

    @pytest.mark.parametrize("block", [0, 16, 24, 31, 2048])
    def test_cuda_block_size_out_of_range_rejected(self, block):
        """Kernel loads 24 matrix entries with threads tid<24; tiny blocks would read uninitialised memory."""
        with pytest.raises(ValueError, match="block_size"):
            CudaNonAssociativeGravityLaw(G, SOFT, DEF.u_state, DEF.q_state, True, block_size=block)
        with pytest.raises(ValueError, match="block_size"):
            CudaNBodySimulator(solar_like(), SimulationConfig(), block_size=block)

    @pytest.mark.parametrize("block", [32, 64, 128, 1024])
    def test_cuda_block_size_valid_values_accepted_on_cpu_fallback(self, block):
        if cuda_available():
            pytest.skip("covered by the CUDA parity tests")
        CudaNonAssociativeGravityLaw(G, SOFT, DEF.u_state, DEF.q_state, True, block_size=block)
        CudaNBodySimulator(solar_like(), SimulationConfig(), block_size=block)

    def test_simulation_config_has_single_post_init(self):
        assert inspect.getsource(SimulationConfig).count("def __post_init__") == 1

    def test_no_dead_triple_quoted_code_blocks_in_simulator(self):
        import octonion_nbody.simulator as sim_mod
        src = inspect.getsource(sim_mod)
        assert not re.search(r'"""def ', src)

    def test_citation_url_is_well_formed(self):
        cff = REPO_ROOT / "citation.cff"
        if not cff.exists():
            pytest.skip("citation.cff not present")
        m = re.search(r'^url:\s*"?([^"\n]+)"?', cff.read_text(), re.M)
        assert m and re.fullmatch(r"https://[A-Za-z0-9./_-]+", m.group(1)), m.group(1) if m else "no url"


# =============================================================================
# 10. CLOSED-FORM MULTIPLIER / OFFSET LENGTH SCALE / ANISOTROPY / ENERGY CACHE
# =============================================================================
import gc  # noqa: E402
import weakref  # noqa: E402

from octonion_nbody import cd_multiply_indices  # noqa: E402


class TestClosedFormMultiplier:
    @pytest.mark.parametrize("n", [8, 16, 64, 256, 512])
    def test_exhaustive_against_independent_reference(self, n):
        for i in range(n):
            for j in range(n):
                assert cd_multiply_indices(i, j) == cd_basis(i, j, n)

    def test_random_pairs_up_to_dimension_2_pow_40(self):
        rng = np.random.default_rng(0)
        for _ in range(5000):
            bits = int(rng.integers(1, 41))
            n = 1 << bits
            i, j = (int(rng.integers(0, n)) for _ in range(2))
            assert cd_multiply_indices(i, j) == cd_basis(i, j, n)

    def test_numpy_integer_inputs_and_negative_rejection(self):
        assert cd_multiply_indices(np.int64(5), np.int32(3)) == cd_multiply_indices(5, 3)
        with pytest.raises(ValueError):
            cd_multiply_indices(-1, 2)
        with pytest.raises(ValueError):
            cd_multiply_indices(-3, -3)

    def test_multiplier_instances_are_not_kept_alive_by_a_cache(self):
        hm = HolographicMultiplier()
        hm.multiply(5, 9)
        ref = weakref.ref(hm)
        del hm
        gc.collect()
        assert ref() is None

    def test_constructing_a_multiplier_does_not_touch_other_instances(self):
        a = HolographicMultiplier()
        before = [a.multiply(i, j) for i in range(16) for j in range(16)]
        HolographicMultiplier()
        assert before == [a.multiply(i, j) for i in range(16) for j in range(16)]

    def test_legacy_arguments_warn_but_default_does_not(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            HolographicMultiplier()
            HolographicMultiplier(mode="recursive")
        with pytest.warns(DeprecationWarning):
            HolographicMultiplier(cache_size=5)
        with pytest.warns(DeprecationWarning):
            HolographicMultiplier(mode="iterative")

    def test_get_cell_alias_still_works_and_checks_range(self):
        hm = HolographicMultiplier()
        assert hm.get_cell_holographic_cached(3, 5, 6) == cd_multiply_indices(5, 6)
        with pytest.raises(ValueError):
            hm.get_cell_holographic_cached(2, 5, 6)

    def test_octonion_algebra_uses_structure_tensor_consistent_with_multiplier(self):
        alg = OctonionAlgebra()
        for i in range(8):
            for j in range(8):
                sign, idx = cd_multiply_indices(i, j)
                assert alg._structure[i, j, idx] == sign
                assert np.count_nonzero(alg._structure[i, j]) == 1


OFFSET_SCALES = [1e3, 0.05]


class TestOffsetLengthScale:
    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_scale_rejected_everywhere(self, bad):
        with pytest.raises(ValueError, match="offset_length_scale"):
            NonAssociativeGravityLaw(G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=bad)
        with pytest.raises(ValueError, match="offset_length_scale"):
            SimulationConfig(offset_length_scale=bad)
        with pytest.raises(ValueError, match="offset_length_scale"):
            AlgebraicVacuum(OctonionState(U_BIG), OctonionState(Q_BIG), offset_length_scale=bad)

    @pytest.mark.parametrize("ell", OFFSET_SCALES)
    def test_zero_offset_vacuum_is_unaffected_and_newtonian(self, ell):
        pos, m = rand_system(n=6, seed=21)
        a, U = NonAssociativeGravityLaw(G, SOFT, DEF.u_state, DEF.q_state, True, offset_length_scale=ell) \
            .all_pairs_accelerations_and_potential(pos, m)
        a_n, U_n = newtonian(pos, m)
        assert np.allclose(a, a_n, rtol=1e-12) and U == pytest.approx(U_n, rel=1e-12)

    @pytest.mark.parametrize("name", list(OCT_VACUA))
    @pytest.mark.parametrize("ell", OFFSET_SCALES)
    def test_force_is_proportional_to_mass_product(self, name, ell):
        law = NonAssociativeGravityLaw(G, SOFT, *OCT_VACUA[name], True, offset_length_scale=ell)

        def force(mi, mj):
            pos = np.array([[0.0, 0, 0], [1.3, 0.4, -0.7]])
            a, _ = law.all_pairs_accelerations_and_potential(pos, np.array([mi, mj]))
            return a[0] * mi

        base = force(0.3, 2e-3)
        assert np.allclose(force(3.0, 2e-3), 10.0 * base, rtol=1e-10)
        assert np.allclose(force(0.3, 2e-2), 10.0 * base, rtol=1e-10)

    @pytest.mark.parametrize("name", list(OCT_VACUA))
    def test_mass_unit_invariance_only_with_offset_scale(self, name):
        """Same physical system, masses in another unit (m -> k m, G -> G/k): identical accelerations."""
        pos, m = rand_system(n=5, seed=22)
        m = m * 1e-5  # light bodies: the offset matters (heavy ones stay Newtonian either way)
        k = 1e3

        def acc(ell, kk):
            law = NonAssociativeGravityLaw(G / kk, SOFT, *OCT_VACUA[name], True, offset_length_scale=ell)
            return law.all_pairs_accelerations_and_potential(pos, m * kk)[0]

        assert np.allclose(acc(0.05, 1.0), acc(0.05, k), rtol=1e-9, atol=0.0)
        # default (absolute offset) mode is unit-dependent; atol=0 because these accelerations are tiny
        assert not np.allclose(acc(None, 1.0), acc(None, k), rtol=1e-3, atol=0.0)

    def test_default_offset_mode_breaks_force_proportionality_documented(self):
        law = make_law(*OCT_VACUA["small"])

        def ratio(mi, mj):
            pos = np.array([[0.0, 0, 0], [30.0, 0, 0]])
            a, _ = law.all_pairs_accelerations_and_potential(pos, np.array([mi, mj]))
            return np.linalg.norm(a[0]) * mi / (G * mi * mj / 900.0)

        assert ratio(1.0, 1.0) == pytest.approx(1.0, rel=1e-6)   # heavy pair: Newtonian
        assert ratio(1.0, 3e-6) < 0.7                              # light pair: offset-dominated

    @pytest.mark.parametrize("name", list(OCT_VACUA))
    @pytest.mark.parametrize("ell", OFFSET_SCALES)
    def test_symmetry_gradient_and_scalar_reference(self, name, ell):
        law = NonAssociativeGravityLaw(G, SOFT, *OCT_VACUA[name], True, offset_length_scale=ell)
        pos, m = rand_system(n=3, seed=23)
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        F = a * m[:, None]
        assert np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1)) < 1e-12
        # larger step: the scaled potential carries a big constant offset, so tiny steps lose precision
        num = fd_force(law, pos, m, h=2e-5)
        assert np.max(np.abs(F - num)) / np.max(np.abs(num)) < 1e-6
        pos, m = rand_system(n=6, seed=24)
        pos[1] = pos[0] + np.array([2e-6, -1e-6, 1e-6])  # softened pair
        a_vec, U_vec = law.all_pairs_accelerations_and_potential(pos, m)
        a_ref = np.zeros_like(pos)
        U_ref = 0.0
        for i in range(6):
            for j in range(i + 1, 6):
                leak, g = law.pair_leakage_and_gradient(pos[i] - pos[j], m[i], m[j])
                U_ref -= leak
                a_ref[i] += g / m[i]
                a_ref[j] -= g / m[j]
        assert np.allclose(a_vec, a_ref, rtol=1e-9, atol=1e-9 * np.abs(a_vec).max())
        assert U_vec == pytest.approx(U_ref, rel=1e-12)

    def test_long_range_exponent_is_minus_three_beyond_crossover(self):
        law = NonAssociativeGravityLaw(G, SOFT, *VACUA["big"], True, offset_length_scale=1e3)

        def f(r):
            a, _ = law.all_pairs_accelerations_and_potential(np.array([[0.0, 0, 0], [r, 0, 0]]), np.array([1.0, 1.0]))
            return np.linalg.norm(a[0])

        slope = lambda r: np.log(f(1.01 * r) / f(r)) / np.log(1.01)
        assert slope(0.1) == pytest.approx(-2.0, abs=0.01)
        assert slope(1e5) == pytest.approx(-3.0, abs=0.01)

    def test_vacuum_json_roundtrip_and_backward_compatible_dict(self, tmp_path):
        plain = AlgebraicVacuum(OctonionState(U_BIG), OctonionState(Q_BIG))
        assert "offset_length_scale" not in plain.to_dict()
        scaled = AlgebraicVacuum(OctonionState(U_BIG), OctonionState(Q_BIG), offset_length_scale=2.5)
        assert scaled.to_dict()["offset_length_scale"] == 2.5
        assert AlgebraicVacuum.from_dict(scaled.to_dict()) == scaled
        assert AlgebraicVacuum.from_json(scaled.to_json()) == scaled
        assert AlgebraicVacuum.weak_octonionic(offset_length_scale=4.0).offset_length_scale == 4.0

    def test_config_takes_scale_from_vacuum_and_scenario_roundtrips(self, tmp_path):
        vac = AlgebraicVacuum(OctonionState(U_BIG), OctonionState(Q_BIG), offset_length_scale=7.0)
        cfg = SimulationConfig(years=0.1, dt=1e-3, vacuum=vac)
        assert cfg.offset_length_scale == 7.0
        p = save_scenario_json(tmp_path / "s.json", two_body(), cfg)
        _, cfg2 = load_scenario_json(p)
        assert cfg2.offset_length_scale == 7.0 and cfg2 == cfg
        _, plain = load_scenario_json(save_scenario_json(tmp_path / "t.json", two_body(), SimulationConfig(years=0.1, dt=1e-3)))
        assert plain.offset_length_scale is None

    def test_simulator_uses_the_configured_scale(self):
        cfg = SimulationConfig(u_state=U_BIG, q_state=Q_BIG, offset_length_scale=0.05)
        assert NBodySimulator(solar_like(), cfg).force_law.offset_length_scale == 0.05
        assert NBodySimulator(solar_like(), SimulationConfig(u_state=U_BIG, q_state=Q_BIG)).force_law.offset_length_scale is None

    def test_scaled_mode_conserves_momentum_and_has_second_order_energy(self):
        errs = []
        for dt in (4e-4, 2e-4, 1e-4):
            bodies = [CelestialBody("C", 1.0, (0, 0, 0), (0.001, 0, 0)),
                      CelestialBody("O", 0.01, (1.0, 0, 0), (0, 2 * np.pi * 0.85, 0))]
            cfg = SimulationConfig(years=1.0, dt=dt, record_interval=10, u_state=U_BIG, q_state=Q_BIG, offset_length_scale=1e3)
            sim = NBodySimulator(bodies, cfg)
            p0 = momentum(sim)
            e = sim.run().energies
            assert np.linalg.norm(momentum(sim) - p0) < 1e-12
            errs.append((e.max() - e.min()) / abs(e.mean()))
        assert all(3.5 < errs[i] / errs[i + 1] < 4.5 for i in range(2)), errs

    @needs_cuda
    @pytest.mark.parametrize("name", list(OCT_VACUA))
    @pytest.mark.parametrize("ell", OFFSET_SCALES)
    def test_cuda_matches_cpu_with_offset_scale(self, name, ell):
        u, q = OCT_VACUA[name]
        gpu = CudaNonAssociativeGravityLaw(G, SOFT, u, q, True, fallback_to_cpu=False, offset_length_scale=ell)
        cpu = NonAssociativeGravityLaw(G, SOFT, u, q, True, offset_length_scale=ell)
        pos, m = rand_system(n=200, seed=31)
        pos[1] = pos[0] + np.array([2e-6, -1e-6, 1e-6])
        a_c, p_c = cpu.all_pairs_accelerations_and_potential(pos, m)
        a_g, p_g = gpu.all_pairs_accelerations_and_potential(pos, m)
        assert np.allclose(a_c, a_g, rtol=1e-9, atol=1e-10 * np.abs(a_c).max()) and p_g == pytest.approx(p_c, rel=1e-10)

    @needs_cuda
    def test_cuda_simulator_with_offset_scale_matches_cpu(self):
        cfg = SimulationConfig(years=0.05, dt=1e-3, record_interval=5, u_state=U_BIG, q_state=Q_BIG, offset_length_scale=0.05)
        cpu = NBodySimulator(solar_like(), cfg).run()
        gpu = CudaNBodySimulator(solar_like(), cfg, fallback_to_cpu=False).run()
        assert np.allclose(gpu.energies, cpu.energies, rtol=1e-10, atol=1e-10)


class TestAnisotropyDiagnostics:
    def test_default_is_isotropic(self):
        law = make_law()
        assert law.is_isotropic() and law.anisotropy_ratio == pytest.approx(1.0, abs=1e-9)

    def test_big_vacuum_is_anisotropic_even_with_calibration(self):
        law = make_law(*VACUA["big"], calibrate=True)
        assert not law.is_isotropic() and law.anisotropy_ratio > 1.5
        assert np.all(np.diff(law.singular_values) <= 1e-15)  # descending
        assert make_law(*VACUA["big"], calibrate=False).anisotropy_ratio == pytest.approx(law.anisotropy_ratio)


class TestCachedPotentialEnergy:
    def test_recorded_energies_equal_fresh_recomputation(self):
        cfg = SimulationConfig(years=0.03, dt=1e-3, record_interval=1, u_state=U_BIG, q_state=Q_BIG)
        sim = NBodySimulator(solar_like(), cfg)
        ref = NBodySimulator(solar_like(), cfg)
        res = sim.run()
        for k in range(len(res.times)):
            kin = 0.5 * float(np.sum(ref.masses * np.sum(ref.velocities**2, axis=1)))
            _, pot = ref.force_law.all_pairs_accelerations_and_potential(ref.positions, ref.masses)
            assert res.energies[k] == pytest.approx(kin + pot, rel=1e-13)
            if k < len(res.times) - 1:
                ref.step(1e-3)

    def test_total_energy_after_step_does_not_reevaluate_forces(self):
        sim = NBodySimulator(solar_like(), SimulationConfig())
        calls = [0]
        original = sim.force_law.all_pairs_accelerations_and_potential

        def counting(*args, **kwargs):
            calls[0] += 1
            return original(*args, **kwargs)

        sim.force_law.all_pairs_accelerations_and_potential = counting
        sim.step(1e-3)
        after_step = calls[0]
        sim.total_energy()
        sim.total_energy()
        assert calls[0] == after_step

    def test_cache_is_invalidated_when_positions_change_externally(self):
        sim = NBodySimulator(solar_like(), SimulationConfig())
        e0 = sim.total_energy()
        sim.positions[1] += np.array([0.1, 0.0, 0.0])
        _, pot = sim.force_law.all_pairs_accelerations_and_potential(sim.positions, sim.masses)
        kin = 0.5 * float(np.sum(sim.masses * np.sum(sim.velocities**2, axis=1)))
        assert sim.total_energy() == pytest.approx(kin + pot, rel=1e-13) and sim.total_energy() != e0


class TestExtraConfigValidation:
    @pytest.mark.parametrize("kw", [dict(years=float("nan")), dict(years=float("inf")), dict(dt=float("nan")),
                                    dict(dt=float("inf")), dict(gravitational_constant=0.0),
                                    dict(gravitational_constant=-1.0), dict(gravitational_constant=float("nan")),
                                    dict(gravitational_constant=float("inf"))])
    def test_non_finite_or_non_positive_values_rejected(self, kw):
        with pytest.raises(ValueError):
            SimulationConfig(**kw)


class TestCudaLauncherContract:
    """CPU-only guard: the Python launcher must pass exactly what the kernel signature declares."""

    def _kernel_params(self):
        from octonion_nbody.cuda_law import _PAIRWISE_KERNEL_SRC as src

        head = src[src.index("void non_assoc_gravity_kernel(") + len("void non_assoc_gravity_kernel("):]
        head = head[: head.index(") {")]
        head = re.sub(r"//[^\n]*", "", head)
        return [p.strip() for p in head.split(",") if p.strip()]

    @pytest.mark.parametrize("ell", [None, 0.05])
    def test_argument_count_order_and_dtypes_match_kernel_signature(self, ell):
        law = CudaNonAssociativeGravityLaw(G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=ell)
        sentinel = object()
        args = law.kernel_args(sentinel, sentinel, 7, sentinel, sentinel)
        params = self._kernel_params()
        assert len(args) == len(params)
        for arg, decl in zip(args, params):
            if "*" in decl:
                assert arg is sentinel or arg is law._d_gram or arg is law._d_offset_proj or arg is None, decl
            elif re.search(r"\bint\b", decl):
                assert isinstance(arg, np.int32), decl
            else:
                assert isinstance(arg, np.float64), decl

    def test_scaled_flag_and_inverse_length_are_encoded(self):
        plain = CudaNonAssociativeGravityLaw(G, SOFT, U_BIG, Q_BIG, True).kernel_args(None, None, 3, None, None)
        scaled = CudaNonAssociativeGravityLaw(G, SOFT, U_BIG, Q_BIG, True, offset_length_scale=4.0).kernel_args(None, None, 3, None, None)
        assert (plain[5], plain[6]) == (0, 0.0)
        assert (scaled[5], scaled[6]) == (1, 0.25)
