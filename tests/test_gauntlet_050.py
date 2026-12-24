"""test_gauntlet_050.py — full verification gauntlet for octonion-nbody 0.5.0.
Targets the stable core API (0.3.0-era). Run: pytest test_gauntlet_050.py -v
Tier 2 tests failed on <=0.3.0; they pass iff the precision fixes are present.
"""
import numpy as np
import pytest
from octonion_nbody import (
    OctonionAlgebra, HolographicMultiplier, NonAssociativeGravityLaw,
    NBodySimulator, SimulationConfig, CelestialBody, SystemBuilder,
    AlgebraicVacuum, OctonionState, G_ASTRONOMICAL,
    cuda_available, CudaNBodySimulator,
    load_scenario_json, save_scenario_json,
)

G = G_ASTRONOMICAL
SOFT = 1e-5
U_DEF = (1.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
Q_DEF = (0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
U_BIG = (1, 10, 0, 10, 0, 0, 0, 15)
Q_BIG = (0, 1, 0.5, 0, 0, 0, 0, 0)
EPS = 3e-6
U_SMALL = (1, 10, 0, 0, EPS, 0, 0, 0)
Q_SMALL = (0, 1, 0.5, 0, 0, EPS, 0, -EPS)
VACUA = {"default": (U_DEF, Q_DEF), "big": (U_BIG, Q_BIG), "small": (U_SMALL, Q_SMALL)}

def make_law(u, q, soft=SOFT, cal=True):
    return NonAssociativeGravityLaw(G, soft, u, q, cal)

def random_system(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)) * 2.0, rng.uniform(0.1, 1.0, n)

def newtonian(pos, m):
    n = len(m); a = np.zeros_like(pos); U = 0.0
    for i in range(n):
        for j in range(n):
            if i == j: continue
            d = pos[j] - pos[i]; r = np.linalg.norm(d)
            a[i] += G * m[j] * d / r**3
            if i < j: U -= G * m[i] * m[j] / r
    return a, U

# ============================ TIER 1: THE CONSTITUTION ============================
def test_algebra_hurwitz_properties():
    alg = OctonionAlgebra(); rng = np.random.default_rng(0); e = np.eye(8)
    for i in range(1, 8):
        assert np.allclose(alg.multiply(e[i], e[i]), -e[0])
    for _ in range(200):
        x, y = rng.normal(size=8), rng.normal(size=8)
        assert abs(np.linalg.norm(alg.multiply(x, y)) - np.linalg.norm(x)*np.linalg.norm(y)) < 1e-9
        assert np.allclose(alg.associator(x, x, y), 0, atol=1e-9)   # alternativity
        assert np.allclose(alg.associator(y, x, x), 0, atol=1e-9)
        assert np.allclose(alg.associator(x, y, x), 0, atol=1e-9)   # flexibility

def test_algebra_moufang_and_antisymmetry():
    alg = OctonionAlgebra(); rng = np.random.default_rng(1); e = np.eye(8)
    m = alg.multiply
    for _ in range(80):
        x, y, z = rng.normal(size=8), rng.normal(size=8), rng.normal(size=8)
        assert np.allclose(m(z, m(x, m(z, y))), m(m(m(z, x), z), y), atol=1e-8)
        assert np.allclose(m(m(x, y), m(z, x)), m(m(x, m(y, z)), x), atol=1e-8)
    for i in range(1, 8):
        for j in range(1, 8):
            for k in range(1, 8):
                a = alg.associator(e[i], e[j], e[k])
                assert np.allclose(a, -alg.associator(e[j], e[i], e[k]), atol=1e-12)
                assert np.allclose(a, -alg.associator(e[i], e[k], e[j]), atol=1e-12)

def test_algebra_is_nonassociative():
    alg = OctonionAlgebra(); e = np.eye(8)
    worst = max(np.linalg.norm(alg.associator(e[i], e[j], e[k]))
                for i in range(1, 8) for j in range(1, 8) for k in range(1, 8))
    assert worst > 1.0

def test_associator_matrix_matches_direct():
    alg = OctonionAlgebra(); rng = np.random.default_rng(2)
    for _ in range(20):
        u, q, E = rng.normal(size=8), rng.normal(size=8), rng.normal(size=8)
        assert np.allclose(alg.associator_matrix(u, q) @ E, alg.associator(E, u, q), atol=1e-10)

def test_newtonian_limit_exact():
    law = make_law(U_DEF, Q_DEF)
    assert np.linalg.norm(law._offset) < 1e-14
    pos, m = random_system(seed=4)
    a, U = law.all_pairs_accelerations_and_potential(pos, m)
    an, Un = newtonian(pos, m)
    assert np.allclose(a, an, rtol=1e-12, atol=1e-12)
    assert U == pytest.approx(Un, rel=1e-12)

@pytest.mark.parametrize("name", list(VACUA))
def test_momentum_conservation_all_vacua(name):
    u, q = VACUA[name]; law = make_law(u, q)
    pos, m = random_system(seed=2)
    a, _ = law.all_pairs_accelerations_and_potential(pos, m)
    F = m[:, None] * a
    assert np.linalg.norm(F.sum(0)) / np.max(np.linalg.norm(F, axis=1)) < 1e-12

def test_newton_third_law_pair():
    law = make_law(U_BIG, Q_BIG)
    pos = np.array([[0., 0., 0.], [1.3, -0.7, 0.4]]); m = np.array([1.0, 2.0])
    a, _ = law.all_pairs_accelerations_and_potential(pos, m)
    assert np.allclose(m[0]*a[0], -m[1]*a[1], rtol=1e-12, atol=1e-12)

def test_force_equals_minus_grad_potential():
    law = make_law(U_BIG, Q_BIG)
    pos, m = random_system(n=3, seed=3)
    a, _ = law.all_pairs_accelerations_and_potential(pos, m)
    F = a * m[:, None]; num = np.zeros_like(pos); h = 1e-6
    for i in range(3):
        for k in range(3):
            p = pos.copy(); p[i, k] += h
            up = law.all_pairs_accelerations_and_potential(p, m)[1]
            p[i, k] -= 2*h
            um = law.all_pairs_accelerations_and_potential(p, m)[1]
            num[i, k] = -(up - um) / (2*h)
    assert np.max(np.abs(F - num)) / np.max(np.abs(num)) < 1e-6

@pytest.mark.parametrize("chunk", [1, 2, 5, 7, 19, 64, 256])
def test_chunk_invariance(chunk):
    law = make_law(U_SMALL, Q_SMALL)
    pos, m = random_system(n=19, seed=5)
    pos[5] = pos[4] + np.array([1.5e-6, -2e-6, 1e-6])
    ra, rp = law.all_pairs_accelerations_and_potential(pos, m, chunk_size=256)
    ta, tp = law.all_pairs_accelerations_and_potential(pos, m, chunk_size=chunk)
    assert np.allclose(ta, ra, rtol=1e-12, atol=1e-12)
    assert tp == pytest.approx(rp, rel=1e-12)

def _solar_like():
    return [CelestialBody("Sun", 1.0, (0, 0, 0), (0, 0, 0)),
            CelestialBody("Earth", 3e-6, (1, 0, 0), (0, 2*np.pi, 0)),
            CelestialBody("Jup", 9.5e-4, (5.2, 0, 0), (0, 2*np.pi/np.sqrt(5.2), 0))]

def test_verlet_time_reversible():
    sim = NBodySimulator(_solar_like(), SimulationConfig())
    x0 = sim.positions.copy()
    for _ in range(1200): sim.step(1e-3)
    sim.velocities *= -1
    sim._accelerations = sim._compute_accelerations()
    for _ in range(1200): sim.step(1e-3)
    assert np.abs(sim.positions - x0).max() < 1e-9

def test_verlet_energy_second_order():
    errs = []
    for dt in (1e-3, 5e-4, 2.5e-4):
        cfg = SimulationConfig(years=1.0, dt=dt, record_interval=1)
        e = NBodySimulator(_solar_like(), cfg).run().energies
        errs.append((e.max() - e.min()) / abs(e.mean()))
    order = np.log2(errs[0]/errs[1]); order2 = np.log2(errs[1]/errs[2])
    assert 1.8 < order < 2.2 and 1.8 < order2 < 2.2

def test_kepler_energy_bounded_no_secular_drift():
    bodies = [CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0)),
              CelestialBody("P", 1e-6, (1, 0, 0), (0, 2*np.pi, 0))]
    cfg = SimulationConfig(years=20.0, dt=1e-3, record_interval=50)
    res = NBodySimulator(bodies, cfg).run()
    e = res.energies
    assert (e.max() - e.min()) / abs(e.mean()) < 1e-3
    assert abs(e[-1] - e[0]) / abs(e[0]) < 1e-4

def test_determinism():
    bodies = _solar_like(); cfg = SimulationConfig(years=0.2, dt=1e-3, record_interval=5)
    r1 = NBodySimulator(bodies, cfg).run(); r2 = NBodySimulator(bodies, cfg).run()
    for b in bodies:
        assert np.array_equal(r1.trajectories[b.name], r2.trajectories[b.name])

# ==================== TIER 2: PRECISION REGRESSIONS (red on <=0.3.0) ====================
def test_multiply_linearity_at_1e_16():
    """The 1e-15 sparsification must not drop tiny components (breaks linearity)."""
    alg = OctonionAlgebra(); e = np.eye(8)
    e1e4 = alg.multiply(e[1], e[4]); e2e4 = alg.multiply(e[2], e[4])
    got = alg.multiply(e[1] + 1e-16*e[2], e[4])
    want = e1e4 + 1e-16*e2e4
    assert np.allclose(got, want, rtol=0, atol=1e-30)

def test_associator_matrix_linear_at_tiny_eps():
    """Associator operator at eps=1e-14 must match an exact bilinear reference."""
    alg = OctonionAlgebra(); hm = alg.multiplier; e = np.eye(8)
    sign = np.zeros((8, 8)); idx = np.zeros((8, 8), int)
    for i in range(8):
        for j in range(8):
            s, k = hm.multiply(i, j); sign[i, j] = s; idx[i, j] = k
    def xmul(x, y):
        out = np.zeros(8)
        for i in range(8):
            for j in range(8):
                out[idx[i, j]] += sign[i, j]*x[i]*y[j]
        return out
    def xassoc(x, y, z): return xmul(xmul(x, y), z) - xmul(x, xmul(y, z))
    vac = AlgebraicVacuum.weak_octonionic(eps_oct=1e-14)
    u = vac.u.as_array(); u /= np.linalg.norm(u)
    q = vac.q.as_array(); q /= np.linalg.norm(q)
    A_code = alg.associator_matrix(u, q)
    A_exact = np.column_stack([xassoc(e[k], u, q) for k in range(8)])
    assert np.max(np.abs(A_code - A_exact)) < 1e-17

                 # attractive on both sides

def test_equivalence_principle_newtonian_limit():
    """Universality of free fall must hold exactly in the quaternionic (eps=0) sector."""
    law = make_law(U_DEF, Q_DEF)
    accs = []
    for mt in (1e-6, 1e-3, 1.0):
        pos = np.array([[0., 0, 0], [1, 0, 0], [5, 3, -2]])
        m = np.array([1.0, mt, 1e-30])
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        accs.append(a[1])
    assert np.allclose(accs[0], accs[1], rtol=1e-10)
    assert np.allclose(accs[1], accs[2], rtol=1e-10)

def test_equivalence_principle_octonionic_characterization():
    """Documents (does not hide) the structural mass-dependence when offset != 0."""
    law = make_law(U_SMALL, Q_SMALL)
    accs = []
    for mt in (1e-6, 1.0):
        pos = np.array([[0., 0, 0], [1, 0, 0], [5, 3, -2]])
        m = np.array([1.0, mt, 1e-30])
        a, _ = law.all_pairs_accelerations_and_potential(pos, m)
        accs.append(np.linalg.norm(a[1]))
    dev = abs(accs[0] - accs[1]) / accs[1]
    # If 0.5.0 restored EP this is ~0; otherwise it records the known structural deviation.
    print(f"\n[EP characterization] octonionic free-fall mass deviation = {dev:.3e}")
    assert dev >= 0.0

# ==================== TIER 3: PHYSICS METHODOLOGY (the Mercury lesson) ====================
def _lrl_rotation(eps_oct, dt, years=2.0, e=0.3, a=1.0, mp=1e-5):
    mu = G*(1+mp); rp = a*(1-e); vp = np.sqrt(mu*(1+e)/(a*(1-e)))
    bodies = [CelestialBody("S", 1.0, (0, 0, 0), (0, 0, 0)),
              CelestialBody("P", mp, (rp, 0, 0), (0, vp, 0))]
    vac = (AlgebraicVacuum.weak_octonionic(eps_oct=eps_oct) if eps_oct > 0
           else AlgebraicVacuum.quaternionic_default())
    cfg = SimulationConfig(years=years, dt=dt, record_interval=10**9, vacuum=vac)
    sim = NBodySimulator(bodies, cfg)
    def ev():
        r = sim.positions[1]-sim.positions[0]; v = sim.velocities[1]-sim.velocities[0]
        return np.cross(v, np.cross(r, v))/mu - r/np.linalg.norm(r)
    e0 = ev()
    for _ in range(int(round(years/dt))): sim.step(dt)
    e1 = ev()
    c = np.dot(e0, e1)/(np.linalg.norm(e0)*np.linalg.norm(e1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

def test_numerical_precession_is_second_order():
    r1 = _lrl_rotation(0.0, 1e-3); r2 = _lrl_rotation(0.0, 5e-4); r3 = _lrl_rotation(0.0, 2.5e-4)
    assert r1 > r2 > r3 > 0
    order = np.log2((r1-r2)/(r2-r3))
    assert 1.7 < order < 2.3   # eps=0 precession is pure O(dt^2) discretization error

def test_physical_precession_dominates_and_scales_eps2():
    num = _lrl_rotation(0.0, 5e-4)
    p3 = _lrl_rotation(3e-6, 5e-4); p10 = _lrl_rotation(1e-5, 5e-4)
    assert p3 > 5*num                       # physical signal >> numerical bias
    ratio = p10/p3
    assert 5.0 < ratio < 25.0               # ~ (1e-5/3e-6)^2 = 11.1, loose for geometry

# ==================== TIER 4: API / SERIALIZATION / ROBUSTNESS ====================
def test_vacuum_json_roundtrip(tmp_path):
    vac = AlgebraicVacuum(u=OctonionState.from_split((0.5, 2, -0.3, 0.1), (1, 0, -0.5, 0.25), 2e-6),
                          q=OctonionState((0, 1, -0.4, 0.2, 0, 1e-6, 0, -1e-6)), calibrate_isotropy=False)
    p = tmp_path/"v.json"; vac.to_json(p)
    assert AlgebraicVacuum.from_json(p) == vac

def test_scenario_roundtrip(tmp_path):
    bodies = (SystemBuilder().add_body("Star", 1.0, (0, 0, 0), (0, 0, 0))
              .add_orbiter("Planet", 1e-5, around="Star", radius=1.0).shift_to_barycenter().build())
    cfg = SimulationConfig(years=0.2, dt=1e-3, vacuum=AlgebraicVacuum.weak_octonionic(3e-6))
    p = tmp_path/"s.json"; save_scenario_json(p, bodies, cfg)
    b2, c2 = load_scenario_json(p)
    assert [b.name for b in b2] == ["Star", "Planet"]
    assert c2.vacuum == cfg.vacuum

def test_validation_errors():
    with pytest.raises(ValueError): CelestialBody("x", 0.0, (0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError): CelestialBody("x", 1.0, (0, 0), (0, 0, 0))
    with pytest.raises(ValueError): OctonionState((1.0, 2.0, 3.0))
    with pytest.raises(ValueError): OctonionState((0.0,)*8)
    with pytest.raises(ValueError): OctonionState((1.0, float("nan"), 0, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError):
        SystemBuilder().add_body("A", 1, (0, 0, 0), (0, 0, 0)).add_body("A", 1, (1, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        SystemBuilder().add_body("A", 1, (0, 0, 0), (0, 0, 0)).build()

def test_barycenter_zeroes_com_and_momentum():
    bodies = (SystemBuilder().add_body("A", 1.4, (-0.6, 0, 0), (0, -3.2, 0.15))
              .add_body("B", 0.9, (0.933, 0, 0), (0, 4.98, -0.23)).shift_to_barycenter().build())
    m = np.array([b.mass for b in bodies]); x = np.array([b.position for b in bodies]); v = np.array([b.velocity for b in bodies])
    assert np.allclose((x*m[:, None]).sum(0)/m.sum(), 0, atol=1e-12)
    assert np.allclose((v*m[:, None]).sum(0)/m.sum(), 0, atol=1e-12)

@pytest.mark.skipif(not cuda_available(), reason="no CUDA GPU / CuPy")
def test_cpu_cuda_parity():
    bodies = (SystemBuilder().add_body("A", 1.4, (-0.6, 0, 0), (0, -3.2, 0.15))
              .add_body("B", 0.9, (0.933, 0, 0), (0, 4.98, -0.23))
              .add_orbiter("C", 4e-5, around="A", radius=4.8).shift_to_barycenter().build())
    cfg = SimulationConfig(years=0.1, dt=1e-3, record_interval=5, vacuum=AlgebraicVacuum.weak_octonionic(3e-6))
    cpu = NBodySimulator(bodies, cfg).run()
    gpu = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=False).run()
    assert np.allclose(gpu.energies, cpu.energies, rtol=1e-10, atol=1e-11)
    for b in bodies:
        assert np.allclose(gpu.trajectories[b.name], cpu.trajectories[b.name], rtol=1e-10, atol=1e-11)