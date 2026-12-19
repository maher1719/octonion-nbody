import numpy as np
import pytest

from octonion_nbody import (
    CelestialBody,
    G_ASTRONOMICAL,
    NBodySimulator,
    NonAssociativeGravityLaw,
    OctonionAlgebra,
    SimulationConfig,
    SystemBuilder,
)
import shutil

from octonion_nbody import SimulationVideoExporter


def make_solar_example(include_rogue: bool = True) -> list[CelestialBody]:
    tau = 2.0 * np.pi
    builder = (
        SystemBuilder(gravitational_constant=G_ASTRONOMICAL)
        .add_body("Sun", mass=1.0, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), color="#FFCC00", marker_size=15.0)
        .add_orbiter("Mercury", mass=1.66e-7, around="Sun", radius=0.387, phase_rad=0.2, inclination_rad=np.deg2rad(7.0))
        .add_orbiter("Venus", mass=2.447e-6, around="Sun", radius=0.723, phase_rad=1.1, inclination_rad=np.deg2rad(3.4))
        .add_orbiter("Earth", mass=3.003e-6, around="Sun", radius=1.000)
        .add_orbiter("Moon", mass=3.69e-8, around="Earth", radius=0.00257, inclination_rad=np.deg2rad(5.1))
        .add_orbiter("Mars", mass=3.227e-7, around="Sun", radius=1.524, phase_rad=2.4, inclination_rad=np.deg2rad(1.85))
        .add_many(
            [
                CelestialBody("Jupiter", mass=9.543e-4, position=(5.204, 0.0, 0.0), velocity=(0.0, tau * 5.204 / 11.86, 0.0)),
                CelestialBody("Saturn", mass=2.857e-4, position=(9.582, 0.0, 0.0), velocity=(0.0, tau * 9.582 / 29.46, 0.0)),
                CelestialBody("Temp Asteroid", mass=1.0e-10, position=(2.8, 0.0, 0.0), velocity=(0.0, 3.7, 0.0)),
            ]
        )
        .remove("Temp Asteroid")
    )
    if include_rogue:
        builder.add(
            CelestialBody.from_flyby(
                name="Rogue Star",
                mass=7.0,
                start_position=(-40.0, -30.0, 5.0),
                target_point=(0.0, 0.0, 0.0),
                speed=17.32,
            )
        )
    return builder.shift_to_barycenter().build()


def make_non_solar_example() -> list[CelestialBody]:
    star_a = CelestialBody("Alpha Core", mass=1.4, position=(-0.6, 0.0, 0.0), velocity=(0.0, -3.2, 0.15))
    star_b = CelestialBody("Beta Companion", mass=0.9, position=(0.933, 0.0, 0.0), velocity=(0.0, 4.98, -0.23))
    relay = CelestialBody.from_circular_orbit(
        name="Retrograde Relay",
        mass=1.5e-7,
        parent=star_b,
        radius=0.22,
        phase_rad=np.pi / 3.0,
        inclination_rad=np.deg2rad(22.0),
        gravitational_constant=G_ASTRONOMICAL,
        retrograde=True,
    )
    nomad = CelestialBody.from_flyby(
        name="Nomad Remnant",
        mass=2.6,
        start_position=(-22.0, 16.0, -4.0),
        target_point=(0.5, -1.0, 0.0),
        speed=11.5,
    )
    return (
        SystemBuilder(gravitational_constant=G_ASTRONOMICAL)
        .add_many([star_a, star_b])
        .add(relay)
        .add_orbiter("Outer Ocean World", mass=4.0e-5, around="Alpha Core", radius=4.8, phase_rad=np.pi, inclination_rad=np.deg2rad(9.5))
        .add_body("Dust Ringlet Node", mass=2.0e-9, position=(7.2, -2.5, 0.4), velocity=(1.1, 3.1, -0.1))
        .add(nomad)
        .shift_to_barycenter()
        .build()
    )


def test_associator_operator_matches_direct_octonion_product():
    cfg = SimulationConfig()
    alg = OctonionAlgebra()
    law = NonAssociativeGravityLaw(
        gravitational_constant=cfg.gravitational_constant,
        softening_length=cfg.softening_length,
        u_state=cfg.u_state,
        q_state=cfg.q_state,
        calibrate_isotropy=False,
        algebra=alg,
    )
    u = np.array(cfg.u_state, dtype=float)
    u /= np.linalg.norm(u)
    q = np.array(cfg.q_state, dtype=float)
    q /= np.linalg.norm(q)

    rel = np.array([1.2, -0.7, 0.4], dtype=float)
    m_i, m_j = 1.0, 3.0e-6
    r_sq = float(np.dot(rel, rel))
    tension = cfg.gravitational_constant * m_i * m_j

    e_vec = np.zeros(8, dtype=float)
    e_vec[3] = 1.0
    e_vec[6] = tension * (rel[0] / r_sq)
    e_vec[5] = tension * (rel[1] / r_sq)
    e_vec[7] = tension * (rel[2] / r_sq)

    direct_norm = float(np.linalg.norm(alg.associator(e_vec, u, q)))
    fast_norm, _ = law.pair_leakage_and_gradient(rel, m_i, m_j)
    assert np.isclose(fast_norm, direct_norm, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("include_rogue", [False, True])
def test_solar_system_example_and_energy_conservation(include_rogue: bool):
    bodies = make_solar_example(include_rogue=include_rogue)
    names = [b.name for b in bodies]
    assert "Temp Asteroid" not in names
    assert ("Rogue Star" in names) is include_rogue

    cfg = SimulationConfig(years=0.25, dt=0.001, record_interval=5)
    result = NBodySimulator(bodies, cfg).run()
    assert result.energy_drift_pct < 0.05
    assert result.relative_trajectory("Earth", "Sun").shape == (len(result.times), 3)


def test_non_solar_example_and_energy_conservation():
    bodies = make_non_solar_example()
    assert len(bodies) == 6
    cfg = SimulationConfig(years=0.25, dt=0.001, record_interval=5)
    result = NBodySimulator(bodies, cfg).run()
    assert result.energy_drift_pct < 0.05
    assert np.all(np.isfinite(result.energies))


def test_barycenter_shift_zeroes_com_and_momentum():
    bodies = make_non_solar_example()
    masses = np.array([b.mass for b in bodies])
    positions = np.array([b.position for b in bodies])
    velocities = np.array([b.velocity for b in bodies])
    com_pos = np.sum(positions * masses[:, None], axis=0) / np.sum(masses)
    com_vel = np.sum(velocities * masses[:, None], axis=0) / np.sum(masses)
    assert np.allclose(com_pos, 0.0, atol=1e-12)
    assert np.allclose(com_vel, 0.0, atol=1e-12)


def test_system_builder_validation_errors():
    with pytest.raises(ValueError, match="positive mass"):
        CelestialBody("BadMass", mass=0.0, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="3D position"):
        CelestialBody("BadDim", mass=1.0, position=(0.0, 0.0), velocity=(0.0, 0.0, 0.0))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Duplicate body name"):
        (
            SystemBuilder()
            .add_body("Star", 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            .add_body("Star", 1.0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        )

    with pytest.raises(KeyError, match="has not been added"):
        SystemBuilder().add_orbiter("Planet", mass=1e-5, around="Missing", radius=1.0)

    with pytest.raises(ValueError, match="at least 2 bodies"):
        SystemBuilder().add_body("Lonely", 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)).build()

    with pytest.raises(ValueError, match="strictly positive"):
        CelestialBody.from_flyby("ZeroSpeed", 1.0, (-5.0, 0.0, 0.0), (0.0, 0.0, 0.0), speed=0.0)

    with pytest.raises(ValueError, match="distinct"):
        CelestialBody.from_flyby("SamePoint", 1.0, (1.0, 2.0, 3.0), (1.0, 2.0, 3.0), speed=5.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("dpi", [100, 151])
def test_video_exporter_2d_and_3d_including_odd_dpi(tmp_path, dpi: int):
    bodies = make_non_solar_example()
    cfg = SimulationConfig(years=0.05, dt=0.005, record_interval=2)
    result = NBodySimulator(bodies, cfg).run()

    exporter = SimulationVideoExporter(result, fps=10, dpi=dpi)

    out_2d = exporter.export_2d_mp4(
        tmp_path / f"clip_2d_{dpi}.mp4",
        max_frames=6,
        trail_length=4,
        center_body="Alpha Core",
        bounds_au=6.0,
    )
    out_3d = exporter.export_3d_mp4(
        tmp_path / f"clip_3d_{dpi}.mp4",
        max_frames=6,
        trail_length=4,
        azim_spin_deg=15.0,
    )

    assert out_2d.exists() and out_2d.stat().st_size > 0
    assert out_3d.exists() and out_3d.stat().st_size > 0
def test_vectorized_accelerations_match_pairwise_loop():
    rng = np.random.default_rng(42)
    n = 18
    positions = rng.normal(0.0, 2.5, size=(n, 3))
    positions[1] = positions[0] + np.array([2e-6, -1e-6, 1e-6])  # triggers softening
    masses = rng.uniform(0.05, 3.0, size=n)

    cfg = SimulationConfig()
    law = NonAssociativeGravityLaw(
        gravitational_constant=cfg.gravitational_constant,
        softening_length=cfg.softening_length,
        u_state=cfg.u_state,
        q_state=cfg.q_state,
        calibrate_isotropy=cfg.calibrate_isotropy,
    )

    ref_forces = np.zeros((n, 3), dtype=float)
    ref_pot = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            rel = positions[i] - positions[j]
            leak, grad = law.pair_leakage_and_gradient(rel, masses[i], masses[j])
            ref_forces[i] += grad
            ref_forces[j] -= grad
            ref_pot -= leak
    ref_acc = ref_forces / masses[:, None]

    vec_acc, vec_pot = law.all_pairs_accelerations_and_potential(positions, masses)
    assert np.allclose(vec_acc, ref_acc, rtol=1e-12, atol=1e-12)
    assert np.isclose(vec_pot, ref_pot, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize("chunk_size", [1, 2, 5, 7, 19, 64])
def test_chunk_boundary_parity_and_validation(chunk_size: int):
    rng = np.random.default_rng(123)
    n = 19  # prime count forces uneven final chunk on all small sizes
    positions = rng.normal(0.0, 3.0, size=(n, 3))
    # Place a softened close pair straddling the chunk_size=5 boundary (row 4 / col 5)
    positions[5] = positions[4] + np.array([1.5e-6, -2.0e-6, 1.0e-6])
    masses = rng.uniform(0.02, 4.0, size=n)

    cfg = SimulationConfig()
    law = NonAssociativeGravityLaw(
        gravitational_constant=cfg.gravitational_constant,
        softening_length=cfg.softening_length,
        u_state=cfg.u_state,
        q_state=cfg.q_state,
        calibrate_isotropy=cfg.calibrate_isotropy,
    )

    ref_acc, ref_pot = law.all_pairs_accelerations_and_potential(
        positions, masses, chunk_size=256
    )
    tiled_acc, tiled_pot = law.all_pairs_accelerations_and_potential(
        positions, masses, chunk_size=chunk_size
    )

    assert np.allclose(tiled_acc, ref_acc, rtol=1e-13, atol=1e-13)
    assert np.isclose(tiled_pot, ref_pot, rtol=1e-13, atol=1e-13)

    with pytest.raises(ValueError, match="chunk_size must be >= 1"):
        law.all_pairs_accelerations_and_potential(positions, masses, chunk_size=0)

