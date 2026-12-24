import numpy as np
import pytest

from octonion_nbody import (
    AlgebraicVacuum,
    CudaNBodySimulator,
    NBodySimulator,
    OctonionState,
    SimulationConfig,
    SystemBuilder,
    cuda_available,
)

def test_octonion_state_and_vacuum_builders():
    q_only = OctonionState.from_quaternionic(e0=1.0, e1=2.0, e2=-0.5, e3=0.25)
    assert q_only.is_quaternionic
    assert np.isclose(np.linalg.norm(q_only.normalized().as_array()), 1.0, atol=1e-15)

    split = OctonionState.from_split(
        quaternionic=(0.5, 2.0, -0.3, 0.1),
        octonionic=(1.0, 0.0, -0.5, 0.25),
        octonionic_scale=2.0e-6,
    )
    assert not split.is_quaternionic
    assert split.components[4:] == (2.0e-6, 0.0, -1.0e-6, 0.5e-6)

    perturbed = q_only.with_octonionic_perturbation((1.0, -1.0, 2.0, 0.0), scale=1.0e-5)
    assert perturbed.components[:4] == q_only.components[:4]
    assert np.allclose(perturbed.components[4:], [1.0e-5, -1.0e-5, 2.0e-5, 0.0])

    rand_a = OctonionState.random(seed=17, octonionic_scale=1.0e-4)
    rand_b = OctonionState.random(seed=17, octonionic_scale=1.0e-4)
    assert rand_a == rand_b

    weak = AlgebraicVacuum.weak_octonionic(eps_oct=3.0e-6)
    assert not weak.u.is_quaternionic
    assert not weak.q.is_quaternionic

def test_octonion_state_and_vacuum_validation_errors():
    with pytest.raises(ValueError, match="exactly 8 components"):
        OctonionState((1.0, 2.0, 3.0))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="nonzero norm"):
        OctonionState((0.0,) * 8)

    with pytest.raises(ValueError, match="finite numbers"):
        OctonionState((1.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="length 4"):
        OctonionState.from_split((1.0, 0.0), (0.0, 0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="length 4"):
        OctonionState.from_quaternionic(e0=1.0).with_octonionic_perturbation((1.0, 0.0))

    with pytest.raises(ValueError, match="8-element"):
        AlgebraicVacuum.from_dict({"u": [1.0, 2.0], "q": [0.0] * 8})

def test_algebraic_vacuum_json_roundtrip_and_config_override(tmp_path):
    u_custom = OctonionState.from_split(
        quaternionic=(0.5, 2.0, -0.3, 0.1),
        octonionic=(1.0, 0.0, -0.5, 0.25),
        octonionic_scale=2.0e-6,
    )
    q_custom = OctonionState((0.0, 1.0, -0.4, 0.2, 0.0, 1.0e-6, 0.0, -1.0e-6))
    vac = AlgebraicVacuum(u=u_custom, q=q_custom, calibrate_isotropy=False)

    out = tmp_path / "vacuum.json"
    vac.to_json(out)
    reloaded = AlgebraicVacuum.from_json(out)
    assert reloaded == vac

    cfg = SimulationConfig(years=0.1, dt=0.001, vacuum=reloaded)
    assert cfg.u_state == u_custom.components
    assert cfg.q_state == q_custom.components
    assert cfg.calibrate_isotropy is False

def test_custom_vacuum_drives_precession_and_matches_cuda():
    bodies = (
        SystemBuilder()
        .add_body("Star", mass=1.0, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
        .add_orbiter("Planet", mass=1e-5, around="Star", radius=1.0)
        .shift_to_barycenter()
        .build()
    )
    vac = AlgebraicVacuum(
        u=OctonionState.from_split((0.5, 2.0, -0.3, 0.1), (1.0, 0.0, -0.5, 0.25), 2.0e-6),
        q=OctonionState((0.0, 1.0, -0.4, 0.2, 0.0, 1.0e-6, 0.0, -1.0e-6)),
        calibrate_isotropy=True,
    )
    cfg = SimulationConfig(years=0.25, dt=0.001, record_interval=5, vacuum=vac)
    cpu_res = NBodySimulator(bodies, cfg).run()

    # Non-quaternionic vacuum breaks planar symmetry (z != 0 from z0 = 0, vz0 = 0)
    rel_z = cpu_res.relative_trajectory("Planet", "Star")[:, 2]
    assert np.max(np.abs(rel_z)) > 1e-6

    if cuda_available():
        gpu_res = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=False).run()
        assert np.allclose(gpu_res.energies, cpu_res.energies, rtol=1e-11, atol=1e-11)
        assert np.allclose(
            gpu_res.trajectories["Planet"],
            cpu_res.trajectories["Planet"],
            rtol=1e-11,
            atol=1e-11,
        )
