import numpy as np
import pytest

from octonion_nbody import AlgebraicVacuum, CelestialBody, CudaNBodySimulator, OctonionState, SimulationConfig
from octonion_nbody.cuda_law import CudaNonAssociativeGravityLaw, cp, cuda_available


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU / CuPy not available")
def test_cuda_simulator_near_cancellation_and_null_fallback_flag() -> None:
    u_tuple = (1.0, 2.0, -0.5, 0.3, 0.4, -0.2, 0.7, -0.1)
    q_tuple = (0.0, 1.0, 0.5, -0.4, 0.2, 0.6, -0.3, 0.8)
    vac = AlgebraicVacuum(
        u=OctonionState(u_tuple),
        q=OctonionState(q_tuple),
        calibrate_isotropy=True,
    )
    law = CudaNonAssociativeGravityLaw(
        gravitational_constant=4.0 * np.pi**2,
        softening_length=1e-5,
        u_state=u_tuple,
        q_state=q_tuple,
        calibrate_isotropy=True,
        fallback_to_cpu=False,
    )

    o_vec = law._offset
    m_mat = law._spatial_map
    r_unit, *_ = np.linalg.lstsq(m_mat, -o_vec, rcond=None)
    tension = law.gravitational_constant * 1.0 * 1.0 * law.norm_scale
    scale_needed = np.linalg.norm(o_vec) / np.linalg.norm(m_mat @ r_unit)
    r_mag = np.sqrt(tension / scale_needed)
    rel = r_unit * r_mag

    bodies = [
        CelestialBody(name="A", mass=1.0, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0)),
        CelestialBody(name="B", mass=1.0, position=tuple(rel), velocity=(0.0, 0.0, 0.0)),
    ]

    cfg = SimulationConfig(years=0.002, dt=0.001, record_interval=1, vacuum=vac)
    sim = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=False)
    res = sim.run()
    assert np.all(np.isfinite(res.trajectories["A"]))
    assert np.all(np.isfinite(res.trajectories["B"]))

    d_pos = cp.asarray(np.array([[0.0, 0.0, 0.0], rel], dtype=np.float64))
    d_mass = cp.asarray(np.array([1.0, 1.0], dtype=np.float64))
    d_acc = cp.empty((2, 3), dtype=np.float64)
    d_pot = cp.empty((2,), dtype=np.float64)
    grid = (2 + law.block_size - 1) // law.block_size
    law._kernel(
        (grid,),
        (law.block_size,),
        law.kernel_args(d_pos, d_mass, 2, d_acc, d_pot, d_fallback=None),
        shared_mem=law.shared_mem_bytes,
    )
    cp.cuda.Stream.null.synchronize()
    assert np.all(np.isfinite(cp.asnumpy(d_acc)))
