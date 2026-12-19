import numpy as np
from octonion_nbody import (
    CelestialBody,
    CudaNBodySimulator,
    G_ASTRONOMICAL,
    NBodySimulator,
    SimulationConfig,
    SystemBuilder,
    cuda_available,
)

def test_device_resident_cuda_simulator_matches_cpu():
    if not cuda_available():
        print("CUDA GPU / CuPy not available — skipping GPU check.")
        return

    bodies = (
        SystemBuilder(gravitational_constant=G_ASTRONOMICAL)
        .add_body("Alpha Core", mass=1.4, position=(-0.6, 0.0, 0.0), velocity=(0.0, -3.2, 0.15))
        .add_body("Beta Companion", mass=0.9, position=(0.933, 0.0, 0.0), velocity=(0.0, 4.98, -0.23))
        .add_orbiter(
            "Outer Ocean World",
            mass=4.0e-5,
            around="Alpha Core",
            radius=4.8,
            phase_rad=np.pi,
            inclination_rad=np.deg2rad(9.5),
        )
        .add(
            CelestialBody.from_flyby(
                name="Nomad Remnant",
                mass=2.6,
                start_position=(-22.0, 16.0, -4.0),
                target_point=(0.5, -1.0, 0.0),
                speed=11.5,
            )
        )
        .shift_to_barycenter()
        .build()
    )

    cfg = SimulationConfig(years=0.1, dt=0.001, record_interval=5)
    cpu_res = NBodySimulator(bodies, cfg).run()
    gpu_res = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=False).run()

    assert np.allclose(gpu_res.times, cpu_res.times, atol=1e-15)
    assert np.allclose(gpu_res.energies, cpu_res.energies, rtol=1e-11, atol=1e-11)
    for body in bodies:
        assert np.allclose(
            gpu_res.trajectories[body.name],
            cpu_res.trajectories[body.name],
            rtol=1e-11,
            atol=1e-11,
        )
    print(f"Parity passed! Max energy diff = {np.max(np.abs(gpu_res.energies - cpu_res.energies)):.3e}")

test_device_resident_cuda_simulator_matches_cpu()
