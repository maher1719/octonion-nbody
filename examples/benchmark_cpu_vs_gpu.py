import time
import cupy as cp
import numpy as np

from octonion_nbody import (
    CelestialBody,
    CudaNBodySimulator,
    NBodySimulator,
    SimulationConfig,
)

def make_cluster(n: int, seed: int = 7) -> list[CelestialBody]:
    rng = np.random.default_rng(seed)
    bodies = [
        CelestialBody(
            name="Core",
            mass=10.0,
            position=(0.0, 0.0, 0.0),
            velocity=(0.0, 0.0, 0.0),
        )
    ]
    for idx in range(1, n):
        bodies.append(
            CelestialBody(
                name=f"Body_{idx}",
                mass=float(rng.uniform(1e-4, 5e-2)),
                position=tuple(rng.normal(0.0, 8.0, size=3).tolist()),
                velocity=tuple(rng.normal(0.0, 1.5, size=3).tolist()),
            )
        )
    return bodies

def benchmark_cpu_vs_gpu(cases: list[tuple[int, int, int]], dt: float = 0.0005) -> None:
    print("version 0.5.2")
    print(f"{'N':>5} | {'CPU ms/step':>12} | {'GPU ms/step':>12} | {'Speedup':>9}")
    print("-" * 48)

    for n, cpu_steps, gpu_steps in cases:
        bodies = make_cluster(n)
        cfg = SimulationConfig(years=1.0, dt=dt)

        # CPU warmup + timing
        cpu_sim = NBodySimulator(bodies, cfg)
        cpu_sim.step(dt)
        t0 = time.perf_counter()
        for _ in range(cpu_steps):
            cpu_sim.step(dt)
        cpu_ms = ((time.perf_counter() - t0) / cpu_steps) * 1000.0

        # GPU warmup (excludes first-call nvrtc compile) + synchronized timing
        gpu_sim = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=False)
        gpu_sim.step(dt)
        cp.cuda.Stream.null.synchronize()

        t0 = time.perf_counter()
        for _ in range(gpu_steps):
            gpu_sim.step(dt)
        cp.cuda.Stream.null.synchronize()
        gpu_ms = ((time.perf_counter() - t0) / gpu_steps) * 1000.0

        speedup = cpu_ms / gpu_ms
        print(f"{n:5d} | {cpu_ms:12.3f} | {gpu_ms:12.3f} | {speedup:8.2f}x")

benchmark_cpu_vs_gpu(
    [
        (200, 100, 300),
        (1000, 15, 200),
        (5000, 2, 50),
    ]
)
