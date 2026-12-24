from collections.abc import Sequence

import numpy as np

from .cuda_law import CudaNonAssociativeGravityLaw, cp, cuda_available
from .domain import CelestialBody, SimulationConfig, SimulationResult
from .simulator import NBodySimulator


class CudaNBodySimulator:
    """Device-resident Velocity Verlet integrator returning a standard SimulationResult."""

    def __init__(
        self,
        bodies: Sequence[CelestialBody],
        config: SimulationConfig | None = None,
        block_size: int = 128,
        fallback_to_cpu: bool = True,
    ) -> None:
        if len(bodies) < 2:
            raise ValueError("CudaNBodySimulator requires at least 2 CelestialBody objects.")
        names = [body.name for body in bodies]
        if len(names) != len(set(names)):
            raise ValueError("Every CelestialBody must have a unique name.")

        self.bodies = tuple(bodies)
        self.config = config or SimulationConfig()
        if not 32 <= int(block_size) <= 1024:
            raise ValueError(
                "block_size must be between 32 and 1024 (the kernel stages 12 matrix entries "
                "through shared memory using the first threads of each block)."
            )
        self.block_size = int(block_size)
        self.use_cuda = cuda_available()
        self._cpu_fallback: NBodySimulator | None = None

        if not self.use_cuda:
            if not fallback_to_cpu:
                raise RuntimeError("CUDA GPU or CuPy is not available.")
            self._cpu_fallback = NBodySimulator(self.bodies, self.config)
            return

        self._cpu_fallback = None
        self.force_law = CudaNonAssociativeGravityLaw(
            gravitational_constant=self.config.gravitational_constant,
            softening_length=self.config.softening_length,
            u_state=self.config.u_state,
            q_state=self.config.q_state,
            calibrate_isotropy=self.config.calibrate_isotropy,
            block_size=self.block_size,
            fallback_to_cpu=False,
            offset_length_scale=self.config.offset_length_scale,
        )

        self._n = len(self.bodies)
        self._grid = (self._n + self.block_size - 1) // self.block_size

        pos_host = np.ascontiguousarray([b.position for b in self.bodies], dtype=np.float64)
        vel_host = np.ascontiguousarray([b.velocity for b in self.bodies], dtype=np.float64)
        mass_host = np.ascontiguousarray([b.mass for b in self.bodies], dtype=np.float64)

        self.d_pos = cp.asarray(pos_host)
        self.d_vel = cp.asarray(vel_host)
        self.d_mass = cp.asarray(mass_host)
        self.d_acc = cp.empty((self._n, 3), dtype=cp.float64)
        self.d_pot = cp.empty((self._n,), dtype=cp.float64)
        self.d_fallback = cp.zeros((1,), dtype=cp.int32)

        self._launch_forces()

    def _launch_forces(self) -> None:
        assert self.force_law._kernel is not None
        self.d_fallback.fill(0)
        self.force_law._kernel(
            (self._grid,),
            (self.block_size,),
            self.force_law.kernel_args(
                self.d_pos,
                self.d_mass,
                self._n,
                self.d_acc,
                self.d_pot,
                self.d_fallback,
            ),
            shared_mem=self.force_law.shared_mem_bytes,
        )
        if int(cp.asnumpy(self.d_fallback)[0]) != 0:
             pos_host = cp.asnumpy(self.d_pos)
             mass_host = cp.asnumpy(self.d_mass)
             acc_host, pot_val = super(
                 CudaNonAssociativeGravityLaw, self.force_law
             ).all_pairs_accelerations_and_potential(pos_host, mass_host)
             self.d_acc = cp.asarray(np.ascontiguousarray(acc_host, dtype=np.float64))
             self.d_pot.fill(0.0)
             self.d_pot[0] = pot_val
    def step(self, dt: float) -> None:
        if self._cpu_fallback is not None:
            self._cpu_fallback.step(dt)
            return
        half_dt = 0.5 * dt
        self.d_vel += half_dt * self.d_acc
        self.d_pos += dt * self.d_vel
        self._launch_forces()
        self.d_vel += half_dt * self.d_acc

    def total_energy(self) -> float:
        if self._cpu_fallback is not None:
            return self._cpu_fallback.total_energy()
        kinetic = 0.5 * cp.sum(self.d_mass * cp.sum(self.d_vel * self.d_vel, axis=1))
        potential = cp.sum(self.d_pot)
        return float((kinetic + potential).item())

    def run(self) -> SimulationResult:
        if self._cpu_fallback is not None:
            return self._cpu_fallback.run()

        dt = self.config.dt
        steps = int(round(self.config.years / dt))
        stride = self.config.record_interval

        recorded_times: list[float] = [0.0]
        recorded_energies: list[float] = [self.total_energy()]
        snapshots: list[np.ndarray] = [cp.asnumpy(self.d_pos)]

        for step_idx in range(1, steps + 1):
            self.step(dt)
            if step_idx % stride == 0:
                recorded_times.append(step_idx * dt)
                recorded_energies.append(self.total_energy())
                snapshots.append(cp.asnumpy(self.d_pos))

        stacked = np.stack(snapshots, axis=0)
        trajectories = {
            body.name: stacked[:, idx, :].copy()
            for idx, body in enumerate(self.bodies)
        }
        return SimulationResult(
            bodies=self.bodies,
            times=np.asarray(recorded_times, dtype=float),
            trajectories=trajectories,
            energies=np.asarray(recorded_energies, dtype=float),
            norm_scale=self.force_law.norm_scale,
        )
