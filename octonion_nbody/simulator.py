from typing import Sequence

import numpy as np

from .domain import CelestialBody, SimulationConfig, SimulationResult
from .force_law import NonAssociativeGravityLaw


class NBodySimulator:
    """Symplectic Velocity Verlet integrator decoupled from body presets and plotting."""

    def __init__(
        self,
        bodies: Sequence[CelestialBody],
        config: SimulationConfig | None = None,
        force_law: NonAssociativeGravityLaw | None = None,
    ) -> None:
        if len(bodies) < 2:
            raise ValueError("NBodySimulator requires at least 2 CelestialBody objects.")
        names = [body.name for body in bodies]
        if len(names) != len(set(names)):
            raise ValueError("Every CelestialBody must have a unique name.")

        self.bodies = tuple(bodies)
        self.config = config or SimulationConfig()
        self.force_law = force_law or NonAssociativeGravityLaw(
            gravitational_constant=self.config.gravitational_constant,
            softening_length=self.config.softening_length,
            u_state=self.config.u_state,
            q_state=self.config.q_state,
            calibrate_isotropy=self.config.calibrate_isotropy,
        )

        self.masses = np.array([b.mass for b in self.bodies], dtype=float)
        self.positions = np.array([b.position for b in self.bodies], dtype=float)
        self.velocities = np.array([b.velocity for b in self.bodies], dtype=float)
        self._accelerations = self._compute_accelerations()

    """def _compute_accelerations(self) -> np.ndarray:
        count = len(self.bodies)
        forces = np.zeros((count, 3), dtype=float)
        for i in range(count):
            for j in range(i + 1, count):
                rel = self.positions[i] - self.positions[j]
                _, grad = self.force_law.pair_leakage_and_gradient(
                    rel, self.masses[i], self.masses[j]
                )
                forces[i] += grad
                forces[j] -= grad
        return forces / self.masses[:, None]"""
    def _compute_accelerations(self) -> np.ndarray:
        accelerations, _ = self.force_law.all_pairs_accelerations_and_potential(
            self.positions, self.masses
        )
        return accelerations

    def total_energy(self) -> float:
        kinetic = 0.5 * float(
            np.sum(self.masses * np.sum(self.velocities**2, axis=1))
        )
        _, potential = self.force_law.all_pairs_accelerations_and_potential(
            self.positions, self.masses
        )
        return kinetic + potential


    def step(self, dt: float) -> None:
        self.velocities += 0.5 * self._accelerations * dt
        self.positions += self.velocities * dt
        self._accelerations = self._compute_accelerations()
        self.velocities += 0.5 * self._accelerations * dt

    """def total_energy(self) -> float:
        kinetic = 0.5 * float(
            np.sum(self.masses * np.sum(self.velocities**2, axis=1))
        )
        potential = 0.0
        count = len(self.bodies)
        for i in range(count):
            for j in range(i + 1, count):
                rel = self.positions[i] - self.positions[j]
                leakage, _ = self.force_law.pair_leakage_and_gradient(
                    rel, self.masses[i], self.masses[j]
                )
                potential -= leakage
        return kinetic + potential"""

    def run(self) -> SimulationResult:
        dt = self.config.dt
        steps = int(round(self.config.years / dt))
        stride = self.config.record_interval

        recorded_times: list[float] = [0.0]
        recorded_energies: list[float] = [self.total_energy()]
        buffers: list[list[np.ndarray]] = [
            [self.positions[idx].copy()] for idx in range(len(self.bodies))
        ]

        for step_idx in range(1, steps + 1):
            self.step(dt)
            if step_idx % stride == 0:
                recorded_times.append(step_idx * dt)
                recorded_energies.append(self.total_energy())
                for idx in range(len(self.bodies)):
                    buffers[idx].append(self.positions[idx].copy())

        trajectories = {
            body.name: np.asarray(buffers[idx], dtype=float)
            for idx, body in enumerate(self.bodies)
        }
        return SimulationResult(
            bodies=self.bodies,
            times=np.asarray(recorded_times, dtype=float),
            trajectories=trajectories,
            energies=np.asarray(recorded_energies, dtype=float),
            norm_scale=self.force_law.norm_scale,
        )
