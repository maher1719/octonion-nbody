from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .vacuum import AlgebraicVacuum

G_ASTRONOMICAL = 4.0 * (np.pi**2)


@dataclass(frozen=True)
class CelestialBody:
    """Immutable specification of a single gravitating body (AU, AU/yr, solar masses)."""

    name: str
    mass: float
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    color: str = "#1E90FF"
    marker_size: float = 6.0
    is_intruder: bool = False

    def __post_init__(self) -> None:
        if len(self.position) != 3 or len(self.velocity) != 3:
            raise ValueError(f"Body '{self.name}' requires 3D position and velocity.")
        if not np.all(np.isfinite([self.mass, *self.position, *self.velocity])):
            raise ValueError(f"Body '{self.name}' has a non-finite mass, position or velocity.")
        if self.mass <= 0.0:
            raise ValueError(f"Body '{self.name}' must have positive mass, got {self.mass}.")
    @classmethod
    def from_circular_orbit(
        cls,
        name: str,
        mass: float,
        parent: "CelestialBody",
        radius: float,
        phase_rad: float = 0.0,
        inclination_rad: float = 0.0,
        gravitational_constant: float = G_ASTRONOMICAL,
        retrograde: bool = False,
        color: str = "#1E90FF",
        marker_size: float = 6.0,
        is_intruder: bool = False,
    ) -> "CelestialBody":
        """Create any satellite/planet orbiting any parent body in 3D."""
        if radius <= 0.0:
            raise ValueError("Orbital radius must be strictly positive.")

        speed = float(np.sqrt(gravitational_constant * (parent.mass + mass) / radius))
        if retrograde:
            speed = -speed

        cos_p, sin_p = float(np.cos(phase_rad)), float(np.sin(phase_rad))
        cos_i, sin_i = float(np.cos(inclination_rad)), float(np.sin(inclination_rad))

        rel_pos = (
            radius * cos_p,
            radius * sin_p * cos_i,
            radius * sin_p * sin_i,
        )
        rel_vel = (
            -speed * sin_p,
            speed * cos_p * cos_i,
            speed * cos_p * sin_i,
        )
        position = (
            parent.position[0] + rel_pos[0],
            parent.position[1] + rel_pos[1],
            parent.position[2] + rel_pos[2],
        )
        velocity = (
            parent.velocity[0] + rel_vel[0],
            parent.velocity[1] + rel_vel[1],
            parent.velocity[2] + rel_vel[2],
        )
        return cls(
            name=name,
            mass=mass,
            position=position,
            velocity=velocity,
            color=color,
            marker_size=marker_size,
            is_intruder=is_intruder,
        )

    @classmethod
    def from_flyby(
        cls,
        name: str,
        mass: float,
        start_position: tuple[float, float, float],
        target_point: tuple[float, float, float],
        speed: float,
        color: str = "#FF0055",
        marker_size: float = 12.0,
    ) -> "CelestialBody":
        """Create any free-flying intruder aimed toward target_point at given speed."""
        if speed <= 0.0:
            raise ValueError("Flyby speed must be strictly positive.")
        direction = np.asarray(target_point, dtype=float) - np.asarray(
            start_position, dtype=float
        )
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            raise ValueError("start_position and target_point must be distinct.")
        vel = tuple((direction / norm * speed).tolist())
        return cls(
            name=name,
            mass=mass,
            position=start_position,
            velocity=vel,
            color=color,
            marker_size=marker_size,
            is_intruder=True,
        )



@dataclass(frozen=True)
class SimulationConfig:
    """Numerical and physical parameters for an N-body integration run."""

    years: float = 12.0
    dt: float = 0.0005
    record_interval: int = 10
    gravitational_constant: float = G_ASTRONOMICAL
    softening_length: float = 1e-5
    u_state: tuple[float, ...] = (1.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    q_state: tuple[float, ...] = (0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    calibrate_isotropy: bool = True
    vacuum: AlgebraicVacuum | None = None
    offset_length_scale: float | None = None

    def __post_init__(self) -> None:
        if self.vacuum is not None:
            object.__setattr__(self, "u_state", self.vacuum.u.components)
            object.__setattr__(self, "q_state", self.vacuum.q.components)
            object.__setattr__(self, "calibrate_isotropy", self.vacuum.calibrate_isotropy)
            object.__setattr__(self, "offset_length_scale", self.vacuum.offset_length_scale)
        if not (np.isfinite(self.years) and np.isfinite(self.dt)) or self.years <= 0.0 or self.dt <= 0.0:
            raise ValueError("years and dt must be finite and strictly positive.")
        if not np.isfinite(self.gravitational_constant) or self.gravitational_constant <= 0.0:
            raise ValueError("gravitational_constant must be finite and strictly positive.")
        if self.record_interval < 1:
            raise ValueError("record_interval must be >= 1.")
        if self.offset_length_scale is not None and (
            not np.isfinite(self.offset_length_scale) or self.offset_length_scale <= 0.0
        ):
            raise ValueError("offset_length_scale must be None or a finite, strictly positive number.")
        if not np.isfinite(self.softening_length) or self.softening_length <= 0.0:
            raise ValueError("softening_length must be a finite, strictly positive number.")
        if len(self.u_state) != 8 or len(self.q_state) != 8:
            raise ValueError("u_state and q_state must be 8-component octonions.")


@dataclass(frozen=True)
class SimulationResult:
    """Immutable output bundle returned by NBodySimulator.run()."""

    bodies: tuple[CelestialBody, ...]
    times: np.ndarray
    trajectories: dict[str, np.ndarray]
    energies: np.ndarray
    norm_scale: float

    @property
    def energy_drift_pct(self) -> float:
        baseline = abs(float(self.energies[0]))
        if baseline < 1e-30:
            return 0.0
        return abs(float(self.energies[-1] - self.energies[0])) / baseline * 100.0

    def relative_trajectory(self, target_name: str, reference_name: str) -> np.ndarray:
        return self.trajectories[target_name] - self.trajectories[reference_name]

    def body_names(self) -> Sequence[str]:
        return [body.name for body in self.bodies]

