from collections.abc import Mapping, Sequence

import numpy as np

from .domain import CelestialBody


def make_rogue_star(
    name: str = "Rogue Star",
    mass: float = 7.0,
    position: tuple[float, float, float] = (-40.0, -30.0, 5.0),
    velocity: tuple[float, float, float] = (14.0, 10.0, -2.0),
    color: str = "#FF0055",
    marker_size: float = 12.0,
) -> CelestialBody:
    return CelestialBody(
        name=name,
        mass=mass,
        position=position,
        velocity=velocity,
        color=color,
        marker_size=marker_size,
        is_intruder=True,
    )


def build_solar_system(
    rogue_star: CelestialBody | None = None,
    mass_overrides: Mapping[str, float] | None = None,
    extra_bodies: Sequence[CelestialBody] = (),
) -> list[CelestialBody]:
    """Build solar system bodies with optional mass overrides, rogue star, or extras."""
    overrides = dict(mass_overrides or {})
    tau = 2.0 * np.pi
    v_earth = tau

    base_specs = [
        ("Sun", 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "#FFCC00", 15.0),
        ("Mercury", 1.66e-7, (0.387, 0.0, 0.0), (0.0, tau * 0.387 / 0.241, 0.0), "#B7B8B9", 4.0),
        ("Venus", 2.447e-6, (0.723, 0.0, 0.0), (0.0, tau * 0.723 / 0.615, 0.0), "#FFD700", 6.0),
        ("Earth", 3.003e-6, (1.000, 0.0, 0.0), (0.0, v_earth, 0.0), "#1E90FF", 6.0),
        ("Moon", 3.69e-8, (1.00257, 0.0, 0.0), (0.0, v_earth + tau * 0.00257 / 0.0748, 0.0), "#CCCCCC", 2.0),
        ("Mars", 3.227e-7, (1.524, 0.0, 0.0), (0.0, tau * 1.524 / 1.88, 0.0), "#FF4500", 4.0),
        ("Jupiter", 9.543e-4, (5.204, 0.0, 0.0), (0.0, tau * 5.204 / 11.86, 0.0), "#FFA500", 10.0),
        ("Saturn", 2.857e-4, (9.582, 0.0, 0.0), (0.0, tau * 9.582 / 29.46, 0.0), "#DAA520", 9.0),
        ("Uranus", 4.366e-5, (19.201, 0.0, 0.0), (0.0, tau * 19.201 / 84.01, 0.0), "#87CEEB", 7.0),
        ("Neptune", 5.151e-5, (30.047, 0.0, 0.0), (0.0, tau * 30.047 / 164.8, 0.0), "#00008B", 7.0),
    ]

    bodies = [
        CelestialBody(
            name=name,
            mass=overrides.get(name, mass),
            position=pos,
            velocity=vel,
            color=color,
            marker_size=size,
        )
        for name, mass, pos, vel, color, size in base_specs
    ]
    if rogue_star is not None:
        bodies.append(rogue_star)
    bodies.extend(extra_bodies)
    return bodies
