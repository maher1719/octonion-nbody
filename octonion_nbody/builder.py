import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .domain import G_ASTRONOMICAL, CelestialBody


class SystemBuilder:
    """Composable builder for arbitrary N-body systems (no preset required)."""

    def __init__(self, gravitational_constant: float = G_ASTRONOMICAL) -> None:
        self.gravitational_constant = gravitational_constant
        self._bodies: dict[str, CelestialBody] = {}

    def add(self, body: CelestialBody) -> "SystemBuilder":
        if body.name in self._bodies:
            raise ValueError(f"Duplicate body name: '{body.name}'.")
        self._bodies[body.name] = body
        return self

    def add_many(self, bodies: Iterable[CelestialBody]) -> "SystemBuilder":
        for body in bodies:
            self.add(body)
        return self

    def add_body(
        self,
        name: str,
        mass: float,
        position: tuple[float, float, float],
        velocity: tuple[float, float, float],
        color: str = "#1E90FF",
        marker_size: float = 6.0,
        is_intruder: bool = False,
    ) -> "SystemBuilder":
        return self.add(
            CelestialBody(
                name=name,
                mass=mass,
                position=position,
                velocity=velocity,
                color=color,
                marker_size=marker_size,
                is_intruder=is_intruder,
            )
        )

    def add_orbiter(
        self,
        name: str,
        mass: float,
        around: str,
        radius: float,
        phase_rad: float = 0.0,
        inclination_rad: float = 0.0,
        retrograde: bool = False,
        color: str = "#38BDF8",
        marker_size: float = 6.0,
    ) -> "SystemBuilder":
        if around not in self._bodies:
            raise KeyError(f"Parent body '{around}' has not been added yet.")
        orbiter = CelestialBody.from_circular_orbit(
            name=name,
            mass=mass,
            parent=self._bodies[around],
            radius=radius,
            phase_rad=phase_rad,
            inclination_rad=inclination_rad,
            gravitational_constant=self.gravitational_constant,
            retrograde=retrograde,
            color=color,
            marker_size=marker_size,
        )
        return self.add(orbiter)

    def remove(self, name: str) -> "SystemBuilder":
        self._bodies.pop(name, None)
        return self

    def shift_to_barycenter(self) -> "SystemBuilder":
        """Zero out total center-of-mass position and linear momentum."""
        items = list(self._bodies.values())
        if not items:
            return self
        masses = np.array([b.mass for b in items], dtype=float)
        total_mass = float(np.sum(masses))
        positions = np.array([b.position for b in items], dtype=float)
        velocities = np.array([b.velocity for b in items], dtype=float)

        com_pos = np.sum(positions * masses[:, None], axis=0) / total_mass
        com_vel = np.sum(velocities * masses[:, None], axis=0) / total_mass

        self._bodies = {
            b.name: CelestialBody(
                name=b.name,
                mass=b.mass,
                position=tuple((positions[idx] - com_pos).tolist()),
                velocity=tuple((velocities[idx] - com_vel).tolist()),
                color=b.color,
                marker_size=b.marker_size,
                is_intruder=b.is_intruder,
            )
            for idx, b in enumerate(items)
        }
        return self

    def build(self) -> list[CelestialBody]:
        if len(self._bodies) < 2:
            raise ValueError("A simulation requires at least 2 bodies.")
        return list(self._bodies.values())
    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> "SystemBuilder":
        """Construct a SystemBuilder from a parsed JSON/mapping specification."""
        g_const = float(spec.get("gravitational_constant", G_ASTRONOMICAL))
        builder = cls(gravitational_constant=g_const)

        entries = spec.get("bodies")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Specification must include a non-empty 'bodies' list.")

        for idx, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Entry {idx} in 'bodies' must be a JSON object.")
            kind = entry.get("kind", "body")
            name = entry["name"]
            mass = float(entry["mass"])
            color = str(entry.get("color", "#1E90FF"))
            marker_size = float(entry.get("marker_size", 6.0))

            if kind == "body":
                pos = tuple(float(v) for v in entry["position"])
                vel = tuple(float(v) for v in entry["velocity"])
                builder.add_body(
                    name=name,
                    mass=mass,
                    position=pos,  # type: ignore[arg-type]
                    velocity=vel,  # type: ignore[arg-type]
                    color=color,
                    marker_size=marker_size,
                    is_intruder=bool(entry.get("is_intruder", False)),
                )
            elif kind == "orbiter":
                builder.add_orbiter(
                    name=name,
                    mass=mass,
                    around=str(entry["around"]),
                    radius=float(entry["radius"]),
                    phase_rad=float(entry.get("phase_rad", 0.0)),
                    inclination_rad=float(entry.get("inclination_rad", 0.0)),
                    retrograde=bool(entry.get("retrograde", False)),
                    color=color,
                    marker_size=marker_size,
                )
            elif kind == "flyby":
                start = tuple(float(v) for v in entry["start_position"])
                target = tuple(float(v) for v in entry["target_point"])
                builder.add(
                    CelestialBody.from_flyby(
                        name=name,
                        mass=mass,
                        start_position=start,  # type: ignore[arg-type]
                        target_point=target,  # type: ignore[arg-type]
                        speed=float(entry["speed"]),
                        color=color,
                        marker_size=marker_size,
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported body kind '{kind}' for '{name}'; expected 'body', 'orbiter', or 'flyby'."
                )

        if spec.get("shift_to_barycenter", False):
            builder.shift_to_barycenter()
        return builder

    @classmethod
    def from_json(cls, source: str | Path) -> "SystemBuilder":
        """Load a system from a JSON file path or a raw JSON string."""
        if isinstance(source, Path):
            raw = source.read_text(encoding="utf-8")
        else:
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw = source
            else:
                raw = Path(source).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Top-level JSON value must be an object.")
        return cls.from_dict(parsed)

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolved bodies (absolute 3D coordinates) to a plain dict."""
        return {
            "gravitational_constant": self.gravitational_constant,
            "bodies": [
                {
                    "kind": "body",
                    "name": b.name,
                    "mass": b.mass,
                    "position": list(b.position),
                    "velocity": list(b.velocity),
                    "color": b.color,
                    "marker_size": b.marker_size,
                    "is_intruder": b.is_intruder,
                }
                for b in self._bodies.values()
            ],
        }

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        """Serialize the current system to JSON, optionally writing to path."""
        payload = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

