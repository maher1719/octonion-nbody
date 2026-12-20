import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .builder import SystemBuilder
from .domain import G_ASTRONOMICAL, CelestialBody, SimulationConfig
from .vacuum import AlgebraicVacuum


def load_scenario_dict(spec: Mapping[str, Any]) -> tuple[list[CelestialBody], SimulationConfig]:
    """Parse a combined scenario mapping into (bodies, SimulationConfig)."""
    if not isinstance(spec, Mapping):
        raise ValueError("Scenario specification must be a JSON object.")

    sim_raw = spec.get("simulation", {})
    if not isinstance(sim_raw, Mapping):
        raise ValueError("'simulation' section must be a JSON object.")

    g_const = float(
        spec.get(
            "gravitational_constant",
            sim_raw.get("gravitational_constant", G_ASTRONOMICAL),
        )
    )
    builder_spec: dict[str, Any] = {
        "gravitational_constant": g_const,
        "shift_to_barycenter": bool(spec.get("shift_to_barycenter", False)),
        "bodies": spec.get("bodies"),
    }
    bodies = SystemBuilder.from_dict(builder_spec).build()

    vacuum: AlgebraicVacuum | None = None
    if "vacuum" in spec and spec["vacuum"] is not None:
        vac_raw = spec["vacuum"]
        if not isinstance(vac_raw, Mapping):
            raise ValueError("'vacuum' section must be a JSON object.")
        vacuum = AlgebraicVacuum.from_dict(vac_raw)

    cfg = SimulationConfig(
        years=float(sim_raw.get("years", 12.0)),
        dt=float(sim_raw.get("dt", 0.0005)),
        record_interval=int(sim_raw.get("record_interval", 10)),
        gravitational_constant=g_const,
        softening_length=float(sim_raw.get("softening_length", 1e-5)),
        vacuum=vacuum,
    )
    return bodies, cfg

def load_scenario_json(source: str | Path) -> tuple[list[CelestialBody], SimulationConfig]:
    """Load a complete (bodies, SimulationConfig) scenario from a JSON path or raw string."""
    if isinstance(source, Path):
        raw = source.read_text(encoding="utf-8")
    else:
        raw = (
            source
            if source.lstrip().startswith("{")
            else Path(source).read_text(encoding="utf-8")
        )
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level scenario JSON must be an object.")
    return load_scenario_dict(parsed)

def save_scenario_json(
    path: str | Path,
    bodies: Sequence[CelestialBody],
    config: SimulationConfig,
    shift_to_barycenter: bool = False,
    indent: int = 2,
) -> Path:
    """Write resolved bodies, simulation settings, and active (u, q) vacuum to one JSON file."""
    vacuum = config.vacuum or AlgebraicVacuum.from_dict(
        {
            "u": list(config.u_state),
            "q": list(config.q_state),
            "calibrate_isotropy": config.calibrate_isotropy,
            "offset_length_scale": config.offset_length_scale,
        }
    )
    payload = {
        "gravitational_constant": config.gravitational_constant,
        "shift_to_barycenter": shift_to_barycenter,
        "simulation": {
            "years": config.years,
            "dt": config.dt,
            "record_interval": config.record_interval,
            "softening_length": config.softening_length,
        },
        "vacuum": vacuum.to_dict(),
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
            for b in bodies
        ],
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=indent) + "\n", encoding="utf-8")
    return out
