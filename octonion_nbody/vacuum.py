from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

@dataclass(frozen=True)
class OctonionState:
    """Immutable 8-component octonion (e0..e3 quaternionic, e4..e7 octonionic)."""

    components: tuple[float, float, float, float, float, float, float, float]

    def __post_init__(self) -> None:
        if len(self.components) != 8:
            raise ValueError(
                f"OctonionState requires exactly 8 components, got {len(self.components)}."
            )
        vals = tuple(float(v) for v in self.components)
        if not np.all(np.isfinite(vals)):
            raise ValueError("OctonionState components must be finite numbers.")
        if float(np.linalg.norm(vals)) < 1e-15:
            raise ValueError("OctonionState must have nonzero norm.")
        object.__setattr__(self, "components", vals)

    @classmethod
    def from_quaternionic(
        cls,
        e0: float = 0.0,
        e1: float = 0.0,
        e2: float = 0.0,
        e3: float = 0.0,
    ) -> "OctonionState":
        """Construct a strictly quaternionic state (slots e4..e7 = 0)."""
        return cls((e0, e1, e2, e3, 0.0, 0.0, 0.0, 0.0))

    @classmethod
    def from_split(
        cls,
        quaternionic: Sequence[float],
        octonionic: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        octonionic_scale: float = 1.0,
    ) -> "OctonionState":
        """Combine 4 quaternionic components (e0..e3) and 4 scaled octonionic ones (e4..e7)."""
        if len(quaternionic) != 4 or len(octonionic) != 4:
            raise ValueError("Both quaternionic and octonionic parts must have length 4.")
        q_part = tuple(float(v) for v in quaternionic)
        o_part = tuple(float(v) * float(octonionic_scale) for v in octonionic)
        return cls(q_part + o_part)  # type: ignore[arg-type]

    @classmethod
    def random(
        cls,
        seed: int | None = None,
        octonionic_scale: float = 0.0,
    ) -> "OctonionState":
        """Sample a reproducible state with controllable octonionic leakage amplitude."""
        rng = np.random.default_rng(seed)
        q_part = rng.normal(0.0, 1.0, size=4)
        o_part = rng.normal(0.0, 1.0, size=4) * float(octonionic_scale)
        return cls(tuple(np.concatenate([q_part, o_part]).tolist()))  # type: ignore[arg-type]

    def normalized(self) -> "OctonionState":
        arr = np.asarray(self.components, dtype=float)
        unit = arr / float(np.linalg.norm(arr))
        return OctonionState(tuple(unit.tolist()))  # type: ignore[arg-type]

    def with_octonionic_perturbation(
        self,
        delta: Sequence[float],
        scale: float = 1.0,
    ) -> "OctonionState":
        """Return a new state adding scale * delta into slots e4..e7."""
        if len(delta) != 4:
            raise ValueError("delta must have length 4 (for slots e4..e7).")
        base = list(self.components)
        for idx in range(4):
            base[4 + idx] += float(scale) * float(delta[idx])
        return OctonionState(tuple(base))  # type: ignore[arg-type]

    @property
    def is_quaternionic(self) -> bool:
        return all(abs(v) < 1e-15 for v in self.components[4:])

    def as_array(self) -> np.ndarray:
        return np.asarray(self.components, dtype=float)

@dataclass(frozen=True)
class AlgebraicVacuum:
    """User-defined (u, q) background pair governing associator gravity [E, u, q]."""

    u: OctonionState
    q: OctonionState
    calibrate_isotropy: bool = True

    @classmethod
    def quaternionic_default(cls, calibrate_isotropy: bool = True) -> "AlgebraicVacuum":
        """Isotropic Kepler-preserving background used as the package default."""
        return cls(
            u=OctonionState.from_quaternionic(e0=1.0, e1=10.0),
            q=OctonionState.from_quaternionic(e1=1.0, e2=0.5),
            calibrate_isotropy=calibrate_isotropy,
        )

    @classmethod
    def weak_octonionic(
        cls,
        eps_oct: float = 3.0e-6,
        u_oct_dir: Sequence[float] = (1.0, -0.5, 0.3, 0.2),
        q_oct_dir: Sequence[float] = (-0.4, 0.8, -0.2, 0.5),
        calibrate_isotropy: bool = True,
    ) -> "AlgebraicVacuum":
        """Perturb the quaternionic baseline by eps_oct in slots e4..e7."""
        base = cls.quaternionic_default(calibrate_isotropy=calibrate_isotropy)
        return cls(
            u=base.u.with_octonionic_perturbation(u_oct_dir, scale=eps_oct),
            q=base.q.with_octonionic_perturbation(q_oct_dir, scale=eps_oct),
            calibrate_isotropy=calibrate_isotropy,
        )

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> "AlgebraicVacuum":
        u_raw = spec["u"]
        q_raw = spec["q"]
        if len(u_raw) != 8 or len(q_raw) != 8:
            raise ValueError("Vacuum spec requires 8-element 'u' and 'q' sequences.")
        return cls(
            u=OctonionState(tuple(float(v) for v in u_raw)),  # type: ignore[arg-type]
            q=OctonionState(tuple(float(v) for v in q_raw)),  # type: ignore[arg-type]
            calibrate_isotropy=bool(spec.get("calibrate_isotropy", True)),
        )

    @classmethod
    def from_json(cls, source: str | Path) -> "AlgebraicVacuum":
        if isinstance(source, Path):
            raw = source.read_text(encoding="utf-8")
        else:
            raw = source if source.lstrip().startswith("{") else Path(source).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Top-level vacuum JSON must be an object.")
        return cls.from_dict(parsed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "u": list(self.u.components),
            "q": list(self.q.components),
            "calibrate_isotropy": self.calibrate_isotropy,
        }

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        payload = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload
