#!/usr/bin/env python3
"""Forensic diagnostics for an octonion-nbody Solar-System run.

Use this with the EXACT body list and SimulationConfig used for the original run:

    from diagnose_octonion_solar_run import run_diagnostics
    diagnostic = run_diagnostics(bodies=bodies, config=cfg)

The helper starts a fresh CPU NBodySimulator from those same initial conditions.
It records Mercury's heliocentric state at every integration step, locates
perihelia with cubic-Hermite interpolation, checks initial accelerations against
an independent Newtonian inverse-square calculation, and compares the CPU force
law against the CUDA kernel when CUDA is available.
"""
from __future__ import annotations

import csv
import json
import math
import time
import zipfile
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from octonion_nbody import (
    CudaNonAssociativeGravityLaw,
    NBodySimulator,
    cuda_available,
)


ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi
DAYS_PER_YEAR = 365.25


def _jsonable(value: Any) -> Any:
    """Convert common dataclass/NumPy values into JSON-safe objects."""
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _elements(r: np.ndarray, v: np.ndarray, mu: float) -> dict[str, Any]:
    """Two-body osculating elements relative to the Sun in the supplied frame."""
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rn = float(np.linalg.norm(r))
    if rn <= 0.0 or not np.isfinite(rn):
        return {"a_au": float("nan"), "e": float("nan"),
                "h": np.full(3, np.nan), "evec": np.full(3, np.nan),
                "varpi_rad": float("nan"), "energy": float("nan")}

    h = np.cross(r, v)
    evec = np.cross(v, h) / mu - r / rn
    specific_energy = 0.5 * float(np.dot(v, v)) - mu / rn
    a = -mu / (2.0 * specific_energy) if abs(specific_energy) > 1e-30 else float("inf")
    e = float(np.linalg.norm(evec))
    varpi = float(math.atan2(float(evec[1]), float(evec[0])))
    return {"a_au": float(a), "e": e, "h": h, "evec": evec,
            "varpi_rad": varpi, "energy": specific_energy}


def _hermite_state(
    r0: np.ndarray, v0: np.ndarray, r1: np.ndarray, v1: np.ndarray,
    dt: float, s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic-Hermite interpolation of position and its time derivative."""
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    r = h00 * r0 + h10 * dt * v0 + h01 * r1 + h11 * dt * v1

    dh00 = (6.0 * s2 - 6.0 * s) / dt
    dh10 = 3.0 * s2 - 4.0 * s + 1.0
    dh01 = (-6.0 * s2 + 6.0 * s) / dt
    dh11 = 3.0 * s2 - 2.0 * s
    v = dh00 * r0 + dh10 * v0 + dh01 * r1 + dh11 * v1
    return r, v


def _interpolate_perihelion(
    r0: np.ndarray, v0: np.ndarray, r1: np.ndarray, v1: np.ndarray, dt: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find r·v=0 on a negative-to-positive radial-motion crossing."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        rm, vm = _hermite_state(r0, v0, r1, v1, dt, mid)
        if float(np.dot(rm, vm)) > 0.0:
            hi = mid
        else:
            lo = mid
    s = 0.5 * (lo + hi)
    r_event, v_event = _hermite_state(r0, v0, r1, v1, dt, s)
    return s * dt, r_event, v_event


def _newtonian_accelerations(
    positions: np.ndarray, masses: np.ndarray, gravitational_constant: float,
) -> np.ndarray:
    """Independent direct O(N²) Newtonian acceleration reference (unsoftened)."""
    n = len(masses)
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        dr = positions[i] - positions
        r2 = np.einsum("ij,ij->i", dr, dr)
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        if np.any(r2[mask] <= 0.0):
            raise ValueError("Coincident bodies make the Newtonian reference singular.")
        out[i] = -gravitational_constant * np.sum(
            masses[mask, None] * dr[mask] / np.power(r2[mask, None], 1.5), axis=0
        )
    return out


def _conserved_quantities(
    positions: np.ndarray, velocities: np.ndarray, masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_mass = float(np.sum(masses))
    momentum = np.sum(masses[:, None] * velocities, axis=0)
    angular_momentum = np.sum(masses[:, None] * np.cross(positions, velocities), axis=0)
    center_of_mass = np.sum(masses[:, None] * positions, axis=0) / total_mass
    return momentum, angular_momentum, center_of_mass


def run_diagnostics(
    bodies: Sequence[Any],
    config: Any,
    output_dir: str | Path | None = None,
    sun_name: str = "Sun",
    mercury_name: str = "Mercury",
    progress_every_pct: int = 10,
    run_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run and log a diagnostic replay using the supplied exact initial conditions.

    Parameters
    ----------
    bodies:
        The same CelestialBody objects used by the original Solar-System run.
    config:
        The same SimulationConfig object. The run is repeated from its initial
        state; the original simulator object is not modified.
    output_dir:
        Directory for report, CSVs, JSON metadata and a ZIP archive.
    sun_name, mercury_name:
        Names of the heliocentric reference and target bodies.
    progress_every_pct:
        Progress-log interval. Set to 0 to disable intermediate progress lines.
    run_context:
        Optional run provenance such as the JD epoch, EPS_OCT, and original
        backend. This is metadata only; it does not change the simulation.
    """
    if not bodies:
        raise ValueError("bodies cannot be empty")
    names = [b.name for b in bodies]
    if len(names) != len(set(names)):
        raise ValueError("Body names must be unique")
    if sun_name not in names or mercury_name not in names:
        raise ValueError(
            f"Expected bodies named {sun_name!r} and {mercury_name!r}; found {names}"
        )

    sun_i = names.index(sun_name)
    mer_i = names.index(mercury_name)
    masses = np.asarray([b.mass for b in bodies], dtype=np.float64)
    dt = float(config.dt)
    years = float(config.years)
    stride = int(config.record_interval)
    steps = int(round(years / dt))
    actual_years = steps * dt
    if dt <= 0.0 or years <= 0.0 or stride < 1:
        raise ValueError("Invalid SimulationConfig: dt, years and record_interval")
    if abs(actual_years - years) > max(1e-12, 1e-9 * years):
        raise ValueError(
            f"years/dt is not integral: years={years}, dt={dt}, steps={steps}, "
            f"actual duration={actual_years}"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(output_dir) if output_dir else Path("outputs") / f"octonion_diagnostics_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.txt"
    timeseries_path = out / "timeseries.csv"
    perihelia_path = out / "perihelia.csv"
    metadata_path = out / "run_metadata.json"
    zip_path = out.with_suffix(".zip")

    log_file = report_path.open("w", encoding="utf-8")

    def log(message: str = "") -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    start_wall = time.perf_counter()
    try:
        # Fresh simulator: guarantees this starts from the exact supplied initial state.
        sim = NBodySimulator(bodies, config)
        pos0 = np.asarray(sim.positions, dtype=np.float64).copy()
        vel0 = np.asarray(sim.velocities, dtype=np.float64).copy()
        law = sim.force_law
        mu = float(config.gravitational_constant) * (masses[sun_i] + masses[mer_i])

        log("=" * 78)
        log("OCTONION N-BODY / MERCURY PERIHELION FORENSIC DIAGNOSTICS")
        log(f"UTC start               : {datetime.now(timezone.utc).isoformat()}")
        log(f"Bodies                  : {len(bodies)} ({', '.join(names)})")
        log(f"Duration                : {years:.12g} yr")
        log(f"dt                      : {dt:.12g} yr ({dt * DAYS_PER_YEAR:.8g} d)")
        log(f"Steps                   : {steps:,}")
        log(f"Record interval         : {stride} steps")
        log(f"Recorded diagnostic dt  : {stride * dt:.12g} yr")
        log(f"G                       : {float(config.gravitational_constant):.16g}")
        log(f"Softening length        : {float(config.softening_length):.16g} AU")
        log(f"Calibrate isotropy      : {bool(config.calibrate_isotropy)}")
        log(f"u_state                 : {list(config.u_state)}")
        log(f"q_state                 : {list(config.q_state)}")
        if run_context:
            log("Run context             : " + json.dumps(_jsonable(run_context), sort_keys=True))

        singular_values = np.linalg.svd(np.asarray(law._spatial_map), compute_uv=False)
        offset_norm = float(np.linalg.norm(law._offset))
        anisotropy = float(singular_values.max() / singular_values.min()) if singular_values.min() > 0 else float("inf")
        log("\n[1] ASSOCIATOR-INDUCED SPATIAL MAP")
        log(f"Spatial-map singular values : {np.array2string(singular_values, precision=15)}")
        log(f"Singular-value ratio max/min: {anisotropy:.16g}")
        log(f"Offset norm                 : {offset_norm:.16g}")
        log(f"Norm scale                  : {float(law.norm_scale):.16g}")

        # Test whether the actual initial force law is numerically Newtonian.
        acc_model = np.asarray(sim._accelerations, dtype=np.float64)
        acc_newton = _newtonian_accelerations(pos0, masses, float(config.gravitational_constant))
        acc_delta = acc_model - acc_newton
        acc_abs = np.linalg.norm(acc_delta, axis=1)
        acc_ref = np.linalg.norm(acc_newton, axis=1)
        acc_rel = acc_abs / np.maximum(acc_ref, 1e-30)
        pair_distances = []
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                pair_distances.append(float(np.linalg.norm(pos0[i] - pos0[j])))
        min_pair_distance = min(pair_distances)
        log("\n[2] INITIAL FORCE-LAW VS INDEPENDENT NEWTONIAN REFERENCE")
        log(f"Minimum pair separation       : {min_pair_distance:.16g} AU")
        log(f"Softening / min separation    : {float(config.softening_length) / min_pair_distance:.6e}")
        if min_pair_distance > 100.0 * float(config.softening_length):
            log("Softening check              : no initial pair is near the softening scale.")
        else:
            log("Softening check              : at least one pair may be affected by softening; interpret the Newtonian mismatch accordingly.")
        log(f"Max abs acceleration mismatch: {float(acc_abs.max()):.16e} AU/yr^2")
        log(f"RMS abs acceleration mismatch: {float(np.sqrt(np.mean(acc_delta**2))):.16e} AU/yr^2")
        log(f"Max bodywise relative mismatch: {float(acc_rel.max()):.16e}")
        log(f"RMS bodywise relative mismatch: {float(np.sqrt(np.mean(acc_rel**2))):.16e}")

        # The original user's runner uses CudaNBodySimulator. Compare its CUDA
        # force kernel with the CPU force law at the identical initial state.
        cuda_comparison: dict[str, Any] = {"available": False}
        log("\n[2b] CPU FORCE LAW VS CUDA FORCE KERNEL")
        if cuda_available():
            try:
                cuda_law = CudaNonAssociativeGravityLaw(
                    gravitational_constant=float(config.gravitational_constant),
                    softening_length=float(config.softening_length),
                    u_state=tuple(config.u_state),
                    q_state=tuple(config.q_state),
                    calibrate_isotropy=bool(config.calibrate_isotropy),
                    fallback_to_cpu=False,
                )
                acc_cuda, _ = cuda_law.all_pairs_accelerations_and_potential(pos0, masses)
                cuda_delta = np.asarray(acc_cuda) - acc_model
                cuda_abs = np.linalg.norm(cuda_delta, axis=1)
                cuda_rel = cuda_abs / np.maximum(np.linalg.norm(acc_model, axis=1), 1e-30)
                cuda_comparison = {
                    "available": True,
                    "max_abs_acceleration_difference": float(cuda_abs.max()),
                    "rms_abs_acceleration_difference": float(np.sqrt(np.mean(cuda_delta**2))),
                    "max_bodywise_relative_difference": float(cuda_rel.max()),
                    "rms_bodywise_relative_difference": float(np.sqrt(np.mean(cuda_rel**2))),
                }
                log("CUDA kernel available       : yes")
                log(f"Max abs CPU/CUDA difference : {cuda_comparison['max_abs_acceleration_difference']:.16e} AU/yr^2")
                log(f"RMS abs CPU/CUDA difference : {cuda_comparison['rms_abs_acceleration_difference']:.16e} AU/yr^2")
                log(f"Max bodywise relative diff  : {cuda_comparison['max_bodywise_relative_difference']:.16e}")
            except Exception as exc:
                cuda_comparison = {"available": True, "error": repr(exc)}
                log(f"CUDA kernel comparison failed: {exc!r}")
        else:
            log("CUDA kernel available       : no (CUDA comparison skipped)")

        r0 = pos0[mer_i] - pos0[sun_i]
        v0 = vel0[mer_i] - vel0[sun_i]
        elem0 = _elements(r0, v0, mu)
        P0, L0, C0 = _conserved_quantities(pos0, vel0, masses)
        E0 = float(sim.total_energy())
        log("\n[3] INITIAL MERCURY OSCULATING STATE")
        log(f"r_helio [AU]             : {np.array2string(r0, precision=16)}")
        log(f"v_helio [AU/yr]          : {np.array2string(v0, precision=16)}")
        log(f"h = r x v                : {np.array2string(elem0['h'], precision=16)}")
        log(f"h_z                     : {float(elem0['h'][2]):+.16e}")
        h0_norm = float(np.linalg.norm(elem0["h"]))
        inclination0 = math.degrees(math.acos(float(np.clip(elem0["h"][2] / h0_norm, -1.0, 1.0)))) if h0_norm > 0.0 else float("nan")
        log(f"inclination to +z       : {inclination0:.12f} deg (h_z sign fixes orbital sense)")
        log(f"a_osculating             : {elem0['a_au']:.16g} AU")
        log(f"e_osculating             : {elem0['e']:.16g}")
        log(f"varpi from e-vector      : {math.degrees(elem0['varpi_rad']):.12f} deg")
        log(f"Kepler period from a     : {2.0 * math.pi * math.sqrt(elem0['a_au']**3 / mu) * DAYS_PER_YEAR:.12f} d")
        log(f"Initial total energy     : {E0:.16e}")
        log(f"Initial total momentum   : {np.array2string(P0, precision=16)}")
        log(f"Initial total angular mom: {np.array2string(L0, precision=16)}")
        log(f"Initial barycenter       : {np.array2string(C0, precision=16)} AU")

        metadata = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "package": "octonion-nbody",
            "run_context": _jsonable(run_context or {}),
            "config": _jsonable(config),
            "bodies": [
                {"name": b.name, "mass": float(b.mass),
                 "position_au": list(map(float, b.position)),
                 "velocity_au_per_year": list(map(float, b.velocity))}
                for b in bodies
            ],
            "force_law": {
                "spatial_map_singular_values": singular_values.tolist(),
                "anisotropy_ratio_max_min": anisotropy,
                "offset_norm": offset_norm,
                "norm_scale": float(law.norm_scale),
            },
            "initial_acceleration_comparison": {
                "max_abs_mismatch": float(acc_abs.max()),
                "rms_abs_mismatch": float(np.sqrt(np.mean(acc_delta**2))),
                "max_bodywise_relative_mismatch": float(acc_rel.max()),
                "rms_bodywise_relative_mismatch": float(np.sqrt(np.mean(acc_rel**2))),
                "minimum_pair_separation_au": min_pair_distance,
            },
            "cpu_cuda_acceleration_comparison": cuda_comparison,
            "mercury_initial_osculating": {
                "a_au": elem0["a_au"], "eccentricity": elem0["e"],
                "varpi_deg": math.degrees(elem0["varpi_rad"]),
                "h": elem0["h"].tolist(),
            },
        }

        events: list[dict[str, Any]] = []
        energy_values: list[float] = []
        momentum_drift_values: list[float] = []
        angular_drift_values: list[float] = []
        com_drift_values: list[float] = []
        osculating_times: list[float] = []
        osculating_varpi: list[float] = []

        previous_r = r0.copy()
        previous_v = v0.copy()
        previous_radial = float(np.dot(previous_r, previous_v))
        progress_step = max(1, int(steps * progress_every_pct / 100)) if progress_every_pct > 0 else steps + 1
        next_progress = progress_step
        tsv_fields = [
            "time_yr", "total_energy", "relative_energy", "px", "py", "pz",
            "Lx", "Ly", "Lz", "com_x", "com_y", "com_z",
            "mercury_r_x", "mercury_r_y", "mercury_r_z",
            "mercury_v_x", "mercury_v_y", "mercury_v_z",
            "mercury_a_au", "mercury_e", "mercury_varpi_e_deg", "mercury_hz",
        ]
        with timeseries_path.open("w", newline="", encoding="utf-8") as tsv_file:
            writer = csv.DictWriter(tsv_file, fieldnames=tsv_fields)
            writer.writeheader()

            # Save the t=0 diagnostics row.
            P, L, C = P0, L0, C0
            writer.writerow({
                "time_yr": 0.0, "total_energy": E0, "relative_energy": 0.0,
                "px": P[0], "py": P[1], "pz": P[2],
                "Lx": L[0], "Ly": L[1], "Lz": L[2],
                "com_x": C[0], "com_y": C[1], "com_z": C[2],
                "mercury_r_x": r0[0], "mercury_r_y": r0[1], "mercury_r_z": r0[2],
                "mercury_v_x": v0[0], "mercury_v_y": v0[1], "mercury_v_z": v0[2],
                "mercury_a_au": elem0["a_au"], "mercury_e": elem0["e"],
                "mercury_varpi_e_deg": math.degrees(elem0["varpi_rad"]),
                "mercury_hz": elem0["h"][2],
            })
            energy_values.append(E0)
            momentum_drift_values.append(0.0)
            angular_drift_values.append(0.0)
            com_drift_values.append(0.0)
            osculating_times.append(0.0)
            osculating_varpi.append(elem0["varpi_rad"])

            log("\n[4] REPLAY / PERIHELION EVENT DETECTION")
            log("Running a fresh CPU NBodySimulator with the supplied initial conditions...")
            for step_idx in range(1, steps + 1):
                sim.step(dt)
                now = step_idx * dt
                pos = np.asarray(sim.positions, dtype=np.float64)
                vel = np.asarray(sim.velocities, dtype=np.float64)
                r = pos[mer_i] - pos[sun_i]
                v = vel[mer_i] - vel[sun_i]
                radial = float(np.dot(r, v))

                # A perihelion is a local minimum of heliocentric radius: r·v crosses - to +.
                if previous_radial < 0.0 <= radial:
                    event_dt, r_event, v_event = _interpolate_perihelion(
                        previous_r, previous_v, r, v, dt
                    )
                    event_time = (step_idx - 1) * dt + event_dt
                    event_elem = _elements(r_event, v_event, mu)
                    varpi_r = float(math.atan2(float(r_event[1]), float(r_event[0])))
                    varpi_e = float(event_elem["varpi_rad"])
                    angle_delta = math.atan2(math.sin(varpi_r - varpi_e), math.cos(varpi_r - varpi_e))
                    events.append({
                        "index": len(events) + 1,
                        "time_yr": event_time,
                        "varpi_r_rad": varpi_r,
                        "varpi_r_deg_wrapped": math.degrees(varpi_r),
                        "varpi_e_rad": varpi_e,
                        "r_peri_au": float(np.linalg.norm(r_event)),
                        "z_peri_au": float(r_event[2]),
                        "a_au": event_elem["a_au"],
                        "eccentricity": event_elem["e"],
                        "h_z": float(event_elem["h"][2]),
                        "r_vs_evec_angle_diff_arcsec": angle_delta * ARCSEC_PER_RAD,
                    })

                previous_r = r.copy()
                previous_v = v.copy()
                previous_radial = radial

                if step_idx % stride == 0 or step_idx == steps:
                    E = float(sim.total_energy())
                    P, L, C = _conserved_quantities(pos, vel, masses)
                    elem = _elements(r, v, mu)
                    energy_values.append(E)
                    momentum_drift_values.append(float(np.linalg.norm(P - P0)))
                    angular_drift_values.append(float(np.linalg.norm(L - L0)) / max(float(np.linalg.norm(L0)), 1e-30))
                    com_drift_values.append(float(np.linalg.norm(C - C0)))
                    osculating_times.append(now)
                    osculating_varpi.append(elem["varpi_rad"])
                    writer.writerow({
                        "time_yr": now, "total_energy": E,
                        "relative_energy": (E - E0) / max(abs(E0), 1e-30),
                        "px": P[0], "py": P[1], "pz": P[2],
                        "Lx": L[0], "Ly": L[1], "Lz": L[2],
                        "com_x": C[0], "com_y": C[1], "com_z": C[2],
                        "mercury_r_x": r[0], "mercury_r_y": r[1], "mercury_r_z": r[2],
                        "mercury_v_x": v[0], "mercury_v_y": v[1], "mercury_v_z": v[2],
                        "mercury_a_au": elem["a_au"], "mercury_e": elem["e"],
                        "mercury_varpi_e_deg": math.degrees(elem["varpi_rad"]),
                        "mercury_hz": elem["h"][2],
                    })

                if progress_step <= steps and step_idx >= next_progress:
                    pct = 100.0 * step_idx / steps
                    log(f"  progress {pct:6.2f}% | step {step_idx:,}/{steps:,} | perihelia {len(events)}")
                    next_progress += progress_step

        # Save event log.
        event_fields = [
            "index", "time_yr", "varpi_r_deg_wrapped", "r_peri_au", "z_peri_au",
            "a_au", "eccentricity", "h_z", "r_vs_evec_angle_diff_arcsec",
        ]
        with perihelia_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=event_fields)
            writer.writeheader()
            for event in events:
                writer.writerow({k: event[k] for k in event_fields})

        log("\n[5] PERIHELION REGRESSION")
        if len(events) >= 3:
            event_times = np.asarray([e["time_yr"] for e in events], dtype=np.float64)
            event_angles = np.unwrap(np.asarray([e["varpi_r_rad"] for e in events], dtype=np.float64))
            slope_rad_per_year, intercept = np.polyfit(event_times, event_angles, 1)
            slope_arcsec_cy = float(slope_rad_per_year * ARCSEC_PER_RAD * 100.0)
            fitted = slope_rad_per_year * event_times + intercept
            residual_arcsec = (event_angles - fitted) * ARCSEC_PER_RAD
            period_days = np.diff(event_times) * DAYS_PER_YEAR
            log(f"Perihelia detected            : {len(events)}")
            log(f"Mean anomalistic period      : {float(np.mean(period_days)):.12f} d")
            log(f"Period standard deviation    : {float(np.std(period_days)):.12f} d")
            log(f"First / last event time      : {event_times[0]:.12f} / {event_times[-1]:.12f} yr")
            log(f"Perihelion varpi slope       : {slope_arcsec_cy:+.9f} arcsec/century")
            log(f"Perihelion fit residual RMS  : {float(np.sqrt(np.mean(residual_arcsec**2))):.9f} arcsec")
            log(f"Perihelion fit residual max  : {float(np.max(np.abs(residual_arcsec))):.9f} arcsec")
            log(f"Mean |r-angle - e-angle|     : {float(np.mean(np.abs([e['r_vs_evec_angle_diff_arcsec'] for e in events]))):.9e} arcsec")
            log(f"Max  |r-angle - e-angle|     : {float(np.max(np.abs([e['r_vs_evec_angle_diff_arcsec'] for e in events]))):.9e} arcsec")
            half = len(events) // 2
            if half >= 2 and len(events) - half >= 2:
                s1 = np.polyfit(event_times[:half], event_angles[:half], 1)[0] * ARCSEC_PER_RAD * 100.0
                s2 = np.polyfit(event_times[half:], event_angles[half:], 1)[0] * ARCSEC_PER_RAD * 100.0
                log(f"First-half / second-half slope: {s1:+.9f} / {s2:+.9f} arcsec/century")
        else:
            slope_arcsec_cy = float("nan")
            log(f"Only {len(events)} perihelia detected; not enough for a regression.")

        log("\n[6] CONSERVATION / INTEGRATION DIAGNOSTICS")
        Earr = np.asarray(energy_values, dtype=np.float64)
        Erel = (Earr - E0) / max(abs(E0), 1e-30)
        log(f"Energy endpoint drift         : {float(Erel[-1]) * 100.0:+.12e}%")
        log(f"Energy peak-to-peak band      : {float(np.ptp(Earr)) / max(abs(E0), 1e-30):.12e}")
        log(f"Max |relative energy error|   : {float(np.max(np.abs(Erel))):.12e}")
        log(f"Max total-momentum drift      : {float(np.max(momentum_drift_values)):.12e} M_sun AU/yr")
        log(f"Max relative angular-momentum drift: {float(np.max(angular_drift_values)):.12e}")
        log(f"Max barycenter displacement  : {float(np.max(com_drift_values)):.12e} AU")
        log(f"Mercury final h_z             : {float(_elements(
            np.asarray(sim.positions)[mer_i] - np.asarray(sim.positions)[sun_i],
            np.asarray(sim.velocities)[mer_i] - np.asarray(sim.velocities)[sun_i], mu
        )["h"][2]):+.12e}")

        # All-sample osculating-vector angle trend provides a second, independent
        # estimate that does not depend on detecting discrete perihelion events.
        ot = np.asarray(osculating_times, dtype=np.float64)
        ov = np.unwrap(np.asarray(osculating_varpi, dtype=np.float64))
        osculating_slope = float(np.polyfit(ot, ov, 1)[0] * ARCSEC_PER_RAD * 100.0) if len(ot) >= 3 else float("nan")
        log(f"Sampled osculating-e-vector slope: {osculating_slope:+.9f} arcsec/century")
        log("\n[7] INTERPRETATION FLAGS")
        if offset_norm < 1e-12 and anisotropy < 1.0000001:
            log("Vacuum geometry: offset is effectively zero and the spatial map is isotropic.")
            if float(acc_rel.max()) < 1e-9:
                log("Force-law check: initial accelerations agree with Newtonian gravity to high precision.")
                log("If the perihelion slope is still retrograde, investigate initial-state frame,")
                log("planetary masses/ephemeris, and the perihelion-angle extraction/convention.")
            else:
                log("Force-law check: mismatch detected despite the nominal zero-offset isotropic setup.")
        else:
            log("Vacuum geometry is not exactly zero-offset/isotropic; Newtonian equivalence is not automatic.")
        if len(events) >= 3 and abs(slope_arcsec_cy) > 100.0 and abs(osculating_slope) > 100.0:
            if math.copysign(1.0, slope_arcsec_cy) != math.copysign(1.0, osculating_slope):
                log("WARNING: perihelion-event and sampled-e-vector slopes have opposite signs.")
            else:
                log("Perihelion-event and sampled-e-vector slope signs agree.")
        log("NOTE: this script validates the run's internal force and orbital diagnostics;")
        log("it does not independently validate the ephemeris used to create the initial state.")

        log("\n[8] OUTPUT FILES")
        log(f"Report     : {report_path}")
        log(f"Timeseries : {timeseries_path}")
        log(f"Perihelia  : {perihelia_path}")
        wall = time.perf_counter() - start_wall
        log(f"Wall time  : {wall:.3f} s")
        log("=" * 78)

        metadata["results"] = {
            "steps_completed": steps,
            "actual_duration_years": actual_years,
            "perihelia_detected": len(events),
            "perihelion_slope_arcsec_per_century": slope_arcsec_cy,
            "sampled_osculating_slope_arcsec_per_century": osculating_slope,
            "energy_endpoint_relative": float(Erel[-1]),
            "energy_peak_to_peak_relative": float(np.ptp(Earr) / max(abs(E0), 1e-30)),
            "max_relative_energy_error": float(np.max(np.abs(Erel))),
            "max_relative_angular_momentum_drift": float(np.max(angular_drift_values)),
            "max_barycenter_displacement_au": float(np.max(com_drift_values)),
            "wall_time_seconds": wall,
        }
        metadata_path.write_text(json.dumps(_jsonable(metadata), indent=2) + "\n", encoding="utf-8")

    finally:
        log_file.close()

    # Bundle only the compact text/CSV/JSON diagnostic artifacts.
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (report_path, timeseries_path, perihelia_path, metadata_path):
            archive.write(path, arcname=path.name)

    print(f"\nDiagnostic archive created: {zip_path.resolve()}", flush=True)
    return {
        "output_dir": str(out.resolve()),
        "report": str(report_path.resolve()),
        "timeseries": str(timeseries_path.resolve()),
        "perihelia": str(perihelia_path.resolve()),
        "metadata": str(metadata_path.resolve()),
        "archive": str(zip_path.resolve()),
    }


def run_step_refinement(
    bodies: Sequence[Any],
    config: Any,
    factors: Sequence[int] = (1, 2, 4),
    output_dir: str | Path = "outputs/octonion_dt_refinement",
    run_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optional three-resolution study: dt, dt/2, dt/4.

    This deliberately reruns the complete integration at each resolution.
    The physical diagnostic sampling interval is kept approximately constant
    by multiplying record_interval by the refinement factor; perihelion event
    detection still runs at every integration step.

    For a 100-year run with dt=1e-4 yr, factors (1,2,4) require 1M + 2M +
    4M integration steps. Run this only after the single-resolution report
    confirms that the baseline force law is the intended Newtonian model.
    """
    if not is_dataclass(config):
        raise TypeError("config must be a dataclass instance such as SimulationConfig")
    normalized = tuple(int(x) for x in factors)
    if not normalized or any(x < 1 for x in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("factors must be unique positive integers, e.g. (1, 2, 4)")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for factor in normalized:
        refined_config = replace(
            config,
            dt=float(config.dt) / factor,
            record_interval=int(config.record_interval) * factor,
        )
        run_dir = root / f"dt_div_{factor}"
        print(f"\n### Starting refinement factor {factor}: dt={refined_config.dt:.12g} yr ###", flush=True)
        paths = run_diagnostics(
            bodies=bodies,
            config=refined_config,
            output_dir=run_dir,
            run_context=run_context,
        )
        metadata = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        result = metadata.get("results", {})
        rows.append({
            "factor": factor,
            "dt_yr": float(refined_config.dt),
            "steps": int(round(float(refined_config.years) / float(refined_config.dt))),
            "perihelia": result.get("perihelia_detected"),
            "perihelion_slope_arcsec_per_century": result.get("perihelion_slope_arcsec_per_century"),
            "osculating_slope_arcsec_per_century": result.get("sampled_osculating_slope_arcsec_per_century"),
            "energy_peak_to_peak_relative": result.get("energy_peak_to_peak_relative"),
            "archive": paths["archive"],
        })

    summary_json = root / "refinement_summary.json"
    summary_csv = root / "refinement_summary.csv"
    summary_json.write_text(json.dumps(_jsonable(rows), indent=2) + "\n", encoding="utf-8")
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        fields = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nSTEP-REFINEMENT SUMMARY", flush=True)
    for row in rows:
        print(
            f"dt={row['dt_yr']:.12g} yr | perihelia slope="
            f"{row['perihelion_slope_arcsec_per_century']} arcsec/cy | "
            f"e-vector slope={row['osculating_slope_arcsec_per_century']} arcsec/cy",
            flush=True,
        )
    print(f"Summary JSON: {summary_json.resolve()}", flush=True)
    print(f"Summary CSV : {summary_csv.resolve()}", flush=True)
    return {
        "summary_json": str(summary_json.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "runs": rows,
    }


if __name__ == "__main__":
    raise SystemExit(
        "Import run_diagnostics() into the script/notebook where your exact "
        "Solar-System bodies and SimulationConfig are defined; see the module docstring."
    )
