from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from octonion_nbody import (
    AlgebraicVacuum,
    CudaNBodySimulator,
    G_ASTRONOMICAL,
    SimulationConfig,
    SystemBuilder,
)

JD_J2000 = 2451545.0
JD_2026_12_19 = 2461393.5  # 2026-12-19 00:00:00 UTC
DAYS_PER_JULIAN_YEAR = 365.25
M_SUN = 1.0

# Standard J2000.0 mean ecliptic Keplerian elements for all 8 major planets
SOLAR_SYSTEM_J2000 = {
    "Mercury": {
        "mass": 1.6601e-7,
        "a_au": 0.38709893,
        "e": 0.20563069,
        "inc_deg": 7.00487,
        "raan_deg": 48.33167,
        "lon_peri_deg": 77.45645,
        "mean_lon_j2000_deg": 252.25084,
        "color": "#94A3B8",
        "size": 5.0,
    },
    "Venus": {
        "mass": 2.4478e-6,
        "a_au": 0.72333199,
        "e": 0.00677323,
        "inc_deg": 3.39471,
        "raan_deg": 76.68069,
        "lon_peri_deg": 131.53298,
        "mean_lon_j2000_deg": 181.97973,
        "color": "#F59E0B",
        "size": 6.0,
    },
    "Earth": {
        "mass": 3.0035e-6,
        "a_au": 1.00000011,
        "e": 0.01671022,
        "inc_deg": 0.00005,
        "raan_deg": -11.26064,
        "lon_peri_deg": 102.94719,
        "mean_lon_j2000_deg": 100.46435,
        "color": "#2563EB",
        "size": 6.0,
    },
    "Mars": {
        "mass": 3.2272e-7,
        "a_au": 1.52366231,
        "e": 0.09341233,
        "inc_deg": 1.85061,
        "raan_deg": 49.57854,
        "lon_peri_deg": 336.04084,
        "mean_lon_j2000_deg": 355.45332,
        "color": "#DC2626",
        "size": 5.0,
    },
    "Jupiter": {
        "mass": 9.5479e-4,
        "a_au": 5.20336301,
        "e": 0.04839266,
        "inc_deg": 1.30530,
        "raan_deg": 100.55615,
        "lon_peri_deg": 14.75385,
        "mean_lon_j2000_deg": 34.40438,
        "color": "#EA580C",
        "size": 10.0,
    },
    "Saturn": {
        "mass": 2.8588e-4,
        "a_au": 9.53707032,
        "e": 0.05415060,
        "inc_deg": 2.48446,
        "raan_deg": 113.71504,
        "lon_peri_deg": 92.43194,
        "mean_lon_j2000_deg": 49.94432,
        "color": "#CA8A04",
        "size": 9.0,
    },
    "Uranus": {
        "mass": 4.3662e-5,
        "a_au": 19.19126393,
        "e": 0.04716771,
        "inc_deg": 0.76986,
        "raan_deg": 74.22988,
        "lon_peri_deg": 170.96424,
        "mean_lon_j2000_deg": 313.23218,
        "color": "#06B6D4",
        "size": 7.0,
    },
    "Neptune": {
        "mass": 5.1514e-5,
        "a_au": 30.06896348,
        "e": 0.00858587,
        "inc_deg": 1.76917,
        "raan_deg": 131.72169,
        "lon_peri_deg": 44.97135,
        "mean_lon_j2000_deg": 304.88003,
        "color": "#1D4ED8",
        "size": 7.0,
    },
}

def solve_kepler(mean_anom_rad: float, ecc: float, tol: float = 1e-13) -> float:
    """Solve M = E - e sin(E) via Newton-Raphson."""
    m = float(mean_anom_rad % (2.0 * np.pi))
    e_anom = m if ecc < 0.8 else np.pi
    for _ in range(50):
        delta = (e_anom - ecc * np.sin(e_anom) - m) / (1.0 - ecc * np.cos(e_anom))
        e_anom -= delta
        if abs(delta) < tol:
            break
    return float(e_anom)

def planet_state_at_jd(spec: dict, jd_epoch: float) -> tuple[np.ndarray, np.ndarray]:
    """Propagate J2000 elements to jd_epoch and rotate to J2000 ecliptic (AU, AU/yr)."""
    mu = G_ASTRONOMICAL * (M_SUN + spec["mass"])
    a, e = spec["a_au"], spec["e"]
    inc = np.deg2rad(spec["inc_deg"])
    raan = np.deg2rad(spec["raan_deg"])
    arg_peri = np.deg2rad(spec["lon_peri_deg"] - spec["raan_deg"])

    n_yr = float(np.sqrt(mu / (a**3)))
    dt_yr = (jd_epoch - JD_J2000) / DAYS_PER_JULIAN_YEAR
    mean_lon = np.deg2rad(spec["mean_lon_j2000_deg"]) + n_yr * dt_yr
    mean_anom = mean_lon - np.deg2rad(spec["lon_peri_deg"])

    ecc_anom = solve_kepler(mean_anom, e)
    cos_e, sin_e = np.cos(ecc_anom), np.sin(ecc_anom)
    fac = np.sqrt(1.0 - e * e)

    r_pf = np.array([a * (cos_e - e), a * fac * sin_e, 0.0], dtype=float)
    v_pf = (np.sqrt(mu * a) / (a * (1.0 - e * cos_e))) * np.array(
        [-sin_e, fac * cos_e, 0.0], dtype=float
    )

    cw, sw = np.cos(arg_peri), np.sin(arg_peri)
    ci, si = np.cos(inc), np.sin(inc)
    co, so = np.cos(raan), np.sin(raan)
    rot = (
        np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]])
        @ np.array([[1.0, 0.0, 0.0], [0.0, ci, -si], [0.0, si, ci]])
        @ np.array([[cw, -sw, 0.0], [sw, cw, 0.0], [0.0, 0.0, 1.0]])
    )
    return rot @ r_pf, rot @ v_pf

def build_full_solar_system(jd_epoch: float = JD_2026_12_19):
    builder = SystemBuilder(gravitational_constant=G_ASTRONOMICAL).add_body(
        "Sun",
        mass=M_SUN,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        color="#FBBF24",
        marker_size=14.0,
    )
    for name, spec in SOLAR_SYSTEM_J2000.items():
        r, v = planet_state_at_jd(spec, jd_epoch)
        builder.add_body(
            name=name,
            mass=spec["mass"],
            position=tuple(r.tolist()),
            velocity=tuple(v.tolist()),
            color=spec["color"],
            marker_size=spec["size"],
        )
    return builder.shift_to_barycenter().build()

def refined_perihelia(times_yr: np.ndarray, rel_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-step 3-point parabolic refinement of perihelion times and longitudes."""
    radii = np.linalg.norm(rel_xyz, axis=1)
    minima = np.where((radii[1:-1] < radii[:-2]) & (radii[1:-1] <= radii[2:]))[0] + 1
    p_times = []
    p_lons = []
    for k in minima:
        y0, y1, y2 = radii[k - 1], radii[k], radii[k + 1]
        denom = y0 - 2.0 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
        dt_sample = times_yr[k] - times_yr[k - 1]
        t_min = times_yr[k] + offset * dt_sample
        pos_interp = rel_xyz[k] + 0.5 * offset * (rel_xyz[k + 1] - rel_xyz[k - 1])
        p_times.append(t_min)
        p_lons.append(np.arctan2(pos_interp[1], pos_interp[0]))
    return np.asarray(p_times, dtype=float), np.unwrap(np.asarray(p_lons, dtype=float))

def run_mercury_5yr_test(
    years: float = 5.0,
    dt: float = 0.0001,
    eps_oct: float = 0.0,
    save_path: str = "outputs/full_solar_system_mercury_5yr.png",
) -> None:
    bodies = build_full_solar_system(JD_2026_12_19)
    vacuum = (
        AlgebraicVacuum.quaternionic_default(calibrate_isotropy=True)
        if eps_oct == 0.0
        else AlgebraicVacuum.weak_octonionic(eps_oct=eps_oct, calibrate_isotropy=True)
    )
    cfg = SimulationConfig(years=years, dt=dt, record_interval=5, vacuum=vacuum)
    result = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=True).run()

    merc_rel = result.relative_trajectory("Mercury", "Sun")
    kepler_rel = np.array(
        [
            planet_state_at_jd(
                SOLAR_SYSTEM_J2000["Mercury"],
                JD_2026_12_19 + float(t) * DAYS_PER_JULIAN_YEAR,
            )[0]
            for t in result.times
        ],
        dtype=float,
    )
    delta_3d = np.linalg.norm(merc_rel - kepler_rel, axis=1)
    radii = np.linalg.norm(merc_rel, axis=1)

    p_times, p_lons = refined_perihelia(result.times, merc_rel)
    period_days = float(np.mean(np.diff(p_times)) * DAYS_PER_JULIAN_YEAR)
    if len(p_lons) >= 3:
        raw_adv = np.diff(p_lons) - 2.0 * np.pi
        wrapped_adv = (raw_adv + np.pi) % (2.0 * np.pi) - np.pi
        orbits_per_century = 100.0 / (period_days / DAYS_PER_JULIAN_YEAR)
        arcsec_per_century = float(np.rad2deg(np.mean(wrapped_adv)) * 3600.0 * orbits_per_century)
    else:
        arcsec_per_century = float("nan")

    print(f"Full 9-body Solar System | Epoch: 2026-12-19 00:00 UTC (JD {JD_2026_12_19:.1f})")
    print(f"  Duration: {years:.1f} yr | dt = {dt} yr | eps_oct = {eps_oct:.1e}")
    print(f"  Mercury r_min  = {radii.min():.6f} AU (real: 0.307499 AU)")
    print(f"  Mercury r_max  = {radii.max():.6f} AU (real: 0.466697 AU)")
    print(f"  Mercury period = {period_days:.4f} days (real: 87.9691 days)")
    print(f"  Mercury perihelion advance (planetary N-body): {arcsec_per_century:+.1f} arcsec/century (Newtonian real: ~+532\"/cy; +43\"/cy GR omitted)")
    print(f"  Max 3D gap vs. unperturbed 2-body Kepler (5 yr): {delta_3d.max():.3e} AU")
    print(f"  Total system energy drift: {result.energy_drift_pct:.6f}%")

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    for name in ("Mercury", "Venus", "Earth", "Mars"):
        rel = result.relative_trajectory(name, "Sun")
        ax1.plot(rel[:, 0], rel[:, 1], color=SOLAR_SYSTEM_J2000[name]["color"], lw=1.3, label=name)
        ax1.scatter([rel[-1, 0]], [rel[-1, 1]], color=SOLAR_SYSTEM_J2000[name]["color"], s=28)
    ax1.scatter([0.0], [0.0], color="#FBBF24", s=120, zorder=5, label="Sun")
    ax1.set_title("Inner Solar System (Sun-Centered, 5 Years)")
    ax1.set_xlabel("X (AU)")
    ax1.set_ylabel("Y (AU)")
    ax1.axis("equal")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.plot(result.times, delta_3d, color="#2563EB", lw=1.7)
    ax2.set_title("Mercury 3D Shift vs. Unperturbed 2-Body Kepler (Planetary Pull)")
    ax2.set_xlabel("Elapsed Time (Julian Years)")
    ax2.set_ylabel("|r_Nbody(t) - r_Kepler(t)| (AU)")
    ax2.grid(True, ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out, dpi=220, bbox_inches="tight")
    print(f"Saved plot to {out}")

if __name__ == "__main__":
    run_mercury_5yr_test(years=5.0, dt=0.0001, eps_oct=0.0)
