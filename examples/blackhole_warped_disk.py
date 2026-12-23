"""
Black Hole Accretion Disk & Octonionic Inclination Pumping Demo (GPU / CPU)
===========================================================================

Simulates a central supermassive black hole (10^6 M_sun) surrounded by an N-body
accretion disk of 500 stars under an anisotropic octonionic vacuum (SO(3) -> SO(2)).

Demonstrates:
1. Device-resident shared-memory tiled CUDA execution (`CudaNBodySimulator`)
   with automatic CPU fallback.
2. Pure octonionic inclination pumping: inner stars lift into high-inclination
   polar halos while the outer disk twists into a warped X-shaped profile.
3. Diagnostic measurement of vertical disk spread (std z), peak polar height,
   barycentric recoil, and Hamiltonian energy conservation.
4. Export of 2D/3D static plots and H.264 MP4 animations.
"""

from pathlib import Path
import numpy as np

from octonion_nbody import (
    AlgebraicVacuum,
    CelestialBody,
    CudaNBodySimulator,
    OctonionState,
    SimulationConfig,
    SimulationVideoExporter,
    SimulationVisualizer,
    SystemBuilder,
)


def build_black_hole_disk(
    n_stars: int = 500,
    bh_mass: float = 1.0e6,
    r_min_au: float = 15.0,
    r_max_au: float = 120.0,
    include_flyby_star: bool = False,
    seed: int = 42,
) -> list[CelestialBody]:
    """Constructs a supermassive black hole surrounded by a thin stellar disk."""
    rng = np.random.default_rng(seed)
    builder = SystemBuilder()

    builder.add_body(
        "BlackHole",
        mass=bh_mass,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        color="#111827",
        marker_size=18.0,
    )

    radii = rng.uniform(r_min_au, r_max_au, size=n_stars)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)
    inclinations = rng.normal(0.0, np.deg2rad(0.25), size=n_stars)
    masses = rng.uniform(0.5, 5.0, size=n_stars)

    for idx in range(n_stars):
        is_inner = radii[idx] < 50.0
        builder.add_orbiter(
            f"Star_{idx}",
            mass=float(masses[idx]),
            around="BlackHole",
            radius=float(radii[idx]),
            phase_rad=float(phases[idx]),
            inclination_rad=float(inclinations[idx]),
            color="#38BDF8" if is_inner else "#F59E0B",
            marker_size=3.5,
        )

    if include_flyby_star:
        builder.add(
            CelestialBody.from_flyby(
                name="HypervelocityIntruder",
                mass=50.0,
                start_position=(-180.0, -140.0, 25.0),
                target_point=(25.0, 0.0, 0.0),
                speed=350.0,
                color="#EF4444",
                marker_size=9.0,
            )
        )

    return builder.shift_to_barycenter().build()


def analyze_disk_warping(result) -> dict[str, float]:
    """Computes vertical disk spread, max polar altitude, recoil, and energy drift."""
    bh_traj = result.trajectories["BlackHole"]
    star_names = [name for name in result.trajectories.keys() if name.startswith("Star_")]
    star_trajs = np.stack([result.trajectories[name] for name in star_names], axis=1)

    rel_pos = star_trajs - bh_traj[:, None, :]
    z_initial = float(np.std(rel_pos[0, :, 2]))
    z_final = float(np.std(rel_pos[-1, :, 2]))
    max_z = float(np.max(np.abs(rel_pos[:, :, 2])))
    bh_recoil = float(np.linalg.norm(bh_traj[-1] - bh_traj[0]))

    return {
        "n_frames": len(result.times),
        "n_stars": len(star_names),
        "z_initial_au": z_initial,
        "z_final_au": z_final,
        "max_z_au": max_z,
        "bh_recoil_au": bh_recoil,
        "energy_drift_pct": float(result.energy_drift_pct),
    }


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Anisotropic octonionic vacuum breaking SO(3) -> SO(2) with equivalence-principle scaling
    vac_octonionic = AlgebraicVacuum(
        u=OctonionState.from_split(
        (1, 10.0, 0, 0),
        (0, 0.0, 0, 0),
        octonionic_scale=0,
    ),
    q=OctonionState((0.0, 1.0, 0.5, 0, 0.0, 0, 0.0, 0)),
        calibrate_isotropy=True,
        offset_length_scale=1.0,
    )

    bodies = build_black_hole_disk(
        n_stars=500,
        bh_mass=1.0e6,
        include_flyby_star=False,
    )

    config = SimulationConfig(
        years=0.40,
        dt=2.0e-6,
        record_interval=50,
        softening_length_au=0.5,
        vacuum=vac_octonionic,
    )

    print("Running 501-body Black Hole Disk simulation on CUDA (with CPU fallback)...")
    result = CudaNBodySimulator(bodies, config, fallback_to_cpu=True).run()

    metrics = analyze_disk_warping(result)
    print("\n=== Black Hole Octonionic Disk Diagnostics ===")
    print(f"Recorded frames                      : {metrics['n_frames']} (stars: {metrics['n_stars']})")
    print(f"Initial Disk Vertical Spread (std z) : {metrics['z_initial_au']:.6f} AU")
    print(f"Final Disk Vertical Spread (std z)   : {metrics['z_final_au']:.6f} AU")
    print(f"Max Star Height Above/Below BH (|z|) : {metrics['max_z_au']:.4f} AU")
    print(f"Black Hole Barycentric Recoil        : {metrics['bh_recoil_au']:.6e} AU")
    print(f"Total Energy Drift (%)               : {metrics['energy_drift_pct']:.6e}%")

    # Render static 2D dashboard & interactive 3D HTML
    SimulationVisualizer.plot_dashboard_2d(
        result,
        center_body="BlackHole",
        save_path=str(output_dir / "blackhole_warped_dashboard_2d.png"),
        max_legend_items=10,
    )
    SimulationVisualizer.plot_3d(
        result,
        center_body="BlackHole",
        title="Black Hole Accretion Disk — Octonionic Inclination Pumping (0.40 yr)",
        save_html=str(output_dir / "blackhole_warped_disk_3d.html"),
    )

    # Export 2D and 3D MP4 animations
    exporter = SimulationVideoExporter(result, fps=30, dpi=150)
    exporter.export_2d_mp4(
        str(output_dir / "blackhole_warped_disk_2d.mp4"),
        max_frames=300,
        trail_length=60,
        center_body="BlackHole",
        bounds_au=135.0,
    )
    exporter.export_3d_mp4(
        str(output_dir / "blackhole_warped_disk_3d.mp4"),
        max_frames=300,
        trail_length=60,
        center_body="BlackHole",
        azim_spin_deg=90.0,
    )
    print(f"\nSaved plots and MP4 animations to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
