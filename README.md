<p align="center">
  <a href="https://github.com/maher1719/octonion-nbody/blob/main/examples/outputs/cropped.gif">
    <img src="https://raw.githubusercontent.com/maher1719/octonion-nbody/main/examples/outputs/cropped.gif" alt="Cropped octonion N-body demo" width="48%">
  </a>
  <a href="https://github.com/maher1719/octonion-nbody/blob/main/examples/outputs/sgr_a_18_stars_fast.gif">
    <img src="https://raw.githubusercontent.com/maher1719/octonion-nbody/main/examples/outputs/sgr_a_18_stars_fast.gif" alt="Sagittarius a 18 stars orbit" width="48%">
  </a>
</p>

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-maher1719%2Foctonion--nbody-black?logo=github)](https://github.com/maher1719/octonion-nbody)
[![PyPI version](https://img.shields.io/pypi/v/octonion-nbody.svg)](https://pypi.org/project/octonion-nbody/)
[![DOI](https://zenodo.org/badge/github/1502695274.svg)](https://doi.org/10.5281/zenodo.25581007)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/maher1719/octonion-nbody)
[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/maher1719/octonion-nbody?utm_source=readme&utm_medium=badge)

# octonion_nbody

Composable N-body gravity simulation engine (and Collisionless) driven by the norm of an octonionic associator \([E, u, q]\), backed by `HolographicMultiplier` and integrated with second-order symplectic Velocity Verlet on CPU (row-tiled NumPy) or GPU (shared-memory tiled CUDA via CuPy).

## Features

- **Exact linear associator operator:** Precomputes the 8 × 8 matrix A satisfying \(A E = [E, u, q]\) once per run from `HolographicMultiplier`, matching direct octonion multiplication to floating-point precision with optional mean-singular-value normalisation (`calibrate_isotropy=True`; this rescales the spatial map but does **not** make an anisotropic vacuum isotropic, see `anisotropy_ratio`).
- **Arbitrary system construction:** Define any N-body configuration via explicit 3D vectors (`add_body`), relative 3D circular orbits (`add_orbiter` / `CelestialBody.from_circular_orbit`), aimed intruders (`CelestialBody.from_flyby`), barycenter centering (`shift_to_barycenter`), or solar-system presets (`build_solar_system`, `make_rogue_star`).
- **JSON configuration I/O:** Load and export systems with `SystemBuilder.from_json` / `from_dict` and `SystemBuilder.to_json` / `to_dict` without editing Python code.
- **CPU & device-resident CUDA backends:** Run row-tiled vectorized NumPy (`NBodySimulator`, default `chunk_size=64`) or a device-resident shared-memory tiled CUDA `RawKernel` (`CudaNBodySimulator`, `inv_r_sq` + `rsqrt` inner loop) that keeps state on VRAM across steps and falls back cleanly to CPU when CUDA is unavailable.
- **Decoupled visualization & MP4 export:** Render 2D dashboards (inertial or parent-centered), static 3D Matplotlib plots, interactive 3D Plotly HTML scenes (`SimulationVisualizer`), and H.264 `yuv420p` MP4 animations (`SimulationVideoExporter`, including automatic even-dimension padding for arbitrary DPIs).

## Package Structure

```text
octonion_nbody/
├── __init__.py
├── algebra.py         # HolographicMultiplier + OctonionAlgebra
├── builder.py         # SystemBuilder (fluent API + JSON I/O + barycenter shift)
├── cuda_law.py        # CudaNonAssociativeGravityLaw (shared-memory tiled RawKernel)
├── cuda_simulator.py  # CudaNBodySimulator (device-resident Velocity Verlet)
├── domain.py          # CelestialBody, SimulationConfig, SimulationResult
├── force_law.py       # NonAssociativeGravityLaw (row-tiled NumPy + exact operator)
├── presets.py         # build_solar_system, make_rogue_star
├── simulator.py       # NBodySimulator (CPU Velocity Verlet)
├── vacuum.py          # AlgebraicVacuum for custom parameters u, q 
├── video.py           # SimulationVideoExporter (2D/3D MP4 via Matplotlib + FFmpeg)
└── visualization.py   # SimulationVisualizer (2D/3D Matplotlib + Plotly)
tests/
├── test_cuda_simulator.py
├── test_custome_u_q.py
├── test_full_correctness.py
├── test_octonion_nbody.py
└── test_scenarios.py
```


Installation

Requires Python 3.10 or newer. MP4 video export requires ffmpeg on PATH (for example, sudo apt install ffmpeg).

```bash
pip install octonion-nbody
```
Or locally if you cloned the repo
```bash
# Editable install with test suite
pip install -e ".[dev]"

# Optional CUDA support: pick the extra that matches your driver
pip install -e ".[dev,cuda12]"   # CUDA 12 drivers (alias: .[cuda])
pip install -e ".[dev,cuda13]"   # CUDA 13 drivers

# Run tests
python3 -m pytest
```


## Quick Start


1. Build a custom system in Python

```python
import numpy as np
from octonion_nbody import (
    CelestialBody,
    NBodySimulator,
    SimulationConfig,
    SimulationVisualizer,
    SystemBuilder,
)

bodies = (
    SystemBuilder()
    .add_body("Primary", mass=1.2, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), color="#FBBF24", marker_size=14.0)
    .add_orbiter("Planet", mass=1.5e-5, around="Primary", radius=1.0, phase_rad=0.4, color="#2563EB", marker_size=7.0)
    .add_orbiter("Moon", mass=2.0e-7, around="Planet", radius=0.012, inclination_rad=np.deg2rad(12.0), retrograde=True)
    .add(
        CelestialBody.from_flyby(
            name="Intruder",
            mass=2.5,
            start_position=(-25.0, -18.0, 5.0),
            target_point=(0.5, 0.0, 0.0),
            speed=12.0,
        )
    )
    .shift_to_barycenter()
    .build()
)

result = NBodySimulator(bodies, SimulationConfig(years=8.0, dt=0.0005)).run()
SimulationVisualizer.plot_dashboard_2d(result, center_body="Primary", save_path="dashboard_2d.png")
```


2. Load a system from JSON

```python
from octonion_nbody import NBodySimulator, SimulationConfig, SystemBuilder

bodies = SystemBuilder.from_json("systems/binary_flyby.json").build()
result = NBodySimulator(bodies, SimulationConfig(years=8.0, dt=0.0005)).run()
```


3. Run on GPU (with automatic CPU fallback)

```python
from octonion_nbody import CudaNBodySimulator, SimulationConfig, build_solar_system, make_rogue_star

bodies = build_solar_system(rogue_star=make_rogue_star(mass=7.0))
result = CudaNBodySimulator(
    bodies,
    SimulationConfig(years=12.0, dt=0.0005, record_interval=10),
    fallback_to_cpu=True,
).run()
```


4. Export 2D and 3D MP4 videos

```python
from octonion_nbody import SimulationVideoExporter

exporter = SimulationVideoExporter(result, fps=30, dpi=150)
exporter.export_2d_mp4("outputs/inner_sun_centered.mp4", max_frames=300, trail_length=180, center_body="Sun", bounds_au=2.5)
exporter.export_3d_mp4("outputs/full_system_3d.mp4", max_frames=240, trail_length=200, azim_spin_deg=60.0)
```

Units default to astronomical units (AU), solar years (yr), and solar masses (M_sun), with $G = 4\pi^2\ \mathrm{AU}^3,\mathrm{yr}^{-2},M_\odot^{-1}$.

Benchmarks & CPU/GPU Parity

Measured locally in IEEE 754 float64 comparing NBodySimulator (CPU) against device-resident CudaNBodySimulator on an NVIDIA GeForce RTX 2050 (sm_86, CuPy RawKernel, synchronized via cp.cuda.Stream.null.synchronize()):

Multi-scenario parity & speed (inv_r_sq + rsqrt shared-memory kernel)

## Quick Explanation

The vectors u and q are octonion expressions where each real entry's position gives its basis index (e0 through e7). In the octonion associator [E, u, q], the quaternionic components (e0 to e3) vanish because quaternions are associative, while the resulting e5, e6, and e7 components map directly to the (x, y, z) positions in 3D space (leaving e4 as the remaining Cayley–Dickson channel).
In the code, tension sets the gravitational coupling strength between two bodies. It is currently hardcoded to match universal gravity (G = 4π² AU³ yr⁻² M_sun⁻¹) for realistic Solar System simulations, and is designed as a pluggable value—planned in future versions to keep universal gravity as the default while allowing custom values for parameter testing.



### Multi-scenario parity & speed (inv_r_sq + rsqrt shared-memory kernel)

| Scenario | Max Pos Diff | Max Energy Diff | CPU (ms/step) | GPU (ms/step) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Solar + Rogue (N = 11) | `7.025e-14` | `2.274e-13` | `0.177` | `0.125` | `1.42x` |
| Binary + Flyby (N = 4) | `0.000e+00` | `2.842e-14` | `0.118` | `0.115` | `1.02x` |
| Softened Cluster (N = 193, r < 1e-5 AU) | `2.910e-11` | `1.526e-05` | `17.962` | `1.263` | `14.22x` |
| Non-zero Offset (N = 64) | `1.355e-20` | `4.547e-13` | `2.319` | `0.330` | `7.03x` |
| Medium Cluster (N = 500) | `6.776e-21` | `4.547e-13` | `147.644` | `3.564` | `41.43x` |

### Larger-N cluster scaling (step throughput, inv_r_sq + rsqrt shared-memory kernel, v0.2.x)

All benchmarks done in i5 12450H , and nvidia RTX 2050

version 0.2.x

| Bodies (N) | CPU (ms/step) | GPU (ms/step) | Speedup |
| ---: | ---: | ---: | ---: |
| `200` | `19.343` | `1.089` | `17.76x` |
| `1000` | `399.712` | `4.201` | `95.14x` |
| `5000` | `9186.829` | `56.779` | `161.80x` |


Version 0.5.x enhancement in CPU speed

| Bodies (N) | CPU (ms/step) | GPU (ms/step) | Speedup |
| ---: | ---: | ---: | ---: |
| `200` | `4.220` | `1.052` | `4.01x` |
| `1000` | `127.879` | `3.966` | `32.24x` |
| `5000` | `3443.924` | `56.086` | `61.40x` |



In the softened close-pair stress test (r < 1e-5 AU), pair potential energy scales near 1e10, so the 1.526e-05 absolute difference corresponds to ~1.5e-15 relative floating-point reduction difference between row-tiled CPU accumulation and block-tiled GPU accumulation.

## New Additions (Custom Vacuum, Unified Scenarios & CI)

- **User-defined `(u, q)` algebraic vacuum (`octonion_nbody/vacuum.py`):** Construct immutable 8-component `OctonionState` objects (`from_quaternionic`, `from_split`, `random`, `normalized`, `with_octonionic_perturbation`) and pair them inside `AlgebraicVacuum` (`quaternionic_default`, `weak_octonionic`, `from_json`, `to_json`). Pass `vacuum=...` directly to `SimulationConfig` on both `NBodySimulator` and `CudaNBodySimulator`.
- **Single-file JSON scenarios (`octonion_nbody/scenario.py`):** Load and save `"bodies"`, `"vacuum"`, and `"simulation"` together via `load_scenario_json`, `load_scenario_dict`, and `save_scenario_json`.
- **Vacuum video examples (`examples/vacuum_videos.py`):** Render Star-centered 2D precession and 3D rotating-camera inclination-pumping MP4 animations directly from `scenarios/custom_vacuum_rosette.json`.
- **Packaging & CI:** Supports OS-independent installs across Python `3.10`–`3.15` (`requires-python = ">=3.10,<3.16"`), with GitHub Actions CI (`.github/workflows/ci.yml`) installing `ffmpeg` and running the full `pytest` suite on every push and pull request.

### Custom `(u, q)` vacuum & unified scenario usage

```python
from octonion_nbody import (
    AlgebraicVacuum,
    CudaNBodySimulator,
    OctonionState,
    SimulationConfig,
    SimulationVideoExporter,
    load_scenario_json,
)

# Load bodies, vacuum, and integration settings from one file
bodies, cfg = load_scenario_json("scenarios/custom_vacuum_rosette.json")
result = CudaNBodySimulator(bodies, cfg, fallback_to_cpu=True).run()

# Or build (u, q) directly in Python
# The default u,q are u= (1.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) 
# q= (0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
vac = AlgebraicVacuum(
    u=OctonionState.from_split((0.5, 2.0, -0.3, 0.1), (1.0, 0.0, -0.5, 0.25), octonionic_scale=2.0e-6),
    q=OctonionState((0.0, 1.0, -0.4, 0.2, 0.0, 1.0e-6, 0.0, -1.0e-6)),
    calibrate_isotropy=True,
)
res_custom = CudaNBodySimulator(bodies, SimulationConfig(years=12.0, dt=0.0005, vacuum=vac)).run()

exporter = SimulationVideoExporter(res_custom, fps=30, dpi=150)
exporter.export_2d_mp4("outputs/vacuum_rosette_2d.mp4", max_frames=360, trail_length=None, center_body="Star", bounds_au=1.55)
exporter.export_3d_mp4("outputs/vacuum_rosette_3d.mp4", max_frames=300, trail_length=None, center_body="Star", azim_spin_deg=90.0)
```


### Parity, Momentum & Conservative Scaling Diagnostics

Verified with `octonion-nbody` across zero, small, and large algebraic vacuum offsets:

| Profile | `\|offset\|` | Singular values (anisotropy) | `U(rel)` vs `U(-rel)` rel diff | `\|sum F\| / max\|F\|` |
| :--- | :--- | :--- | :--- | :--- |
| `default` (`offset=0`) | `0.000e+00` | `[0.89, 0.89, 0.89]` | `0.000e+00` | `8.378e-17` |
| `small_offset` | `7.761e-06` | `[0.89, 0.89, 0.89]` | `0.000e+00` | `8.941e-17` |
| `big_offset` | `1.454e+00` | `[1.7998, 1.0615, 1.0615]` | `0.000e+00` | `1.106e-16` |

Two-body conservative check (`center = 1000`, `orbiter = 1`, `big_offset`, `2 yr`):

| `dt` | Current `\|dP\|` | Current `dE p2p/\|E\|` | Symmetrized `\|dP\|` | Symmetrized `dE p2p/\|E\|` | Energy band shrink |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2e-04` | `3.813e-12` | `3.114e-02` | `1.199e-12` | `3.114e-02` | — |
| `1e-04` | `1.080e-12` | `7.891e-03` | `3.063e-12` | `7.891e-03` | `3.946x` |
| `5e-05` | `2.889e-12` | `2.000e-03` | `4.466e-12` | `2.000e-03` | `3.946x` |


Even at `|offset| = 1.454` (axisymmetric prolate anisotropy `[1.7998, 1.0615, 1.0615]`), parity `U(rel) == U(-rel)` holds to `0.000e+00`, Newton's third law holds to `~1e-16`, total momentum drift stays at `~1e-12`, and halving `dt` cuts peak-to-peak energy oscillation by `3.946x` (matching second-order symplectic Velocity Verlet scaling).


### Advanced diagnostics (v0.2.2)

| Experiment | Measured quantity | Value |
| :--- | :--- | ---: |
| Exp 5: Mercury bound sweep | `EPS_OCT` matching `43 arcsec/century` (`0.01194 deg/cy`) | `1.750e-14` |
| Exp 6: 3-body non-additivity gap | Relative triangle gap at `eps = 0` / `eps = 1e-2` | `0.3148` / `0.2571` |
| Exp 7: `SO(3)` rotation of `(e1, e2, e3)` | Max singular-value delta / max `&#124;dr(t)&#124;` | `6.925e-12` / `1.600e-01 AU` |
| Exp 8: Velocity Verlet order | Log-log global error slope (`dt` in `1e-3..1.25e-4 yr`) | `2.029` |


### 100-Year 9-Body Solar System Validation (`2026-12-19` to `2126-12-19`, `eps_oct = 0.0`, v0.3.0)

Integrating the Sun and all 8 major planets on the `CUDA` backend (`JD 2461393.5`, `quaternionic_default` vacuum, `softening_length_au = 1e-05`, fixed `0.001 yr` snapshot cadence = `100,001` snapshots per run) yields `415` captured Mercury perihelia per level (`~7.98"` synodic fit RMS) and confirms clean second-order Velocity Verlet convergence:

- **Initial force-law equivalence:** `8.714913e-16` max bodywise relative acceleration mismatch (`4.142967e-16` RMS; minimum pair separation `4.629994e-01 AU`).
- **1-year CPU / CUDA trajectory parity:** `CUDA` `0.525 s` vs. `CPU` `0.831 s`; max position difference `0.000000e+00 AU` (`Saturn`, `Uranus`, `Neptune`), `2.220446e-16 AU` (`Jupiter`), `5.027227e-15 AU` (`Earth`), and `2.895460e-13 AU` (`Mercury`).

| `dt` (yr) | Steps | `record_interval` | Raw `d(varpi)/dt` (`"/cy`) | Period (`days`) | Fit RMS (`"`) | Energy relative band | Endpoint drift (`%`) | Elapsed (`s`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.000100` | `1,000,000` | `10` | `-523.963442` | `87.968069` | `7.984178` | `3.845241e-09` | `1.499015e-09` | `44.60` |
| `0.000050` | `2,000,000` | `20` | `+262.849601` | `87.968073` | `7.981300` | `9.613524e-10` | `3.777581e-10` | `78.91` |
| `0.000025` | `4,000,000` | `40` | `+459.555921` | `87.968074` | `7.980775` | `2.404993e-10` | `6.832566e-11` | `157.66` |
| **Richardson (`0.0001` / `0.00005`)** | — | — | **`+525.120616`** | — | — | — | — | — |
| **Richardson (`0.00005` / `0.000025`)** | — | — | **`+525.124694`** | — | — | — | — | — |

Observed convergence order across the three levels is **`1.99997757`**, the two Richardson estimates agree to **`0.004078"/cy`**, and each halving of `dt` cuts the relative energy band by `~4x` (`3.845e-09` -> `9.614e-10` -> `2.405e-10`). The extrapolated **`+525.12"/cy`** rate matches classical Newtonian planetary precession (`~+532"/cy`, excluding General Relativity's `+42.98"/cy` and single-century osculating vs. multi-millennium secular mean-element differences) without applying any ad-hoc two-body bias subtraction. Reproduced in run archive `mercury_clean_convergence_20261219T223513Z`.

### Sagittarius A* 18-Star Cluster Validation (200 Years, v0.5.1+)

To verify long-term orbital stability in high-eccentricity, strong-field regimes, the engine was tested on a 200-year integration of the **Sagittarius A\*** supermassive black hole and 18 tracked S-stars (illustrated in `examples/outputs/sgr_a_18_stars.gif`). Across 401 recorded snapshots, simulated periapsis (`Min`) and apoapsis (`Max`) distances match analytical Keplerian orbital bounds within sub-AU margins—including extreme close passages such as **Star\_S62** at `17.76 AU`—while total energy drift remains bounded at `7.662421e-04%` and barycentric black hole recoil stays minimal at `7.284438e-02 AU`.

#### Sagittarius A* Full 18-Star Orbital Bounds (200 Years)

| Star | Simulated Min (AU) | Real Min (AU) | Simulated Max (AU) | Real Max (AU) |
| :--- | :---: | :---: | :---: | :---: |
| **Star_S4711** | 143.65 | 143.65 | 1094.50 | 1094.75 |
| **Star_S62** | 17.76 | 17.76 | 1462.69 | 1462.44 |
| **Star_S55** | 246.11 | 246.11 | 1517.59 | 1517.49 |
| **Star_S2** | 118.40 | 118.40 | 1928.28 | 1928.20 |
| **Star_S38** | 208.38 | 208.38 | 2108.14 | 2108.22 |
| **Star_S18** | 1029.43 | 1029.43 | 2862.17 | 2862.57 |
| **Star_S13** | 1242.00 | 1242.00 | 3078.21 | 3078.00 |
| **Star_S9** | 793.24 | 793.24 | 3663.42 | 3663.16 |
| **Star_S14** | 56.00 | 56.00 | 4627.48 | 4630.20 |
| **Star_S12** | 272.91 | 272.91 | 4612.35 | 4613.49 |
| **Star_S17** | 1755.48 | 1755.51 | 4066.24 | 4067.09 |
| **Star_S4** | 1779.92 | 1779.92 | 4059.92 | 4060.68 |
| **Star_S60** | 905.15 | 905.15 | 5512.17 | 5512.05 |
| **Star_S8** | 651.69 | 651.70 | 5964.74 | 5967.90 |
| **Star_S29** | 952.27 | 952.27 | 6048.51 | 6049.73 |
| **Star_S31** | 1653.86 | 1653.86 | 5691.05 | 5691.74 |
| **Star_S19** | 1063.40 | 1063.40 | 7444.69 | 7443.80 |
| **Star_S1** | 2160.68 | 2160.68 | 7572.29 | 7572.12 |

#### Sagittarius A* 200-Year System Diagnostics

| Metric | Value |
| :--- | :--- |
| **Recorded frames** | `401` (stars: `18`) |
| **Initial Cluster Vertical Spread ($z$)** | `669.8986 AU` |
| **Final Cluster Vertical Spread ($z$)** | `1878.2802 AU` |
| **Max Star Height Above/Below BH ($\|z\|$)** | `6056.2038 AU` |
| **Black Hole Barycentric Recoil** | `7.284438e-02 AU` |
| **Total Energy Drift (%)** | `7.662421e-04%` |


## Physical Scope & Limitations

- **Mathematical testbed, not a replacement for General Relativity:** `octonion-nbody` models instantaneous pairwise interactions from an associator norm and does not include finite propagation speed ($c$), light bending, Shapiro delay, or gravitational radiation.
- **Pairwise non-additive potential:** Each pair $(i, j)$ satisfies Newton's third law and conserves total Hamiltonian energy, yet summing separate Euclidean norms does not derive from a single linear field equation such as Poisson's equation or Einstein's field equations.
- **Long-range force law with a non-zero offset:** For a quaternionic `(u, q)` the offset `[E3, u, q]` is zero and the force is exactly Newtonian. For a non-zero offset the position-dependent part of the pair potential falls like `1/r^2`, so beyond a crossover radius the force falls like `1/r^3`, not `1/r^2`. By default the offset is an absolute energy in the chosen units, so the crossover radius depends on the masses (light pairs leave the Newtonian regime first) and on the unit system. Set `offset_length_scale` (AU by default) in `AlgebraicVacuum` / `SimulationConfig` to make the offset proportional to `G m_i m_j`: the force then scales with `m_i m_j` for every pair and the vacuum is unit-independent.
- **Softening is a repulsive core:** inside `softening_length` the force has constant magnitude and points away from the partner (the potential has its minimum at `r = softening_length`). It is not Plummer softening.
- **Strong observational bounds on `EPS_OCT`:** Nonzero octonionic vacuum components (`e4..e7`) break $SO(3)$ isotropy and produce Stark-like precession and angular-momentum drift (for example, `+1.9115 deg/orbit` at `EPS_OCT = 3.0e-6`), far above Solar System limits such as Mercury's `43 arcseconds` (`0.0119 deg`) per century.

## The parameters u and q
In previous versions, u and q (octonion expressions) parameters were tested; each change of elements yields a different orbit for further reading and inspection [Different orbits plots: Resulted Orbit from different parameters](https://doi.org/10.6084/m9.figshare.33868075), [original codes: Jupyter notebook code and results](https://doi.org/10.6084/m9.figshare.33867997) and [preprint: Octonionic Associator Interactions: Exact Newtonian Limit on the Quaternionic Sector, a Closed Coupling Law, and Stable N-Body Dynamics](https://doi.org/10.6084/m9.figshare.33867982)

## GitDiagram

[![Architecture diagram of maher1719/octonion-nbody](https://gitdiagram.com/maher1719/octonion-nbody/diagram.png)](https://gitdiagram.com/maher1719/octonion-nbody?utm_source=readme&utm_medium=picture)

```mermaid
%% Generated by https://gitdiagram.com/maher1719/octonion-nbody
flowchart TD

subgraph group_system["System Definition"]
  node_builder["System Builder<br/>[builder.py]"]
  node_presets["System Presets<br/>[presets.py]"]
  node_scenario["Scenario JSON<br/>[scenario.py]"]
  node_domain["Bodies and Config<br/>[domain.py]"]
end

subgraph group_physics["Gravity Physics"]
  node_vacuum["Algebraic Vacuum<br/>[vacuum.py]"]
  node_algebra["Octonion Algebra<br/>[algebra.py]"]
  node_force["CPU Force Law<br/>[force_law.py]"]
  node_cuda_force["CUDA Force Law<br/>[cuda_law.py]"]
end

subgraph group_compute["Simulation Backends"]
  node_cpu_sim["CPU Integrator<br/>[simulator.py]"]
  node_cuda_sim["CUDA Integrator<br/>[cuda_simulator.py]"]
end

subgraph group_results["Results and Rendering"]
  node_result["Simulation Result<br/>[domain.py]"]
  node_visualizer["Interactive and Static Plots<br/>[visualization.py]"]
  node_video["MP4 Export<br/>[video.py]"]
end

node_user(("User"))

node_user -->|"defines system"| node_builder
node_user -->|"selects preset"| node_presets
node_user -->|"loads scenario"| node_scenario
node_builder -->|"creates bodies"| node_domain
node_presets -->|"creates bodies"| node_domain
node_scenario -->|"builds bodies"| node_builder
node_scenario -->|"configures simulation"| node_domain
node_scenario -->|"loads vacuum"| node_vacuum
node_domain -->|"holds vacuum config"| node_vacuum
node_user -->|"runs simulation"| node_cpu_sim
node_user -->|"runs on GPU"| node_cuda_sim
node_cpu_sim -->|"reads config"| node_domain
node_cpu_sim -->|"computes forces"| node_force
node_force -->|"builds associator"| node_algebra
node_cuda_sim -->|"reads config"| node_domain
node_cuda_sim -->|"launches kernel"| node_cuda_force
node_cuda_force -->|"extends force law"| node_force
node_cuda_sim -->|"falls back"| node_cpu_sim
node_cpu_sim -->|"returns result"| node_result
node_cuda_sim -->|"returns result"| node_result
node_user -->|"renders plots"| node_visualizer
node_user -->|"exports animation"| node_video
node_result -->|"provides trajectories"| node_visualizer
node_result -->|"provides trajectories"| node_video

click node_builder "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/builder.py"
click node_presets "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/presets.py"
click node_scenario "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/scenario.py"
click node_domain "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/domain.py"
click node_vacuum "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/vacuum.py"
click node_algebra "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/algebra.py"
click node_force "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/force_law.py"
click node_cuda_force "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/cuda_law.py"
click node_cpu_sim "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/simulator.py"
click node_cuda_sim "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/cuda_simulator.py"
click node_result "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/domain.py"
click node_visualizer "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/visualization.py"
click node_video "https://github.com/maher1719/octonion-nbody/blob/main/octonion_nbody/video.py"

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a
class node_builder,node_presets,node_scenario,node_domain,node_user toneBlue
class node_vacuum,node_algebra,node_force,node_cuda_force toneAmber
class node_cpu_sim,node_cuda_sim toneMint
class node_result,node_visualizer,node_video toneRose
```



## Troubleshooting: Stale Python Bytecode

Python caches compiled modules as `.pyc` files inside `__pycache__` directories. By default, timestamp-based bytecode validation uses the source file's modification timestamp and size to determine whether cached bytecode is still valid.

In unusual development or deployment scenarios, replacing a Python source file while preserving its recorded timestamp and file size can cause an outdated bytecode cache to be reused. This is especially relevant to rapid source modifications, editable installations, and workflows that replace files in place.

**This is not normally an installation requirement for users installing a clean wheel using pip.** Wheel distributions generally contain Python source files rather than precompiled `.pyc` files, and the local interpreter generates its own bytecode.

### When troubleshooting an outdated implementation

If the behavior of the installed package does not match the current source code, first verify which installation Python is importing:

```bash
python - <<'PY'
import sys
import octonion_nbody
import octonion_nbody.force_law as force_law

print("Python executable:", sys.executable)
print("Package location:", octonion_nbody.__file__)
print("Force-law location:", force_law.__file__)
PY
```

For a source checkout, remove its generated bytecode caches:

```bash
find octonion_nbody tests \
    -type d -name __pycache__ -prune -exec rm -rf {} +
```

Then rerun the tests using the same Python interpreter:

```bash
python -m pytest -q
```

Alternatively, execute tests using an isolated bytecode cache:

```bash
CACHE_DIR="$(mktemp -d)"

PYTHONPYCACHEPREFIX="$CACHE_DIR" \
python -m pytest -q

STATUS=$?
rm -rf "$CACHE_DIR"
exit "$STATUS"
```

### Checked-hash bytecode for managed deployments

Python supports checked-hash `.pyc` files through PEP 552. Unlike timestamp-based bytecode, checked-hash bytecode is validated against the source file's contents.

For deployments that manage their own bytecode compilation, this mode can be generated with:

```bash
python -m compileall \
    --invalidation-mode checked-hash \
    -f -q path/to/site-packages/octonion_nbody
```

This is an optional deployment-hardening measure, not a requirement for normal package installation.

For bug reports involving potentially outdated imports, please include the Python executable, Python version, and imported module locations.


## AI Disclosure

The underlying HolographicMultiplier engine, octonionic associator gravity formulation (compute_E_gravity and leakage-gradient model), solar-system + rogue-star problem setup, scientific direction, local execution, and numerical benchmarking were created and verified by Maher Ben Abdessalem.

An AI coding assistant (Google LLM) was used during software engineering and packaging to assist with:
• Refactoring the prototype script into modular classes (domain.py, builder.py, force_law.py, simulator.py, presets.py, visualization.py, video.py, cuda_law.py, and cuda_simulator.py) while keeping HolographicMultiplier unchanged.
• Deriving the exact $8 \times 8$ linear associator operator, isotropic SVD scaling calibration, Velocity Verlet update, row-tiled NumPy reduction, and shared-memory tiled CUDA RawKernel.
• Drafting JSON serialization (from_json / to_json), FFmpeg MP4 animation export (SimulationVideoExporter), pytest unit tests, pyproject.toml, CITATION.cff, and this README.md.

All generated code was reviewed, executed locally on CPU and NVIDIA GeForce RTX 2050 hardware, and checked against direct octonionic associator evaluation and CPU/GPU parity assertions before release.

Author & Citation

• Author: Maher Ben Abdessalem — ORCID: 0000-0001-5948-9718
• Machine-readable citation metadata is provided in `CITATION.cff`.

License

Released under the Apache v2 License.


