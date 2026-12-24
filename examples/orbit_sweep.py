"""Rerun the old linear-embedding two-body orbits: original vs two-sided potential.
Needs numpy, matplotlib and octonion-nbody."""
import numpy as np
import matplotlib.pyplot as plt
from octonion_nbody import OctonionAlgebra

Q = [0, 1, 0.5, 0, 0, 0, 0, 0]
RUNS = [  # u, central mass, steps, embedding strength c
    # c was inferred from the old plots (original.py says 1.5, which does not match them)
    ([1, 10, 0, 0, 0, 10, 0, 0], 10, 30000, 0.5),
    ([1, 10, 10, 0, 0, 0, 0, 0], 10, 50000, 0.1),
    ([0.1, 1, 1, 0, 0, 1, 0, 0], 1000, 50000, 0.1),
    ([1, 10, 0, 0, 0, 0, 0, 5], 1000, 50000, 0.5),
]

def run(u, mc, steps, c, two_sided, dt=0.01):
    u, q = (np.asarray(v, float) / np.linalg.norm(v) for v in (u, Q))
    A = OctonionAlgebra().associator_matrix(u, q)
    M, o = c * A[:, [6, 5, 7]], A[:, 3]
    signs = (1, -1) if two_sided else (1,)
    x, v = np.array([2, 0, 0.1]), np.array([0, 0.4, 0.05])
    X, V = np.zeros(3), np.zeros(3)
    path, energy = np.empty((steps, 3)), np.empty(steps)
    for k in range(steps):               # semi-implicit Euler, as in original.py
        r = x - X
        F = 0
        for s in signs:
            w = o + s * (M @ r)
            F = F - s * (M.T @ w) / max(np.linalg.norm(w), 1e-30) / len(signs)
        v = v + F * dt
        V = V - F / mc * dt
        x = x + v * dt
        X = X + V * dt
        U = sum(np.linalg.norm(o + s * (M @ (x - X))) for s in signs) / len(signs)
        energy[k] = 0.5 * v @ v + 0.5 * mc * V @ V + U
        path[k] = x - X
    return path, energy, np.linalg.norm(o)

if __name__ == "__main__":
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for col, (u, mc, steps, c) in enumerate(RUNS):
        for row, two in enumerate((False, True)):
            p, e, off = run(u, mc, steps, c, two)
            drift = abs(e[-1] - e[0]) / e[0] * 100
            centre = (p.max(0) + p.min(0)) / 2
            print(f"u={u} two_sided={two} |o|={off:.3f} drift={drift:.6f}% "
                  f"box_centre={np.round(centre, 2)} max|z|={abs(p[:,2]).max():.2f}")
            ax = axes[row, col]
            ax.plot(p[:, 0], p[:, 1], lw=0.5)
            ax.plot(0, 0, "k.")
            ax.set_aspect("equal")
            ax.set_title(f"{'two-sided' if two else 'original'}\nu={u}", fontsize=9)
    plt.tight_layout()
    plt.savefig("orbit_sweep.png", dpi=150)
