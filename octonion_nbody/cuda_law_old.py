import numpy as np

from .force_law import NonAssociativeGravityLaw

try:
    import cupy as cp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    cp = None

_PAIRWISE_KERNEL_SRC = r"""
extern "C" __global__
void non_assoc_gravity_kernel(
    const double* __restrict__ pos,
    const double* __restrict__ mass,
    const double* __restrict__ M,
    const double* __restrict__ offset,
    const int n,
    const double G_scaled,
    const double soft_sq,
    double* __restrict__ acc,
    double* __restrict__ pot_out
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;

    double xi = pos[3 * i + 0];
    double yi = pos[3 * i + 1];
    double zi = pos[3 * i + 2];
    double mi = mass[i];

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    double local_pot = 0.0;

    for (int j = 0; j < n; ++j) {
        if (j == i) continue;

        double rx = xi - pos[3 * j + 0];
        double ry = yi - pos[3 * j + 1];
        double rz = zi - pos[3 * j + 2];

        double r_sq_raw = rx * rx + ry * ry + rz * rz;
        bool softened = (r_sq_raw < soft_sq);
        double r_sq = softened ? soft_sq : r_sq_raw;

        double scale = (G_scaled * mi * mass[j]) / r_sq;

        double v[8];
        double norm_sq = 0.0;
        #pragma unroll
        for (int a = 0; a < 8; ++a) {
            double val = offset[a] + scale * (
                M[3 * a + 0] * rx +
                M[3 * a + 1] * ry +
                M[3 * a + 2] * rz
            );
            v[a] = val;
            norm_sq += val * val;
        }

        double leakage = sqrt(norm_sq);
        if (j > i) {
            local_pot -= leakage;
        }
        if (leakage < 1e-30) continue;

        double mx = 0.0;
        double my = 0.0;
        double mz = 0.0;
        #pragma unroll
        for (int a = 0; a < 8; ++a) {
            double va = v[a];
            mx += M[3 * a + 0] * va;
            my += M[3 * a + 1] * va;
            mz += M[3 * a + 2] * va;
        }

        double coeff = scale / leakage;
        if (softened) {
            fx += coeff * mx;
            fy += coeff * my;
            fz += coeff * mz;
        } else {
            double radial = (2.0 / r_sq) * (rx * mx + ry * my + rz * mz);
            fx += coeff * (mx - radial * rx);
            fy += coeff * (my - radial * ry);
            fz += coeff * (mz - radial * rz);
        }
    }

    double inv_m = 1.0 / mi;
    acc[3 * i + 0] = fx * inv_m;
    acc[3 * i + 1] = fy * inv_m;
    acc[3 * i + 2] = fz * inv_m;
    pot_out[i] = local_pot;
}
"""

def cuda_available() -> bool:
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False

class CudaNonAssociativeGravityLaw(NonAssociativeGravityLaw):
    """Fused CUDA RawKernel implementation with identical physics to CPU."""

    def __init__(
        self,
        gravitational_constant: float,
        softening_length: float,
        u_state: tuple[float, ...],
        q_state: tuple[float, ...],
        calibrate_isotropy: bool = True,
        block_size: int = 128,
        fallback_to_cpu: bool = True,
    ) -> None:
        super().__init__(
            gravitational_constant=gravitational_constant,
            softening_length=softening_length,
            u_state=u_state,
            q_state=q_state,
            calibrate_isotropy=calibrate_isotropy,
        )
        self.block_size = int(block_size)
        self.use_cuda = cuda_available()

        if not self.use_cuda:
            if not fallback_to_cpu:
                raise RuntimeError("CUDA GPU or CuPy is not available.")
            self._kernel = None
            self._d_map = None
            self._d_offset = None
            return

        self._kernel = cp.RawKernel(_PAIRWISE_KERNEL_SRC, "non_assoc_gravity_kernel")
        self._d_map = cp.asarray(np.ascontiguousarray(self._spatial_map, dtype=np.float64))
        self._d_offset = cp.asarray(np.ascontiguousarray(self._offset, dtype=np.float64))

    def all_pairs_accelerations_and_potential(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        chunk_size: int = 64,
    ) -> tuple[np.ndarray, float]:
        if not self.use_cuda:
            return super().all_pairs_accelerations_and_potential(
                positions, masses, chunk_size=chunk_size
            )

        n = int(positions.shape[0])
        d_pos = cp.asarray(np.ascontiguousarray(positions, dtype=np.float64))
        d_mass = cp.asarray(np.ascontiguousarray(masses, dtype=np.float64))
        d_acc = cp.empty((n, 3), dtype=cp.float64)
        d_pot = cp.empty((n,), dtype=cp.float64)

        grid = (n + self.block_size - 1) // self.block_size
        g_scaled = float(self.gravitational_constant * self.norm_scale)

        self._kernel(
            (grid,),
            (self.block_size,),
            (
                d_pos,
                d_mass,
                self._d_map,
                self._d_offset,
                np.int32(n),
                np.float64(g_scaled),
                np.float64(self.softening_sq),
                d_acc,
                d_pot,
            ),
        )
        return cp.asnumpy(d_acc), float(cp.sum(d_pot).item())
