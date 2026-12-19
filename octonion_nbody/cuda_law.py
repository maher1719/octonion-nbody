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
    extern __shared__ double smem[];
    const int B = blockDim.x;
    double* sh_x = smem;               // [B]
    double* sh_y = sh_x + B;           // [B]
    double* sh_z = sh_y + B;           // [B]
    double* sh_m = sh_z + B;           // [B]
    double* sh_M = sh_m + B;           // [24]
    double* sh_off = sh_M + 24;        // [8]

    const int tid = threadIdx.x;
    const int i = blockDim.x * blockIdx.x + tid;

    if (tid < 24) {
        sh_M[tid] = M[tid];
    }
    if (tid < 8) {
        sh_off[tid] = offset[tid];
    }

    const bool active = (i < n);
    const double xi = active ? pos[3 * i + 0] : 0.0;
    const double yi = active ? pos[3 * i + 1] : 0.0;
    const double zi = active ? pos[3 * i + 2] : 0.0;
    const double mi = active ? mass[i] : 0.0;
    const double g_mi = G_scaled * mi;

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    double local_pot = 0.0;

    for (int tile_start = 0; tile_start < n; tile_start += B) {
        int load_idx = tile_start + tid;
        if (load_idx < n) {
            sh_x[tid] = pos[3 * load_idx + 0];
            sh_y[tid] = pos[3 * load_idx + 1];
            sh_z[tid] = pos[3 * load_idx + 2];
            sh_m[tid] = mass[load_idx];
        }
        __syncthreads();

        if (active) {
            int tile_end = (tile_start + B < n) ? B : (n - tile_start);
            for (int t = 0; t < tile_end; ++t) {
                int j = tile_start + t;
                if (j == i) continue;

                double rx = xi - sh_x[t];
                double ry = yi - sh_y[t];
                double rz = zi - sh_z[t];

                double r_sq_raw = rx * rx + ry * ry + rz * rz;
                bool softened = (r_sq_raw < soft_sq);
                double r_sq = softened ? soft_sq : r_sq_raw;

                double inv_r_sq = 1.0 / r_sq;
                double scale = (g_mi * sh_m[t]) * inv_r_sq;

                double v[8];
                double norm_sq = 0.0;
                #pragma unroll
                for (int a = 0; a < 8; ++a) {
                    double val = sh_off[a] + scale * (
                        sh_M[3 * a + 0] * rx +
                        sh_M[3 * a + 1] * ry +
                        sh_M[3 * a + 2] * rz
                    );
                    v[a] = val;
                    norm_sq += val * val;
                }

                if (norm_sq < 1e-60) continue;
                double inv_leakage = rsqrt(norm_sq);
                if (j > i) {
                    local_pot -= norm_sq * inv_leakage;
                }

                double mx = 0.0;
                double my = 0.0;
                double mz = 0.0;
                #pragma unroll
                for (int a = 0; a < 8; ++a) {
                    double va = v[a];
                    mx += sh_M[3 * a + 0] * va;
                    my += sh_M[3 * a + 1] * va;
                    mz += sh_M[3 * a + 2] * va;
                }

                double coeff = scale * inv_leakage;
                if (softened) {
                    fx += coeff * mx;
                    fy += coeff * my;
                    fz += coeff * mz;
                } else {
                    double radial = (2.0 * inv_r_sq) * (rx * mx + ry * my + rz * mz);
                    fx += coeff * (mx - radial * rx);
                    fy += coeff * (my - radial * ry);
                    fz += coeff * (mz - radial * rz);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        double inv_m = 1.0 / mi;
        acc[3 * i + 0] = fx * inv_m;
        acc[3 * i + 1] = fy * inv_m;
        acc[3 * i + 2] = fz * inv_m;
        pot_out[i] = local_pot;
    }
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
    """Shared-memory tiled CUDA RawKernel with inv_r_sq + rsqrt inner loop."""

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
        self.shared_mem_bytes = (4 * self.block_size + 32) * 8
        self.use_cuda = cuda_available()

        if not self.use_cuda:
            if not fallback_to_cpu:
                raise RuntimeError("CUDA GPU or CuPy is not available.")
            self._kernel = None
            self._d_map = None
            self._d_offset = None
            return

        self._kernel = cp.RawKernel(_PAIRWISE_KERNEL_SRC, "non_assoc_gravity_kernel")
        self._d_map = cp.asarray(
            np.ascontiguousarray(self._spatial_map, dtype=np.float64)
        )
        self._d_offset = cp.asarray(
            np.ascontiguousarray(self._offset, dtype=np.float64)
        )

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
            shared_mem=self.shared_mem_bytes,
        )
        return cp.asnumpy(d_acc), float(cp.sum(d_pot).item())
