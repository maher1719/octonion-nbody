import numpy as np

from .force_law import NonAssociativeGravityLaw

try:
    import cupy as cp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    cp = None

_PAIRWISE_KERNEL_SRC = r"""
#define GRAM_CANCELLATION_RTOL 1.0e-8
extern "C" __global__
void non_assoc_gravity_kernel(
    const double* __restrict__ pos,
    const double* __restrict__ mass,
    const double* __restrict__ gram,      // K = M^T M, row-major 3x3
    const double* __restrict__ cvec,      // c = M^T offset
    const double offset_sq,               // |offset|^2
    const int scaled_offset,              // 1: offset gain = tension / ell, 0: absolute offset
    const double inv_ell,                 // 1 / offset_length_scale (used when scaled_offset)
    const int n,
    const double G_scaled,
    const double soft_sq,
    double* __restrict__ acc,
    double* __restrict__ pot_out,
    int* __restrict__ fallback_flag
) {
    extern __shared__ double smem[];
    const int B = blockDim.x;
    double* sh_x = smem;               // [B]
    double* sh_y = sh_x + B;           // [B]
    double* sh_z = sh_y + B;           // [B]
    double* sh_m = sh_z + B;           // [B]
    double* sh_K = sh_m + B;           // [9]
    double* sh_c = sh_K + 9;           // [3]

    const int tid = threadIdx.x;
    const int i = blockDim.x * blockIdx.x + tid;

    if (tid < 9) {
        sh_K[tid] = gram[tid];
    }
    if (tid < 3) {
        sh_c[tid] = cvec[tid];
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

                const double rx = xi - sh_x[t];
                const double ry = yi - sh_y[t];
                const double rz = zi - sh_z[t];

                const double r_sq_raw = rx * rx + ry * ry + rz * rz;
                const bool softened = (r_sq_raw < soft_sq);
                const double r_sq = softened ? soft_sq : r_sq_raw;
                const double inv_r_sq = 1.0 / r_sq;

                const double tension = g_mi * sh_m[t];
                const double scale = tension * inv_r_sq;
                const double gain = scaled_offset ? tension * inv_ell : 1.0;

                // Symmetrised pair potential U_s = (|o + s| + |o - s|) / 2 with
                // s = scale * M rel. Only 3-vectors are needed:
                //   |o +- s|^2 = gain^2 |o|^2 +- 2 gain scale (c . rel) + scale^2 rel^T K rel
                //   M^T (o +- s) = gain c +- scale K rel
                const double kx = sh_K[0] * rx + sh_K[1] * ry + sh_K[2] * rz;
                const double ky = sh_K[3] * rx + sh_K[4] * ry + sh_K[5] * rz;
                const double kz = sh_K[6] * rx + sh_K[7] * ry + sh_K[8] * rz;
                const double c_dot_r = sh_c[0] * rx + sh_c[1] * ry + sh_c[2] * rz;
                const double r_k_r = rx * kx + ry * ky + rz * kz;

                const double offset_term = gain * gain * offset_sq;
                const double spatial_term = scale * scale * r_k_r;
                const double base = offset_term + spatial_term;
                const double cross = 2.0 * gain * scale * c_dot_r;
                const double l2_p_raw = base + cross;
                const double l2_m_raw = base - cross;
                const double cancellation_scale =
                    fabs(offset_term) + fabs(cross) + fabs(spatial_term);
                if (cancellation_scale > 0.0 &&
                    (l2_p_raw <= GRAM_CANCELLATION_RTOL * cancellation_scale ||
                     l2_m_raw <= GRAM_CANCELLATION_RTOL * cancellation_scale)) {
                    if (fallback_flag != nullptr) {
                        atomicExch(fallback_flag, 1);
                    }
                }
                const double l2_p = fmax(l2_p_raw, 0.0);
                const double l2_m = fmax(l2_m_raw, 0.0);

                const bool ok_p = (l2_p >= 1e-60);
                const bool ok_m = (l2_m >= 1e-60);
                const double inv_lp = ok_p ? rsqrt(l2_p) : 0.0;
                const double inv_lm = ok_m ? rsqrt(l2_m) : 0.0;
                if (j > i) {
                    local_pot -= 0.5 * (l2_p * inv_lp + l2_m * inv_lm);
                }

                const double mxp = gain * sh_c[0] + scale * kx;
                const double myp = gain * sh_c[1] + scale * ky;
                const double mzp = gain * sh_c[2] + scale * kz;
                const double mxm = gain * sh_c[0] - scale * kx;
                const double mym = gain * sh_c[1] - scale * ky;
                const double mzm = gain * sh_c[2] - scale * kz;

                double radial_p = 0.0;
                double radial_m = 0.0;
                if (!softened) {
                    radial_p = (2.0 * inv_r_sq) * (rx * mxp + ry * myp + rz * mzp);
                    radial_m = (2.0 * inv_r_sq) * (rx * mxm + ry * mym + rz * mzm);
                }
                const double cp = 0.5 * scale * inv_lp;
                const double cm = 0.5 * scale * inv_lm;
                fx += cp * (mxp - radial_p * rx) - cm * (mxm - radial_m * rx);
                fy += cp * (myp - radial_p * ry) - cm * (mym - radial_m * ry);
                fz += cp * (mzp - radial_p * rz) - cm * (mzm - radial_m * rz);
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
        offset_length_scale: float | None = None,
    ) -> None:
        if not 32 <= int(block_size) <= 1024:
            raise ValueError(
                "block_size must be between 32 and 1024 (the kernel stages 12 matrix entries "
                "through shared memory using the first threads of each block)."
            )
        super().__init__(
            gravitational_constant=gravitational_constant,
            softening_length=softening_length,
            u_state=u_state,
            q_state=q_state,
            calibrate_isotropy=calibrate_isotropy,
            offset_length_scale=offset_length_scale,
        )
        self.block_size = int(block_size)
        self.shared_mem_bytes = (4 * self.block_size + 12) * 8
        self.use_cuda = cuda_available()
        if not self.use_cuda:
            if not fallback_to_cpu:
                raise RuntimeError("CUDA GPU or CuPy is not available.")
            self._kernel = None
            self._d_gram = None
            self._d_offset_proj = None
            return

        self._kernel = cp.RawKernel(_PAIRWISE_KERNEL_SRC, "non_assoc_gravity_kernel")
        self._d_gram = cp.asarray(np.ascontiguousarray(self._gram, dtype=np.float64))
        self._d_offset_proj = cp.asarray(
            np.ascontiguousarray(self._offset_proj, dtype=np.float64)
        )

    def kernel_args(self, d_pos, d_mass, n: int, d_acc, d_pot, d_fallback=None) -> tuple:
        """Argument tuple for ``non_assoc_gravity_kernel`` (shared by every launcher)."""
        ell = self.offset_length_scale
        scaled = ell is not None
        return (
            d_pos,
            d_mass,
            self._d_gram,
            self._d_offset_proj,
            np.float64(self._offset_sq),
            np.int32(1 if scaled else 0),
            np.float64(1.0 / ell if ell is not None else 0.0),
            np.int32(n),
            np.float64(self.gravitational_constant * self.norm_scale),
            np.float64(self.softening_sq),
            d_acc,
            d_pot,
            d_fallback,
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
        d_fallback = cp.zeros((1,), dtype=cp.int32)
        grid = (n + self.block_size - 1) // self.block_size
        assert self._kernel is not None
        self._kernel(
            (grid,),
            (self.block_size,),
            self.kernel_args(d_pos, d_mass, n, d_acc, d_pot, d_fallback),
            shared_mem=self.shared_mem_bytes,
        )
        if int(cp.asnumpy(d_fallback)[0]) != 0:
            # The GPU only detects ill-conditioned pairs.  The CPU recomputes the
            # complete system, using Decimal for those pairs and the Gram fast path
            # for all remaining pairs.
            return super().all_pairs_accelerations_and_potential(
                positions, masses, chunk_size=chunk_size
            )
        return cp.asnumpy(d_acc), float(cp.sum(d_pot).item())
