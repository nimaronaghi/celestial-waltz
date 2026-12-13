#ifdef COMPENSATED
// Explicit RN operations keep subtraction roundoff visible to the next update.
__device__ __forceinline__
void kahan(float &sum, float &correction, float value) {
    const float adjusted = __fsub_rn(value, correction);
    const float updated = __fadd_rn(sum, adjusted);
    correction = __fsub_rn(__fsub_rn(updated, sum), adjusted);
    sum = updated;
}
#endif

// Each block shares 128 sources across one tile of targets. The other grid
// dimensions index softening lengths and independent particle realizations.
// Real, Acc, Body and TILE are supplied by fields.py at compile time.
extern "C" __global__
void gravity(const Body* sources, const Real* targets, const Real* eps2,
             Acc* output, const int n, const int m) {
    __shared__ Body tile[TILE];
    const int lane = threadIdx.x;
    const int target = blockIdx.x * TILE + lane;
    const size_t batch = blockIdx.z;
    const size_t offset = 3 * (batch * m + target);
    const Real x = target < m ? targets[offset] : 0;
    const Real y = target < m ? targets[offset + 1] : 0;
    const Real z = target < m ? targets[offset + 2] : 0;
    const Real soft = eps2[blockIdx.y];
    Acc ax = 0, ay = 0, az = 0;
#ifdef COMPENSATED
    float cx = 0, cy = 0, cz = 0;
#endif

    for (int start = 0; start < n; start += TILE) {
        if (start + lane < n)
            tile[lane] = sources[batch * n + start + lane];
        __syncthreads();
        // Inactive threads still participate in loads and both barriers.
        if (target < m) {
            const int count = min(TILE, n - start);
            #pragma unroll 8
            for (int j = 0; j < count; ++j) {
                const Real dx = tile[j].x - x;
                const Real dy = tile[j].y - y;
                const Real dz = tile[j].z - z;
                const Real inv = INV_SQRT(dx*dx + dy*dy + dz*dz + soft);
                const Real f = tile[j].w * inv * inv * inv;
#ifdef COMPENSATED
                kahan(ax, cx, dx * f);
                kahan(ay, cy, dy * f);
                kahan(az, cz, dz * f);
#else
                ax += dx * f;
                ay += dy * f;
                az += dz * f;
#endif
            }
        }
        __syncthreads();
    }
    if (target < m) {
        const size_t i = 3 * ((batch * gridDim.y + blockIdx.y) * m + target);
        output[i] = ax;
        output[i + 1] = ay;
        output[i + 2] = az;
    }
}
