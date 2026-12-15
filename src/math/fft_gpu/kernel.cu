#include "kernel.h"

#include <stdexcept>
#include <string>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define FFT_RT(name) hip##name
#else
#include <cuda_runtime.h>
#define FFT_RT(name) cuda##name
#endif

namespace librpa_int::spatial
{
namespace
{
#ifdef LIBRPA_TEST_GPU_FFT
thread_local std::size_t completed_batches = 0;
#endif

void check(FFT_RT(Error_t) status)
{
    if (status != FFT_RT(Success))
        throw std::runtime_error(std::string("Spatial FFT: ") + FFT_RT(GetErrorString)(status));
}

// Pack independent transforms together to fill shared memory on small grids.
// The host has bit-reversed each axis. All threads, including padding lanes,
// participate in every barrier. Each stage owns disjoint pairs.
__global__ void radix_two(Value *data, const Value *roots, int lanes,
                          int nx, int ny, int nz, int root_count, int grouped)
{
    __shared__ Value tile[1024];
    const int offset = blockIdx.x * grouped;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x)
    {
        const int lane = offset + i % grouped;
        tile[i] = lane < lanes ? data[(i / grouped) * lanes + lane] : Value{};
    }
    __syncthreads();

    int step = grouped;
    for (int axis = 2; axis >= 0; --axis)
    {
        const int length = axis == 2 ? nz : axis == 1 ? ny : nx;
        for (int span = 1; span < length; span *= 2)
        {
            const int gap = span * step;
            for (int i = threadIdx.x; i < 512; i += blockDim.x)
            {
                const int j = 2 * i - (i & (gap - 1));
                const int phase = (i / step) & (span - 1);
                const Value w = roots[phase * (root_count / (2 * span))];
                const Value a = tile[j], b = tile[j + gap];
                const Value t{b.re * w.re - b.im * w.im, b.re * w.im + b.im * w.re};
                tile[j] = {a.re + t.re, a.im + t.im};
                tile[j + gap] = {a.re - t.re, a.im - t.im};
            }
            __syncthreads();
        }
        step *= length;
    }
    for (int i = threadIdx.x; i < 1024; i += blockDim.x)
    {
        const int lane = offset + i % grouped;
        if (lane < lanes) data[(i / grouped) * lanes + lane] = tile[i];
    }
}
}  // namespace

#ifdef LIBRPA_TEST_GPU_FFT
std::size_t completed_gpu_batches()
{
    return completed_batches;
}
#endif

bool DeviceBuffer::available()
{
    int count = 0;
    return FFT_RT(GetDeviceCount)(&count) == FFT_RT(Success) && count > 0;
}

DeviceBuffer::~DeviceBuffer()
{
    if (data) (void)FFT_RT(Free)(data);
#if defined(__HIPCC__)
    if (host) (void)hipHostFree(host);
#else
    if (host) (void)cudaFreeHost(host);
#endif
}

void DeviceBuffer::allocate(std::size_t capacity, const Value *roots, int root_count)
{
#if defined(__HIPCC__)
    check(hipHostMalloc(reinterpret_cast<void **>(&host), capacity * sizeof(Value)));
#else
    check(cudaMallocHost(reinterpret_cast<void **>(&host), capacity * sizeof(Value)));
#endif
    check(FFT_RT(Malloc)(reinterpret_cast<void **>(&data), (capacity + root_count) * sizeof(Value)));
    check(FFT_RT(Memcpy)(data, roots, root_count * sizeof(Value), FFT_RT(MemcpyHostToDevice)));
}

void DeviceBuffer::transform(int lanes, int nx, int ny, int nz, int root_count) const
{
    const int n = nx * ny * nz;
    const int grouped = 1024 / n;
    const auto bytes = lanes * n * sizeof(Value);
    auto *values = data + root_count;
    check(FFT_RT(Memcpy)(values, host, bytes, FFT_RT(MemcpyHostToDevice)));
    radix_two<<<(lanes + grouped - 1) / grouped, 256>>>(
        values, data, lanes, nx, ny, nz, root_count, grouped);
    check(FFT_RT(GetLastError)());
    check(FFT_RT(Memcpy)(host, values, bytes, FFT_RT(MemcpyDeviceToHost)));
#ifdef LIBRPA_TEST_GPU_FFT
    // Count only after the launch and synchronous copy back both succeeded.
    ++completed_batches;
#endif
}
}  // namespace librpa_int::spatial
