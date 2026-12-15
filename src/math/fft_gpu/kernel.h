#pragma once

#include <cstddef>

namespace librpa_int::spatial
{
struct Value
{
    double re, im;
};

#ifdef LIBRPA_TEST_GPU_FFT
// Counts successful device batches on the calling host thread.
std::size_t completed_gpu_batches();
#endif

// The caller owns the current device. Each allocation belongs to one plan.
struct DeviceBuffer
{
    Value *host = nullptr;
    Value *data = nullptr;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer();
    static bool available();
    void allocate(std::size_t capacity, const Value *roots, int root_count);
    void transform(int lanes, int nx, int ny, int nz, int root_count) const;
};
}  // namespace librpa_int::spatial
