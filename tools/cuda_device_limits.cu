// Runtime CUDA topology/limit probe for the machine executing this binary.
// Author: Carter Schonwald

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

static void check(cudaError_t result, const char* expression) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s failed: %s\n", expression, cudaGetErrorString(result));
  std::exit(1);
}

#define CUDA_CHECK(expression) check((expression), #expression)

int main() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));

  cudaDeviceProp property{};
  CUDA_CHECK(cudaGetDeviceProperties(&property, device));

  int clock_khz = 0;
  int memory_clock_khz = 0;
  CUDA_CHECK(
      cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&memory_clock_khz,
                                    cudaDevAttrMemoryClockRate, device));

  const double theoretical_memory_gbps =
      2.0 * static_cast<double>(memory_clock_khz) * 1000.0 *
      (static_cast<double>(property.memoryBusWidth) / 8.0) / 1.0e9;

  std::printf("device.ordinal=%d\n", device);
  std::printf("device.name=%s\n", property.name);
  std::printf("device.compute_capability=%d.%d\n", property.major, property.minor);
  std::printf("device.global_bytes=%zu\n", property.totalGlobalMem);
  std::printf("device.sm_count=%d\n", property.multiProcessorCount);
  std::printf("device.clock_khz=%d\n", clock_khz);
  std::printf("device.memory_clock_khz=%d\n", memory_clock_khz);
  std::printf("device.memory_bus_bits=%d\n", property.memoryBusWidth);
  std::printf("device.theoretical_memory_gbps=%.3f\n", theoretical_memory_gbps);
  std::printf("device.l2_bytes=%d\n", property.l2CacheSize);
  std::printf("device.persisting_l2_max_bytes=%d\n",
              property.persistingL2CacheMaxSize);
  std::printf("device.async_engines=%d\n", property.asyncEngineCount);
  std::printf("device.concurrent_kernels=%d\n", property.concurrentKernels);
  std::printf("device.unified_addressing=%d\n", property.unifiedAddressing);
  std::printf("device.managed_memory=%d\n", property.managedMemory);
  std::printf("device.memory_pools=%d\n", property.memoryPoolsSupported);

  std::printf("grid.max_xyz=%d,%d,%d\n", property.maxGridSize[0],
              property.maxGridSize[1], property.maxGridSize[2]);

  std::printf("sm.max_resident_blocks=%d\n",
              property.maxBlocksPerMultiProcessor);
  std::printf("sm.max_resident_threads=%d\n",
              property.maxThreadsPerMultiProcessor);
  std::printf("sm.registers_32bit=%d\n", property.regsPerMultiprocessor);
  std::printf("sm.shared_bytes=%zu\n", property.sharedMemPerMultiprocessor);

  std::printf("block.max_threads=%d\n", property.maxThreadsPerBlock);
  std::printf("block.max_xyz=%d,%d,%d\n", property.maxThreadsDim[0],
              property.maxThreadsDim[1], property.maxThreadsDim[2]);
  std::printf("block.max_registers_32bit=%d\n", property.regsPerBlock);
  std::printf("block.max_shared_bytes=%zu\n", property.sharedMemPerBlock);
  std::printf("block.max_shared_optin_bytes=%zu\n",
              property.sharedMemPerBlockOptin);
  std::printf("block.reserved_shared_bytes=%zu\n",
              property.reservedSharedMemPerBlock);

  std::printf("warp.lanes=%d\n", property.warpSize);
  std::printf("device.constant_bytes=%zu\n", property.totalConstMem);

  return 0;
}
