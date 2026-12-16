#!/usr/bin/env python3
"""Apply local compatibility patches to pin llama.cpp aa16847d for MUSA SDK 4.0.1 headers + mcc 4.3.0 compiler (MTT S80, CC2.1).

Each patch is a literal string replacement with an assertion on the expected occurrence count, so
re-running on an already patched tree fails loudly instead of double-patching.

Usage:  python3 apply-musa-sdk401-patches.py [--sdk401-compiler] <llama.cpp source root>

--sdk401-compiler additionally applies the -Od3 -> -O3 workaround needed by the mcc 3.1.0
bundled in musa-s80:tm2.0.0-sdk4.0.1. The recommended build (hybrid: mcc 4.3.0 compiler +
SDK 4.0.1 headers/libs) does not need it.
"""
import sys
import pathlib

PATCHES = []


def patch(rel_path, old, new, count=1, note="", only_with_sdk401_compiler=False):
    # rel_path may be a tuple of candidates: the hunk moved between llama.cpp revisions
    # (e.g. common.cuh -> common-context.cuh, ggml-cuda.cu -> mm.cu after 2026-12).
    PATCHES.append((rel_path, old, new, count, note, only_with_sdk401_compiler))


# ---------------------------------------------------------------- P1: -Od3 -> -O3 (opt-in)
# mcc 3.1.0 (the SDK 4.0.1 toolchain bundled in musa-s80:tm2.0.0-sdk4.0.1) rejects "-Od3"
# ("error: invalid integral value 'd3'"). mcc 4.3.0 accepts it, so this patch is only applied
# with --sdk401-compiler; the hybrid build (mcc 4.3.0) keeps the upstream flag.
patch(
    "ggml/src/ggml-musa/CMakeLists.txt",
    'set(COMPILE_FLAGS "-Od3 -fno-strict-aliasing',
    'set(COMPILE_FLAGS "-O3 -fno-strict-aliasing',
    only_with_sdk401_compiler=True,
)

# ---------------------------------------------------------------- P2: mublas math mode name
# Upstream vendors/musa.h maps CUBLAS_TF32_TENSOR_OP_MATH -> MUBLAS_TENSOR_OP_MATH, which only exists in
# newer mublas headers. mublas 1.6.0 (SDK 4.0.1) spells it MUBLAS_MATH_MODE_TENSOR_OP; we map to DEFAULT
# math instead: S80 has no tensor-core (TCE) path, and DEFAULT is the numerically conservative choice
# (avoids turning on a reduced-precision mode that was never tested on CC2.1).
patch(
    "ggml/src/ggml-cuda/vendors/musa.h",
    "#define CUBLAS_TF32_TENSOR_OP_MATH MUBLAS_TENSOR_OP_MATH",
    "#define CUBLAS_TF32_TENSOR_OP_MATH MUBLAS_MATH_MODE_DEFAULT  // SDK 4.0.1 mublas has no MUBLAS_TENSOR_OP_MATH; S80 has no TCE",
)

# ---------------------------------------------------------------- P3: mublasGetStatusString missing
# mublas 1.6.0 exports no mublasGetStatusString(); spell the few status codes out by hand.
patch(
    ("ggml/src/ggml-cuda/common-context.cuh", "ggml/src/ggml-cuda/common.cuh"),
    """#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else""",
    """#if defined(GGML_USE_MUSA)
    // MUSA SDK 4.0.1 mublas 1.6.0 has no mublasGetStatusString()
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case MUBLAS_STATUS_SUCCESS:          return "MUBLAS_STATUS_SUCCESS";
            case MUBLAS_STATUS_INVALID_HANDLE:   return "MUBLAS_STATUS_INVALID_HANDLE";
            case MUBLAS_STATUS_NOT_IMPLEMENTED:  return "MUBLAS_STATUS_NOT_IMPLEMENTED";
            case MUBLAS_STATUS_INVALID_POINTER:  return "MUBLAS_STATUS_INVALID_POINTER";
            case MUBLAS_STATUS_INVALID_SIZE:     return "MUBLAS_STATUS_INVALID_SIZE";
            case MUBLAS_STATUS_MEMORY_ERROR:     return "MUBLAS_STATUS_MEMORY_ERROR";
            case MUBLAS_STATUS_INTERNAL_ERROR:   return "MUBLAS_STATUS_INTERNAL_ERROR";
            case MUBLAS_STATUS_INVALID_VALUE:    return "MUBLAS_STATUS_INVALID_VALUE";
            default:                             return "unknown mublas error";
        }
    }
#elif CUDART_VERSION >= 12000
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else""",
)

# ---------------------------------------------------------------- P4: cub::DeviceSegmentedSort missing
# The bundled CUB 1.12 (SDK 4.0.1) only ships DeviceSegmentedRadixSort. Upstream llama.cpp calls
# DeviceSegmentedSort (CCCL >= 2.x) on the non-capture path. Redirect those calls to the radix variant,
# which produces the same ordering (stable radix sort) and was the historical llama.cpp code path.
patch(
    "ggml/src/ggml-cuda/argsort.cu",
    """            CUDA_CHECK(DeviceSegmentedSort::SortPairs(nullptr, temp_storage_bytes, temp_keys,
                                                      temp_keys_out, // keys out
                                                      temp_indices, dst,     // values (indices)
                                                      ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1, stream));""",
    """            // MUSA SDK 4.0.1 CUB has no DeviceSegmentedSort; the radix variant gives the same ordering.
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(nullptr, temp_storage_bytes, temp_keys,
                                                      temp_keys_out, // keys out
                                                      temp_indices, dst,     // values (indices)
                                                      ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1,
                                                      0, sizeof(float) * 8, stream));""",
)
patch(
    "ggml/src/ggml-cuda/argsort.cu",
    """            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,
                                                                temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));""",
    """            // MUSA SDK 4.0.1 CUB has no DeviceSegmentedSort; the radix variant gives the same ordering.
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys,
                                                                temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1,
                                                                0, sizeof(float) * 8, stream));""",
)
patch(
    "ggml/src/ggml-cuda/argsort.cu",
    """            CUDA_CHECK(DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                      temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                      offset_iterator + 1, stream));""",
    """            // MUSA SDK 4.0.1 CUB has no DeviceSegmentedSort; the radix variant gives the same ordering.
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys,
                                                      temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                      offset_iterator, offset_iterator + 1,
                                                      0, sizeof(float) * 8, stream));""",
)
patch(
    "ggml/src/ggml-cuda/argsort.cu",
    """            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                                temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));""",
    """            // MUSA SDK 4.0.1 CUB has no DeviceSegmentedSort; the radix variant gives the same ordering.
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                                temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1,
                                                                0, sizeof(float) * 8, stream));""",
)

# ---------------------------------------------------------------- P4b: mublas default-math enum name
# mublas 1.6.0 spells it MUBLAS_MATH_MODE_DEFAULT (no MUBLAS_DEFAULT_MATH).
patch(
    "ggml/src/ggml-cuda/vendors/musa.h",
    "#define CUBLAS_DEFAULT_MATH MUBLAS_DEFAULT_MATH",
    "#define CUBLAS_DEFAULT_MATH MUBLAS_MATH_MODE_DEFAULT  // SDK 4.0.1 mublas enum name",
)


# ---------------------------------------------------------------- P5: __dp4a missing in the host pass
# MUSA's crt/device_functions.h only brings __dp4a into scope for the device pass, but ggml's
# ggml_cuda_dp4a() takes the __dp4a branch whenever GGML_USE_MUSA is set, including while the .cu is
# being compiled for the host. Declare the two scalar overloads in the host pass; they are never
# called from host code, the declaration only makes the host parse succeed.
patch(
    "ggml/src/ggml-cuda/vendors/musa.h",
    "#include <cstdint>",
    """#include <cstdint>

// MUSA SDK headers expose __dp4a only for the device pass; ggml_cuda_dp4a() also needs it while
// compiling the host pass of a .cu translation unit (the host copy is never executed).
#if !defined(__MUSA_ARCH__)
__device__ int          __dp4a(int a, int b, int c);
__device__ unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c);
#endif""",
)

# ---------------------------------------------------------------- P6: mcc ISel crash on fully unrolled 128-float state loop
# wkv.cu's rwkv_wkv7_f32<128> instantiates a 2048-bit "frame load" when the state[] init loop is fully
# unrolled; mcc 4.3.0 for mp_21 dies with
#   fatal error: error in backend: Cannot select: v64i32 ... MTGPUISD::FRAME_LOAD
# Limiting the unroll pragma keeps the vector width legal. Only an unroll hint changes; the loop
# semantics are identical, and this kernel is not used by any model in scope here (RWKV only).
patch(
    "ggml/src/ggml-cuda/wkv.cu",
    """    #pragma unroll
    for (int i = 0; i < head_size; i++) {
        state[i] = s[batch_i * state_size + head_i * head_size * head_size + tid * head_size + i];
    }""",
    """    #pragma unroll 4  // full unroll of the 128-wide state load makes mcc 4.3.0/mp_21 ISel crash
    for (int i = 0; i < head_size; i++) {
        state[i] = s[batch_i * state_size + head_i * head_size * head_size + tid * head_size + i];
    }""",
)

# ---------------------------------------------------------------- P7: musaFuncSetAttribute(MaxDynamicSharedMemorySize) is unsupported
# On S80 with driver 3.0.0 / SDK 4.0.1 userspace the runtime rejects
#   musaFuncSetAttribute(kernel, musaFuncAttributeMaxDynamicSharedMemorySize, N) == invalid argument
# for every N, including N == prop.sharedMemPerBlock (there is no opt-in headroom on this device:
# smpbo == smpb == 28672 B). ggml turns that into a hard abort even though the kernel would launch
# fine with the default limit. Ask for the attribute only when it could actually help, and warn
# instead of aborting when the runtime refuses.
patch(
    "ggml/src/ggml-cuda/common.cuh",
    r"""#if !defined(GGML_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)""",
    r"""#if defined(GGML_USE_MUSA)
// musaFuncSetAttribute(MaxDynamicSharedMemorySize) always fails with "invalid argument" on MTT S80
// (driver 3.0.0 + SDK 4.0.1 userspace; smpbo == smpb == 28672 B, so there is nothing to opt in to).
// Only ask when the request exceeds the default per-block limit, and degrade to a warning.
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                shared_memory_limit_raised[id] = true;                                                         \
                const size_t smpb_ = (size_t) ggml_cuda_info().devices[id].smpb;                               \
                if ((size_t) (nbytes) > smpb_) {                                                               \
                    musaError_t err_ = musaFuncSetAttribute(kernel, musaFuncAttributeMaxDynamicSharedMemorySize, \
                                                            (int) (nbytes));                                   \
                    if (err_ != musaSuccess) {                                                                 \
                        GGML_LOG_WARN("%s: musaFuncSetAttribute(MaxDynamicSharedMemorySize=%zu) failed: %s\n", \
                                      __func__, (size_t) (nbytes), musaGetErrorString(err_));                  \
                    }                                                                                          \
                }                                                                                              \
            }                                                                                                  \
        } while (0)
#elif !defined(GGML_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)""",
)
# ---------------------------------------------------------------- P9: host warp_size must stay 32
# ggml's device-side code hardcodes WARP_SIZE = 32 and ggml_cuda_get_physical_warp_size() returns 32 for
# anything that is not gfx8/gfx9, but the host sizes blockDim.x, the shared warp arrays and
# warp_reduce_sum<warp_size> from prop.warpSize, which is 128 on MTT S80. The launch geometry and the
# in-kernel reductions then disagree and MMVQ/MMQ produce silently wrong results (greedy output of a
# Q4_K_M model is garbage while the same model in fp16 is fine). Partially fixing only the device side
# is not possible: warp_size = 128 trips MMQ's `static_assert(I % warp_size == 0)` tile constraints.
# Keep the host geometry at 32 lanes, matching the device-side assumption.
patch(
    "ggml/src/ggml-cuda/ggml-cuda.cu",
    "        info.devices[id].warp_size  = prop.warpSize;",
    """#if defined(GGML_USE_MUSA)
        // ggml device code assumes a 32-lane warp (WARP_SIZE / ggml_cuda_get_physical_warp_size());
        // MTT S80 reports prop.warpSize == 128. Using 128 here desynchronises the launch geometry from
        // the in-kernel warp reductions and silently corrupts quantised mat-vec results, and it also
        // violates MMQ's tile-height static assertions. Keep the host view at 32 lanes.
        info.devices[id].warp_size  = 32;
#else
        info.devices[id].warp_size  = prop.warpSize;
#endif""",
)

# ---------------------------------------------------------------- P10: mublasGemmBatchedEx segfaults
# mublas 1.6.0's pointer-array GEMM (mublasGemmBatchedEx) crashes inside libmublas on S80. ggml only
# reaches that branch for batched matmuls whose inputs are neither single nor uniformly strided, i.e.
# prefill batches with broadcasting. Emit one mublasGemmEx per batch item instead, using a host copy of
# the pointer arrays that ggml already builds on the device. See P12 for why that host copy must be taken
# on main_stream.
patch(
    ("ggml/src/ggml-cuda/mm.cu", "ggml/src/ggml-cuda/ggml-cuda.cu"),
    """        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));""",
    """#if defined(GGML_USE_MUSA)
        // mublas 1.6.0 (SDK 4.0.1) segfaults inside libmublas for the pointer-array form, so run one
        // GEMM per batch item. This path only handles non-contiguous/broadcast batched matmuls, so the
        // extra launches cost nothing measurable.
        std::vector<const void *> h_src(2*ne23);
        std::vector<void *>       h_dst(1*ne23);
        CUDA_CHECK(cudaMemcpy(h_src.data(), ptrs_src.get(), 2*ne23*sizeof(const void *), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dst.data(), ptrs_dst.get(), 1*ne23*sizeof(void *),       cudaMemcpyDeviceToHost));
        for (int64_t i23 = 0; i23 < ne23; ++i23) {
            CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, h_src[0*ne23 + i23], cu_data_type_a, s01,
                           h_src[1*ne23 + i23], cu_data_type_b, s11,
                    beta,   h_dst[0*ne23 + i23], cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
#else
        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#endif""",
)

# ---------------------------------------------------------------- P11: VMM pool crashes libmusa memset/memcpy
# MUSA reports MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 1 on MTT S80 (driver 3.0.0 +
# SDK 4.0.1 userspace) and the whole muMemAddressReserve/muMemCreate/muMemMap/muMemSetAccess sequence
# succeeds, so ggml selects ggml_cuda_pool_vmm for its compute buffers. libmusa 1.5.4 then cannot drive
# those mappings:
#   * musaMemsetAsync/musaMemset on a VMM-mapped address SIGSEGVs inside
#     Musa::MemsetCommand::CpuExecute (musaMemsetAsync -> Musa::Stream::AsyncSubmit -> Submit ->
#     MemsetCommand::CpuExecute -> crash). This is what killed `test-backend-ops -o MUL_MAT_ID` outright:
#     ggml_cuda_mul_mat_id zeroes the dst row of the skipped slots and ggml zeroes the padding of every
#     quantized weight, both with cudaMemsetAsync on a pool pointer;
#   * musaMemsetAsync/musaMemset on a VMM address can also return "invalid argument";
#   * musaMemcpyAsync on a VMM address crashes the same way.
# Standalone repro: reserve 4 MiB with muMemAddressReserve, muMemCreate/muMemMap/muMemSetAccess it (all
# return 0), then musaMemsetAsync(addr + 4, 0, 260, stream) -> core dump. The identical call on a
# cudaMalloc pointer succeeds for every offset/size tried. Kernels can use the mapping, only the
# runtime's memset/memcpy command path is broken, so no local workaround keeps VMM usable.
# Fall back to the plain cudaMalloc pool (ggml_cuda_pool_leg) on MUSA. Only the compute pool used VMM
# (weights already go through ggml_cuda_device_malloc -> cudaMalloc), so the cost is just pool reuse.
patch(
    "ggml/src/ggml-cuda/ggml-cuda.cu",
    "        info.devices[id].vmm = !!device_vmm;",
    """#if defined(GGML_USE_MUSA)
        // libmusa 1.5.4 advertises VMM support and every muMem* call succeeds, but its memset/memcpy
        // command path segfaults on VMM-mapped addresses (Musa::MemsetCommand::CpuExecute). ggml memsets
        // pool buffers for quantized padding and for MUL_MAT_ID's skipped-slot rows, so keeping VMM
        // turns those into a SIGSEGV. Use the cudaMalloc pool instead.
        GGML_UNUSED(device_vmm);
        info.devices[id].vmm = false;
#else
        info.devices[id].vmm = !!device_vmm;
#endif""",
)
# ... and make the startup line report the pool actually in use, otherwise it keeps printing "VMM: yes"
# on S80 and contradicts P11.
patch(
    "ggml/src/ggml-cuda/ggml-cuda.cu",
    """        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);""",
    """        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\\n",
                      id, prop.name, prop.major, prop.minor, info.devices[id].vmm ? "yes" : "no",
                      device_vram_mib);""",
)


# ---------------------------------------------------------------- P12: host copy of the batched ptrs races the GPU
# P10 copies the device-side k_compute_batched_ptrs result back with plain cudaMemcpy, which runs on the
# legacy default stream. ggml creates its streams with cudaStreamCreateWithFlags(cudaStreamNonBlocking)
# (common.cuh), so the default stream does NOT implicitly order against main_stream and the copy can
# read the pointer array before k_compute_batched_ptrs wrote it. The garbage pointers then reach mublas
# and surface as a sporadic "MUSA error: an illegal memory access was encountered" in
# ggml_cuda_compute_forward: MUL_MAT, i.e. exactly the prefill crash this phase is fixing
# (reproduced about 1 run in 3 with `llama-bench -p 128`, and never with `-p 64 -ub 2..8` which stay on
# the single-GEMM paths). Issue the copies on main_stream and wait for that stream.
patch(
    ("ggml/src/ggml-cuda/mm.cu", "ggml/src/ggml-cuda/ggml-cuda.cu"),
    """        CUDA_CHECK(cudaMemcpy(h_src.data(), ptrs_src.get(), 2*ne23*sizeof(const void *), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dst.data(), ptrs_dst.get(), 1*ne23*sizeof(void *),       cudaMemcpyDeviceToHost));
        for (int64_t i23 = 0; i23 < ne23; ++i23) {""",
    """        // k_compute_batched_ptrs ran on main_stream and the streams are non-blocking, so a plain
        // cudaMemcpy (legacy default stream) may read the pointer arrays before that kernel wrote them.
        CUDA_CHECK(cudaMemcpyAsync(h_src.data(), ptrs_src.get(), 2*ne23*sizeof(const void *), cudaMemcpyDeviceToHost, main_stream));
        CUDA_CHECK(cudaMemcpyAsync(h_dst.data(), ptrs_dst.get(), 1*ne23*sizeof(void *),       cudaMemcpyDeviceToHost, main_stream));
        CUDA_CHECK(cudaStreamSynchronize(main_stream));
        for (int64_t i23 = 0; i23 < ne23; ++i23) {""",
)

# ---------------------------------------------------------------- P13: mublas rejects BF16 as compute type
# fast_bf16_hardware_available() only knows AMD and NVIDIA, so it returns false on MTT S80. The
# ggml_cuda_mul_mat_cublas() branch that downgrades a BF16 compute type to F32 when BF16 is not fast is
# guarded by GGML_CUDA_CC_IS_AMD / GGML_CUDA_CC_IS_NVIDIA, so on MUSA compute_type stays BF16 and
# reach mublasGemmEx with CUDA_R_16BF, which answers MUBLAS_STATUS_NOT_IMPLEMENTED:
#   MUSA error: MUBLAS_STATUS_NOT_IMPLEMENTED
#     in function ggml_cuda_mul_mat_cublas_impl at ggml-cuda.cu:2080
#     mublasGemmEx(..., cu_data_type_a=..., cu_compute_type, MUBLAS_GEMM_DEFAULT)
# It is reachable from MUL_MAT_ID whenever an expert matmul ends up in the batched path with BF16
# weights (test case: MUL_MAT_ID(type_a=bf16,type_b=f32,n_mats=16,n_used=16,m=32,n=1024,k=16)), and
# `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` makes those cases pass, which confirms the cause. Downgrade to F32
# on MUSA the way the AMD/NVIDIA branches do. F32 is mublas' safe compute type for BF16 weights here and
# the results match the CPU reference (test-backend-ops reports OK for the cases above).
patch(
    ("ggml/src/ggml-cuda/mm.cu", "ggml/src/ggml-cuda/ggml-cuda.cu"),
    """        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }""",
    """        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_MTHREADS(cc)) {
            // fast_bf16_hardware_available() is false on MUSA and there is no MUSA branch above, so a
            // BF16 compute type reaches mublasGemmEx, which rejects it with MUBLAS_STATUS_NOT_IMPLEMENTED.
            compute_type = GGML_TYPE_F32;
        }""",
)


def main():
    sdk401_compiler = "--sdk401-compiler" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    root = pathlib.Path(args[0]).resolve()
    for rel, old, new, count, _note, opt_in in PATCHES:
        cands = (rel,) if isinstance(rel, str) else tuple(rel)
        label = cands[0]
        if opt_in and not sdk401_compiler:
            print(f"skip {label} (only needed with the SDK 4.0.1 mcc)")
            continue
        hit = None
        for c in cands:
            path = root / c
            if not path.exists():
                continue
            text = path.read_text()
            found = text.count(old)
            if found == count:
                hit = (path, text)
                label = c
                break
            if found:
                sys.exit(f"FAIL {c}: expected {count} occurrence(s), found {found}")
        if hit is None:
            sys.exit(f"FAIL {' | '.join(cands)}: expected {count} occurrence(s), found 0 in any candidate")
        path, text = hit
        path.write_text(text.replace(old, new))
        print(f"patched {label}")
    print("all patches applied")


if __name__ == "__main__":
    main()
