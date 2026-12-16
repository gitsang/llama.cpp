# MTT S80 / MUSA SDK 4.0.1 support (`musa` branch)

Branch `musa` = [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) master
(`4f0f968`) **with the compatibility fixups committed in the source tree**, so a
plain `git clone -b musa` builds on a **Moore Threads MTT S80 (CC 2.1 / mp_21)**
with the **MUSA 3.0.0 PC driver** (userspace 4.0.1, `libmusa.so.1.5.4`).
Nothing else is changed: the `ggml-musa` backend itself is upstream's.

The 16 hunks touch 7 files under `ggml/src/ggml-cuda/` (+112/−16 lines); see
`git diff 4f0f968 -- ggml` and the table below. `docs/musa/apply-musa-sdk401-patches.py`
is the same set as a re-appliable script (literal replacements with per-hunk
path candidates and occurrence assertions; it **fails loudly if run on an
already-patched tree**, so run it on a clean checkout) — useful when rebasing
onto a newer master or reproducing the fixups on the older production pin
`aa16847`, where it also applies. On `4f0f968` its output is byte-identical to
`git diff 4f0f968 -- ggml`.

| Component | Version |
|---|---|
| Kernel driver | MUSA 3.0.0 PC (`musa_3.0.0-pc.amd64.deb`; Debian 12 needs 2 kernel patches — see [gitsang/mtgpu-s80](https://github.com/gitsang/mtgpu-s80)) |
| Headers / static libs | MUSA SDK 4.0.1 (`mudnn 2.8.1`, `mublas 1.6.0`, CUB 1.12) |
| Compiler | `mcc` / `clang` 4.3.0 (MUSA SDK 4.3.0 toolkit — the 4.0.1 `mcc` 3.1.0 lacks `__byte_perm` and rejects `-Od3`) |
| Host runtime | `/usr/local/musa/lib` (driver soname 1.5) + `/opt/stack/lib` (SDK 4.0.1 libs) |

## Build (hybrid toolchain)

Prerequisites (all from Moore Threads' download site; SDK zips need a
developer.mthreads.com login): MUSA SDK 4.0.1 (headers + libs + mudnn/mublas),
MUSA SDK 4.3.0.CC2.1 (take only `bin/{clang,clang++,mcc}` as the compiler), and
a `libomp.so` (e.g. from the `musa-pytorch` conda env; put it in its own dir,
not the whole conda lib dir — its `libtinfo.so.6` breaks `libmusa.so.1.5`).

```bash
git clone -b musa https://github.com/gitsang/llama.cpp llama.cpp
cd llama.cpp

# toolchain/ = dir with bin/{clang,clang++,mcc} -> SDK 4.3.0, include+lib -> SDK 4.0.1
cmake -S . -B build \
  -DGGML_MUSA=ON -DMUSA_ARCHITECTURES=21 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=toolchain/bin/clang -DCMAKE_CXX_COMPILER=toolchain/bin/clang++ \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_EXE_LINKER_FLAGS="-L/opt/omp-lib -Wl,-rpath,/opt/omp-lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/omp-lib -Wl,-rpath,/opt/omp-lib" \
  -DMUSA_PATH=$PWD/toolchain -DMUSAToolkit_ROOT=$PWD/toolchain
cmake --build build -j12 --target llama-server
```

Runtime env: `LD_LIBRARY_PATH=/usr/local/musa/lib:/opt/stack/lib:...`.
The deployment build script is `gitsang/moore`
`deploy/scripts/build-llama-cpp-musa.sh`; deployment notes:
`docs/adaptation-qwen4-35b-a3b.md` (Qwen4-35B-A3B, `-c 262144 --n-cpu-moe 48
-fa on -ctk q4_0 -ctv q4_0`, measured 4–5 tok/s on S80).

## Fixups (16 hunks: P2–P6, P4b, P7, P9–P13; P1 `-Od3` not needed with mcc 4.3.0)

| ID | File (master) | What / why |
|---|---|---|
| P2 | `ggml-cuda/vendors/musa.h` | `MUBLAS_TENSOR_OP_MATH` doesn't exist in mublas 1.6.0 → map `CUBLAS_TF32_TENSOR_OP_MATH` to `MUBLAS_MATH_MODE_DEFAULT` (S80 has no TCE) |
| P3 | `ggml-cuda/common-context.cuh` | mublas 1.6.0 has no `mublasGetStatusString()` → hand-written status switch |
| P4 ×4 | `ggml-cuda/argsort.cu` | CUB 1.12 has no `cub::DeviceSegmentedSort` → `DeviceSegmentedRadixSort` (same ordering) |
| P4b | `ggml-cuda/vendors/musa.h` | mublas default-math enum is `MUBLAS_MATH_MODE_DEFAULT` |
| P5 | `ggml-cuda/vendors/musa.h` | `__dp4a` declared only for the device pass; declare it in the host pass |
| P6 | `ggml-cuda/wkv.cu` | mcc 4.3.0/mp_21 ISel crash on the fully unrolled 128-float state loop → `#pragma unroll 4` (RWKV only) |
| P7 | `ggml-cuda/common.cuh` | `musaFuncSetAttribute(MaxDynamicSharedMemorySize)` always returns invalid argument on S80 → only request above `smpb`, warn instead of abort |
| P9 | `ggml-cuda/ggml-cuda.cu` | host `warp_size` must be 32: S80 reports `prop.warpSize == 128`, which silently corrupts quantised mat-vec results (and trips MMQ tile asserts) |
| P10 | `ggml-cuda/mm.cu` | `mublasGemmBatchedEx` segfaults in mublas 1.6.0 on S80 → loop `mublasGemmEx` per batch item |
| P11 | `ggml-cuda/ggml-cuda.cu` | VMM pool crashes `libmusa` memset/memcpy → disable device VMM under MUSA |
| P12 | `ggml-cuda/mm.cu` | host copy of batched pointer arrays races the GPU → async copy on `main_stream` + sync |
| P13 | `ggml-cuda/mm.cu` | mublas rejects BF16 as compute type → compute in F32 under MUSA |

## Verified on S80 (VM `debian@192.168.5.158`, 2026-12-15)

Built from master `4f0f968` + these hunks (hybrid toolchain), run with Qwen4-35B-A3B
UD-Q4_K_M + engram Q8_0 at `-c 8192 --n-cpu-moe 48 -fa on -ctk q4_0 -ctv q4_0`:
server starts, 42/42 layers on GPU, `/health` & `/v1/models` 200; decode 5.58 tok/s
median (baseline pin `aa16847`: 5.44), prefill 35.3 tok/s (baseline 36.0), VRAM
3067 MiB per PID (baseline 3073), no MUSA/mublas/mudnn errors. Outputs are
coherent; greedy output is not byte-identical to the `aa16847` build on longer
prompts (upstream drift between the two pins), identical on short factual prompts.

## Known limits on this stack

- **bf16 is unsupported on S80 hardware** (Moore Threads: "S80 的架构确实不支持 BF16").
- **fp16 GEMM is ~13× slower than fp32** on S80 (measured 357 GFLOPS vs 5.1 TFLOPS fp32) → compute is fp32 in practice.
- `GGML_MUSA_GRAPHS=ON` compiles but **SIGSEGV**s at the first graph capture/launch in `libmusart.so.1.5.4` (`ggml_cuda_graph_launch_chunk -> ggml_abort`); graphs stay OFF.
- `--spec-type draft-mtp` changes greedy output (upstream batch-invariance issue [ggml-org/llama.cpp#25618](https://github.com/ggml-org/llama.cpp/issues/25618)).
- `--moe-cache-mib` on this model degenerates output at ≥4750 MiB (leave off).
