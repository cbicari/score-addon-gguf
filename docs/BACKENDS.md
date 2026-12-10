# llama.cpp libraries and backends

For whoever packages score with this add-on, or builds llama.cpp separately
for a device, such as the CUDA backend of a Jetson image.

## The pinned llama.cpp

| | |
|---|---|
| Tag | **b12257** |
| Commit | `17701e48d7fa3b7dac949cb9e5e6d241a382333c` |
| Where | `3rdparty/llama.cpp` (git submodule), `cmake/llama.cmake` |

It is the llama.cpp of Ollama 0.40.17, the version the Jetson work started
from. Its CUDA backend builds with **CUDA 11.4** (JetPack 5) for **sm_72**
(Xavier) without patches. This was checked with a cross-build that used the
Yocto / meta-tegra toolchain: nvcc 11.4.315, host compiler gcc 10.3,
cuBLAS 11.6. All 147 CUDA sources compiled, with only nvcc front-end warnings.
It was not run on a device.

Every library and backend loaded together must come from this commit:
llama.cpp has no stable ABI between commits. The node warns in score's log
when the libraries it loads report another commit.

## What the add-on builds

`cmake/llama.cmake` adds llama.cpp to score's build with:

```
BUILD_SHARED_LIBS=ON  GGML_BACKEND_DL=ON  GGML_NATIVE=OFF  GGML_OPENMP=OFF  GGML_CCACHE=OFF
GGML_CPU_ALL_VARIANTS=ON (x86 but Intel Macs; ARM on Linux and macOS)
Intel Macs: one CPU backend at the Haswell level (SSE4.2 AVX F16C FMA AVX2 BMI2)
clang-cl: -mavxvnni for the Alder Lake variant
clang 22.0 to 22.1.7: the Sapphire Rapids variant without AMX (-mno-amx-tile -mno-amx-int8)
GGML_CUDA=<SCORE_GGUF_CUDA>  GGML_VULKAN=<SCORE_GGUF_VULKAN>
GGML_METAL and GGML_BLAS: llama.cpp's defaults (on for macOS, shaders embedded)
LLAMA_BUILD_COMMON/TESTS/TOOLS/EXAMPLES/SERVER/APP=OFF  LLAMA_CURL=OFF  LLAMA_OPENSSL=OFF
C11 / C++17, without score's -Ofast (ggml needs IEEE infinities and NaNs)
Debug builds: RelWithDebInfo's flags (SCORE_GGUF_OPTIMIZE_DEBUG=ON)
```

It produces these files, with their SOVERSION links, in `<build>/lib`. They
are installed with score, in `lib/` (Linux), next to `score.exe` (Windows) or
in `ossia score.app/Contents/Frameworks` (macOS):

| Library | Linux | Windows | macOS |
|---|---|---|---|
| llama | `libllama.so.0` | `llama.dll` | `libllama.0.dylib` |
| ggml | `libggml.so.0` | `ggml.dll` | `libggml.0.dylib` |
| ggml-base | `libggml-base.so.0` | `ggml-base.dll` | `libggml-base.0.dylib` |
| CPU backends | `libggml-cpu-<level>.so` | `ggml-cpu-<level>.dll` | `libggml-cpu-<level>.so` |
| CUDA backend | `libggml-cuda.so` | `ggml-cuda.dll` | |
| Vulkan backend | `libggml-vulkan.so` | `ggml-vulkan.dll` | `libggml-vulkan.so` |
| Metal backend | | | `libggml-metal.so` |
| BLAS backend (Accelerate) | | | `libggml-blas.so` |

Why not llama.cpp's defaults everywhere:

- `GGML_CCACHE=OFF`: with ccache installed, ggml makes it the launcher of
  every compilation of the whole build, score's own included, and ccache
  cannot run the resource compiler of score's `score.rc` on Windows.
- Intel Macs: Apple clang stalled for over an hour on the AVX-512 variants in
  score's CI. Every Intel Mac that runs macOS 12 has AVX2, except the 2013
  Mac Pro: there, ggml's feature check turns the CPU backend down, and the
  node reports that it has no CPU backend this processor can run.
- clang-cl: ggml passes MSVC's `/arch` flags to the Alder Lake variant, which
  clang needs to complete with `-mavxvnni`.
- clang 22.1.2 (Ubuntu 26.04) never finished compiling the Sapphire Rapids
  variant's AMX code (`ggml-cpu/amx/mmq.cpp`) in score's CI, twice in over
  4 hours; clang 19, 20 and 22.1.8 take seconds. With clang 22 before 22.1.8,
  that variant is built without AMX. It still loads only on CPUs with AMX, and
  runs its AVX-512 code there.

The node also accepts the names without the version (`libllama.so`,
`libllama.dylib`) and MinGW's `libllama.dll`.

An add-on package, built against score's SDK (as the CI's SDK builds do),
installs them next to its plugin, at the root of the package, without the
version in their names: `libllama.so`, `libggml.so`, `libggml-base.so`, the
backends. score installs the package in its user library
(`Documents/ossia/score/packages/score-addon-gguf/`), and the node finds them
there.

## Building a GPU backend with score

`-DSCORE_GGUF_CUDA=ON` (with `-DSCORE_GGUF_CUDA_ARCHITECTURES=72` for a
Xavier, `120` for an RTX 50xx...) or `-DSCORE_GGUF_VULKAN=ON` builds the
backend with score, into the same folder as the other libraries. nvcc only
accepts some host compilers: when score is built with one it does not accept
(clang 23, say), give it another with `-DCMAKE_CUDA_HOST_COMPILER`, for
instance clang 19 for CUDA 12.9. It must also accept score's linker flags.

## How the node finds them

The node does not link to llama.cpp. When the first model loads, it loads
`libggml-base`, `libggml` and `libllama`, in that order, from the first of
these folders that has `libllama`:

1. each folder of **`SCORE_GGUF_LIBRARY_PATH`** (separated by `;`, or also
   `:` outside Windows)
2. the folder of the add-on's own plugin library (an add-on package's
   folder; for an add-on built into score, the executable's)
3. the folder of the score executable
4. `<exe folder>/lib`
5. `<exe folder>/../lib`
6. `<exe folder>/../lib64`
7. `<exe folder>/../Frameworks` (macOS)
8. in a development build only, the build tree's library folder

The current working folder is never searched.

ggml then loads every backend of **one folder**, with
`ggml_backend_load_all_from_path`. That folder is
**`SCORE_GGUF_BACKEND_PATH`** if it is set, otherwise the folder `libllama`
was loaded from. For each kind of backend, ggml loads the file whose
CPU-feature score is best (`libggml-cpu-haswell.so` on a Haswell, for
example). A GPU backend whose runtime is missing (no driver, no `libcudart`)
does not load, and the model runs on the CPU (with Run on: GPU + CPU; GPU
only reports the error). The folder must have a CPU
backend, or the node reports "no libggml-cpu library in <folder> that this
processor can run". ggml's own
**`GGML_BACKEND_PATH`** names one more backend file to load.

Once loaded, the node lists the GPUs llama.cpp can use and numbers them for
its GPU input: GPUs first, then integrated GPUs, in the order the backends
loaded. A GPU two backends both reach (CUDA and Vulkan on an NVIDIA card) is
listed once, under the first backend that found it (ggml loads CUDA before
Vulkan), as llama.cpp itself does. It also looks for the GPU backend files in
the folder that are not in use, and says why: the file did not load (its
runtime, such as NVIDIA's CUDA libraries or a Vulkan driver, is missing) or
it found no GPU it can use. That reason is in the log and in the error of a
GPU only node.

Set **`SCORE_GGUF_VERBOSE=1`** to see all of llama.cpp's log in score's
output; by default only its warnings and errors are shown.

## What the node logs

When llama.cpp loads:

```
GGUF: llama.cpp b12257 (<commit>) from <folder>; devices: CUDA0 (GPU, NVIDIA GeForce RTX 5070 Ti, 15.5 GiB, GPU 0), CPU (CPU, <processor>); not available: <backend> (<why>)
```

When a model loads (and in the node's Status output):

```
GGUF: <model name> (<architecture, size, quantization>, <file size>) | llama.cpp b12257 (<commit>) | <GPU, or CPU> | <n>/<m> layers on GPU | context <n> | <n> threads | loaded in <s> s | <file> | <note>
```

The note, when there is one, says why the model is not all where Run on asked
(fewer layers on the GPU, or on the CPU, and the memory numbers that decided
it).

Errors (library not found or not loadable, model not loadable, context too
large for the memory) are logged as `GGUF: ...` and shown in the node's Status
and Response outputs.

## Building llama.cpp for a device (Jetson)

There are two ways to give score a GPU backend it was not built with.

**Only the backend.** Build llama.cpp from the pinned commit (below) and take
its `libggml-cuda.so`. Either put it next to score's `libllama.so`, or put it
in a folder of its own with copies of score's `libggml-cpu-*.so`, and set
`SCORE_GGUF_BACKEND_PATH` to that folder. The backend then runs with score's
`libggml-base`, which it finds already loaded by its SONAME. This was tested
on x86_64 Linux: score's libraries built with clang 23, and the `libggml-cuda.so`
of a separate build of the same commit (gcc 14, CUDA 12.9). All the tests pass
on the GPU that way, and the replies are the same as llama.cpp's own tools
give.

**The whole set.** Build all the libraries from the pinned commit, install
them in one folder, and point the node to it. score's own copies are then not
used:

```sh
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout 17701e48d7fa3b7dac949cb9e5e6d241a382333c

cmake -S llama.cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=OFF \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 \
  -DGGML_BACKEND_DIR=/usr/lib/score-gguf \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
```

Then install `libllama.so*`, `libggml.so*`, `libggml-base.so*`,
`libggml-cpu-*.so` and `libggml-cuda.so` into `/usr/lib/score-gguf`, and set
`SCORE_GGUF_LIBRARY_PATH=/usr/lib/score-gguf` in score's environment.

Notes from the CUDA 11.4 cross-build:

- `LLAMA_BUILD_APP=OFF` is needed: at b12257 this option is ON by default and
  does not follow `LLAMA_BUILD_COMMON`. Without it, `llama-app` fails to
  build.
- For CMake's `find_package(CUDAToolkit)` to find the target's `libcudart`
  rather than the build machine's, a cross toolchain file needs meta-tegra's
  two lines: `set(CUDAToolkit_TARGET_DIR <sysroot>/usr/local/cuda-11.4)` and
  the `find_library(CUDA_CUDART ...)` that follows it in
  `cuda_toolchain.cmake`.
- `libggml-cuda.so` needs `libcudart.so.11.0`, `libcublas.so.11` and
  `libcuda.so.1` (CUDA virtual memory is on by default;
  `-DGGML_CUDA_NO_VMM=ON` removes the direct `libcuda` dependency).
- Built with the image's toolchain, the libraries need that image's glibc
  (2.38) and libstdc++. They will not run on a stock JetPack 5 (Ubuntu
  20.04) root file system.
- Without `GGML_BACKEND_DIR`, `cmake --install` puts the backends in `bin/`.
  The node does not need that option: it loads backends from the folder it
  found `libllama` in, or from `SCORE_GGUF_BACKEND_PATH`.
- `GGML_CPU_ALL_VARIANTS=ON` builds one CPU backend per ARM level. ggml picks
  the best one for the Xavier's Carmel cores at run time. A single CPU
  backend built with `GGML_NATIVE=OFF` and no `GGML_CPU_ARM_ARCH` only uses
  `armv8-a` instructions.

Sizes from that build, not stripped: `libggml-cuda.so` 159 MB (147 sm_72
cubins plus their PTX), `libllama.so` 65 MB, `libggml-base.so` 5.9 MB,
`libggml-cpu.so` 4.4 MB.

The score running on the device must itself be a build that includes this
add-on. score 3.9 as released does not include it.
