# llama.cpp for score-addon-gguf.
#
# llama.cpp is the 3rdparty/llama.cpp submodule, pinned to one commit. A GGML
# backend library must come from the same ggml as the code that loads it, so
# whoever builds a backend for this add-on separately (e.g. the CUDA backend of
# an embedded image) builds it from that commit too: see docs/BACKENDS.md.
set(SCORE_GGUF_LLAMA_TAG "b12257")
set(SCORE_GGUF_LLAMA_COMMIT "17701e48d7fa3b7dac949cb9e5e6d241a382333c")
string(SUBSTRING "${SCORE_GGUF_LLAMA_COMMIT}" 0 7 SCORE_GGUF_LLAMA_COMMIT_SHORT)

set(SCORE_GGUF_LLAMA_DIR "${CMAKE_CURRENT_LIST_DIR}/../3rdparty/llama.cpp")
cmake_path(NORMAL_PATH SCORE_GGUF_LLAMA_DIR)

if(NOT EXISTS "${SCORE_GGUF_LLAMA_DIR}/CMakeLists.txt")
  message(WARNING
    "score-addon-gguf: 3rdparty/llama.cpp is missing; run "
    "'git submodule update --init' in ${CMAKE_CURRENT_LIST_DIR}/..")
  return()
endif()

# The submodule should be at the pinned commit; warn otherwise (a tarball
# without .git cannot be checked, and is trusted).
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${SCORE_GGUF_LLAMA_DIR}/.git")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
    WORKING_DIRECTORY "${SCORE_GGUF_LLAMA_DIR}"
    OUTPUT_VARIABLE _gguf_llama_head
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_gguf_llama_head AND NOT _gguf_llama_head STREQUAL SCORE_GGUF_LLAMA_COMMIT)
    message(WARNING
      "score-addon-gguf: 3rdparty/llama.cpp is at ${_gguf_llama_head}, "
      "not at the pinned ${SCORE_GGUF_LLAMA_TAG} (${SCORE_GGUF_LLAMA_COMMIT}).")
  endif()
endif()

# How the node gets llama.cpp:
#  - by default, at run time: libllama and libggml* are shared libraries that
#    the node loads with ossia::dylib_loader (dlopen / LoadLibrary), and ggml
#    loads its backends (CPU variants, CUDA, Vulkan, Metal...) from a folder
#    (GGML_BACKEND_DL). Neither score nor the add-on has a link-time
#    dependency on llama.cpp or on any GPU runtime.
#  - SCORE_GGUF_STATIC: linked into the add-on, backends included, for
#    platforms without dynamic loading (WebAssembly).
if(EMSCRIPTEN)
  set(_gguf_static_default ON)
else()
  set(_gguf_static_default OFF)
endif()
option(SCORE_GGUF_STATIC
  "Link llama.cpp into the add-on instead of loading it at run time" ${_gguf_static_default})

# One CPU backend per instruction set level, the best one picked at run time,
# where ggml supports it (x86, ARM on Linux / Apple). Elsewhere one CPU
# backend built for a baseline CPU.
set(_gguf_variants_default OFF)
if(NOT SCORE_GGUF_STATIC)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i686|x86)$")
    set(_gguf_variants_default ON)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
         AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE))
    set(_gguf_variants_default ON)
  endif()
endif()
# Intel Macs (built on an Intel Mac or cross-compiled for one, as ggml
# decides): one CPU backend at the Haswell level (AVX2, FMA), which every Intel
# Mac macOS 12 runs on has, but the 2013 Mac Pro. Apple clang stalled for over
# an hour on the AVX-512 variants' x86/repack.cpp in score's CI (Xcode 27.1),
# and no Intel Mac has the AMX or AVX-VNNI ones.
set(_gguf_apple_x86 OFF)
if(APPLE AND (CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64"
   OR (NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")))
  set(_gguf_apple_x86 ON)
  set(_gguf_variants_default OFF)
endif()
option(SCORE_GGUF_CPU_ALL_VARIANTS
  "Build every CPU backend variant of ggml (requires run-time loading)" ${_gguf_variants_default})

# GPU backends. Each one is a separate library loaded at run time when it can
# be: a machine without the GPU runtime just does not load it.
option(SCORE_GGUF_CUDA "Build ggml's CUDA backend" OFF)
option(SCORE_GGUF_VULKAN "Build ggml's Vulkan backend" OFF)
set(SCORE_GGUF_CUDA_ARCHITECTURES "" CACHE STRING
  "CUDA architectures for the CUDA backend (empty: ggml's default list)")

# A Debug build of score (score's tools/developer.sh makes one) would build
# llama.cpp without optimizations, and run models several times slower on the
# CPU. llama.cpp then gets the flags of RelWithDebInfo instead: optimized, with
# debug information, without assert().
option(SCORE_GGUF_OPTIMIZE_DEBUG
  "Build llama.cpp with optimizations in Debug builds too" ON)

# Where the libraries go in the build tree: next to the score executable's
# lib folder, where the node looks for them in a development build.
set(SCORE_GGUF_LIBRARY_OUTPUT_DIR "${CMAKE_BINARY_DIR}/lib" CACHE PATH
  "Build-tree folder of the llama.cpp libraries and backends")

block(SCOPE_FOR VARIABLES)
  set(CMAKE_UNITY_BUILD OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  # The language standards llama.cpp is written for, not score's C++23: with
  # C++23's constexpr std::unique_ptr, some of its pimpl classes do not compile.
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)

  # score's release flags have -Ofast: fast math breaks ggml, which relies on
  # IEEE infinities (attention masks) and NaN checks. Also drop the warnings
  # that only make noise in third-party code, and -fnew-infallible: llama.cpp
  # reports allocation failures as exceptions.
  foreach(_var CMAKE_C_FLAGS CMAKE_CXX_FLAGS
               CMAKE_C_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELEASE
               CMAKE_C_FLAGS_RELWITHDEBINFO CMAKE_CXX_FLAGS_RELWITHDEBINFO)
    separate_arguments(_flags UNIX_COMMAND "${${_var}}")
    list(TRANSFORM _flags REPLACE "^-Ofast$" "-O3")
    list(FILTER _flags EXCLUDE REGEX
      "^-(ffast-math|ffinite-math-only|fno-finite-math-only|funsafe-math-optimizations|fnew-infallible|pedantic)$")
    # Warnings only (-Wall, -Werror=...), not -Wl, / -Wa, pass-through flags.
    list(FILTER _flags EXCLUDE REGEX "^-W[a-z][a-z0-9_+=-]*$")
    list(JOIN _flags " " ${_var})
  endforeach()

  # Debug: optimized all the same (see SCORE_GGUF_OPTIMIZE_DEBUG). CUDA keeps
  # its own: its device code is optimized in Debug too, as long as -G is
  # not given.
  if(SCORE_GGUF_OPTIMIZE_DEBUG)
    set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
  endif()

  # llama.cpp's own install rules (headers, CMake package, pkg-config) are of
  # no use in score's package: keep them out of its component.
  set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME gguf_llama_dev)

  set(LLAMA_BUILD_NUMBER "${SCORE_GGUF_LLAMA_TAG}")
  string(REPLACE "b" "" LLAMA_BUILD_NUMBER "${LLAMA_BUILD_NUMBER}")
  set(LLAMA_BUILD_COMMIT "${SCORE_GGUF_LLAMA_COMMIT_SHORT}")

  set(LLAMA_BUILD_COMMON OFF)
  set(LLAMA_BUILD_TESTS OFF)
  set(LLAMA_BUILD_TOOLS OFF)
  set(LLAMA_BUILD_EXAMPLES OFF)
  set(LLAMA_BUILD_SERVER OFF)
  set(LLAMA_BUILD_APP OFF)
  set(LLAMA_BUILD_UI OFF)
  set(LLAMA_CURL OFF)
  set(LLAMA_OPENSSL OFF)
  set(LLAMA_ALL_WARNINGS OFF)
  set(LLAMA_FATAL_WARNINGS OFF)
  set(LLAMA_USE_SYSTEM_GGML OFF)

  # ggml would wrap every compilation of the whole build in ccache (a global
  # RULE_LAUNCH_COMPILE), score's included: on Windows, ccache cannot run
  # score.rc's resource compiler ("Missing output file"). score's CI sets its
  # own launcher.
  set(GGML_CCACHE OFF)

  # Never tuned for the build machine: the binaries are distributed.
  set(GGML_NATIVE OFF)
  # The one CPU backend of an Intel Mac (see SCORE_GGUF_CPU_ALL_VARIANTS):
  # Haswell's instructions, whatever the machine it is built on.
  if(_gguf_apple_x86 AND NOT SCORE_GGUF_CPU_ALL_VARIANTS)
    foreach(_feat SSE42 AVX F16C FMA AVX2 BMI2)
      set(GGML_${_feat} ON)
    endforeach()
  endif()
  # ggml's own thread pool everywhere: no libgomp / libomp to ship, and the
  # same behaviour on every platform.
  set(GGML_OPENMP OFF)
  set(GGML_CUDA ${SCORE_GGUF_CUDA})
  set(GGML_VULKAN ${SCORE_GGUF_VULKAN})
  if(SCORE_GGUF_CUDA AND SCORE_GGUF_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "${SCORE_GGUF_CUDA_ARCHITECTURES}")
  endif()

  if(SCORE_GGUF_STATIC)
    set(BUILD_SHARED_LIBS OFF)
    set(GGML_BACKEND_DL OFF)
    set(GGML_CPU_ALL_VARIANTS OFF)
  else()
    set(BUILD_SHARED_LIBS ON)
    set(GGML_BACKEND_DL ON)
    set(GGML_CPU_ALL_VARIANTS ${SCORE_GGUF_CPU_ALL_VARIANTS})

    # The libraries find each other in their own folder, wherever it is.
    if(APPLE)
      set(CMAKE_BUILD_RPATH "@loader_path")
      set(CMAKE_INSTALL_RPATH "@loader_path")
      set(CMAKE_INSTALL_NAME_DIR "@rpath")
    elseif(UNIX)
      set(CMAKE_BUILD_RPATH "$ORIGIN")
      set(CMAKE_INSTALL_RPATH "$ORIGIN")
    endif()
  endif()

  add_subdirectory("${SCORE_GGUF_LLAMA_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

  # clang-cl: ggml gives the Alder Lake variant (AVX-VNNI) MSVC's flags only,
  # and clang needs the feature enabled to compile its intrinsics
  # (_mm256_dpbusd_avx_epi32), as ggml does itself for AVX-512 VNNI.
  if(MSVC AND CMAKE_C_COMPILER_ID STREQUAL "Clang" AND TARGET ggml-cpu-alderlake)
    target_compile_options(ggml-cpu-alderlake PRIVATE -mavxvnni)
  endif()

  # clang 22.1.2 (Ubuntu 26.04's, in score's CI) never finishes compiling the
  # Sapphire Rapids variant's AMX code (ggml-cpu/amx/mmq.cpp): twice over 4 h,
  # on two runners, where clang 19, 20 and 22.1.8 take seconds. With these
  # compilers that variant is built without AMX: ggml leaves its AMX kernels
  # out (they are behind __AMX_INT8__), the variant still loads only on CPUs
  # with AMX, and runs its AVX-512 code there.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT MSVC
     AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 22
     AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 22.1.8
     AND TARGET ggml-cpu-sapphirerapids)
    target_compile_options(ggml-cpu-sapphirerapids PRIVATE -mno-amx-tile -mno-amx-int8)
  endif()

  # ggml asks git for the commit it reports (ggml_commit(), in the node's
  # log); a source tree without git (an archive, a Flatpak build) gets
  # "unknown". Its version header is then written again with the pinned one.
  get_directory_property(_gguf_ggml_commit
    DIRECTORY "${SCORE_GGUF_LLAMA_DIR}/ggml" DEFINITION GGML_BUILD_COMMIT)
  if(_gguf_ggml_commit STREQUAL "" OR _gguf_ggml_commit STREQUAL "unknown")
    get_directory_property(GGML_VERSION
      DIRECTORY "${SCORE_GGUF_LLAMA_DIR}/ggml" DEFINITION GGML_VERSION)
    set(GGML_BUILD_COMMIT "${SCORE_GGUF_LLAMA_COMMIT_SHORT}")
    configure_file("${SCORE_GGUF_LLAMA_DIR}/ggml/src/ggml-version.h.in"
      "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp/ggml/src/ggml-version.h" @ONLY)
  endif()
endblock()

# The ggml libraries and backend modules that end up in SCORE_GGUF_LIBRARY_OUTPUT_DIR.
set(SCORE_GGUF_GGML_TARGETS llama ggml ggml-base)
if(NOT SCORE_GGUF_STATIC)
  foreach(_backend IN LISTS GGML_AVAILABLE_BACKENDS)
    if(TARGET ${_backend})
      list(APPEND SCORE_GGUF_GGML_TARGETS ${_backend})
    endif()
  endforeach()
  list(REMOVE_DUPLICATES SCORE_GGUF_GGML_TARGETS)

  # All in one folder, which llama.cpp's CMakeLists would make <build>/bin
  # ($<1:...>: without a per-configuration subfolder).
  set_target_properties(${SCORE_GGUF_GGML_TARGETS} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<1:${SCORE_GGUF_LIBRARY_OUTPUT_DIR}>"
    LIBRARY_OUTPUT_DIRECTORY "$<1:${SCORE_GGUF_LIBRARY_OUTPUT_DIR}>")
endif()

# What a target that uses llama.cpp needs: the headers, and either the
# libraries (static) or a dependency on them being built (run-time loading).
function(score_gguf_use_llama target)
  target_compile_definitions(${target} PRIVATE
    SCORE_GGUF_LLAMA_TAG="${SCORE_GGUF_LLAMA_TAG}"
    SCORE_GGUF_LLAMA_COMMIT="${SCORE_GGUF_LLAMA_COMMIT_SHORT}")
  if(SCORE_GGUF_STATIC)
    target_compile_definitions(${target} PRIVATE SCORE_GGUF_STATIC=1)
    target_link_libraries(${target} PRIVATE llama)
  else()
    target_include_directories(${target} SYSTEM PRIVATE
      "${SCORE_GGUF_LLAMA_DIR}/include"
      "${SCORE_GGUF_LLAMA_DIR}/ggml/include")
    # Boost.DLL finds the add-on's own folder (Gguf/Library.cpp), header-only
    # with std::filesystem.
    target_compile_definitions(${target} PRIVATE BOOST_DLL_USE_STD_FS=1)
    if(NOT SCORE_DEPLOYMENT_BUILD)
      # A development build finds the libraries where they were built.
      target_compile_definitions(${target} PRIVATE
        SCORE_GGUF_BUILD_LIBRARY_DIR="${SCORE_GGUF_LIBRARY_OUTPUT_DIR}")
    endif()
    add_dependencies(${target} ${SCORE_GGUF_GGML_TARGETS})
  endif()
endfunction()

# Shipping: the libraries and backends go where score ships the other
# libraries it loads at run time (see score-addon-onnx's onnxruntime): lib/ on
# Linux, next to the executable on Windows, Frameworks/ in the macOS bundle.
if(SCORE_DEPLOYMENT_BUILD AND NOT SCORE_GGUF_STATIC AND NOT OSSIA_USE_SYSTEM_LIBRARIES)
  if(APPLE)
    set(_gguf_dest "ossia score.app/Contents/Frameworks")
  elseif(WIN32)
    set(_gguf_dest "${SCORE_BIN_INSTALL_DIR}")
  else()
    set(_gguf_dest "lib")
  endif()
  install(
    TARGETS ${SCORE_GGUF_GGML_TARGETS}
    RUNTIME DESTINATION "${_gguf_dest}" COMPONENT OssiaScore
    LIBRARY DESTINATION "${_gguf_dest}" COMPONENT OssiaScore
    ARCHIVE EXCLUDE_FROM_ALL COMPONENT gguf_dev
    PUBLIC_HEADER EXCLUDE_FROM_ALL COMPONENT gguf_dev)
elseif(SCORE_GGUF_EXTERNAL_ADDON AND NOT SCORE_GGUF_STATIC)
  # An add-on package, built against score's SDK: score installs it in its
  # user library (packages/<add-on>/) and loads the plugin from there. The
  # libraries and backends go next to the plugin, where the node looks.
  # One file each: without VERSION / SOVERSION there are no versioned names
  # and symbolic links, which the package's archive may not keep.
  set_property(TARGET llama ggml ggml-base PROPERTY VERSION)
  set_property(TARGET llama ggml ggml-base PROPERTY SOVERSION)
  install(
    TARGETS ${SCORE_GGUF_GGML_TARGETS}
    RUNTIME DESTINATION .
    LIBRARY DESTINATION .
    ARCHIVE EXCLUDE_FROM_ALL
    PUBLIC_HEADER EXCLUDE_FROM_ALL)
endif()

if(COMMAND score_register_license)
  score_register_license("llama.cpp" URL "https://github.com/ggml-org/llama.cpp"
    FILES "${SCORE_GGUF_LLAMA_DIR}/LICENSE")
endif()

if(SCORE_GGUF_STATIC)
  set(_gguf_variants OFF)
else()
  set(_gguf_variants ${SCORE_GGUF_CPU_ALL_VARIANTS})
endif()
message(STATUS "score-addon-gguf: llama.cpp ${SCORE_GGUF_LLAMA_TAG} (${SCORE_GGUF_LLAMA_COMMIT_SHORT}), "
               "static=${SCORE_GGUF_STATIC} cpu-variants=${_gguf_variants} "
               "cuda=${SCORE_GGUF_CUDA} vulkan=${SCORE_GGUF_VULKAN}")
