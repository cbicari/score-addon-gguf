cmake_minimum_required(VERSION 3.25 FATAL_ERROR)

if(NOT TARGET score_lib_base)
  # Built against score's SDK, outside score: a package (see cmake/llama.cmake).
  set(SCORE_GGUF_EXTERNAL_ADDON ON)
  include(ScoreExternalAddon)
endif()

if(NOT TARGET score_plugin_avnd)
  return()
endif()

# C: ggml is partly C.
project(score_addon_gguf LANGUAGES C CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/llama.cmake")
if(NOT TARGET llama)
  return()
endif()

score_common_setup()

avnd_score_plugin_init(
  BASE_TARGET score_addon_gguf
)

avnd_score_plugin_add(
  BASE_TARGET score_addon_gguf
  SOURCES
    GgufModels/LanguageModel.hpp
    GgufModels/LanguageModel.cpp
  TARGET gguf_language_model
  MAIN_CLASS LanguageModel
  NAMESPACE Gguf
)

avnd_score_plugin_finalize(
  BASE_TARGET score_addon_gguf
  PLUGIN_VERSION 1
  PLUGIN_UUID "bc8fd3de-8d5e-47ed-8bbd-7dfd2efe0de4"
)

# The engine: llama.cpp, loaded at run time or linked in (cmake/llama.cmake).
set(SCORE_GGUF_ENGINE_SOURCES
  Gguf/LlamaApi.hpp
  Gguf/Library.hpp
  Gguf/Library.cpp
  Gguf/SearchPaths.hpp
  Gguf/Engine.hpp
  Gguf/Engine.cpp
  Gguf/MemoryPlan.hpp
  Gguf/SystemMemory.hpp
  Gguf/SystemMemory.cpp
  Gguf/Utf8.hpp
)
# The system's own headers (<windows.h>, Mach) stay in that file.
set_source_files_properties(Gguf/SystemMemory.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
target_sources(score_addon_gguf PRIVATE
  ${SCORE_GGUF_ENGINE_SOURCES}
  GgufModels/JobPool.hpp
  GgufModels/ModelLoader.hpp
  GgufModels/TextSegmentation.hpp
  GgufModels/ThinkFilter.hpp
)
target_include_directories(score_addon_gguf PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(score_addon_gguf PUBLIC cxx_std_20)
score_gguf_use_llama(score_addon_gguf)

# Unity builds stay on (CMAKE_UNITY_BUILD), as in ossia's add-on template: score's
# add-on CI turns them on. With score 3.9.0's SDK, the generated plugin file
# compiled alone uses fmt as a compiled library, which a Windows add-on cannot
# link to; in the same translation unit as the node's binding, it does not.
# A second node will need its own UNITY_GROUP: two generated <object>_avnd.cpp
# files cannot share a translation unit.

# Unit tests (as score-addon-onnx): Catch2, score's own copy. Off by default.
#
# Test cases tagged [model] need real GGUF models, found in the folder given
# by GGUF_TEST_MODELS (see tests/TestPaths.hpp), and SKIP without them; they
# run on the GPU when llama.cpp has one. They are registered apart, labelled
# "model", so that `ctest -LE model` excludes them. The other cases use the
# tiny model bundled in tests/data and run on the CPU.
option(SCORE_ADDON_GGUF_TESTS "Build score-addon-gguf unit tests" OFF)
if(SCORE_ADDON_GGUF_TESTS AND NOT SCORE_FAST_DEV_BUILD)
  include("${CMAKE_CURRENT_SOURCE_DIR}/tests/tests.cmake")
endif()
