# score-addon-gguf's tests, included by CMakeLists.txt when
# SCORE_ADDON_GGUF_TESTS is ON.
#
#   score_addon_gguf_tests       helpers only: no llama.cpp, no model
#   score_addon_gguf_node_tests  the engine and the node on llama.cpp, with
#                                the tiny model of tests/data (CPU); the
#                                [model] cases need GGUF_TEST_MODELS
#   score_addon_gguf_generate    the engine from the command line, to compare
#                                with llama.cpp's tools (not a test)
#   score_addon_gguf_script      ossia score itself, headless, scripted
#                                (Linux)
#
#   ctest -L gguf -LE model      everything that needs no downloaded model

# Catch2: score's own copy (libossia's submodule), never downloaded.
if(NOT TARGET Catch2::Catch2WithMain)
  set(_gguf_catch2 "${SCORE_ROOT_SOURCE_DIR}/3rdparty/libossia/3rdparty/Catch2")
  if(COMMAND score_setup_catch2)
    score_setup_catch2()
  elseif(DEFINED SCORE_ROOT_SOURCE_DIR AND EXISTS "${_gguf_catch2}/CMakeLists.txt")
    block()
      set(BUILD_SHARED_LIBS OFF)
      set(CATCH_INSTALL_DOCS OFF)
      set(CATCH_INSTALL_EXTRAS OFF)
      set(CATCH_BUILD_TESTING OFF)
      add_subdirectory("${_gguf_catch2}" "${CMAKE_BINARY_DIR}/3rdparty/Catch2" EXCLUDE_FROM_ALL)
    endblock()
  else()
    find_package(Catch2 3 REQUIRED)
  endif()
endif()

enable_testing()

add_executable(score_addon_gguf_tests
  tests/test_utf8.cpp
  tests/test_search_paths.cpp
  tests/test_memory.cpp
  Gguf/SystemMemory.cpp
)
target_include_directories(score_addon_gguf_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(score_addon_gguf_tests PRIVATE cxx_std_20)
target_link_libraries(score_addon_gguf_tests PRIVATE Catch2::Catch2WithMain)
add_test(NAME score_addon_gguf_tests COMMAND score_addon_gguf_tests)
set_tests_properties(score_addon_gguf_tests PROPERTIES LABELS "gguf")

add_executable(score_addon_gguf_node_tests
  tests/test_engine.cpp
  tests/test_node.cpp
  tests/test_models.cpp
  ${SCORE_GGUF_ENGINE_SOURCES}
  GgufModels/LanguageModel.cpp
)
target_include_directories(score_addon_gguf_node_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(score_addon_gguf_node_tests PRIVATE cxx_std_20)
target_compile_definitions(score_addon_gguf_node_tests PRIVATE
  SCORE_GGUF_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
target_link_libraries(score_addon_gguf_node_tests PRIVATE
  Catch2::Catch2WithMain
  score_plugin_avnd
)
score_gguf_use_llama(score_addon_gguf_node_tests)

add_test(NAME score_addon_gguf_node_tests COMMAND score_addon_gguf_node_tests "~[model]")
set_tests_properties(score_addon_gguf_node_tests PROPERTIES LABELS "gguf")
# Catch2 exits with 4 when every selected test case SKIPped.
add_test(NAME score_addon_gguf_node_tests_models COMMAND score_addon_gguf_node_tests "[model]")
set_tests_properties(score_addon_gguf_node_tests_models PROPERTIES
  LABELS "gguf;model" SKIP_RETURN_CODE 4)

add_executable(score_addon_gguf_generate
  tests/generate.cpp
  ${SCORE_GGUF_ENGINE_SOURCES}
)
target_include_directories(score_addon_gguf_generate PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(score_addon_gguf_generate PRIVATE cxx_std_20)
target_link_libraries(score_addon_gguf_generate PRIVATE score_plugin_avnd)
score_gguf_use_llama(score_addon_gguf_generate)

set_target_properties(
  score_addon_gguf_tests score_addon_gguf_node_tests score_addon_gguf_generate
  PROPERTIES UNITY_BUILD OFF)

# The add-on in score: needs ossia-score built in this tree (it SKIPs
# otherwise), and bash, timeout and python3.
if(UNIX AND NOT APPLE AND NOT EMSCRIPTEN)
  add_test(NAME score_addon_gguf_script
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/script/gguf-llm.sh"
      "${CMAKE_BINARY_DIR}/ossia-score"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/stories260K.gguf"
      "$<TARGET_FILE:score_addon_gguf_generate>"
      "${CMAKE_CURRENT_BINARY_DIR}/script-test")
  set_tests_properties(score_addon_gguf_script PROPERTIES
    LABELS "gguf;script" SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
