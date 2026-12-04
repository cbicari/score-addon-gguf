#pragma once
// Where the tests find their models. The tiny model bundled in tests/data
// (SCORE_GGUF_TEST_DATA_DIR) runs everywhere, on the CPU. Real models are too
// large to bundle: they are .gguf files in the folder GGUF_TEST_MODELS names,
// found by a part of their file name, and a test whose model is missing
// SKIPs. Such tests carry the [model] tag.
//
//   GGUF_TEST_MODELS  a folder of .gguf files, e.g. with
//                     Qwen3-0.6B-Q4_K_M.gguf, Llama-3.2-1B-Instruct-Q4_K_M.gguf
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace TestPaths
{
inline std::string env(const char* var)
{
  if(const char* v = std::getenv(var); v && *v)
    return v;
  return {};
}

// stories260K.gguf: a 260K-parameter Llama trained on TinyStories
// (github.com/karpathy/llama2.c, MIT), converted by ggml-org
// (huggingface.co/ggml-org/models, tinyllamas/). No chat template.
inline std::string tinyModel()
{
  return SCORE_GGUF_TEST_DATA_DIR "/stories260K.gguf";
}

inline std::string models()
{
  return env("GGUF_TEST_MODELS");
}

inline std::string lower(std::string_view s)
{
  std::string r{s};
  for(auto& c : r)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  return r;
}

// The first .gguf file of models(), by name, whose name contains `part`
// (case ignored); empty if there is none.
inline std::string findModel(std::string_view part)
{
  namespace fs = std::filesystem;
  const auto dir = models();
  std::error_code ec;
  if(dir.empty() || !fs::is_directory(dir, ec))
    return {};
  std::vector<std::string> found;
  for(const auto& e : fs::directory_iterator(dir, ec))
  {
    const auto name = e.path().filename().string();
    if(e.is_regular_file(ec) && lower(e.path().extension().string()) == ".gguf"
       && lower(name).find(lower(part)) != std::string::npos)
      found.push_back(e.path().string());
  }
  std::sort(found.begin(), found.end());
  return found.empty() ? std::string{} : found.front();
}
}
