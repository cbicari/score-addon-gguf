#pragma once
// Text generation with llama.cpp, independent of score's node API: what the
// node runs on its worker, and what the tests drive directly.
//
// A Session is one node's model: the weights, shared with every other session
// on the same file and GPU layers (a model is in memory once however many
// nodes use it), and the node's own context (KV cache). A Session keeps the
// tokens of its last request in that cache, so a request that starts the same
// way (same system prompt, same chat template header) only has the end of its
// prompt read again.
//
// Not thread-safe: one generation at a time per session, on any one thread.
#include <Gguf/LlamaApi.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace Gguf
{
// What a Session is built from. A change of any of these needs a new one.
struct SessionConfig
{
  std::string model;      // path of the .gguf file, UTF-8
  int contextSize = 4096; // tokens; 0: the model's training context
  int gpuLayers = -1;     // layers on the GPU: -1 all, 0 none

  bool operator==(const SessionConfig&) const noexcept = default;
};

struct Request
{
  std::string system; // optional system prompt
  std::string prompt;
  float temperature = 0.7f; // 0: greedy (deterministic)
  float topP = 0.9f;        // 1: off
  int topK = 40;            // 0: off
  int maxTokens = 512;
  int threads = 0;      // CPU threads, 0: defaultThreads()
  int64_t seed = -1;    // sampling seed, -1: random
  bool thinking = true; // false: ask a reasoning model (Qwen3...) not to think
  // The prompt is the model's whole input, read as is: no chat template, no
  // system prompt (base models, and comparisons with llama.cpp's tools).
  bool raw = false;
};

struct GenerationStats
{
  enum class Stop
  {
    EndOfText,
    MaxTokens,
    ContextFull,
    Cancelled
  };

  int promptTokens{};    // tokens of the formatted prompt
  int reusedTokens{};    // of which were already in the cache
  int generatedTokens{}; // including the end-of-text token, if any
  double promptSeconds{};
  double generationSeconds{};
  Stop stop{Stop::EndOfText};

  // Generation speed, prompt reading excluded.
  float tokensPerSecond() const noexcept
  {
    return generationSeconds > 0. ? float(generatedTokens / generationSeconds) : 0.f;
  }
};

// Half the hardware threads, between 1 and 8: generation does not get every
// core, score's own threads keep some.
int defaultThreads() noexcept;

struct Weights;

class Session
{
public:
  // Loads the model (or shares it) and creates the context. Throws
  // std::runtime_error with a message for the user.
  explicit Session(const SessionConfig& config);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // The text the model reads for `r`: the system and user prompts in the
  // model's chat template (plain text for a model without one, or raw).
  std::string formatPrompt(const Request& r) const;
  std::vector<llama_token> tokenize(std::string_view text) const;

  // Generates a reply. `onToken` is called once per generated token with the
  // text it completes (empty while a split character waits for its end);
  // returning false stops the generation, as does `cancel` becoming true.
  // Throws std::runtime_error when llama.cpp fails.
  GenerationStats generate(
      const Request& r, const std::function<bool(std::string_view)>& onToken,
      const std::atomic_bool* cancel = nullptr);

  const SessionConfig& config() const noexcept { return m_config; }
  int contextSize() const noexcept { return m_contextSize; }
  const std::string& modelName() const noexcept;
  // A reasoning model, that has <think> blocks.
  bool thinkingModel() const noexcept;
  // The model's chat template is one llama.cpp applies (or it has none).
  bool chatTemplateSupported() const noexcept { return m_templateSupported; }
  // One line describing the loaded model, as logged.
  const std::string& summary() const noexcept { return m_summary; }

private:
  std::string tokenPiece(llama_token t) const;
  void dropCache() noexcept;
  void setThreads(int threads);

  SessionConfig m_config;
  std::shared_ptr<Weights> m_weights;
  llama_context* m_ctx{};
  int m_contextSize{};
  int m_batchSize{};
  int m_threads{};
  // The CPU threads of the context, kept between computations (without one,
  // ggml starts and stops its threads for every token). Idle, they sleep.
  ggml_threadpool* m_threadpool{};
  // The tokens in the context's KV cache, in order.
  std::vector<llama_token> m_cached;
  mutable bool m_templateSupported{true};
  std::string m_summary;
};
}
