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
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace Gguf
{
struct Device;

// Where a model runs.
enum class Placement
{
  // On the GPU and the CPU: the layers the GPU has room for (or GPU layers of
  // them) on the GPU, the rest on the CPU. Without a GPU, or if the GPU
  // cannot load it after all, on the CPU.
  GpuAndCpu,
  // Every layer on the GPU, or an error saying why not.
  GpuOnly,
  // Nothing on the GPU.
  CpuOnly
};

// What a Session is built from. A change of any of these needs a new one.
struct SessionConfig
{
  std::string model;      // path of the .gguf file, UTF-8
  int contextSize = 4096; // tokens; 0: the model's training context
  // With GpuAndCpu: layers on the GPU, -1 as many as it has room for, 0 none.
  int gpuLayers = -1;
  Placement placement = Placement::GpuAndCpu;
  int gpu = 0; // which of Library::gpus(); one that does not exist: the first

  bool operator==(const SessionConfig&) const noexcept = default;
};

// The memory of a GPU and of the computer, now, and a session's part of it.
struct MemoryReport
{
  std::string gpu; // "CUDA0 (NVIDIA GeForce RTX 5070 Ti)"; empty: none known
  uint64_t gpuTotal{};
  uint64_t gpuFree{};
  uint64_t ramTotal{};
  uint64_t ramAvailable{};

  // The session's own memory: on the GPU, measured when it loaded; in RAM,
  // estimated (the model file is mapped: the system reads it in as needed).
  bool hasSession{};
  uint64_t modelGpu{};
  uint64_t contextGpu{};
  uint64_t modelRam{};
  uint64_t contextRam{};
  bool sharedModel{}; // the model's weights were already loaded by another node
  // llama.cpp is not loaded yet: the GPUs are not known.
  bool gpuUnknown{};

  // Of all the memory, the part in use (by every program), from 0 to 1.
  float gpuUsedRatio() const noexcept;
  float ramUsedRatio() const noexcept;
  // "CUDA0 (...): 3.1 GiB of 15.5 GiB used, this node 1.3 GiB (model
  // 604 MiB, context 757 MiB) | RAM: 21.3 GiB of 62.5 GiB used"
  std::string text() const;
};

// The memory of GPU `gpu` (of Library::gpus()) and of the computer, for a
// node without a model. The GPU part only once llama.cpp is loaded, by any
// node: loading it just to look would take GPU memory.
MemoryReport memoryReport(int gpu);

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
  // Why the model is not all where it was asked to be (fewer layers on the
  // GPU, on the CPU instead), or empty. Also at the end of summary().
  const std::string& note() const noexcept { return m_note; }
  // Layers on the GPU, out of offloadable ones.
  int gpuLayers() const noexcept;
  int offloadableLayers() const noexcept;

  // Memory now, with this session's part. Any thread.
  MemoryReport memory() const;

private:
  void create(const Device* gpu, std::chrono::steady_clock::time_point t0);
  std::string tokenPiece(llama_token t) const;
  void dropCache() noexcept;
  void setThreads(int threads);

  SessionConfig m_config;
  const Device* m_gpu{};      // the GPU it runs on, if any
  const Device* m_shownGpu{}; // the one its memory report shows
  std::string m_note;
  uint64_t m_contextGpu{};
  uint64_t m_contextRam{};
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
