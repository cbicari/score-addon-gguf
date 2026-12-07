#pragma once
#include <Gguf/Engine.hpp>
#include <GgufModels/ModelLoader.hpp>
#include <GgufModels/ThinkFilter.hpp>
#include <halp/controls.hpp>
#include <halp/file_port.hpp>
#include <halp/meta.hpp>

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Gguf
{
// Text streamed from the worker's generation loop, drained on the processing
// thread every tick. `cancelled` stops the generation after its current token.
struct TokenStream
{
  std::mutex mutex;
  std::vector<std::string> pending;
  int tokens{};
  std::atomic_bool cancelled{false};
};

// The session (model + context) loads on the worker (`load`); a generation is
// a reply to `request`, streamed to `stream`.
struct LlmJob
{
  ModelJob<Session, SessionConfig> load;
  Request request;
  std::shared_ptr<Session> session;
  std::shared_ptr<TokenStream> stream;
  // A look at the memory: the session's, or GPU `gpu`'s without one.
  bool probe{};
  int gpu{};
};

// Runs GGUF language models (Qwen, Llama, Gemma, Phi, Mistral, SmolLM...) with
// llama.cpp. Its ports are those of score-addon-onnx's Language Model, by
// name and in order, minus Tokenizer (a GGUF file has its own), so projects
// can switch from one to the other; its own ports come after them.
struct LanguageModel
{
public:
  halp_meta(name, "Language Model (GGUF)");
  halp_meta(c_name, "gguf_llm");
  halp_meta(category, "AI/Text");
  halp_meta(author, "llama.cpp, SAT");
  halp_meta(
      description,
      "Real-time inference of local language models in GGUF files (Qwen, "
      "Llama, Gemma, Phi, Mistral, SmolLM, DeepSeek...) with llama.cpp, on "
      "the GPU when one is available.");
  halp_meta(uuid, "6c341a7b-5d35-4499-af20-1b4bf89017dd");

  enum PartialMode
  {
    Sentence,
    Word,
    Token
  };

  // What a reasoning model (Qwen3, DeepSeek-R1) does with its <think> block:
  // shown as generated, removed from Partial and Response (it still counts
  // against Max tokens), or not generated at all. Other models ignore it.
  enum ThinkingMode
  {
    Show,
    Hide,
    Off
  };

  // Where the model runs (Gguf::Placement).
  enum RunOn
  {
    GpuAndCpu,
    GpuOnly,
    CpuOnly
  };

  struct
  {
    struct : halp::lineedit<"Prompt", "">
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } prompt;

    // The path only: llama.cpp maps the file itself.
    struct : halp::file_path<"Model", "GGUF models (*.gguf)">
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } model;

    struct : halp::knob_f32<"Temperature", halp::range{0.f, 2.f, 0.7f}>
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } temperature;
    struct : halp::knob_f32<"Top P", halp::range{0.f, 1.f, 0.9f}>
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } topP;
    struct : halp::spinbox_i32<"Max tokens", halp::range{1, 32768, 512}>
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } maxTokens;
    struct : halp::spinbox_i32<"Top K", halp::range{0, 100, 40}>
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } topK;

    // In manual mode nothing runs until Trigger is banged.
    halp::toggle<"Manual mode"> manual;
    halp::val_port<"Trigger", std::optional<halp::impulse>> trigger;

    // Granularity of the Partial output during generation.
    struct : halp::enum_t<PartialMode, "Partial mode">
    {
      enum widget
      {
        combobox
      };
    } partialMode;

    struct : halp::enum_t<ThinkingMode, "Thinking">
    {
      enum widget
      {
        combobox
      };
      void update(LanguageModel& g) { g.must_infer = true; }
    } thinking;

    // Not in the ONNX node.
    struct : halp::lineedit<"System prompt", "">
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } system;
    // Tokens of prompt + reply the model can hold; 0: the model's own (can be
    // very large). The cache grows with it, on the GPU when layers are there.
    halp::spinbox_i32<"Context size", halp::range{0, 262144, 4096}> contextSize;
    // With Run on: GPU + CPU, layers on the GPU: -1 as many as it has room
    // for, 0 none.
    halp::spinbox_i32<"GPU layers", halp::range{-1, 999, -1}> gpuLayers;
    // CPU threads for generation; 0: half the cores, at most 8.
    halp::spinbox_i32<"Threads", halp::range{0, 256, 0}> threads;
    // -1: a new random seed every time; otherwise the same reply each time.
    struct : halp::spinbox_i32<"Seed", halp::range{-1, 2147483647, -1}>
    {
      void update(LanguageModel& g) { g.must_infer = true; }
    } seed;
    // Stops the generation in progress.
    halp::val_port<"Stop", std::optional<halp::impulse>> stop;

    // GPU + CPU: what the GPU has room for on it (see GPU layers), the rest on
    // the CPU; on the CPU if there is no GPU or the GPU cannot load it. GPU
    // only: all of it on the GPU, or an error saying why not. CPU only.
    struct : halp::enum_t<RunOn, "Run on">
    {
      enum widget
      {
        combobox
      };
      struct range
      {
        std::string_view values[3] = {"GPU + CPU", "GPU only", "CPU only"};
        RunOn init = GpuAndCpu;
      };
    } runOn;
    // Which GPU, on a computer with several: 0 the first. score's log lists
    // them when llama.cpp loads ("GPU 0", "GPU 1"...).
    halp::spinbox_i32<"GPU", halp::range{0, 15, 0}> gpu;
  } inputs;

  struct
  {
    // The full reply, sent once when the generation finishes.
    halp::val_port<"Response", std::string> response;
    // Generation speed, prompt reading excluded.
    halp::val_port<"Tokens/sec", float> tokensPerSecond;
    halp::toggle<"Generating"> isGenerating;
    // Streamed increments during generation, segmented according to the
    // "Partial mode" input: finished sentences, words, or raw per-tick
    // token text. One message per tick at most.
    halp::val_port<"Partial", std::optional<std::string>> partial;
    // What the node is doing: loading, the model it runs and where, or why
    // it cannot run.
    halp::val_port<"Status", std::string> status;

    // The memory of the GPU the node runs on (or would) and of the computer,
    // and how much of it this node takes. Refreshed every 2 seconds.
    halp::val_port<"Memory", std::string> memory;
    // The part of the GPU's memory and of the RAM in use, by every program,
    // from 0 to 1 (as score-addon-sysinfo's /memory/usage).
    halp::hbargraph_f32<"GPU memory", halp::range{0., 1., 0.}> gpuMemory;
    halp::hbargraph_f32<"RAM", halp::range{0., 1., 0.}> ramMemory;
  } outputs;

  LanguageModel() noexcept;
  ~LanguageModel();

  void operator()();

  // How often the memory outputs are refreshed, and right after a model
  // loads; zero: never (the tests that count jobs).
  std::chrono::milliseconds memory_refresh{2000};

  // Loading the model and generating both happen on the worker.
  struct worker
  {
    std::function<void(std::unique_ptr<LlmJob>)> request;
    static std::function<void(LanguageModel&)> work(std::unique_ptr<LlmJob> job);
  } worker;

private:
  void request_inference();
  void cancel_generation() noexcept;
  void drain_stream();
  void segmentPartials(std::string_view delta);
  // Adds generated text to the response and the partials, through the
  // think filter when Thinking is Hide or Off.
  void appendGenerated(std::string_view delta);
  void finishGeneration();
  void probe_memory();

  ModelLoader<Session, LlmJob, SessionConfig> models;
  std::shared_ptr<Session> llm; // the installed session of `models`

  ThinkFilter think_filter;
  bool filter_thinking = false;

  std::shared_ptr<TokenStream> token_stream;
  std::string accumulated_response;
  std::string partial_buffer;
  std::deque<std::string> ready_partials;
  std::chrono::steady_clock::time_point first_token_time;
  int total_tokens_generated = 0;
  bool must_infer = false;
  // A start was asked for while a generation ran: it begins once that one
  // has stopped.
  bool restart = false;
  bool inference_in_progress = false;

  std::chrono::steady_clock::time_point next_memory_probe{};
  bool memory_probe_in_flight = false;
};
}
