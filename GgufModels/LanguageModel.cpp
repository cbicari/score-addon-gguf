#include "LanguageModel.hpp"

#include <Gguf/Utf8.hpp>
#include <GgufModels/TextSegmentation.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <utility>

namespace Gguf
{
using Loader = ModelLoader<Session, LlmJob, SessionConfig>;

namespace
{
Placement placementOf(LanguageModel::RunOn r) noexcept
{
  switch(r)
  {
    case LanguageModel::GpuOnly:
      return Placement::GpuOnly;
    case LanguageModel::CpuOnly:
      return Placement::CpuOnly;
    default:
      return Placement::GpuAndCpu;
  }
}
}

LanguageModel::LanguageModel() noexcept = default;

// A generation still running for this node stops after its current token.
LanguageModel::~LanguageModel()
{
  cancel_generation();
}

void LanguageModel::cancel_generation() noexcept
{
  if(token_stream)
    token_stream->cancelled = true;
}

// The memory outputs are read on the worker: reading them can block (a
// file, the GPU driver).
void LanguageModel::probe_memory()
{
  memory_probe_in_flight = true;
  auto job = std::make_unique<LlmJob>();
  job->probe = true;
  job->session = llm;
  job->gpu = inputs.gpu.value;
  worker.request(std::move(job));
}

void LanguageModel::request_inference()
{
  if(inference_in_progress || !llm)
    return;

  const std::string& prompt = inputs.prompt.value;
  if(prompt.empty())
    return;

  inference_in_progress = true;
  outputs.isGenerating.value = true;
  // The previous response stays visible until the new one is finished.
  accumulated_response.clear();
  partial_buffer.clear();
  ready_partials.clear();
  think_filter.reset();
  filter_thinking = inputs.thinking.value != ThinkingMode::Show;
  total_tokens_generated = 0;

  token_stream = std::make_shared<TokenStream>();
  auto job = std::make_unique<LlmJob>();
  auto& r = job->request;
  r.system = inputs.system.value;
  r.prompt = prompt;
  r.temperature = inputs.temperature.value;
  r.topP = inputs.topP.value;
  r.topK = inputs.topK.value;
  r.maxTokens = inputs.maxTokens.value;
  r.threads = inputs.threads.value;
  r.seed = inputs.seed.value;
  r.thinking = inputs.thinking.value != ThinkingMode::Off;
  job->session = llm;
  job->stream = token_stream;
  worker.request(std::move(job));
}

// Cuts the growing reply into segments according to the Partial mode:
// finished words, finished sentences, or the raw increment. Segments queue
// up in ready_partials and are sent one per tick.
void LanguageModel::segmentPartials(std::string_view delta)
{
  std::vector<std::string> segments;
  switch(inputs.partialMode.value)
  {
    case PartialMode::Token:
      if(!delta.empty())
        segments.emplace_back(delta);
      break;
    case PartialMode::Word:
      TextSegmentation::cut_words(partial_buffer, delta, segments);
      break;
    case PartialMode::Sentence:
      TextSegmentation::cut_sentences(partial_buffer, delta, segments);
      break;
  }
  for(auto& s : segments)
    ready_partials.push_back(std::move(s));
}

void LanguageModel::appendGenerated(std::string_view delta)
{
  if(filter_thinking)
  {
    const std::string visible = think_filter.feed(delta);
    accumulated_response += visible;
    segmentPartials(visible);
  }
  else
  {
    accumulated_response += delta;
    segmentPartials(delta);
  }
}

// The text the worker generated since the last tick. The worker only holds
// the lock to append one token: when it does, the text is taken next tick
// rather than waited for.
void LanguageModel::drain_stream()
{
  if(!token_stream)
    return;
  std::vector<std::string> chunk;
  int tokens{};
  {
    std::unique_lock lock{token_stream->mutex, std::try_to_lock};
    if(!lock.owns_lock())
      return;
    chunk.swap(token_stream->pending);
    tokens = std::exchange(token_stream->tokens, 0);
  }
  if(tokens == 0)
    return;

  using namespace std::chrono;
  const auto now = steady_clock::now();
  if(total_tokens_generated == 0)
    first_token_time = now;
  total_tokens_generated += tokens;

  std::string delta;
  for(auto& c : chunk)
    delta += c;
  appendGenerated(delta);

  // Live estimate; the worker sends the measured speed at the end.
  const float elapsed = duration_cast<duration<float>>(now - first_token_time).count();
  if(elapsed > 0.f && total_tokens_generated > 1)
    outputs.tokensPerSecond.value = (total_tokens_generated - 1) / elapsed;
}

// The generation has ended: what the last tick left in the stream (nothing
// holds its lock any more), the unterminated tail as a final partial, and the
// finished response.
void LanguageModel::finishGeneration()
{
  if(token_stream)
  {
    std::vector<std::string> chunk;
    {
      std::lock_guard lock{token_stream->mutex};
      chunk.swap(token_stream->pending);
      total_tokens_generated += std::exchange(token_stream->tokens, 0);
    }
    for(auto& c : chunk)
      appendGenerated(c);
  }
  if(filter_thinking)
  {
    const std::string rest = think_filter.finish();
    accumulated_response += rest;
    segmentPartials(rest);
  }
  if(!partial_buffer.empty())
  {
    ready_partials.push_back(std::move(partial_buffer));
    partial_buffer.clear();
  }
  token_stream.reset();
  outputs.response.value = accumulated_response;
}

void LanguageModel::operator()()
try
{
  outputs.partial.value.reset();

  if(inputs.stop.value)
  {
    cancel_generation();
    restart = false;
    must_infer = false;
  }

  if(!memory_probe_in_flight && memory_refresh.count() > 0)
  {
    const auto now = std::chrono::steady_clock::now();
    if(now >= next_memory_probe)
    {
      next_memory_probe = now + memory_refresh;
      probe_memory();
    }
  }

  // A new file, context size, GPU layers, Run on or GPU: the session loads on the worker;
  // the running one (if any) keeps answering until it arrives, with the
  // generation it was running stopped. One that fails is not loaded again
  // until one of them changes. No file: the session is freed.
  const auto& path = inputs.model.value;
  const auto& requested = models.requested();
  if(path.empty())
  {
    if(llm || models.loading() || !requested.model.empty())
    {
      cancel_generation();
      models.release(worker);
      llm.reset();
    }
    constexpr std::string_view noModel = "No model: choose a .gguf file";
    if(outputs.status.value != noModel)
      outputs.status.value = noModel;
    return;
  }

  const auto placement = placementOf(inputs.runOn.value);
  if(requested.model != path || requested.contextSize != inputs.contextSize.value
     || requested.gpuLayers != inputs.gpuLayers.value || requested.placement != placement
     || requested.gpu != inputs.gpu.value)
  {
    // A generation this stops runs again on the new session.
    if(inference_in_progress)
      must_infer = true;
    cancel_generation();
    // Before the request: a worker may answer it at once.
    outputs.status.value
        = "Loading " + utf8FromPath(pathFromUtf8(path).filename()) + "...";
    models.request(
        worker, SessionConfig{
                    path, inputs.contextSize.value, inputs.gpuLayers.value, placement,
                    inputs.gpu.value});
  }

  if(!llm)
    return;

  // Trigger always (re)starts a generation with the current prompt; prompt
  // and parameter changes only start one on their own outside manual mode.
  // A generation of an outdated prompt stops, the new one starts once it has.
  // While new files load, such a change waits for them.
  const bool start
      = inputs.trigger.value.has_value() || restart
        || (must_infer && !models.loading() && !inputs.manual && !inputs.prompt.value.empty());
  if(start)
  {
    if(inference_in_progress)
    {
      cancel_generation();
      restart = true;
    }
    else
    {
      must_infer = false;
      restart = false;
      request_inference();
    }
  }

  drain_stream();

  if(!ready_partials.empty())
  {
    outputs.partial.value = std::move(ready_partials.front());
    ready_partials.pop_front();
  }
}
catch(const std::exception& e)
{
  outputs.response.value = std::string("Error: ") + e.what();
}
catch(...)
{
  outputs.response.value = "Unknown error occurred";
}

std::function<void(LanguageModel&)> LanguageModel::worker::work(std::unique_ptr<LlmJob> job)
{
  if(!job)
    return {};

  if(job->load.active())
    return Loader::work<&LanguageModel::models, LanguageModel>(
        job->load,
        [](const SessionConfig& c) {
      auto s = std::make_shared<Session>(c);
      std::fprintf(stderr, "GGUF: %s\n", s->summary().c_str());
      return s;
    },
        [](LanguageModel& node) {
      node.llm = node.models.model();
      if(node.llm)
        node.outputs.status.value = node.llm->summary();
      // The memory with the new model, at the next tick.
      node.next_memory_probe = {};
    },
        [](LanguageModel& node, std::string_view what) {
      std::string msg = std::string("Cannot load the model: ").append(what);
      std::fprintf(stderr, "GGUF: %s\n", msg.c_str());
      node.outputs.status.value = msg;
      node.outputs.response.value = std::move(msg);
      node.next_memory_probe = {};
    });

  if(job->probe)
  {
    try
    {
      const auto r = job->session ? job->session->memory() : memoryReport(job->gpu);
      return [text = r.text(), gpu = r.gpuUsedRatio(),
              ram = r.ramUsedRatio()](LanguageModel& node) mutable {
        node.memory_probe_in_flight = false;
        node.outputs.memory.value = std::move(text);
        node.outputs.gpuMemory.value = gpu;
        node.outputs.ramMemory.value = ram;
      };
    }
    catch(...)
    {
      return [](LanguageModel& node) { node.memory_probe_in_flight = false; };
    }
  }

  auto& stream = job->stream;
  if(!job->session || job->request.prompt.empty() || !stream)
  {
    return [](LanguageModel& node) {
      node.inference_in_progress = false;
      node.outputs.isGenerating.value = false;
      node.outputs.response.value = "Invalid input for inference";
    };
  }

  try
  {
    // Each token's text goes to the shared stream, which the processing
    // thread drains every tick.
    const auto stats = job->session->generate(
        job->request,
        [&stream](std::string_view text) {
      if(stream->cancelled.load(std::memory_order_relaxed))
        return false;
      std::lock_guard lock{stream->mutex};
      stream->tokens++;
      if(!text.empty())
        stream->pending.emplace_back(text);
      return true;
    },
        &stream->cancelled);

    const bool cancelled = stats.stop == GenerationStats::Stop::Cancelled
                           || stream->cancelled.load(std::memory_order_relaxed);
    const bool contextFull = stats.stop == GenerationStats::Stop::ContextFull;
    const float speed = stats.tokensPerSecond();
    return [cancelled, contextFull, speed](LanguageModel& node) {
      node.inference_in_progress = false;
      node.outputs.isGenerating.value = false;
      if(cancelled)
      {
        // Stopped for a newer prompt, a new model or Stop: nothing to show.
        node.token_stream.reset();
        return;
      }
      node.finishGeneration();
      node.outputs.tokensPerSecond.value = speed;
      if(contextFull)
        node.outputs.status.value
            = "The reply filled the context: it is cut short (raise Context size)";
      else if(node.llm)
        node.outputs.status.value = node.llm->summary();
    };
  }
  catch(const std::exception& e)
  {
    std::string errorMsg = std::string("Inference error: ") + e.what();
    return [errorMsg = std::move(errorMsg)](LanguageModel& node) mutable {
      node.inference_in_progress = false;
      node.outputs.isGenerating.value = false;
      node.token_stream.reset();
      node.outputs.status.value = errorMsg;
      node.outputs.response.value = std::move(errorMsg);
    };
  }
  catch(...)
  {
    return [](LanguageModel& node) {
      node.inference_in_progress = false;
      node.outputs.isGenerating.value = false;
      node.token_stream.reset();
      node.outputs.response.value = "Unknown inference error";
    };
  }
}
}
