#include "Engine.hpp"

#include <Gguf/Library.hpp>
#include <Gguf/Utf8.hpp>

#include <ossia/detail/hash_map.hpp>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace Gguf
{
namespace fs = std::filesystem;
using clock = std::chrono::steady_clock;

namespace
{
double secondsSince(clock::time_point t0)
{
  return std::chrono::duration<double>(clock::now() - t0).count();
}

// What llama.cpp logged as errors, to append to a message on one line.
std::string errorLines(const Library::LogCapture& log)
{
  std::string res;
  const std::string& e = log.errors;
  std::size_t pos = 0;
  while(pos < e.size())
  {
    auto end = e.find('\n', pos);
    if(end == std::string::npos)
      end = e.size();
    if(end > pos)
    {
      res += res.empty() ? ": " : "; ";
      res.append(e, pos, end - pos);
    }
    pos = end + 1;
  }
  return res;
}

std::string fileName(const std::string& path)
{
  return utf8FromPath(pathFromUtf8(path).filename());
}

std::string formatSize(uint64_t bytes)
{
  char buf[32];
  if(bytes >= (1ull << 30))
    std::snprintf(buf, sizeof(buf), "%.2f GiB", double(bytes) / double(1ull << 30));
  else
    std::snprintf(buf, sizeof(buf), "%.0f MiB", double(bytes) / double(1ull << 20));
  return buf;
}
}

int defaultThreads() noexcept
{
  const int hw = int(std::thread::hardware_concurrency());
  return std::clamp(hw / 2, 1, 8);
}

// A model file's weights in memory (mapped from the file, and on the GPU for
// the offloaded layers).
struct Weights
{
  const LlamaApi& api;
  llama_model* model{};
  const llama_vocab* vocab{};

  std::string path;
  std::string name;        // general.name, or the file name
  std::string description; // architecture, size, quantization
  std::string chatTemplate;
  int layers{};
  int trainContext{};
  int slidingWindow{};
  uint64_t size{};
  int offloaded{};   // layers llama.cpp put on a GPU
  int offloadable{}; // out of
  double loadSeconds{};
  bool thinkTokens{};

  explicit Weights(const LlamaApi& api)
      : api{api}
  {
  }
  ~Weights()
  {
    if(model)
      api.llama_model_free(model);
  }
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  static std::shared_ptr<Weights> load(const std::string& path, int gpuLayers)
  {
    const auto& lib = Library::instance();
    if(!lib.available())
      throw std::runtime_error(lib.error());
    const auto& api = lib.api();

    std::error_code ec;
    if(!fs::is_regular_file(pathFromUtf8(path), ec))
      throw std::runtime_error("no such file: " + path);

    auto params = api.llama_model_default_params();
    params.n_gpu_layers = gpuLayers < 0 ? -1 : gpuLayers;

    auto w = std::make_shared<Weights>(api);
    w->path = path;

    const auto t0 = clock::now();
    Library::LogCapture log;
    w->model = api.llama_model_load_from_file(path.c_str(), params);
    if(!w->model)
      throw std::runtime_error("llama.cpp cannot load " + fileName(path) + errorLines(log));
    w->loadSeconds = secondsSince(t0);

    if(api.llama_model_has_encoder(w->model) || !api.llama_model_has_decoder(w->model))
      throw std::runtime_error(fileName(path) + " is not a text generation model");

    w->vocab = api.llama_model_get_vocab(w->model);
    w->layers = api.llama_model_n_layer(w->model);
    w->trainContext = api.llama_model_n_ctx_train(w->model);
    w->slidingWindow = api.llama_model_n_swa(w->model);
    w->size = api.llama_model_size(w->model);

    char buf[256];
    if(api.llama_model_meta_val_str(w->model, "general.name", buf, sizeof(buf)) > 0)
      w->name = buf;
    else
      w->name = utf8FromPath(pathFromUtf8(path).stem());
    if(api.llama_model_desc(w->model, buf, sizeof(buf)) > 0)
      w->description = buf;
    if(const char* t = api.llama_model_chat_template(w->model, nullptr))
      w->chatTemplate = t;

    // "load_tensors: offloaded 29/29 layers to GPU"
    if(auto pos = log.text.find("offloaded "); pos != std::string::npos)
      std::sscanf(log.text.c_str() + pos, "offloaded %d/%d", &w->offloaded, &w->offloadable);
    else
      w->offloadable = w->layers + 1;

    // Reasoning models have <think> as one token of their vocabulary.
    llama_token think[4];
    const char* tag = "<think>";
    w->thinkTokens
        = api.llama_tokenize(w->vocab, tag, int32_t(std::strlen(tag)), think, 4, false, true) == 1;
    return w;
  }
};

namespace
{
// The weights in memory, by file and GPU layers. Loads are serialized: two
// nodes asking for the same model get the same weights, and two different
// large models never load at once.
std::shared_ptr<Weights> acquireWeights(const std::string& path, int gpuLayers)
{
  static std::mutex mutex;
  static ossia::hash_map<std::string, std::weak_ptr<Weights>> cache;

  std::lock_guard lock{mutex};
  for(auto it = cache.begin(); it != cache.end();)
  {
    if(it->second.expired())
      it = cache.erase(it);
    else
      ++it;
  }

  const std::string key = path + '\n' + std::to_string(gpuLayers < 0 ? -1 : gpuLayers);
  if(auto it = cache.find(key); it != cache.end())
    if(auto w = it->second.lock())
      return w;

  auto w = Weights::load(path, gpuLayers);
  cache[key] = w;
  return w;
}

struct SamplerDeleter
{
  const LlamaApi* api;
  void operator()(llama_sampler* s) const noexcept { api->llama_sampler_free(s); }
};
using SamplerPtr = std::unique_ptr<llama_sampler, SamplerDeleter>;

bool abortCallback(void* data)
{
  return static_cast<const std::atomic_bool*>(data)->load(std::memory_order_relaxed);
}
}

Session::Session(const SessionConfig& config)
    : m_config{config}
{
  const auto t0 = clock::now();
  m_weights = acquireWeights(config.model, config.gpuLayers);
  const auto& api = m_weights->api;

  int nctx = config.contextSize > 0 ? config.contextSize : m_weights->trainContext;
  if(m_weights->trainContext > 0)
    nctx = std::min(nctx, m_weights->trainContext);

  auto params = api.llama_context_default_params();
  params.n_ctx = uint32_t(nctx);
  params.n_seq_max = 1;
  m_threads = defaultThreads();
  params.n_threads = m_threads;
  params.n_threads_batch = m_threads;
  params.no_perf = true;

  Library::LogCapture log;
  m_ctx = api.llama_init_from_model(m_weights->model, params);
  if(!m_ctx)
    throw std::runtime_error(
        "llama.cpp cannot create a context of " + std::to_string(nctx) + " tokens for "
        + fileName(config.model) + " (lower Context size or GPU layers?)"
        + errorLines(log));
  m_contextSize = int(api.llama_n_ctx(m_ctx));
  m_batchSize = int(api.llama_n_batch(m_ctx));
  m_threads = 0;
  setThreads(defaultThreads());

  // The one line logged per load: what runs where.
  const auto& lib = Library::instance();
  std::string where;
  if(m_weights->offloaded > 0)
  {
    for(const auto& d : lib.devices())
      if(d.type == GGML_BACKEND_DEVICE_TYPE_GPU || d.type == GGML_BACKEND_DEVICE_TYPE_IGPU)
        where += (where.empty() ? "" : "+") + d.name
                 + (d.description.empty() ? "" : " (" + d.description + ")");
  }
  if(where.empty())
    where = "CPU";

  char line[256];
  std::snprintf(
      line, sizeof(line), "%d/%d layers on GPU | context %d | %d threads | loaded in %.2f s",
      m_weights->offloaded, m_weights->offloadable, m_contextSize, m_threads,
      secondsSince(t0));
  m_summary = m_weights->name;
  if(!m_weights->description.empty())
    m_summary += " (" + m_weights->description + ", " + formatSize(m_weights->size) + ")";
  m_summary += " | llama.cpp " + std::string(Library::pinnedTag()) + " ("
               + (lib.libraryCommit().empty() ? Library::pinnedCommit() : lib.libraryCommit())
               + ") | " + where + " | " + line + " | " + config.model;
}

Session::~Session()
{
  const auto& api = m_weights->api;
  if(m_ctx)
    api.llama_free(m_ctx);
  if(m_threadpool)
    api.ggml_threadpool_free(m_threadpool);
}

void Session::setThreads(int threads)
{
  if(threads == m_threads)
    return;
  const auto& api = m_weights->api;
  if(api.ggml_threadpool_new)
  {
    // Hybrid polling, as llama.cpp's own tools: the threads spin briefly
    // between the operations of a token, then sleep. Started paused: the
    // first computation wakes them.
    auto params = api.ggml_threadpool_params_default(threads);
    params.paused = true;
    if(auto* tp = api.ggml_threadpool_new(&params))
    {
      api.llama_attach_threadpool(m_ctx, tp, nullptr);
      if(m_threadpool)
        api.ggml_threadpool_free(m_threadpool);
      m_threadpool = tp;
    }
  }
  api.llama_set_n_threads(m_ctx, threads, threads);
  m_threads = threads;
}

const std::string& Session::modelName() const noexcept
{
  return m_weights->name;
}

bool Session::thinkingModel() const noexcept
{
  return m_weights->thinkTokens;
}

std::string Session::formatPrompt(const Request& r) const
{
  if(r.raw)
    return r.prompt;

  const auto& api = m_weights->api;
  std::string text;
  if(!m_weights->chatTemplate.empty())
  {
    llama_chat_message msgs[2];
    std::size_t n = 0;
    if(!r.system.empty())
      msgs[n++] = {"system", r.system.c_str()};
    msgs[n++] = {"user", r.prompt.c_str()};

    std::string buf(2 * (r.system.size() + r.prompt.size()) + 1024, '\0');
    int len = api.llama_chat_apply_template(
        m_weights->chatTemplate.c_str(), msgs, n, true, buf.data(), int32_t(buf.size()));
    if(len > int(buf.size()))
    {
      buf.resize(len);
      len = api.llama_chat_apply_template(
          m_weights->chatTemplate.c_str(), msgs, n, true, buf.data(), int32_t(buf.size()));
    }
    if(len >= 0)
    {
      buf.resize(len);
      text = std::move(buf);
    }
    else if(m_templateSupported)
    {
      m_templateSupported = false;
      std::fprintf(
          stderr,
          "GGUF: llama.cpp does not know the chat template of %s: prompts are "
          "sent as plain text.\n",
          m_weights->name.c_str());
    }
  }

  if(text.empty())
    return r.system.empty() ? r.prompt : r.system + "\n\n" + r.prompt;

  // What Qwen3's template adds for enable_thinking=false: an empty think
  // block. Templates that already open the block (DeepSeek-R1) get it closed.
  if(!r.thinking && m_weights->thinkTokens)
  {
    if(text.ends_with("<think>\n"))
      text += "\n</think>\n\n";
    else
      text += "<think>\n\n</think>\n\n";
  }
  return text;
}

std::vector<llama_token> Session::tokenize(std::string_view text) const
{
  const auto& api = m_weights->api;
  // The chat template's text has no BOS: the vocabulary adds it if the model
  // wants one, as llama.cpp's own chat does on a first message.
  int n = api.llama_tokenize(
      m_weights->vocab, text.data(), int32_t(text.size()), nullptr, 0, true, true);
  if(n == INT32_MIN)
    throw std::runtime_error("the prompt is too long");
  std::vector<llama_token> tokens(std::size_t(n < 0 ? -n : n));
  n = api.llama_tokenize(
      m_weights->vocab, text.data(), int32_t(text.size()), tokens.data(),
      int32_t(tokens.size()), true, true);
  if(n < 0)
    throw std::runtime_error("cannot tokenize the prompt");
  tokens.resize(std::size_t(n));
  return tokens;
}

std::string Session::tokenPiece(llama_token t) const
{
  const auto& api = m_weights->api;
  char buf[128];
  // Control tokens (end of turn...) are not part of the text.
  int n = api.llama_token_to_piece(m_weights->vocab, t, buf, sizeof(buf), 0, false);
  if(n >= 0)
    return std::string(buf, std::size_t(n));
  std::string s(std::size_t(-n), '\0');
  n = api.llama_token_to_piece(m_weights->vocab, t, s.data(), int32_t(s.size()), 0, false);
  s.resize(std::size_t(std::max(n, 0)));
  return s;
}

void Session::dropCache() noexcept
{
  m_weights->api.llama_memory_clear(m_weights->api.llama_get_memory(m_ctx), true);
  m_cached.clear();
}

GenerationStats Session::generate(
    const Request& r, const std::function<bool(std::string_view)>& onToken,
    const std::atomic_bool* cancel)
{
  const auto& api = m_weights->api;
  const auto cancelled = [cancel] {
    return cancel && cancel->load(std::memory_order_relaxed);
  };

  GenerationStats stats;
  const auto tokens = tokenize(formatPrompt(r));
  stats.promptTokens = int(tokens.size());
  if(tokens.empty())
    throw std::runtime_error("the prompt is empty");
  if(int(tokens.size()) >= m_contextSize)
    throw std::runtime_error(
        "the prompt is " + std::to_string(tokens.size())
        + " tokens, the context only holds " + std::to_string(m_contextSize)
        + ": raise Context size");

  setThreads(r.threads > 0 ? r.threads : defaultThreads());

  // Reading a long prompt stops when cancelled (on the CPU backend; GPU
  // backends finish the batch they run).
  api.llama_set_abort_callback(
      m_ctx, cancel ? abortCallback : nullptr, const_cast<std::atomic_bool*>(cancel));
  // `cancel` is the caller's: not used after the generation, however it ends.
  struct ResetAbort
  {
    const LlamaApi& api;
    llama_context* ctx;
    ~ResetAbort() { api.llama_set_abort_callback(ctx, nullptr, nullptr); }
  } resetAbort{api, m_ctx};

  // Keep what the cache already holds of this prompt. The last prompt token
  // is always read again: its logits give the first generated token.
  auto* mem = api.llama_get_memory(m_ctx);
  std::size_t keep
      = std::mismatch(m_cached.begin(), m_cached.end(), tokens.begin(), tokens.end()).first
        - m_cached.begin();
  keep = std::min(keep, tokens.size() - 1);
  if(api.llama_memory_seq_pos_max(mem, 0) >= llama_pos(keep))
  {
    // Recurrent and hybrid models cannot drop the end of a sequence.
    if(!api.llama_memory_seq_rm(mem, 0, llama_pos(keep), -1))
    {
      dropCache();
      keep = 0;
    }
  }
  // A sliding-window cache may not hold the positions the rest needs.
  if(keep > 0 && m_weights->slidingWindow > 0)
  {
    const auto posMin = api.llama_memory_seq_pos_min(mem, 0);
    if(posMin > std::max(0, int(keep) - m_weights->slidingWindow))
    {
      dropCache();
      keep = 0;
    }
  }
  m_cached.assign(tokens.begin(), tokens.begin() + std::ptrdiff_t(keep));
  stats.reusedTokens = int(keep);

  // Read the rest of the prompt.
  const auto t0 = clock::now();
  for(std::size_t i = keep; i < tokens.size();)
  {
    if(cancelled())
    {
      stats.stop = GenerationStats::Stop::Cancelled;
      return stats;
    }
    const int n = int(std::min<std::size_t>(std::size_t(m_batchSize), tokens.size() - i));
    const int res = api.llama_decode(
        m_ctx, api.llama_batch_get_one(const_cast<llama_token*>(tokens.data() + i), n));
    if(res != 0)
    {
      // Part of the batch may be in the cache: start afresh next time.
      dropCache();
      if(res == 2 || cancelled())
      {
        stats.stop = GenerationStats::Stop::Cancelled;
        return stats;
      }
      throw std::runtime_error(
          "llama.cpp failed to read the prompt (error " + std::to_string(res) + ")");
    }
    m_cached.insert(m_cached.end(), tokens.begin() + std::ptrdiff_t(i),
                    tokens.begin() + std::ptrdiff_t(i + n));
    i += std::size_t(n);
  }
  stats.promptSeconds = secondsSince(t0);

  SamplerPtr sampler{
      api.llama_sampler_chain_init(api.llama_sampler_chain_default_params()),
      SamplerDeleter{&api}};
  if(r.temperature <= 0.f)
  {
    api.llama_sampler_chain_add(sampler.get(), api.llama_sampler_init_greedy());
  }
  else
  {
    if(r.topK > 0)
      api.llama_sampler_chain_add(sampler.get(), api.llama_sampler_init_top_k(r.topK));
    if(r.topP < 1.f)
      api.llama_sampler_chain_add(sampler.get(), api.llama_sampler_init_top_p(r.topP, 1));
    api.llama_sampler_chain_add(sampler.get(), api.llama_sampler_init_temp(r.temperature));
    api.llama_sampler_chain_add(
        sampler.get(),
        api.llama_sampler_init_dist(r.seed < 0 ? LLAMA_DEFAULT_SEED : uint32_t(r.seed)));
  }

  // Generate.
  Utf8Stream utf8;
  const auto t1 = clock::now();
  stats.stop = GenerationStats::Stop::MaxTokens;
  while(stats.generatedTokens < r.maxTokens)
  {
    if(cancelled())
    {
      stats.stop = GenerationStats::Stop::Cancelled;
      break;
    }

    llama_token t = api.llama_sampler_sample(sampler.get(), m_ctx, -1);
    stats.generatedTokens++;
    if(api.llama_vocab_is_eog(m_weights->vocab, t))
    {
      stats.stop = GenerationStats::Stop::EndOfText;
      break;
    }

    if(!onToken(utf8.push(tokenPiece(t))))
    {
      stats.stop = GenerationStats::Stop::Cancelled;
      break;
    }

    if(stats.generatedTokens >= r.maxTokens)
      break;
    if(int(m_cached.size()) >= m_contextSize)
    {
      stats.stop = GenerationStats::Stop::ContextFull;
      break;
    }

    const int res = api.llama_decode(m_ctx, api.llama_batch_get_one(&t, 1));
    if(res != 0)
    {
      dropCache();
      if(res == 2 || cancelled())
      {
        stats.stop = GenerationStats::Stop::Cancelled;
        break;
      }
      if(res == 1)
      {
        stats.stop = GenerationStats::Stop::ContextFull;
        break;
      }
      throw std::runtime_error(
          "llama.cpp failed to generate (error " + std::to_string(res) + ")");
    }
    m_cached.push_back(t);
  }
  stats.generationSeconds = secondsSince(t1);

  if(Library::verbose())
    std::fprintf(
        stderr,
        "GGUF: %s: prompt %d tokens (%d cached) in %.3f s, %d tokens in %.3f s "
        "(%.1f tokens/s)\n",
        m_weights->name.c_str(), stats.promptTokens, stats.reusedTokens,
        stats.promptSeconds, stats.generatedTokens, stats.generationSeconds,
        stats.tokensPerSecond());
  return stats;
}
}
