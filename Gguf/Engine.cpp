#include "Engine.hpp"

#include <Gguf/Library.hpp>
#include <Gguf/MemoryPlan.hpp>
#include <Gguf/SystemMemory.hpp>
#include <Gguf/Utf8.hpp>

#include <ossia/detail/hash_map.hpp>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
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

// What a model is made of, from its file's metadata.
struct ModelInfo
{
  int layers{};
  int trainContext{};
  int heads{};
  int headsKv{};
  int keySize{};   // of one attention head
  int valueSize{};
  int embedding{};
  int vocabulary{};
  uint64_t size{}; // all of its tensors

  static ModelInfo of(const LlamaApi& api, const llama_model* m)
  {
    ModelInfo i;
    i.layers = api.llama_model_n_layer(m);
    i.trainContext = api.llama_model_n_ctx_train(m);
    i.heads = api.llama_model_n_head(m);
    i.headsKv = api.llama_model_n_head_kv(m);
    i.embedding = api.llama_model_n_embd(m);
    i.vocabulary = api.llama_vocab_n_tokens(api.llama_model_get_vocab(m));
    i.size = api.llama_model_size(m);

    // The size of a head, when the model gives it (Qwen3: 128, not 1024 / 16).
    i.keySize = i.heads > 0 ? i.embedding / i.heads : 0;
    char arch[64], buf[32];
    if(api.llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch)) > 0)
    {
      const std::string prefix = std::string(arch) + ".attention.";
      if(api.llama_model_meta_val_str(m, (prefix + "key_length").c_str(), buf, sizeof(buf)) > 0)
        i.keySize = std::atoi(buf);
      i.valueSize = i.keySize;
      if(api.llama_model_meta_val_str(m, (prefix + "value_length").c_str(), buf, sizeof(buf)) > 0)
        i.valueSize = std::atoi(buf);
    }
    else
      i.valueSize = i.keySize;
    return i;
  }

  // Memory for this model and a context of `contextSize` tokens.
  MemoryPlan::Shape shape(int contextSize) const
  {
    return {
        size, layers, MemoryPlan::kvPerLayer(contextSize, headsKv, keySize, valueSize),
        MemoryPlan::computeEstimate(vocabulary, embedding, contextSize)};
  }
};

namespace
{
void checkTextModel(const LlamaApi& api, const llama_model* m, const std::string& path)
{
  if(api.llama_model_has_encoder(m) || !api.llama_model_has_decoder(m))
    throw std::runtime_error(fileName(path) + " is not a text generation model");
}

// A dry load: llama.cpp reads the file's metadata and lays its tensors out,
// without reading or allocating them, as its own --fit does.
ModelInfo probeModel(const LlamaApi& api, const std::string& path)
{
  auto params = api.llama_model_default_params();
  ggml_backend_dev_t none[1] = {nullptr};
  params.devices = none;
  params.n_gpu_layers = 0;
  params.no_alloc = true;
  params.load_mode = LLAMA_LOAD_MODE_NONE;

  Library::LogCapture log;
  llama_model* m = api.llama_model_load_from_file(path.c_str(), params);
  if(!m)
    throw std::runtime_error("llama.cpp cannot load " + fileName(path) + errorLines(log));
  try
  {
    checkTextModel(api, m, path);
  }
  catch(...)
  {
    api.llama_model_free(m);
    throw;
  }
  const auto info = ModelInfo::of(api, m);
  api.llama_model_free(m);
  return info;
}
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
  ModelInfo info;
  int layers{};
  int trainContext{};
  int slidingWindow{};
  uint64_t size{};
  int offloaded{};   // layers llama.cpp put on a GPU
  int offloadable{}; // out of
  uint64_t gpuBytes{}; // GPU memory loading them took, measured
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

  // `gpuLayers` of the model's layers on `gpu`; none: all on the CPU.
  static std::shared_ptr<Weights> load(const std::string& path, const Device* gpu, int gpuLayers)
  {
    const auto& lib = Library::instance();
    const auto& api = lib.api();

    auto params = api.llama_model_default_params();
    // Only this GPU, or none at all: with an empty list llama.cpp uses no
    // GPU for anything.
    ggml_backend_dev_t devices[2] = {gpu && gpuLayers != 0 ? gpu->dev : nullptr, nullptr};
    params.devices = devices;
    params.n_gpu_layers = devices[0] ? gpuLayers : 0;

    auto w = std::make_shared<Weights>(api);
    w->path = path;

    const auto t0 = clock::now();
    const auto freeBefore = devices[0] ? lib.memory(*gpu).free : 0;
    Library::LogCapture log;
    w->model = api.llama_model_load_from_file(path.c_str(), params);
    if(!w->model)
      throw std::runtime_error("llama.cpp cannot load " + fileName(path) + errorLines(log));
    w->loadSeconds = secondsSince(t0);
    if(devices[0])
    {
      const auto freeAfter = lib.memory(*gpu).free;
      w->gpuBytes = freeBefore > freeAfter ? freeBefore - freeAfter : 0;
    }

    checkTextModel(api, w->model, path);

    w->vocab = api.llama_model_get_vocab(w->model);
    w->info = ModelInfo::of(api, w->model);
    w->layers = w->info.layers;
    w->trainContext = w->info.trainContext;
    w->slidingWindow = api.llama_model_n_swa(w->model);
    w->size = w->info.size;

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
    w->offloadable = w->layers + 1;
    if(auto pos = log.text.find("offloaded "); pos != std::string::npos)
      std::sscanf(log.text.c_str() + pos, "offloaded %d/%d", &w->offloaded, &w->offloadable);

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
// One load at a time in the whole process: two large models never load at
// once, two nodes asking for the same model get the same weights, and the GPU
// memory measured around a load is that load's.
std::mutex& loadMutex()
{
  static std::mutex m;
  return m;
}

// The weights in memory, by file and placement (under loadMutex).
ossia::hash_map<std::string, std::weak_ptr<Weights>>& weightsCache()
{
  static ossia::hash_map<std::string, std::weak_ptr<Weights>> cache;
  return cache;
}

std::shared_ptr<Weights> cachedWeights(const std::string& key)
{
  auto& cache = weightsCache();
  for(auto it = cache.begin(); it != cache.end();)
  {
    if(it->second.expired())
      it = cache.erase(it);
    else
      ++it;
  }
  if(auto it = cache.find(key); it != cache.end())
    return it->second.lock();
  return {};
}

std::string gpuName(const Device& d)
{
  return d.description.empty() || d.description == d.name ? d.name
                                                          : d.name + " (" + d.description + ")";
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

MemoryReport memoryReportFor(const Device* gpu)
{
  MemoryReport r;
  if(gpu)
  {
    const auto m = Library::instance().memory(*gpu);
    r.gpu = gpuName(*gpu);
    r.gpuTotal = m.total;
    r.gpuFree = m.free;
  }
  const auto ram = systemMemory();
  r.ramTotal = ram.total;
  r.ramAvailable = ram.available;
  return r;
}
}

Session::Session(const SessionConfig& config)
    : m_config{config}
{
  const auto t0 = clock::now();
  const auto& lib = Library::instance();
  if(!lib.available())
    throw std::runtime_error(lib.error());

  std::error_code ec;
  if(!fs::is_regular_file(pathFromUtf8(config.model), ec))
    throw std::runtime_error("no such file: " + config.model);

  // The GPU asked for; one that does not exist is the first one.
  const auto& gpus = lib.gpus();
  const bool validGpu = config.gpu >= 0 && config.gpu < int(gpus.size());
  if(!gpus.empty())
    m_shownGpu = gpus[validGpu ? config.gpu : 0];

  const Device* gpu{};
  const bool wantsGpu = config.placement == Placement::GpuOnly
                        || (config.placement == Placement::GpuAndCpu && config.gpuLayers != 0);
  if(wantsGpu)
  {
    if(gpus.empty())
    {
      std::string why = "llama.cpp found no GPU";
      for(const auto& u : lib.unavailableBackends())
        why += "; " + u;
      if(config.placement == Placement::GpuOnly)
        throw std::runtime_error("GPU only, but " + why);
      m_note = "on the CPU: " + why;
    }
    else
    {
      if(!validGpu)
        m_note = "there is no GPU " + std::to_string(config.gpu) + " (" + lib.gpuList()
                 + "): GPU 0 instead";
      gpu = m_shownGpu;
    }
  }

  std::lock_guard lock{loadMutex()};
  const std::string noteBefore = m_note;
  try
  {
    create(gpu, t0);
  }
  catch(const std::exception& e)
  {
    // GPU + CPU: what the GPU cannot load runs on the CPU, as the ONNX nodes
    // do.
    if(config.placement != Placement::GpuAndCpu || !m_gpu)
      throw;
    const std::string why = e.what();
    m_gpu = nullptr;
    m_weights.reset();
    m_note = (noteBefore.empty() ? "" : noteBefore + "; ")
             + "on the CPU: the GPU could not load it (" + why + ")";
    create(nullptr, t0);
  }
}

void Session::create(const Device* gpu, clock::time_point t0)
{
  using namespace MemoryPlan;
  const auto& lib = Library::instance();
  const auto& api = lib.api();
  const auto& path = m_config.model;
  const bool gpuOnly = m_config.placement == Placement::GpuOnly;

  // Weights already loaded the same way by another node.
  auto keyOf = [&](const Device* d) {
    if(!d)
      return path + "\nCPU";
    return path + '\n' + d->name + '\n'
           + (gpuOnly ? std::string("all") : std::to_string(std::max(m_config.gpuLayers, -1)));
  };
  std::string key = keyOf(gpu);
  auto weights = cachedWeights(key);

  // The model's shape and the context size.
  const ModelInfo info = weights ? weights->info : probeModel(api, path);
  int nctx = m_config.contextSize > 0 ? m_config.contextSize : info.trainContext;
  if(info.trainContext > 0)
    nctx = std::min(nctx, info.trainContext);
  const Shape shape = info.shape(nctx);
  const int all = offloadable(shape);

  // Layers on the GPU.
  int layers = 0;
  DeviceMemory gpuMemory{};
  if(gpu)
  {
    gpuMemory = lib.memory(*gpu);
    const auto margin = gpuMargin(gpuMemory.total);
    if(weights)
      layers = weights->offloaded;
    else if(gpuOnly || m_config.gpuLayers > 0)
      layers = gpuOnly ? all : std::min(m_config.gpuLayers, all);
    else
    {
      layers = layersThatFit(shape, gpuMemory.free, margin, false);
      if(layers < all)
      {
        const std::string room = gpu->name + " has " + formatBytes(gpuMemory.free)
                                 + " free, the whole model needs ~"
                                 + formatBytes(gpuNeed(shape, all, false) + margin);
        if(layers == 0)
          m_note = "on the CPU: " + room;
        else
          m_note = std::to_string(layers) + " of " + std::to_string(all)
                   + " layers on the GPU, the rest on the CPU (slower): " + room;
      }
    }

    if(gpuOnly && gpuNeed(shape, all, bool(weights)) > gpuMemory.total)
      throw std::runtime_error(
          fileName(path) + " does not fit on " + gpu->name + ": it needs ~"
          + formatBytes(gpuNeed(shape, all, bool(weights))) + " with a context of "
          + std::to_string(nctx) + " tokens, the GPU has " + formatBytes(gpuMemory.total)
          + " in all. Choose GPU + CPU, lower Context size, or use a smaller model");

    if(layers == 0)
    {
      gpu = nullptr;
      key = keyOf(nullptr);
      weights = cachedWeights(key);
    }
  }

  // System memory: what this computer cannot hold is not loaded, rather than
  // swapping the whole system to a crawl.
  const auto ram = systemMemory();
  const auto ramNeeded = ramNeed(shape, layers, bool(weights));
  if(ram.known() && ramNeeded > ram.available)
    throw std::runtime_error(
        "not enough memory on this computer for " + fileName(path) + ": it needs ~"
        + formatBytes(ramNeeded) + " of RAM" + (layers > 0 ? " besides the GPU" : "") + ", "
        + formatBytes(ram.available) + " are available (of " + formatBytes(ram.total)
        + "). Close other programs, lower Context size, put more of it on the GPU, or use a "
          "smaller model");

  // What the GPU had and the model needs, for the errors.
  auto onGpu = [&](int n, bool loaded) {
    if(!gpu)
      return std::string{};
    return " (it needs ~" + formatBytes(gpuNeed(shape, n, loaded)) + " on " + gpu->name + ", "
           + formatBytes(gpuMemory.free) + " were free)";
  };

  m_gpu = gpu;
  if(!weights)
  {
    try
    {
      weights = Weights::load(path, gpu, layers);
    }
    catch(const std::exception& e)
    {
      throw std::runtime_error(e.what() + onGpu(layers, false));
    }
    weightsCache()[key] = weights;
  }
  m_weights = weights;

  auto params = api.llama_context_default_params();
  params.n_ctx = uint32_t(nctx);
  params.n_seq_max = 1;
  m_threads = defaultThreads();
  params.n_threads = m_threads;
  params.n_threads_batch = m_threads;
  params.no_perf = true;

  const auto freeBefore = gpu ? lib.memory(*gpu).free : 0;
  Library::LogCapture log;
  m_ctx = api.llama_init_from_model(m_weights->model, params);
  if(!m_ctx)
    throw std::runtime_error(
        "llama.cpp cannot create a context of " + std::to_string(nctx) + " tokens for "
        + fileName(path) + " (lower Context size or GPU layers?)" + errorLines(log)
        + onGpu(m_weights->offloaded, true));
  if(gpu)
  {
    const auto freeAfter = lib.memory(*gpu).free;
    m_contextGpu = freeBefore > freeAfter ? freeBefore - freeAfter : 0;
  }
  m_contextRam = ramNeed(shape, m_weights->offloaded, true);
  m_contextSize = int(api.llama_n_ctx(m_ctx));
  m_batchSize = int(api.llama_n_batch(m_ctx));
  m_threads = 0;
  setThreads(defaultThreads());

  // The one line logged per load: what runs where.
  const std::string where = gpu && m_weights->offloaded > 0 ? gpuName(*gpu) : "CPU";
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
               + ") | " + where + " | " + line + " | " + path;
  if(!m_note.empty())
    m_summary += " | " + m_note;
}

int Session::gpuLayers() const noexcept
{
  return m_weights->offloaded;
}

int Session::offloadableLayers() const noexcept
{
  return m_weights->offloadable;
}

MemoryReport Session::memory() const
{
  MemoryReport r = memoryReportFor(m_shownGpu);
  r.hasSession = true;
  if(m_gpu)
  {
    r.modelGpu = m_weights->gpuBytes;
    r.contextGpu = m_contextGpu;
  }
  const auto& w = *m_weights;
  const int all = std::max(w.offloadable, 1);
  r.modelRam = w.size / uint64_t(all) * uint64_t(std::max(all - w.offloaded, 0));
  r.contextRam = m_contextRam;
  // The cache only holds weak references: another owner is another node.
  r.sharedModel = m_weights.use_count() > 1;
  return r;
}

MemoryReport memoryReport(int gpu)
{
  if(!Library::loaded())
  {
    auto r = memoryReportFor(nullptr);
    r.gpuUnknown = true;
    return r;
  }
  const auto& lib = Library::instance();
  const auto& gpus = lib.gpus();
  if(!lib.available() || gpus.empty())
    return memoryReportFor(nullptr);
  return memoryReportFor(gpus[gpu >= 0 && gpu < int(gpus.size()) ? gpu : 0]);
}

float MemoryReport::gpuUsedRatio() const noexcept
{
  return gpuTotal > 0 ? float(double(gpuTotal - std::min(gpuFree, gpuTotal)) / double(gpuTotal))
                      : 0.f;
}

float MemoryReport::ramUsedRatio() const noexcept
{
  return ramTotal > 0
             ? float(double(ramTotal - std::min(ramAvailable, ramTotal)) / double(ramTotal))
             : 0.f;
}

std::string MemoryReport::text() const
{
  using MemoryPlan::formatBytes;
  std::string s;
  if(!gpu.empty())
  {
    s = gpu + ": " + formatBytes(gpuTotal - std::min(gpuFree, gpuTotal)) + " of "
        + formatBytes(gpuTotal) + " used";
    if(hasSession && modelGpu + contextGpu > 0)
      s += ", this node " + formatBytes(modelGpu + contextGpu) + " (model "
           + formatBytes(modelGpu) + (sharedModel ? " shared with other nodes" : "")
           + ", context " + formatBytes(contextGpu) + ")";
    s += " | ";
  }
  if(ramTotal > 0)
  {
    s += "RAM: " + formatBytes(ramTotal - std::min(ramAvailable, ramTotal)) + " of "
         + formatBytes(ramTotal) + " used";
    // The model's part is its file, which the system counts as cache, not as
    // used: this node's part can be more than what is used.
    if(hasSession && modelRam + contextRam > 0)
    {
      s += ", this node ~" + formatBytes(modelRam + contextRam);
      if(modelRam > 0 && contextRam > 0)
        s += " (model file " + formatBytes(modelRam) + ", context " + formatBytes(contextRam)
             + ")";
    }
  }
  else
    s += "RAM: unknown";
  if(gpuUnknown)
    s += " | GPU: checked once a model loads";
  return s;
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
