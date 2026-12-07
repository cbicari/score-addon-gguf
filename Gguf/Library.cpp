#include "Library.hpp"

#include <Gguf/SearchPaths.hpp>

#if !defined(SCORE_GGUF_STATIC)
#include <ossia/detail/dylib_loader.hpp>

// Header-only with BOOST_DLL_USE_STD_FS (set by score_gguf_use_llama).
#include <boost/dll/runtime_symbol_info.hpp>
#endif
#include <ossia/detail/thread.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string_view>

#if !defined(SCORE_GGUF_LLAMA_TAG)
#define SCORE_GGUF_LLAMA_TAG "unknown"
#endif
#if !defined(SCORE_GGUF_LLAMA_COMMIT)
#define SCORE_GGUF_LLAMA_COMMIT "unknown"
#endif

namespace Gguf
{
namespace fs = std::filesystem;

namespace
{
std::string env(const char* name)
{
  if(const char* v = std::getenv(name); v && *v)
    return v;
  return {};
}

std::atomic_bool g_loaded{false};

thread_local Library::LogCapture* t_capture{};
thread_local ggml_log_level t_lastLevel{GGML_LOG_LEVEL_INFO};

// llama.cpp is chatty: only its warnings and errors reach score's console,
// unless SCORE_GGUF_VERBOSE is set. A thread loading a model captures it all.
void logCallback(ggml_log_level level, const char* text, void*)
{
  if(level == GGML_LOG_LEVEL_CONT)
    level = t_lastLevel;
  else
    t_lastLevel = level;

  if(t_capture)
  {
    t_capture->text += text;
    if(level == GGML_LOG_LEVEL_ERROR)
      t_capture->errors += text;
  }

  if(level >= GGML_LOG_LEVEL_WARN || Library::verbose())
    std::fputs(text, stderr);
}

std::string formatBytes(std::size_t bytes)
{
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f GiB", double(bytes) / (1024. * 1024. * 1024.));
  return buf;
}

const char* deviceTypeName(enum ggml_backend_dev_type t)
{
  switch(t)
  {
    case GGML_BACKEND_DEVICE_TYPE_CPU:
      return "CPU";
    case GGML_BACKEND_DEVICE_TYPE_GPU:
      return "GPU";
    case GGML_BACKEND_DEVICE_TYPE_IGPU:
      return "integrated GPU";
    case GGML_BACKEND_DEVICE_TYPE_ACCEL:
      return "accelerator";
    default:
      return "device";
  }
}
}

struct Library::Handles
{
#if !defined(SCORE_GGUF_STATIC)
  std::vector<ossia::dylib_loader> libs;

  template <typename T>
  T resolve(const char* name) const noexcept
  {
    for(const auto& lib : libs)
      if(auto f = lib.template symbol<T>(name))
        return f;
    return nullptr;
  }
#endif
};

Library::LogCapture::LogCapture()
{
  t_capture = this;
}

Library::LogCapture::~LogCapture()
{
  t_capture = nullptr;
}

bool Library::verbose() noexcept
{
  static const bool v = [] {
    const auto e = env("SCORE_GGUF_VERBOSE");
    return !e.empty() && e != "0";
  }();
  return v;
}

const char* Library::pinnedTag() noexcept
{
  return SCORE_GGUF_LLAMA_TAG;
}

const char* Library::pinnedCommit() noexcept
{
  return SCORE_GGUF_LLAMA_COMMIT;
}

const Library& Library::instance()
{
  // Never destroyed: llama.cpp's libraries stay loaded until the process
  // exits, whatever the order the other statics go away in.
  static const Library* lib = [] {
    auto* l = new Library;
    g_loaded = true;
    return l;
  }();
  return *lib;
}

bool Library::loaded() noexcept
{
  return g_loaded;
}

Library::Library()
    : m_handles{std::make_unique<Handles>()}
{
  try
  {
    if(!loadLibraries())
      return;

    m_api.llama_log_set(logCallback, nullptr);
    m_api.llama_backend_init();

    if(!loadBackends())
      return;

    if(const char* c = m_api.ggml_commit())
      m_libraryCommit = c;
    m_available = true;

    // A backend or a libllama from another commit may not match the
    // structures this node was compiled with.
    std::string_view pinned{pinnedCommit()};
    if(!m_libraryFolder.empty() && !m_libraryCommit.empty()
       && m_libraryCommit != "unknown"
       && std::string_view{m_libraryCommit}.substr(0, pinned.size()) != pinned)
    {
      std::fprintf(
          stderr,
          "GGUF: warning: %s was built from llama.cpp %s, but this node was "
          "built against %s (%s): they may not be compatible.\n",
          m_libraryFolder.c_str(), m_libraryCommit.c_str(), pinnedTag(),
          pinnedCommit());
    }
    std::fprintf(stderr, "GGUF: %s\n", describe().c_str());
  }
  catch(const std::exception& e)
  {
    m_available = false;
    m_error = std::string("llama.cpp failed to initialize: ") + e.what();
  }
  catch(...)
  {
    m_available = false;
    m_error = "llama.cpp failed to initialize";
  }

  if(!m_available)
    std::fprintf(stderr, "GGUF: %s\n", m_error.c_str());
}

Library::~Library() = default;

bool Library::loadLibraries()
{
#if defined(SCORE_GGUF_STATIC)
#define SCORE_GGUF_BIND(name) m_api.name = &::name;
  SCORE_GGUF_LLAMA_FUNCTIONS(SCORE_GGUF_BIND)
#undef SCORE_GGUF_BIND
  return true;
#else
#if defined(SCORE_GGUF_BUILD_LIBRARY_DIR)
  constexpr std::string_view buildFolder = SCORE_GGUF_BUILD_LIBRARY_DIR;
#else
  constexpr std::string_view buildFolder = "";
#endif

  std::string exeFolder;
  try
  {
    exeFolder = ossia::get_exe_folder();
  }
  catch(...)
  {
  }

  // The file this code is in: the add-on's plugin in score (wherever score
  // loaded it from), the executable in the tests.
  fs::path pluginFolder;
  {
    std::error_code ec;
    const auto self = boost::dll::this_line_location(ec);
    if(!ec && !self.empty())
      pluginFolder = self.parent_path();
  }

  const auto folders = SearchPaths::libraryFolders(
      env("SCORE_GGUF_LIBRARY_PATH"), pluginFolder, pathFromUtf8(exeFolder),
      buildFolder);

  std::string tried;
  std::string problems;
  for(const auto& folder : folders)
  {
    if(!tried.empty())
      tried += ", ";
    tried += utf8FromPath(folder);

    const auto llama = SearchPaths::find(folder, "llama");
    if(llama.empty())
      continue;

    // In dependency order, each from this folder: libllama's own
    // dependencies then resolve to the libraries already loaded, whatever
    // the platform's search rules for them would be.
    std::vector<ossia::dylib_loader> libs;
    std::string failed;
    for(std::string_view base : {"ggml-base", "ggml", "llama"})
    {
      const auto path = base == "llama" ? llama : SearchPaths::find(folder, base);
      if(path.empty())
        continue;
      try
      {
        libs.emplace_back(path.string().c_str());
      }
      catch(...)
      {
        failed = utf8FromPath(path);
        break;
      }
    }
    if(!failed.empty())
    {
      problems += "\n  " + failed
                  + " exists but cannot be loaded (another architecture, or a "
                    "library it needs is missing)";
      continue;
    }

    m_handles->libs = std::move(libs);
    std::string missing;
#define SCORE_GGUF_BIND(name)                                     \
  m_api.name = m_handles->resolve<decltype(&::name)>(#name);      \
  if(!m_api.name)                                                 \
    missing += missing.empty() ? #name : ", " #name;
    SCORE_GGUF_LLAMA_FUNCTIONS(SCORE_GGUF_BIND)
#undef SCORE_GGUF_BIND

    if(!missing.empty())
    {
      problems += "\n  " + utf8FromPath(llama) + " is not a compatible llama.cpp (missing "
                  + missing + "); this node needs llama.cpp " + pinnedTag();
      m_handles->libs.clear();
      m_api = {};
      continue;
    }

    m_libraryFolder = utf8FromPath(folder);
    return true;
  }

  m_error = "llama.cpp libraries not found (searched " + tried
            + "). Set SCORE_GGUF_LIBRARY_PATH to the folder holding libllama.";
  m_error += problems;
  return false;
#endif
}

bool Library::loadBackends()
{
#if !defined(SCORE_GGUF_STATIC)
  // Backends come from one folder, the library's unless overridden.
  m_backendFolder = m_libraryFolder;
  for(const auto& f : SearchPaths::splitList(env("SCORE_GGUF_BACKEND_PATH")))
  {
    std::error_code ec;
    if(fs::is_directory(pathFromUtf8(f), ec))
    {
      m_backendFolder = f;
      break;
    }
  }
  m_api.ggml_backend_load_all_from_path(m_backendFolder.c_str());
#endif

  auto* cpu = m_api.ggml_backend_reg_by_name("CPU");
  if(!cpu)
  {
    m_error = "llama.cpp has no CPU backend: no libggml-cpu library in " + m_backendFolder;
    return false;
  }
  auto proc = [&](const char* name) { return m_api.ggml_backend_reg_get_proc_address(cpu, name); };
  m_api.ggml_threadpool_new
      = reinterpret_cast<decltype(m_api.ggml_threadpool_new)>(proc("ggml_threadpool_new"));
  m_api.ggml_threadpool_free
      = reinterpret_cast<decltype(m_api.ggml_threadpool_free)>(proc("ggml_threadpool_free"));
  if(!m_api.ggml_threadpool_free)
    m_api.ggml_threadpool_new = nullptr;

  const auto n = m_api.ggml_backend_dev_count();
  for(std::size_t i = 0; i < n; i++)
  {
    auto* dev = m_api.ggml_backend_dev_get(i);
    Device d;
    d.dev = dev;
    if(const char* s = m_api.ggml_backend_dev_name(dev))
      d.name = s;
    if(const char* s = m_api.ggml_backend_dev_description(dev))
      d.description = s;
    d.type = m_api.ggml_backend_dev_type(dev);
    ggml_backend_dev_props props{};
    m_api.ggml_backend_dev_get_props(dev, &props);
    if(props.device_id)
      d.id = props.device_id;
    std::size_t free{}, total{};
    m_api.ggml_backend_dev_memory(dev, &free, &total);
    d.memoryTotal = total;
    m_devices.push_back(std::move(d));
  }

  // The GPUs, each once, as llama.cpp picks them (llama_prepare_model_devices):
  // a device with the id of one already listed is the same GPU.
  for(auto type : {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU})
  {
    for(const auto& d : m_devices)
    {
      if(d.type != type)
        continue;
      const bool known = !d.id.empty()
                         && std::any_of(m_gpus.begin(), m_gpus.end(), [&](const Device* g) {
                              return g->id == d.id;
                            });
      if(!known)
        m_gpus.push_back(&d);
    }
  }

  findUnavailableBackends();
  return true;
}

void Library::findUnavailableBackends()
{
#if !defined(SCORE_GGUF_STATIC)
  // The GPU backends ggml can load, by the name in their file
  // (libggml-<name>.so, ggml-<name>.dll), with their registry names and what
  // they need from the system.
  struct Known
  {
    std::string_view file;
    std::string_view display;
    const char* registries[2];
    std::string_view needs;
  };
  static const Known known[] = {
      {"cuda", "CUDA", {"CUDA", nullptr},
       "NVIDIA's CUDA libraries (libcudart, libcublas) missing, or the NVIDIA driver "
       "too old"},
      {"vulkan", "Vulkan", {"Vulkan", nullptr}, "no Vulkan driver for the GPU"},
      {"hip", "ROCm", {"ROCm", "HIP"}, "AMD's ROCm libraries missing"},
      {"metal", "Metal", {"Metal", "MTL"}, "Metal not available"},
      {"sycl", "SYCL", {"SYCL", nullptr}, "Intel's oneAPI runtime missing"},
      {"opencl", "OpenCL", {"OpenCL", nullptr}, "no OpenCL driver"},
      {"musa", "MUSA", {"MUSA", nullptr}, "Moore Threads' MUSA runtime missing"},
  };

  std::error_code ec;
  fs::directory_iterator it{pathFromUtf8(m_backendFolder), ec};
  if(ec)
    return;
  std::vector<std::string_view> seen;
  for(const auto& entry : it)
  {
    // "libggml-cuda.so" -> "cuda", "ggml-vulkan.dll" -> "vulkan"
    std::string name = utf8FromPath(entry.path().filename());
    for(auto& c : name)
      c = char(std::tolower(static_cast<unsigned char>(c)));
    std::string_view s{name};
    if(s.starts_with("lib"))
      s.remove_prefix(3);
    if(!s.starts_with("ggml-"))
      continue;
    s.remove_prefix(5);
    s = s.substr(0, s.find_first_of("-."));

    for(const auto& k : known)
    {
      if(s != k.file
         || std::find(seen.begin(), seen.end(), k.file) != seen.end())
        continue;
      seen.push_back(k.file);

      ggml_backend_reg_t reg{};
      for(const char* r : k.registries)
        if(r && (reg = m_api.ggml_backend_reg_by_name(r)))
          break;
      if(!reg)
        m_unavailable.push_back(
            std::string(k.display) + " (" + utf8FromPath(entry.path().filename())
            + " did not load: " + std::string(k.needs) + ")");
      else if(m_api.ggml_backend_reg_dev_count(reg) == 0)
        m_unavailable.push_back(std::string(k.display) + " (no GPU it can use)");
    }
  }
#endif
}

DeviceMemory Library::memory(const Device& d) const noexcept
{
  DeviceMemory m;
  if(d.dev && m_api.ggml_backend_dev_memory)
    m_api.ggml_backend_dev_memory(d.dev, &m.free, &m.total);
  return m;
}

std::string Library::gpuList() const
{
  std::string s;
  for(std::size_t i = 0; i < m_gpus.size(); i++)
  {
    const auto& d = *m_gpus[i];
    if(!s.empty())
      s += ", ";
    s += "GPU " + std::to_string(i) + ": " + d.name;
    if(!d.description.empty() && d.description != d.name)
      s += " (" + d.description + ", " + formatBytes(d.memoryTotal) + ")";
  }
  return s;
}

bool Library::hasGpu() const noexcept
{
  for(const auto& d : m_devices)
    if(d.type == GGML_BACKEND_DEVICE_TYPE_GPU || d.type == GGML_BACKEND_DEVICE_TYPE_IGPU)
      return true;
  return false;
}

std::string Library::describe() const
{
  std::string s = "llama.cpp ";
  s += pinnedTag();
  s += " (";
  s += m_libraryCommit.empty() ? pinnedCommit() : m_libraryCommit.c_str();
  s += ")";
  if(!m_libraryFolder.empty())
  {
    s += " from " + m_libraryFolder;
    if(m_backendFolder != m_libraryFolder)
      s += ", backends from " + m_backendFolder;
  }
  s += "; devices:";
  bool first = true;
  for(const auto& d : m_devices)
  {
    s += first ? " " : ", ";
    first = false;
    s += d.name + " (" + deviceTypeName(d.type);
    if(!d.description.empty() && d.description != d.name)
      s += ", " + d.description;
    if(d.type != GGML_BACKEND_DEVICE_TYPE_CPU && d.memoryTotal > 0)
      s += ", " + formatBytes(d.memoryTotal);
    const auto gpu = std::find(m_gpus.begin(), m_gpus.end(), &d);
    if(gpu != m_gpus.end())
      s += ", GPU " + std::to_string(gpu - m_gpus.begin());
    else if(d.type == GGML_BACKEND_DEVICE_TYPE_GPU || d.type == GGML_BACKEND_DEVICE_TYPE_IGPU)
      s += ", a GPU listed already";
    s += ")";
  }
  for(std::size_t i = 0; i < m_unavailable.size(); i++)
    s += (i == 0 ? "; not available: " : ", ") + m_unavailable[i];
  return s;
}
}
