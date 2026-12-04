#pragma once
// llama.cpp, loaded once for the whole process the first time a model loads
// (on a worker thread: loading GPU backends can take a while).
//
// libllama and its libggml / libggml-base are found as SearchPaths.hpp says
// and loaded with ossia::dylib_loader, the way score loads CUDA
// (score/tools/Cuda.cpp) and onnxruntime. Then ggml loads its backends from
// one folder: SCORE_GGUF_BACKEND_PATH if set, else the folder libllama came
// from. That folder must have a CPU backend (libggml-cpu*); it may have GPU
// ones (libggml-cuda, -vulkan, -metal...), each of which ggml only keeps if
// its runtime is there. ggml's own GGML_BACKEND_PATH adds one more backend
// file.
#include <Gguf/LlamaApi.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace Gguf
{
struct Device
{
  std::string name;        // CUDA0, Vulkan0, Metal, CPU
  std::string description; // the GPU or CPU model
  // "enum": ggml also has a function of that name.
  enum ggml_backend_dev_type type{};
  std::size_t memoryTotal{};
};

class Library
{
public:
  // Loads llama.cpp on the first call. Never throws: check available().
  static const Library& instance();

  bool available() const noexcept { return m_available; }
  // Why it is not available.
  const std::string& error() const noexcept { return m_error; }

  const LlamaApi& api() const noexcept { return m_api; }

  // Where libllama and the backends were loaded from (empty when linked in).
  const std::string& libraryFolder() const noexcept { return m_libraryFolder; }
  const std::string& backendFolder() const noexcept { return m_backendFolder; }

  const std::vector<Device>& devices() const noexcept { return m_devices; }
  bool hasGpu() const noexcept;

  // The llama.cpp commit the loaded library was built from, as ggml reports
  // it, and the one this add-on was built against.
  const std::string& libraryCommit() const noexcept { return m_libraryCommit; }
  static const char* pinnedTag() noexcept;
  static const char* pinnedCommit() noexcept;

  // One line for the log: version, folders, devices.
  std::string describe() const;

  // While one exists, llama.cpp's log messages emitted on this thread are
  // also appended to `text` (model loading reports what it offloaded there),
  // and its errors to `errors`.
  struct LogCapture
  {
    LogCapture();
    ~LogCapture();
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;
    std::string text;
    std::string errors;
  };

  // SCORE_GGUF_VERBOSE: all of llama.cpp's log, not only its warnings.
  static bool verbose() noexcept;

private:
  Library();
  ~Library();
  bool loadLibraries();
  bool loadBackends();

  struct Handles;
  std::unique_ptr<Handles> m_handles;
  LlamaApi m_api{};
  bool m_available{};
  std::string m_error;
  std::string m_libraryFolder;
  std::string m_backendFolder;
  std::string m_libraryCommit;
  std::vector<Device> m_devices;
};
}
