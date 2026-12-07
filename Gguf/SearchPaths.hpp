#pragma once
// Where the node looks for the llama.cpp libraries, kept free of any
// dependency so the unit tests can check it.
//
// In order:
//  1. SCORE_GGUF_LIBRARY_PATH: one or more folders, set by whoever installs
//     the libraries elsewhere (e.g. an embedded image).
//  2. The folder of the add-on's own library: an add-on package, installed in
//     score's user library (packages/<add-on>/), has the libraries next to it.
//  3. Around the score executable: its folder (Windows), lib/ (development
//     builds), ../lib and ../lib64 (Linux packages, Flatpak),
//     ../Frameworks (the macOS bundle).
//  4. A development build's own output folder.
// Never the current working folder: what loads must not depend on where
// score was started from.
#include <Gguf/Utf8.hpp>

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace Gguf::SearchPaths
{
// A list of folders as an environment variable holds it: separated by ';',
// and also by ':' outside Windows (where ':' is part of a drive letter).
inline std::vector<std::string> splitList(std::string_view list)
{
  std::vector<std::string> res;
  std::string cur;
  for(char c : list)
  {
#if defined(_WIN32)
    const bool sep = c == ';';
#else
    const bool sep = c == ';' || c == ':';
#endif
    if(sep)
    {
      if(!cur.empty())
        res.push_back(std::move(cur));
      cur.clear();
    }
    else
    {
      cur += c;
    }
  }
  if(!cur.empty())
    res.push_back(std::move(cur));
  return res;
}

inline std::vector<std::filesystem::path> libraryFolders(
    std::string_view overrideList, const std::filesystem::path& pluginFolder,
    const std::filesystem::path& exeFolder, std::string_view buildFolder)
{
  namespace fs = std::filesystem;
  std::vector<fs::path> res;
  auto add = [&res](fs::path p) {
    if(p.empty())
      return;
    p = p.lexically_normal();
    for(const auto& q : res)
      if(q == p)
        return;
    res.push_back(std::move(p));
  };

  for(const auto& f : splitList(overrideList))
    add(pathFromUtf8(f));

  add(pluginFolder);

  if(!exeFolder.empty())
  {
    add(exeFolder);
    add(exeFolder / "lib");
    add(exeFolder / ".." / "lib");
    add(exeFolder / ".." / "lib64");
#if defined(__APPLE__)
    add(exeFolder / ".." / "Frameworks");
#endif
  }

  if(!buildFolder.empty())
    add(pathFromUtf8(buildFolder));
  return res;
}

// The names a llama.cpp library can have on disk, most specific first:
// llama.cpp's CMake gives the shared libraries a SOVERSION (0).
//   "llama" -> libllama.so.0, libllama.so | libllama.0.dylib, libllama.dylib
//              | llama.dll, libllama.dll (MinGW)
inline std::vector<std::string> fileNames(std::string_view base)
{
  const std::string b{base};
#if defined(_WIN32)
  return {b + ".dll", "lib" + b + ".dll"};
#elif defined(__APPLE__)
  return {"lib" + b + ".0.dylib", "lib" + b + ".dylib"};
#else
  return {"lib" + b + ".so.0", "lib" + b + ".so"};
#endif
}

// The first of fileNames(base) that exists in folder, or an empty path.
inline std::filesystem::path find(const std::filesystem::path& folder, std::string_view base)
{
  std::error_code ec;
  for(const auto& name : fileNames(base))
  {
    auto p = folder / name;
    if(std::filesystem::is_regular_file(p, ec))
      return p;
  }
  return {};
}
}
