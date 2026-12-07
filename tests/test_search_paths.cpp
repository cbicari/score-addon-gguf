// Gguf::SearchPaths: where the node looks for the llama.cpp libraries. Never
// the current folder; the override first, then the add-on's own folder; each
// folder once.
#include <Gguf/SearchPaths.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace SP = Gguf::SearchPaths;

TEST_CASE("SearchPaths: lists of folders", "[gguf][paths]")
{
  CHECK(SP::splitList("").empty());
  CHECK(SP::splitList("a;b;;c") == std::vector<std::string>{"a", "b", "c"});
#if defined(_WIN32)
  CHECK(SP::splitList("C:\\llama;D:\\cuda") == std::vector<std::string>{"C:\\llama", "D:\\cuda"});
#else
  CHECK(SP::splitList("/opt/llama:/usr/lib/gguf") == std::vector<std::string>{"/opt/llama", "/usr/lib/gguf"});
#endif
}

TEST_CASE(
    "SearchPaths: override, the add-on's folder, around the executable, the build",
    "[gguf][paths]")
{
  const fs::path exe = fs::path("score") / "bin";
  const fs::path plugin = fs::path("packages") / "score-addon-gguf";
  const auto folders
      = SP::libraryFolders("override1;override2", plugin, exe, "build/lib");

  REQUIRE(folders.size() >= 8);
  CHECK(folders[0] == fs::path("override1"));
  CHECK(folders[1] == fs::path("override2"));
  CHECK(folders[2] == plugin.lexically_normal());
  CHECK(folders[3] == exe.lexically_normal());
  CHECK(folders[4] == (exe / "lib").lexically_normal());
  CHECK(folders[5] == fs::path("score/lib").lexically_normal());
  CHECK(folders[6] == fs::path("score/lib64").lexically_normal());
  CHECK(folders.back() == fs::path("build/lib").lexically_normal());
#if defined(__APPLE__)
  CHECK(std::find(folders.begin(), folders.end(), fs::path("score/Frameworks").lexically_normal())
        != folders.end());
#endif

  for(const auto& f : folders)
  {
    CHECK(f != fs::path("."));
    CHECK(!f.empty());
  }
}

TEST_CASE("SearchPaths: each folder once", "[gguf][paths]")
{
  const fs::path exe = fs::path("score") / "bin";
  // The build folder is the executable's lib/, as in a development build.
  const auto folders
      = SP::libraryFolders("score/bin/lib", {}, exe, "score/bin/lib");
  CHECK(std::count(folders.begin(), folders.end(), fs::path("score/bin/lib").lexically_normal()) == 1);
  CHECK(folders.front() == fs::path("score/bin/lib").lexically_normal());

  // The add-on built into score: its folder is the executable's.
  const auto builtIn = SP::libraryFolders("", exe, exe, "");
  CHECK(std::count(builtIn.begin(), builtIn.end(), exe.lexically_normal()) == 1);
  CHECK(builtIn.front() == exe.lexically_normal());

  // Nothing known: nothing to search, not even the current folder.
  CHECK(SP::libraryFolders("", {}, {}, "").empty());
}

TEST_CASE("SearchPaths: library file names", "[gguf][paths]")
{
  const auto names = SP::fileNames("llama");
  REQUIRE(names.size() == 2);
#if defined(_WIN32)
  CHECK(names[0] == "llama.dll");
#elif defined(__APPLE__)
  CHECK(names[0] == "libllama.0.dylib");
#else
  CHECK(names[0] == "libllama.so.0");
  CHECK(names[1] == "libllama.so");
#endif

  const auto dir = fs::temp_directory_path() / "score-addon-gguf-search-paths";
  fs::remove_all(dir);
  fs::create_directories(dir);
  CHECK(SP::find(dir, "llama").empty());

  std::ofstream{dir / names[1]} << "x";
  CHECK(SP::find(dir, "llama") == dir / names[1]);
  std::ofstream{dir / names[0]} << "x";
  CHECK(SP::find(dir, "llama") == dir / names[0]);

  // A folder of that name is not a library.
  fs::create_directories(dir / "sub" / SP::fileNames("ggml")[0]);
  CHECK(SP::find(dir / "sub", "ggml").empty());
  fs::remove_all(dir);
}
