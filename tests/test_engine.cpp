// Gguf::Session on the tiny model bundled in tests/data, on the CPU: llama.cpp
// loads at run time, generation is deterministic when asked to be, the
// prompt cache changes nothing to what is generated, and every way a
// generation stops is reported.
#include <tests/TestPaths.hpp>

#include <Gguf/Engine.hpp>
#include <Gguf/Library.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>

using namespace Gguf;
using Catch::Matchers::ContainsSubstring;
using Stop = GenerationStats::Stop;

namespace
{
SessionConfig tinyConfig(int contextSize = 512)
{
  return SessionConfig{TestPaths::tinyModel(), contextSize, 0};
}

Request greedy(std::string prompt, int maxTokens = 48)
{
  Request r;
  r.prompt = std::move(prompt);
  r.temperature = 0.f;
  r.maxTokens = maxTokens;
  r.threads = 2;
  return r;
}

struct Reply
{
  std::string text;
  int calls{};
  GenerationStats stats;
};

Reply run(Session& s, const Request& r)
{
  Reply res;
  res.stats = s.generate(r, [&res](std::string_view t) {
    res.text += t;
    res.calls++;
    return true;
  });
  return res;
}

bool validUtf8(std::string_view s)
{
  std::size_t i = 0;
  while(i < s.size())
  {
    const auto c = static_cast<unsigned char>(s[i]);
    const std::size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
    if(n == 0 || i + n > s.size())
      return false;
    for(std::size_t k = 1; k < n; k++)
      if((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80)
        return false;
    i += n;
  }
  return true;
}
}

TEST_CASE("Library: llama.cpp loads, with a CPU backend", "[gguf][engine]")
{
  const auto& lib = Library::instance();
  INFO(lib.error());
  REQUIRE(lib.available());
  CHECK_THAT(lib.describe(), ContainsSubstring(Library::pinnedTag()));

  bool cpu = false;
  for(const auto& d : lib.devices())
    cpu = cpu || d.type == GGML_BACKEND_DEVICE_TYPE_CPU;
  CHECK(cpu);

#if !defined(SCORE_GGUF_STATIC)
  // Loaded from a folder, its backends from the same one by default.
  CHECK(!lib.libraryFolder().empty());
  CHECK(!lib.backendFolder().empty());
#endif
}

TEST_CASE("Session: the tiny model loads on the CPU", "[gguf][engine]")
{
  Session s{tinyConfig()};
  CHECK(s.contextSize() > 0);
  CHECK(s.contextSize() <= 512);
  CHECK_FALSE(s.thinkingModel());
  CHECK_THAT(s.summary(), ContainsSubstring("CPU"));
  CHECK_THAT(s.summary(), ContainsSubstring("stories260K.gguf"));
  CHECK_THAT(s.summary(), ContainsSubstring(Library::pinnedTag()));

  // Without a chat template, the prompt is the text itself.
  Request r;
  r.prompt = "Once upon a time";
  CHECK(s.formatPrompt(r) == "Once upon a time");
  r.system = "A story.";
  CHECK(s.formatPrompt(r) == "A story.\n\nOnce upon a time");
  r.raw = true;
  CHECK(s.formatPrompt(r) == "Once upon a time");
}

TEST_CASE("Session: greedy generation is deterministic", "[gguf][engine]")
{
  Session s{tinyConfig()};
  const auto r = greedy("Once upon a time, there was a little dog");
  const auto a = run(s, r);
  REQUIRE(!a.text.empty());
  CHECK(a.calls >= 1);
  CHECK(a.stats.promptTokens > 1);
  CHECK(a.stats.reusedTokens == 0);
  CHECK(a.stats.generatedTokens >= 1);
  CHECK(a.stats.generatedTokens <= r.maxTokens);
  CHECK(a.stats.tokensPerSecond() > 0.f);

  // The same prompt again: all of it but its last token comes from the cache.
  const auto b = run(s, r);
  CHECK(b.text == a.text);
  CHECK(b.stats.reusedTokens == b.stats.promptTokens - 1);

  // And on a fresh session.
  Session s2{tinyConfig()};
  CHECK(run(s2, r).text == a.text);
}

TEST_CASE("Session: the prompt cache does not change the reply", "[gguf][engine]")
{
  // Each prompt after the first shares a beginning with the one before,
  // shorter or longer than what the cache then holds (prompt + reply).
  const char* prompts[] = {
      "Once upon a time, there was a little girl named Lily",
      "Once upon a time, there was a little girl named Lily. She liked to play",
      "Once upon a time, there was a big cat",
      "Once upon a time, there was a big cat",
      "One day, a bird flew over the house",
  };

  Session cached{tinyConfig()};
  int reused = 0;
  for(const char* p : prompts)
  {
    const auto r = greedy(p, 32);
    const auto a = run(cached, r);
    Session fresh{tinyConfig()};
    const auto b = run(fresh, r);
    INFO(p);
    CHECK(a.text == b.text);
    CHECK(a.stats.generatedTokens == b.stats.generatedTokens);
    reused += a.stats.reusedTokens;
  }
  CHECK(reused > 0);
}

TEST_CASE("Session: sampling follows the seed", "[gguf][engine]")
{
  Session s{tinyConfig()};
  Request r = greedy("Once upon a time", 40);
  r.temperature = 1.0f;
  r.topK = 40;
  r.topP = 0.95f;

  r.seed = 42;
  const auto a = run(s, r).text;
  const auto b = run(s, r).text;
  CHECK(a == b);

  // Other seeds give other stories (at least one of these).
  bool differs = false;
  for(int seed : {43, 44, 45})
  {
    r.seed = seed;
    differs = differs || run(s, r).text != a;
  }
  CHECK(differs);
}

TEST_CASE("Session: Max tokens", "[gguf][engine]")
{
  Session s{tinyConfig()};
  const auto a = run(s, greedy("Once upon a time", 5));
  CHECK(a.stats.generatedTokens <= 5);
  if(a.stats.stop != Stop::EndOfText)
  {
    CHECK(a.stats.stop == Stop::MaxTokens);
    CHECK(a.stats.generatedTokens == 5);
    CHECK(a.calls == 5);
  }
}

TEST_CASE("Session: stopping a generation", "[gguf][engine]")
{
  Session s{tinyConfig()};
  const auto r = greedy("Once upon a time", 200);

  SECTION("by the token callback")
  {
    int calls = 0;
    const auto stats = s.generate(r, [&calls](std::string_view) { return ++calls < 3; });
    CHECK(stats.stop == Stop::Cancelled);
    CHECK(calls == 3);
  }

  SECTION("by the cancel flag, set during generation")
  {
    std::atomic_bool cancel{false};
    int calls = 0;
    const auto stats = s.generate(
        r,
        [&](std::string_view) {
      if(++calls == 4)
        cancel = true;
      return true;
    },
        &cancel);
    CHECK(stats.stop == Stop::Cancelled);
    CHECK(calls == 4);
  }

  SECTION("by the cancel flag, set before")
  {
    std::atomic_bool cancel{true};
    int calls = 0;
    const auto stats = s.generate(r, [&](std::string_view) { return ++calls, true; }, &cancel);
    CHECK(stats.stop == Stop::Cancelled);
    CHECK(calls == 0);
  }

  // A stopped generation leaves the session usable, and its cache right.
  const auto after = run(s, greedy("Once upon a time, a frog", 24));
  Session fresh{tinyConfig()};
  CHECK(after.text == run(fresh, greedy("Once upon a time, a frog", 24)).text);
}

TEST_CASE("Session: a small context", "[gguf][engine]")
{
  Session s{tinyConfig(64)};
  REQUIRE(s.contextSize() >= 16);

  SECTION("fills up")
  {
    const auto a = run(s, greedy("Once upon a time", 100000));
    CHECK(a.stats.generatedTokens <= s.contextSize());
    if(a.stats.stop != Stop::EndOfText)
      CHECK(a.stats.stop == Stop::ContextFull);
  }

  SECTION("cannot hold a long prompt")
  {
    std::string longPrompt;
    for(int i = 0; i < 100; i++)
      longPrompt += "The cat sat on the mat. ";
    CHECK_THROWS_WITH(
        run(s, greedy(longPrompt)), ContainsSubstring("raise Context size"));
  }

  // Still usable.
  CHECK(!run(s, greedy("Once upon a time", 8)).text.empty());
}

TEST_CASE("Session: the text sent is valid UTF-8", "[gguf][engine]")
{
  Session s{tinyConfig()};
  // Characters the tiny vocabulary only has as bytes.
  for(const char* p : {"Caf\xC3\xA9 \xE6\x9D\xB1\xE4\xBA\xAC \xF0\x9F\x8E\xB5", "Once upon a time"})
  {
    Request r = greedy(p, 64);
    r.temperature = 1.5f;
    r.topK = 0;
    r.topP = 1.f;
    r.seed = 7;
    std::string all;
    s.generate(r, [&](std::string_view t) {
      CHECK(validUtf8(t));
      all += t;
      return true;
    });
    CHECK(validUtf8(all));
  }
}

TEST_CASE("Session: files that are not models", "[gguf][engine]")
{
  CHECK_THROWS_WITH(
      Session(SessionConfig{"/no/such/folder/model.gguf", 512, 0}),
      ContainsSubstring("no such file"));

  const auto bad = std::filesystem::temp_directory_path() / "score-addon-gguf-not-a-model.gguf";
  std::ofstream{bad} << "This is not a GGUF file.";
  CHECK_THROWS_WITH(
      Session(SessionConfig{bad.string(), 512, 0}), ContainsSubstring("cannot load"));
  std::filesystem::remove(bad);
}

TEST_CASE("Session: sessions of one model run at once", "[gguf][engine]")
{
  const auto r1 = greedy("Once upon a time, there was a boy", 40);
  const auto r2 = greedy("The sun was shining and the birds", 40);

  std::string expected1, expected2;
  {
    Session s{tinyConfig()};
    expected1 = run(s, r1).text;
    expected2 = run(s, r2).text;
  }

  Session a{tinyConfig()};
  Session b{tinyConfig()};
  std::string got1, got2;
  std::thread t1{[&] { got1 = run(a, r1).text; }};
  std::thread t2{[&] { got2 = run(b, r2).text; }};
  t1.join();
  t2.join();
  CHECK(got1 == expected1);
  CHECK(got2 == expected2);
}

TEST_CASE("Session: Run on", "[gguf][engine]")
{
  const auto& lib = Library::instance();
  const auto& gpus = lib.gpus();
  INFO(lib.describe());
  const auto tiny = TestPaths::tinyModel();

  SECTION("CPU only: nothing on the GPU")
  {
    Session s{SessionConfig{tiny, 512, -1, Placement::CpuOnly}};
    CHECK(s.gpuLayers() == 0);
    CHECK(s.note().empty());
    CHECK_THAT(s.summary(), ContainsSubstring("| CPU |"));
  }

  SECTION("GPU + CPU: as many layers as the GPU has room for")
  {
    Session s{SessionConfig{tiny, 512, -1, Placement::GpuAndCpu}};
    INFO(s.summary());
    if(gpus.empty())
    {
      CHECK(s.gpuLayers() == 0);
      CHECK_THAT(s.note(), ContainsSubstring("on the CPU: llama.cpp found no GPU"));
    }
    else
    {
      // The tiny model fits on any GPU.
      CHECK(s.gpuLayers() == s.offloadableLayers());
      CHECK(s.note().empty());
      CHECK_THAT(s.summary(), ContainsSubstring(gpus[0]->name));
    }
  }

  SECTION("GPU + CPU with GPU layers 0: on the CPU")
  {
    Session s{SessionConfig{tiny, 512, 0, Placement::GpuAndCpu}};
    CHECK(s.gpuLayers() == 0);
    CHECK(s.note().empty());
  }

  SECTION("GPU only")
  {
    const SessionConfig c{tiny, 512, -1, Placement::GpuOnly};
    if(gpus.empty())
      CHECK_THROWS_WITH(Session{c}, ContainsSubstring("GPU only, but llama.cpp found no GPU"));
    else
    {
      Session s{c};
      CHECK(s.gpuLayers() == s.offloadableLayers());
    }
  }

  SECTION("a GPU that does not exist: the first one")
  {
    Session s{SessionConfig{tiny, 512, -1, Placement::GpuAndCpu, 99}};
    if(!gpus.empty())
    {
      CHECK_THAT(s.note(), ContainsSubstring("there is no GPU 99"));
      CHECK(s.gpuLayers() == s.offloadableLayers());
    }
  }
}

TEST_CASE("Session: memory", "[gguf][engine]")
{
  Session a{tinyConfig()};
  const auto m = a.memory();
  INFO(m.text());
  CHECK(m.hasSession);
  REQUIRE(m.ramTotal > 0);
  CHECK(m.ramAvailable <= m.ramTotal);
  // On the CPU: the whole model, and its context, in RAM.
  CHECK(m.modelRam > 0);
  CHECK(m.contextRam > 0);
  CHECK(m.modelGpu + m.contextGpu == 0);
  CHECK_FALSE(m.sharedModel);
  CHECK_THAT(m.text(), ContainsSubstring("this node ~"));
  CHECK(m.ramUsedRatio() > 0.f);
  CHECK(m.ramUsedRatio() <= 1.f);

  // Another node on the same model shares its weights.
  {
    Session b{tinyConfig()};
    CHECK(a.memory().sharedModel);
    CHECK(b.memory().sharedModel);
  }
  CHECK_FALSE(a.memory().sharedModel);

  // Without a session: the computer's memory.
  const auto none = memoryReport(0);
  CHECK_FALSE(none.hasSession);
  CHECK_THAT(none.text(), ContainsSubstring("RAM: "));
  CHECK_THAT(none.text(), !ContainsSubstring("this node"));
}

TEST_CASE("MemoryReport: as text", "[gguf][engine]")
{
  constexpr uint64_t MiB = uint64_t(1) << 20;
  constexpr uint64_t GiB = uint64_t(1) << 30;
  MemoryReport r;
  r.gpu = "CUDA0 (NVIDIA GeForce RTX 5070 Ti)";
  r.gpuTotal = 16 * GiB;
  r.gpuFree = 12 * GiB;
  r.ramTotal = 64 * GiB;
  r.ramAvailable = 48 * GiB;
  CHECK(
      r.text()
      == "CUDA0 (NVIDIA GeForce RTX 5070 Ti): 4.0 GiB of 16.0 GiB used | RAM: 16.0 GiB of 64.0 GiB "
         "used");
  CHECK(r.gpuUsedRatio() == 0.25f);
  CHECK(r.ramUsedRatio() == 0.25f);

  r.hasSession = true;
  r.modelGpu = 604 * MiB;
  r.contextGpu = 757 * MiB;
  r.modelRam = 0;
  r.contextRam = 0;
  r.sharedModel = true;
  CHECK(
      r.text()
      == "CUDA0 (NVIDIA GeForce RTX 5070 Ti): 4.0 GiB of 16.0 GiB used, this node 1.3 GiB (model "
         "604 MiB shared with other nodes, context 757 MiB) | RAM: 16.0 GiB of 64.0 GiB used");

  // On the CPU.
  r.gpuFree = 15 * GiB;
  r.modelGpu = r.contextGpu = 0;
  r.modelRam = 604 * MiB;
  r.contextRam = 841 * MiB;
  r.sharedModel = false;
  CHECK(
      r.text()
      == "CUDA0 (NVIDIA GeForce RTX 5070 Ti): 1.0 GiB of 16.0 GiB used | RAM: 16.0 GiB of 64.0 "
         "GiB used, this node ~1.4 GiB (model file 604 MiB, context 841 MiB)");

  MemoryReport ramOnly;
  ramOnly.ramTotal = 64 * GiB;
  ramOnly.ramAvailable = 48 * GiB;
  ramOnly.gpuUnknown = true;
  CHECK(ramOnly.text() == "RAM: 16.0 GiB of 64.0 GiB used | GPU: checked once a model loads");
  CHECK(ramOnly.gpuUsedRatio() == 0.f);
}
