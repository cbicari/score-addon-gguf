// The Language Model (GGUF) node, ticked as score ticks it, on the tiny model
// of tests/data: its model loads on the worker, its reply streams to Partial
// and arrives in Response, and Status says what it does or why it cannot.
#include <tests/TestPaths.hpp>
#include <tests/TestWorker.hpp>

#include <GgufModels/LanguageModel.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using Gguf::LanguageModel;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;

namespace
{
void setup(LanguageModel& node, const std::string& model = TestPaths::tinyModel())
{
  node.inputs.model.value = model;
  node.inputs.model.update(node);
  node.inputs.temperature.value = 0.f; // greedy
  node.inputs.threads.value = 2;
  node.inputs.contextSize.value = 512;
  node.inputs.gpuLayers.value = 0;
  node.inputs.partialMode.value = LanguageModel::Token;
  // No memory outputs: the tests count the jobs.
  node.memory_refresh = {};
}

void setPrompt(LanguageModel& node, const std::string& prompt)
{
  node.inputs.prompt.value = prompt;
  node.inputs.prompt.update(node);
}

// The node on an inline worker: one tick loads the model, the next runs a
// whole generation. Ticks until the partials are all out.
struct Inline
{
  LanguageModel node;
  std::vector<std::string> partials;

  Inline()
  {
    inlineWorker(node);
    setup(node);
  }

  std::string ask(const std::string& prompt, int maxTokens = 32)
  {
    node.inputs.maxTokens.value = maxTokens;
    setPrompt(node, prompt);
    partials.clear();
    for(int i = 0; i < 10000; i++)
    {
      node();
      if(node.outputs.partial.value)
        partials.push_back(*node.outputs.partial.value);
      else if(i > 0 && !node.outputs.isGenerating.value)
        break;
    }
    return node.outputs.response.value;
  }

  std::string joined() const
  {
    std::string s;
    for(auto& p : partials)
      s += p;
    return s;
  }
};

template <typename F>
bool tickUntil(ThreadWorker<LanguageModel, Gguf::LlmJob>& w, LanguageModel& node, F done)
{
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + seconds(60);
  while(steady_clock::now() < deadline)
  {
    w.tick(node);
    if(done())
      return true;
    std::this_thread::sleep_for(milliseconds(1));
  }
  return false;
}
}

TEST_CASE("Node: no model", "[gguf][node]")
{
  LanguageModel node;
  int requests = 0, probes = 0;
  node.worker.request = [&](std::unique_ptr<Gguf::LlmJob> job) {
    (job->probe ? probes : requests)++;
  };
  setPrompt(node, "Once upon a time");
  node();
  CHECK(node.outputs.status.value == "No model: choose a .gguf file");
  CHECK(node.outputs.response.value.empty());
  CHECK_FALSE(node.outputs.isGenerating.value);
  CHECK(requests == 0);
  // The memory outputs show the computer's memory, to choose a model.
  CHECK(probes == 1);
}

TEST_CASE("Node: a reply streams to Partial, then to Response", "[gguf][node]")
{
  Inline h;
  const auto reply = h.ask("Once upon a time, there was a little dog");
  REQUIRE(!reply.empty());
  CHECK(h.joined() == reply);
  CHECK(h.partials.size() > 1);
  CHECK(h.node.outputs.tokensPerSecond.value > 0.f);
  CHECK_FALSE(h.node.outputs.isGenerating.value);
  CHECK_THAT(h.node.outputs.status.value, ContainsSubstring("stories260K.gguf"));
  CHECK_THAT(h.node.outputs.status.value, ContainsSubstring("CPU"));

  // The same as the engine generates.
  Gguf::Session s{Gguf::SessionConfig{TestPaths::tinyModel(), 512, 0}};
  Gguf::Request r;
  r.prompt = "Once upon a time, there was a little dog";
  r.temperature = 0.f;
  r.maxTokens = 32;
  std::string direct;
  s.generate(r, [&](std::string_view t) { return direct += t, true; });
  CHECK(direct == reply);

  // A new prompt, a new reply.
  const auto other = h.ask("The big red ball rolled");
  CHECK(other != reply);
  CHECK(h.joined() == other);
}

TEST_CASE("Node: Partial mode", "[gguf][node]")
{
  Inline h;
  h.node.inputs.partialMode.value = LanguageModel::Word;
  const auto reply = h.ask("Once upon a time, there was a little dog", 40);
  REQUIRE(h.partials.size() > 1);
  for(const auto& w : h.partials)
  {
    CHECK(!w.empty());
    CHECK(w.find(' ') == std::string::npos);
    CHECK(reply.find(w) != std::string::npos);
  }

  h.node.inputs.partialMode.value = LanguageModel::Sentence;
  const auto again = h.ask("Once upon a time, there was a little cat", 64);
  REQUIRE(!h.partials.empty());
  std::string joined = h.joined();
  CHECK(joined.size() <= again.size());
  for(const auto& s : h.partials)
    CHECK(again.find(s) != std::string::npos);
}

TEST_CASE("Node: a file that is not a model", "[gguf][node]")
{
  const auto bad = std::filesystem::temp_directory_path() / "score-addon-gguf-node-bad.gguf";
  std::ofstream{bad} << "not a model";

  LanguageModel node;
  inlineWorker(node);
  setup(node, bad.string());
  setPrompt(node, "Once upon a time");
  for(int i = 0; i < 5; i++)
    node();
  CHECK_THAT(node.outputs.status.value, StartsWith("Cannot load the model"));
  CHECK_THAT(node.outputs.response.value, StartsWith("Cannot load the model"));
  CHECK_FALSE(node.outputs.isGenerating.value);

  // A good file next: it loads and replies.
  node.inputs.maxTokens.value = 16;
  node.inputs.model.value = TestPaths::tinyModel();
  node.inputs.model.update(node);
  for(int i = 0; i < 100 && !node.outputs.status.value.contains("stories260K"); i++)
    node();
  CHECK_THAT(node.outputs.status.value, ContainsSubstring("stories260K.gguf"));
  std::filesystem::remove(bad);
}

TEST_CASE("Node: manual mode waits for Trigger", "[gguf][node]")
{
  Inline h;
  h.node.inputs.manual.value = true;
  h.node.inputs.maxTokens.value = 16;
  setPrompt(h.node, "Once upon a time");
  for(int i = 0; i < 20; i++)
    h.node();
  CHECK(h.node.outputs.response.value.empty());
  CHECK_THAT(h.node.outputs.status.value, ContainsSubstring("stories260K"));

  h.node.inputs.trigger.value = halp::impulse{};
  h.node();
  h.node.inputs.trigger.value.reset();
  CHECK(!h.node.outputs.response.value.empty());
}

TEST_CASE("Node: a change of model or context size reloads", "[gguf][node]")
{
  QueuedWorker<LanguageModel, Gguf::LlmJob> w;
  LanguageModel node;
  w.attach(node);
  setup(node);
  node.inputs.maxTokens.value = 8;
  setPrompt(node, "Once upon a time");

  node();
  CHECK_THAT(node.outputs.status.value, StartsWith("Loading stories260K.gguf"));
  REQUIRE(w.jobs.size() == 1);
  w.run(node); // the load
  CHECK_THAT(node.outputs.status.value, ContainsSubstring("context 512"));
  node(); // starts the generation
  REQUIRE(w.jobs.size() == 1);
  w.run(node);
  node();
  CHECK(!node.outputs.response.value.empty());

  // The context size is part of the session: a new one loads, and the old
  // one is freed on the worker.
  node.inputs.contextSize.value = 256;
  node();
  CHECK_THAT(node.outputs.status.value, StartsWith("Loading"));
  w.drain(node);
  node();
  w.drain(node);
  CHECK_THAT(node.outputs.status.value, ContainsSubstring("context 256"));

  // No file: the session is freed.
  node.inputs.model.value.clear();
  node();
  w.drain(node);
  CHECK(node.outputs.status.value == "No model: choose a .gguf file");
}

TEST_CASE("Node: Stop, and a new prompt during a generation", "[gguf][node]")
{
  // The generation job waits in the queue while the node is ticked: what the
  // node does meanwhile reaches it as the generation's first token would.
  QueuedWorker<LanguageModel, Gguf::LlmJob> w;
  LanguageModel node;
  w.attach(node);
  setup(node);
  node.inputs.maxTokens.value = 12;
  setPrompt(node, "Once upon a time");
  node();
  w.run(node); // the load
  node();      // starts the generation
  REQUIRE(w.jobs.size() == 1);
  CHECK(node.outputs.isGenerating.value);

  SECTION("Stop")
  {
    node.inputs.stop.value = halp::impulse{};
    node();
    node.inputs.stop.value.reset();
    w.run(node);
    // A stopped reply is not sent, and nothing starts again by itself.
    CHECK_FALSE(node.outputs.isGenerating.value);
    CHECK(node.outputs.response.value.empty());
    for(int i = 0; i < 5; i++)
      node();
    CHECK(w.jobs.empty());
  }

  SECTION("A new prompt replaces the running generation")
  {
    setPrompt(node, "The dog ran");
    node();
    CHECK(w.jobs.size() == 1); // waits for the running one to stop
    w.run(node);               // stopped: nothing sent
    CHECK(node.outputs.response.value.empty());
    node(); // the new prompt starts
    REQUIRE(w.jobs.size() == 1);
    w.run(node);
    node();

    Gguf::Session s{Gguf::SessionConfig{TestPaths::tinyModel(), 512, 0}};
    Gguf::Request r;
    r.prompt = "The dog ran";
    r.temperature = 0.f;
    r.maxTokens = 12;
    std::string direct;
    s.generate(r, [&](std::string_view t) { return direct += t, true; });
    CHECK(node.outputs.response.value == direct);
  }
}

TEST_CASE("Node: on worker threads, as in score", "[gguf][node]")
{
  ThreadWorker<LanguageModel, Gguf::LlmJob> w;
  LanguageModel node;
  w.attach(node);
  setup(node);
  node.inputs.maxTokens.value = 64;
  setPrompt(node, "Once upon a time, there was a little dog");

  std::string partials;
  bool sawGenerating = false;
  REQUIRE(tickUntil(w, node, [&] {
    sawGenerating = sawGenerating || node.outputs.isGenerating.value;
    if(node.outputs.partial.value)
      partials += *node.outputs.partial.value;
    return !node.outputs.response.value.empty() && !node.outputs.isGenerating.value;
  }));
  // The last partials go out on the ticks after the response.
  for(int i = 0; i < 200; i++)
  {
    w.tick(node);
    if(node.outputs.partial.value)
      partials += *node.outputs.partial.value;
  }
  CHECK(sawGenerating);
  CHECK(partials == node.outputs.response.value);
}

TEST_CASE("Node: Memory, GPU memory and RAM", "[gguf][node]")
{
  QueuedWorker<LanguageModel, Gguf::LlmJob> w;
  LanguageModel node;
  w.attach(node);
  setup(node);
  // A look at the start, then one when the model has loaded.
  node.memory_refresh = std::chrono::hours{1};

  node();
  REQUIRE(w.jobs.size() == 2);
  REQUIRE(w.jobs[0]->probe); // before the load
  w.run(node);
  CHECK_THAT(node.outputs.memory.value, ContainsSubstring("RAM: "));
  CHECK_THAT(node.outputs.memory.value, !ContainsSubstring("this node"));
  CHECK(node.outputs.ramMemory.value > 0.f);
  CHECK(node.outputs.ramMemory.value <= 1.f);

  w.run(node); // the load
  node();
  REQUIRE(w.jobs.size() == 1);
  REQUIRE(w.jobs[0]->probe);
  w.run(node);
  INFO(node.outputs.memory.value);
  CHECK_THAT(node.outputs.memory.value, ContainsSubstring("RAM: "));
  CHECK_THAT(node.outputs.memory.value, ContainsSubstring("this node ~"));
  CHECK(node.outputs.ramMemory.value > 0.f);
  CHECK(node.outputs.gpuMemory.value >= 0.f);
  CHECK(node.outputs.gpuMemory.value <= 1.f);

  // Not again before the next refresh.
  for(int i = 0; i < 5; i++)
    node();
  CHECK(w.jobs.empty());
}

TEST_CASE("Node: Run on and GPU reload the model", "[gguf][node]")
{
  QueuedWorker<LanguageModel, Gguf::LlmJob> w;
  LanguageModel node;
  w.attach(node);
  setup(node);
  node.inputs.gpuLayers.value = -1;
  node.inputs.runOn.value = LanguageModel::CpuOnly;
  node();
  w.drain(node);
  CHECK_THAT(node.outputs.status.value, ContainsSubstring("| CPU | 0/"));
  node();
  CHECK(w.jobs.empty());

  node.inputs.runOn.value = LanguageModel::GpuAndCpu;
  node();
  CHECK_THAT(node.outputs.status.value, StartsWith("Loading"));
  w.drain(node);
  node();
  w.drain(node);
  CHECK_THAT(node.outputs.status.value, ContainsSubstring("stories260K.gguf"));

  node.inputs.gpu.value = 1;
  node();
  CHECK_THAT(node.outputs.status.value, StartsWith("Loading"));
  w.drain(node);
  node();
  w.drain(node);
  CHECK_THAT(node.outputs.status.value, ContainsSubstring("stories260K.gguf"));
}
