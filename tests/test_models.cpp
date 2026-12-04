// Real models of several architectures and chat templates, from the folder
// GGUF_TEST_MODELS names (tests/TestPaths.hpp); a missing one is skipped. They
// run on the GPU when llama.cpp has one. Greedy generation throughout.
#include <tests/TestPaths.hpp>
#include <tests/TestWorker.hpp>

#include <Gguf/Engine.hpp>
#include <GgufModels/LanguageModel.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <vector>

using namespace Gguf;
using Catch::Matchers::ContainsSubstring;

namespace
{
// The models, by a part of their file name, and what makes each one worth
// testing.
const char* const chatModels[] = {
    "Qwen3-0.6B",                    // qwen3: ChatML, <think> blocks
    "qwen2.5-0.5b-instruct",         // qwen2: ChatML
    "Llama-3.2-1B-Instruct",         // llama 3 template
    "gemma-3-1b-it",                 // gemma 3: sliding-window attention
    "smollm2-360m-instruct",         // ChatML, a small llama
    "LFM2-350M",                     // lfm2: hybrid (convolution + attention)
    "DeepSeek-R1-Distill-Qwen-1.5B", // the template opens the <think> block
};

Request ask(const std::string& system, const std::string& prompt, int maxTokens = 32)
{
  Request r;
  r.system = system;
  r.prompt = prompt;
  r.temperature = 0.f;
  r.maxTokens = maxTokens;
  r.thinking = false;
  return r;
}

std::string run(Session& s, const Request& r, GenerationStats* stats = nullptr)
{
  std::string text;
  auto st = s.generate(r, [&](std::string_view t) { return text += t, true; });
  if(stats)
    *stats = st;
  return text;
}

std::string lower(std::string s)
{
  return TestPaths::lower(s);
}
}

TEST_CASE("Models: chat models answer, and reuse their prompt cache", "[gguf][model]")
{
  int ran = 0;
  for(const char* name : chatModels)
  {
    const auto path = TestPaths::findModel(name);
    if(path.empty())
      continue;
    ran++;
    INFO(name);
    Session s{SessionConfig{path, 2048, -1}};
    INFO(s.summary());

    const std::string sys = "You are a geography assistant. Answer with the city name only.";
    GenerationStats st1, st2;
    // DeepSeek-R1 always thinks first: it gets room for it.
    const int n = std::string_view{name}.starts_with("DeepSeek") ? 768 : 24;
    Request q1 = ask(sys, "What is the capital of France?", n);
    Request q2 = ask(sys, "What is the capital of Japan?", n);
    const auto a1 = run(s, q1, &st1);
    const auto a2 = run(s, q2, &st2);
    INFO(a1);
    INFO(a2);
    CHECK(s.chatTemplateSupported());
    CHECK_THAT(lower(a1), ContainsSubstring("paris"));
    CHECK_THAT(lower(a2), ContainsSubstring("tokyo"));
    CHECK(st1.reusedTokens == 0);
    // The system prompt and template header come from the cache (not for a
    // hybrid model, whose recurrent state cannot be rewound).
    if(std::string_view{name} != "LFM2-350M")
      CHECK(st2.reusedTokens > 0);
    CHECK(st2.reusedTokens < st2.promptTokens);
  }
  if(!ran)
    SKIP("no chat model in GGUF_TEST_MODELS");
}

TEST_CASE("Models: Thinking Show / Hide / Off", "[gguf][model]")
{
  const auto path = TestPaths::findModel("Qwen3-0.6B");
  if(path.empty())
    SKIP("Qwen3-0.6B not found");

  LanguageModel node;
  inlineWorker(node);
  node.inputs.model.value = path;
  node.inputs.model.update(node);
  node.inputs.temperature.value = 0.f;
  node.inputs.partialMode.value = LanguageModel::Token;
  node.inputs.contextSize.value = 2048;

  std::string partials;
  auto query = [&](int maxTokens) {
    node.inputs.prompt.value = "What is the capital of France? Answer in one word.";
    node.inputs.maxTokens.value = maxTokens;
    node.inputs.prompt.update(node);
    partials.clear();
    for(int i = 0; i < 10000; i++)
    {
      node();
      if(node.outputs.partial.value)
        partials += *node.outputs.partial.value;
      else if(i > 0 && !node.outputs.isGenerating.value)
        break;
    }
    return node.outputs.response.value;
  };

  using M = LanguageModel::ThinkingMode;
  // Show (the default): the block is part of the reply.
  const auto shown = query(48);
  INFO(shown);
  CHECK(shown.find("<think>") != std::string::npos);
  CHECK(partials == shown);

  // Hide: nothing of the block is sent.
  node.inputs.thinking.value = M::Hide;
  node.inputs.thinking.update(node);
  const auto hidden = query(600);
  INFO(hidden);
  CHECK(hidden.find("think>") == std::string::npos);
  CHECK_THAT(hidden, ContainsSubstring("Paris"));
  CHECK(partials == hidden);

  // Off: the model answers directly, within a few tokens.
  node.inputs.thinking.value = M::Off;
  node.inputs.thinking.update(node);
  const auto direct = query(16);
  INFO(direct);
  CHECK(direct.find("think>") == std::string::npos);
  CHECK_THAT(direct, ContainsSubstring("Paris"));
}

TEST_CASE("Models: Thinking Off leaves other models alone", "[gguf][model]")
{
  const auto path = TestPaths::findModel("qwen2.5-0.5b-instruct");
  if(path.empty())
    SKIP("Qwen2.5-0.5B-Instruct not found");
  Session s{SessionConfig{path, 2048, -1}};
  CHECK_FALSE(s.thinkingModel());
  Request r = ask("", "Name a color.", 12);
  r.thinking = true;
  const auto on = s.formatPrompt(r);
  r.thinking = false;
  CHECK(s.formatPrompt(r) == on);
}

TEST_CASE("Models: a template llama.cpp does not know", "[gguf][model]")
{
  // Gemma 4's template is newer than what llama.cpp applies without Jinja:
  // the prompt goes as plain text, and the model still answers something.
  const auto path = TestPaths::findModel("gemma-4");
  if(path.empty())
    SKIP("no Gemma 4 model");
  Session s{SessionConfig{path, 2048, 0}};
  const auto prompt = s.formatPrompt(ask("", "Hello"));
  INFO(prompt);
  if(s.chatTemplateSupported())
    CHECK(prompt != "Hello");
  else
    CHECK(prompt == "Hello");
}
