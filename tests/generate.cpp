// score_addon_gguf_generate: the node's engine from the command line, to
// compare it with llama.cpp's own tools and to measure it. Not a test.
//
//   score_addon_gguf_generate -m model.gguf -p "Once upon a time" -n 64 --raw
//   llama-simple            -m model.gguf -n 64 "Once upon a time"
// print the same text: --raw reads the prompt as is, and --temp 0 (the
// default here) is greedy, as llama-simple is.
//
// The generated text goes to stdout; the summary and one line of statistics
// per run go to stderr.
#include <Gguf/Engine.hpp>
#include <Gguf/Library.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace
{
void usage()
{
  std::fprintf(
      stderr,
      "usage: score_addon_gguf_generate -m model.gguf [options]\n"
      "  -p, --prompt TEXT     the prompt (default: \"Once upon a time\")\n"
      "  -s, --system TEXT     system prompt\n"
      "  -n, --max-tokens N    tokens to generate (default 64)\n"
      "  -c, --ctx N           context size (default 4096, 0: the model's)\n"
      "  -ngl, --gpu-layers N  layers on the GPU (default -1: as many as fit)\n"
      "  --run-on WHERE        gpu+cpu (default), gpu or cpu\n"
      "  --gpu N               which GPU (default 0)\n"
      "  -t, --threads N       CPU threads (default: half the cores, at most 8)\n"
      "  --temp F              temperature (default 0: greedy)\n"
      "  --top-k N, --top-p F, --seed N\n"
      "  --raw                 the prompt as is, without chat template\n"
      "  --no-think            ask a reasoning model not to think\n"
      "  --print-prompt        print the formatted prompt and exit\n"
      "  -r, --repeat N        generate N times (the prompt cache at work)\n");
}
}

int main(int argc, char** argv)
{
  Gguf::SessionConfig config;
  Gguf::Request r;
  r.prompt = "Once upon a time";
  r.maxTokens = 64;
  r.temperature = 0.f;
  bool printPrompt = false;
  int repeat = 1;

  for(int i = 1; i < argc; i++)
  {
    const std::string_view a = argv[i];
    auto next = [&]() -> const char* {
      if(i + 1 >= argc)
      {
        usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if(a == "-m" || a == "--model")
      config.model = next();
    else if(a == "-p" || a == "--prompt")
      r.prompt = next();
    else if(a == "-s" || a == "--system")
      r.system = next();
    else if(a == "-n" || a == "--max-tokens")
      r.maxTokens = std::atoi(next());
    else if(a == "-c" || a == "--ctx")
      config.contextSize = std::atoi(next());
    else if(a == "-ngl" || a == "--gpu-layers")
      config.gpuLayers = std::atoi(next());
    else if(a == "--run-on")
    {
      const std::string_view w = next();
      if(w == "gpu")
        config.placement = Gguf::Placement::GpuOnly;
      else if(w == "cpu")
        config.placement = Gguf::Placement::CpuOnly;
      else if(w == "gpu+cpu")
        config.placement = Gguf::Placement::GpuAndCpu;
      else
      {
        usage();
        return 2;
      }
    }
    else if(a == "--gpu")
      config.gpu = std::atoi(next());
    else if(a == "-t" || a == "--threads")
      r.threads = std::atoi(next());
    else if(a == "--temp")
      r.temperature = float(std::atof(next()));
    else if(a == "--top-k")
      r.topK = std::atoi(next());
    else if(a == "--top-p")
      r.topP = float(std::atof(next()));
    else if(a == "--seed")
      r.seed = std::atoll(next());
    else if(a == "--raw")
      r.raw = true;
    else if(a == "--no-think")
      r.thinking = false;
    else if(a == "--print-prompt")
      printPrompt = true;
    else if(a == "-r" || a == "--repeat")
      repeat = std::atoi(next());
    else
    {
      usage();
      return 2;
    }
  }
  if(config.model.empty())
  {
    usage();
    return 2;
  }

  try
  {
    Gguf::Session s{config};
    std::fprintf(stderr, "%s\n", s.summary().c_str());
    std::fprintf(stderr, "memory: %s\n", s.memory().text().c_str());
    if(printPrompt)
    {
      std::fputs(s.formatPrompt(r).c_str(), stdout);
      return 0;
    }

    for(int k = 0; k < repeat; k++)
    {
      const auto stats = s.generate(r, [](std::string_view t) {
        std::fwrite(t.data(), 1, t.size(), stdout);
        std::fflush(stdout);
        return true;
      });
      std::fputc('\n', stdout);
      static constexpr const char* stops[] = {"end of text", "max tokens", "context full", "cancelled"};
      std::fprintf(
          stderr,
          "prompt: %d tokens (%d cached) in %.3f s (%.1f tokens/s) | generated: %d "
          "tokens in %.3f s (%.1f tokens/s) | %s\n",
          stats.promptTokens, stats.reusedTokens, stats.promptSeconds,
          stats.promptSeconds > 0
              ? (stats.promptTokens - stats.reusedTokens) / stats.promptSeconds
              : 0.,
          stats.generatedTokens, stats.generationSeconds, stats.tokensPerSecond(),
          stops[int(stats.stop)]);
    }
  }
  catch(const std::exception& e)
  {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
