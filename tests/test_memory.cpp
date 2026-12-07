// The memory estimates (MemoryPlan.hpp) and the system's memory
// (SystemMemory.cpp), without llama.cpp.
#include <Gguf/MemoryPlan.hpp>
#include <Gguf/SystemMemory.hpp>

#include <catch2/catch_test_macros.hpp>

using namespace Gguf::MemoryPlan;

namespace
{
constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

// Qwen3 0.6B Q8_0 with a context of 4096 tokens: 28 layers, 8 KV heads of
// 128, a vocabulary of 151936. Measured on CUDA: KV cache 448 MiB.
Shape qwen3()
{
  return {604 * MiB, 28, kvPerLayer(4096, 8, 128, 128), computeEstimate(151936, 1024, 4096)};
}
}

TEST_CASE("MemoryPlan: KV cache", "[gguf][memory]")
{
  CHECK(kvPerLayer(4096, 8, 128, 128) * 28 == 448 * MiB);
  CHECK(kvPerLayer(2048, 8, 128, 128) * 2 == kvPerLayer(4096, 8, 128, 128));
  CHECK(kvPerLayer(0, 8, 128, 128) == 0);
  CHECK(kvPerLayer(4096, 0, 128, 128) == 0);
}

TEST_CASE("MemoryPlan: what goes on the GPU and what stays in RAM", "[gguf][memory]")
{
  const auto s = qwen3();
  const int all = offloadable(s);
  REQUIRE(all == 29);

  SECTION("all on the GPU")
  {
    CHECK(gpuNeed(s, all, false) == weightsPerLayer(s) * 29 + s.kvPerLayer * 28 + s.compute);
    CHECK(ramNeed(s, all, false) == 0);
  }
  SECTION("all on the CPU")
  {
    CHECK(gpuNeed(s, 0, false) == 0);
    CHECK(ramNeed(s, 0, false) == weightsPerLayer(s) * 29 + s.kvPerLayer * 28 + s.compute);
  }
  SECTION("split: the two parts add up to the whole")
  {
    const uint64_t whole = weightsPerLayer(s) * 29 + s.kvPerLayer * 28;
    for(int n = 1; n < all; n++)
      CHECK(gpuNeed(s, n, false) + ramNeed(s, n, false) == whole + s.compute);
  }
  SECTION("weights already loaded by another node: only the context")
  {
    CHECK(gpuNeed(s, all, true) == s.kvPerLayer * 28 + s.compute);
    CHECK(ramNeed(s, 0, true) == s.kvPerLayer * 28 + s.compute);
  }
  SECTION("out of range layer counts are clamped")
  {
    CHECK(gpuNeed(s, 999, false) == gpuNeed(s, all, false));
    CHECK(gpuNeed(s, -1, false) == 0);
  }
}

TEST_CASE("MemoryPlan: layers that fit", "[gguf][memory]")
{
  const auto s = qwen3();
  const int all = offloadable(s);
  const uint64_t margin = gpuMargin(16 * GiB);
  CHECK(margin == 512 * MiB);
  CHECK(gpuMargin(4 * GiB) == 256 * MiB);

  CHECK(layersThatFit(s, 16 * GiB, margin, false) == all);
  CHECK(layersThatFit(s, margin, margin, false) == 0);
  CHECK(layersThatFit(s, 0, margin, false) == 0);
  // Less than the compute buffers: nothing.
  CHECK(layersThatFit(s, margin + s.compute / 2, margin, false) == 0);

  // In between: the most that fit, and one more would not.
  for(uint64_t free : {margin + 600 * MiB, margin + 800 * MiB, margin + 1 * GiB})
  {
    const int n = layersThatFit(s, free, margin, false);
    INFO("free " << free / MiB << " MiB: " << n << " layers");
    REQUIRE(n > 0);
    REQUIRE(n < all);
    CHECK(gpuNeed(s, n, false) <= free - margin);
    CHECK(gpuNeed(s, n + 1, false) > free - margin);
  }

  // Weights already there: more room for the context.
  CHECK(layersThatFit(s, margin + 1 * GiB, margin, true) == all);
}

TEST_CASE("MemoryPlan: sizes as text", "[gguf][memory]")
{
  CHECK(formatBytes(604 * MiB) == "604 MiB");
  CHECK(formatBytes(15 * GiB + GiB / 2) == "15.5 GiB");
}

TEST_CASE("SystemMemory: the computer's memory", "[gguf][memory]")
{
  const auto m = Gguf::systemMemory();
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
  REQUIRE(m.known());
  CHECK(m.total > 256 * MiB);
  CHECK(m.available <= m.total);
#endif
}
