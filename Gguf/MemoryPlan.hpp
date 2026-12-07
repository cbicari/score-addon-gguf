#pragma once
// How much memory a model and one context need, and how many of the model's
// layers a GPU can hold: estimates from the model's shape, made before
// loading it. Arithmetic only, without llama.cpp, so the tests check it with
// any numbers.
//
// llama.cpp puts a model's last layers on the GPU first: with n of them
// there, the weights and KV cache of those layers are on the GPU, and so are
// the compute buffers. A model has `layers` repeating layers plus its output
// layer, offloaded last.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace Gguf::MemoryPlan
{
struct Shape
{
  uint64_t weights{};    // all of the model's tensors
  int layers{};          // repeating layers
  uint64_t kvPerLayer{}; // KV cache of one layer, for the context size
  uint64_t compute{};    // compute buffers of a context
};

// What llama.cpp counts as layers to offload: the repeating ones and the
// output layer.
inline int offloadable(const Shape& s) noexcept
{
  return s.layers + 1;
}

inline uint64_t weightsPerLayer(const Shape& s) noexcept
{
  return s.weights / uint64_t(offloadable(s));
}

// KV cache of one layer: for each token of the context and each KV head, a
// key and a value of their sizes, in f16. Models with a sliding window or
// compressed attention need less: this is an upper bound.
inline uint64_t kvPerLayer(int contextSize, int headsKv, int keySize, int valueSize) noexcept
{
  if(contextSize <= 0 || headsKv <= 0 || keySize <= 0 || valueSize <= 0)
    return 0;
  return uint64_t(contextSize) * uint64_t(headsKv) * uint64_t(keySize + valueSize) * 2;
}

// Compute buffers: llama.cpp reserves them for a batch of 512 tokens, whose
// logits over the vocabulary are most of it, plus activations that grow
// with the context, plus some slack.
inline uint64_t computeEstimate(int vocabulary, int embedding, int contextSize) noexcept
{
  return uint64_t(512) * uint64_t(std::max(vocabulary, 0)) * 4
         + uint64_t(std::max(contextSize, 0)) * uint64_t(std::max(embedding, 0)) * 8
         + (uint64_t(64) << 20);
}

// GPU memory left free: score's own rendering and other programs use the GPU
// too, and allocations need room. 1/32 of the GPU, at least 256 MiB.
inline uint64_t gpuMargin(uint64_t gpuTotal) noexcept
{
  return std::max<uint64_t>(uint64_t(256) << 20, gpuTotal / 32);
}

// GPU memory for `gpuLayers` layers on the GPU: their weights (unless they
// are already there, shared with another node), their KV cache, and the
// compute buffers.
inline uint64_t gpuNeed(const Shape& s, int gpuLayers, bool weightsLoaded) noexcept
{
  const int n = std::clamp(gpuLayers, 0, offloadable(s));
  if(n == 0)
    return 0;
  const int kvLayers = std::min(n, s.layers);
  return (weightsLoaded ? 0 : uint64_t(n) * weightsPerLayer(s))
         + uint64_t(kvLayers) * s.kvPerLayer + s.compute;
}

// System memory for the rest: the layers left on the CPU and their KV cache,
// and the compute buffers when no layer is on the GPU.
inline uint64_t ramNeed(const Shape& s, int gpuLayers, bool weightsLoaded) noexcept
{
  const int n = std::clamp(gpuLayers, 0, offloadable(s));
  const int kvLayers = s.layers - std::min(n, s.layers);
  return (weightsLoaded ? 0 : uint64_t(offloadable(s) - n) * weightsPerLayer(s))
         + uint64_t(kvLayers) * s.kvPerLayer + (n == 0 ? s.compute : 0);
}

// The most layers that fit in `free` bytes of GPU memory, keeping `margin`
// free; 0 when not even one does.
inline int layersThatFit(const Shape& s, uint64_t free, uint64_t margin, bool weightsLoaded) noexcept
{
  if(free <= margin)
    return 0;
  const uint64_t budget = free - margin;
  for(int n = offloadable(s); n > 0; n--)
    if(gpuNeed(s, n, weightsLoaded) <= budget)
      return n;
  return 0;
}

// "604 MiB", "15.5 GiB"
inline std::string formatBytes(uint64_t bytes)
{
  char buf[32];
  if(bytes >= (uint64_t(1) << 30))
    std::snprintf(buf, sizeof(buf), "%.1f GiB", double(bytes) / double(uint64_t(1) << 30));
  else
    std::snprintf(buf, sizeof(buf), "%.0f MiB", double(bytes) / double(uint64_t(1) << 20));
  return buf;
}
}
