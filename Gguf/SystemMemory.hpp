#pragma once
// The computer's physical memory: its total, and what is available, that is
// what programs can still use without the system swapping (the file cache
// counts as available: the system gives it up when needed).
//
// ggml reports this for its CPU device on Windows only; elsewhere it says all
// of the memory is free. So the node reads it itself, from the system: one
// function per platform, in SystemMemory.cpp.
#include <cstdint>

namespace Gguf
{
struct SystemMemory
{
  uint64_t total{};
  uint64_t available{};

  // False where the system does not tell (WebAssembly...).
  bool known() const noexcept { return total > 0 && available > 0; }
};

SystemMemory systemMemory() noexcept;
}
