#include "SystemMemory.hpp"

// Kept out of unity builds (CMakeLists.txt): <windows.h> and the Mach headers
// stay in this file.
#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <cstdio>
#include <cstring>
#endif

namespace Gguf
{
SystemMemory systemMemory() noexcept
{
  SystemMemory m;
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if(GlobalMemoryStatusEx(&status))
  {
    m.total = status.ullTotalPhys;
    m.available = status.ullAvailPhys;
  }
#elif defined(__APPLE__)
  uint64_t total{};
  size_t size = sizeof(total);
  if(sysctlbyname("hw.memsize", &total, &size, nullptr, 0) == 0)
    m.total = total;

  // As Activity Monitor's "available": free pages, plus the inactive and
  // purgeable ones the system reclaims first.
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  vm_size_t page = 0;
  const mach_port_t host = mach_host_self();
  if(host_page_size(host, &page) == KERN_SUCCESS
     && host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count)
            == KERN_SUCCESS)
  {
    m.available = (uint64_t(vm.free_count) + vm.inactive_count + vm.purgeable_count)
                  * uint64_t(page);
  }
  mach_port_deallocate(mach_task_self(), host);
#elif defined(__linux__)
  // MemAvailable: the kernel's own estimate of the memory available to new
  // programs without swapping (Linux 3.14 and later).
  if(std::FILE* f = std::fopen("/proc/meminfo", "r"))
  {
    char line[256];
    unsigned long long kb{};
    while(std::fgets(line, sizeof(line), f))
    {
      if(std::sscanf(line, "MemTotal: %llu kB", &kb) == 1)
        m.total = uint64_t(kb) * 1024;
      else if(std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
        m.available = uint64_t(kb) * 1024;
    }
    std::fclose(f);
  }
#endif
  if(m.available > m.total)
    m.available = m.total;
  return m;
}
}
