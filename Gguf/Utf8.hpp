#pragma once
// Token pieces are bytes: a character of several bytes (accents, CJK, emoji)
// can be split across tokens by byte-fallback tokenizers. Utf8Stream holds a
// split character back until it is complete, so the text the node sends is
// always valid UTF-8. Kept free of any dependency for the unit tests.
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

namespace Gguf
{
// How many leading bytes of `s` end on a character boundary: all of them,
// unless `s` ends with the first bytes of a multi-byte character. Bytes that
// cannot start or continue a character are counted as complete: they are
// passed on rather than held back forever.
inline std::size_t utf8CompletePrefix(std::string_view s) noexcept
{
  const std::size_t n = s.size();
  std::size_t i = n;
  std::size_t continuation = 0;
  while(i > 0 && continuation < 3 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80)
  {
    --i;
    ++continuation;
  }
  if(i == 0)
    return n;

  const auto lead = static_cast<unsigned char>(s[i - 1]);
  std::size_t length = 1;
  if((lead & 0xE0) == 0xC0)
    length = 2;
  else if((lead & 0xF0) == 0xE0)
    length = 3;
  else if((lead & 0xF8) == 0xF0)
    length = 4;
  else
    return n; // ASCII, or not a lead byte

  return continuation + 1 < length ? i - 1 : n;
}

class Utf8Stream
{
public:
  // The text of `piece` that completes characters, with what was held back.
  std::string push(std::string_view piece)
  {
    m_pending += piece;
    const auto k = utf8CompletePrefix(m_pending);
    std::string out = m_pending.substr(0, k);
    m_pending.erase(0, k);
    return out;
  }

  // End of the text: a character still incomplete then never will be.
  void reset() noexcept { m_pending.clear(); }

  bool holding() const noexcept { return !m_pending.empty(); }

private:
  std::string m_pending;
};

// Paths from and to UTF-8 text (file names from score, messages), the same
// in C++17 and C++20, where u8path is deprecated and u8string() is a
// std::u8string.
inline std::filesystem::path pathFromUtf8(std::string_view s)
{
#if defined(__cpp_char8_t)
  return std::filesystem::path(std::u8string(s.begin(), s.end()));
#else
  return std::filesystem::u8path(s.begin(), s.end());
#endif
}

inline std::string utf8FromPath(const std::filesystem::path& p)
{
  const auto s = p.u8string();
  return std::string(s.begin(), s.end());
}
}
