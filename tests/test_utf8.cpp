// Gguf::Utf8Stream: a character split across tokens is held back until it is
// complete, so the node never sends half of one.
#include <Gguf/Utf8.hpp>

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

using Gguf::Utf8Stream;
using Gguf::utf8CompletePrefix;

TEST_CASE("UTF-8: complete text passes through", "[gguf][utf8]")
{
  CHECK(utf8CompletePrefix("") == 0);
  CHECK(utf8CompletePrefix("hello") == 5);
  CHECK(utf8CompletePrefix("caf\xC3\xA9") == 5);              // café
  CHECK(utf8CompletePrefix("\xE6\x9D\xB1\xE4\xBA\xAC") == 6); // 東京
  CHECK(utf8CompletePrefix("\xF0\x9F\x8E\xB5") == 4);         // 🎵

  Utf8Stream s;
  CHECK(s.push("Once upon a time") == "Once upon a time");
  CHECK_FALSE(s.holding());
}

TEST_CASE("UTF-8: the start of a character waits for its end", "[gguf][utf8]")
{
  CHECK(utf8CompletePrefix("caf\xC3") == 3);
  CHECK(utf8CompletePrefix("\xE6\x9D") == 0);
  CHECK(utf8CompletePrefix("a\xF0\x9F\x8E") == 1);

  Utf8Stream s;
  CHECK(s.push("caf\xC3") == "caf");
  CHECK(s.holding());
  CHECK(s.push("\xA9!") == "\xC3\xA9!");
  CHECK_FALSE(s.holding());

  // An emoji in byte-fallback tokens, one byte each.
  std::string out;
  for(const char* b : {"\xF0", "\x9F", "\x8E", "\xB5"})
    out += s.push(b);
  CHECK(out == "\xF0\x9F\x8E\xB5");
  CHECK_FALSE(s.holding());
}

TEST_CASE("UTF-8: invalid bytes are not held forever", "[gguf][utf8]")
{
  // A stray continuation byte, a byte that cannot start a character, and a
  // lead byte followed by too many continuations all pass.
  CHECK(utf8CompletePrefix("\x80") == 1);
  CHECK(utf8CompletePrefix("ab\xFF") == 3);
  CHECK(utf8CompletePrefix("\xC3\xA9\xA9\xA9\xA9") == 5);

  Utf8Stream s;
  CHECK(s.push("\xE6") == "");
  s.reset();
  CHECK_FALSE(s.holding());
  CHECK(s.push("x") == "x");
}
