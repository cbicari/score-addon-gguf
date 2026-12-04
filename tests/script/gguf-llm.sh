#!/usr/bin/env bash
# The Language Model (GGUF) node in ossia score itself: headless, a script
# (gguf-llm.js) builds a document with the node on the tiny model, given by a
# path relative to the document, plays it and reads the reply back. The reply
# must be the one the engine gives on its own (score_addon_gguf_generate,
# greedy, same settings).
#
#   gguf-llm.sh <ossia-score> <model.gguf> [score_addon_gguf_generate] [out dir]
#
# Exits 77 (skipped) when score or python3 is missing.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="${1:?ossia-score}"
MODEL="${2:?model}"
GENERATE="${3:-}"
OUT="${4:-${TMPDIR:-/tmp}/score-addon-gguf-script}"

[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
command -v python3 >/dev/null || { echo "SKIP: python3 not found"; exit 77; }

free_port() {
  python3 -c 'import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])'
}

rm -rf "$OUT"
mkdir -p "$OUT/config-home" "$OUT/models"
cp "$MODEL" "$OUT/models/"
{
  printf 'var MODEL = "models/%s";\n' "$(basename "$MODEL")"
  printf 'var OUT_DIR = "%s";\n' "$OUT"
  printf 'var IN_PORT = %s;\nvar OUT_PORT = %s;\n' "$(free_port)" "$(free_port)"
  cat "$HERE/gguf-llm.js"
} > "$OUT/scene.js"

env XDG_CONFIG_HOME="$OUT/config-home" QT_QPA_PLATFORM=offscreen \
    SCORE_AUDIO_BACKEND=dummy SCORE_DISABLE_AUDIOPLUGINS=1 \
    SCORE_LOCAL_OSC_PORT=0 SCORE_LOCAL_WS_PORT=0 \
    QT_FORCE_STDERR_LOGGING=1 QT_ASSUME_STDERR_HAS_CONSOLE=1 \
  timeout --foreground 180 "$BIN" --no-gui --no-restore --wait 0 \
    --script "$OUT/scene.js" > "$OUT/run.log" 2>&1
RC=$?

grep "GGUF" "$OUT/run.log"
if ! grep -q "GGUF-RESULT=ok" "$OUT/run.log"; then
  echo "FAIL: no reply (exit $RC, log: $OUT/run.log)"
  tail -n 30 "$OUT/run.log"
  exit 1
fi

# The model was loaded once and said where.
grep -q "^GGUF: .*stories260K.gguf" "$OUT/run.log" || { echo "FAIL: no load line"; exit 1; }

if [ -n "$GENERATE" ] && [ -x "$GENERATE" ]; then
  EXPECTED=$("$GENERATE" -m "$MODEL" -p "Once upon a time" -n 24 -ngl 0 2>/dev/null \
    | python3 -c 'import json, sys; print(json.dumps(sys.stdin.read().rstrip("\n")))')
  GOT=$(sed -n 's/^.*GGUF-RESPONSE=//p' "$OUT/run.log" | tail -n 1)
  if [ "$EXPECTED" != "$GOT" ]; then
    echo "FAIL: the node replied $GOT, the engine $EXPECTED"
    exit 1
  fi
fi
echo "gguf-llm PASS"
