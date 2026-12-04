#!/bin/bash
# The add-on's sources, llama.cpp included, in score-addon-gguf.zip.
set -e
rm -rf release score-addon-gguf score-addon-gguf.zip
mkdir -p release/3rdparty

cp -rf Gguf GgufModels cmake tests docs examples CMakeLists.txt addon.json LICENSE README.md release/
git -C 3rdparty/llama.cpp archive --format=tar --prefix=llama.cpp/ HEAD | tar -x -C release/3rdparty

mv release score-addon-gguf
7z a score-addon-gguf.zip score-addon-gguf
