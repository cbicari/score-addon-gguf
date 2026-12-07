# Example project

`gguf-llm.score` has one Language Model (GGUF) node, in a 10-minute box of the
scenario, "Language model". It asks Qwen3 0.6B to describe the sea at night,
with Thinking off, a 2048-token context, and Run on: GPU + CPU (all of it on
the GPU when it has room, on the CPU without a GPU).

The node's outputs go to an OSC device, `llm`, so you can watch them in the
Device Explorer:

| Output | Address |
|---|---|
| Response | `llm:/response` |
| Partial | `llm:/partial` |
| Status | `llm:/status` |
| Tokens/sec | `llm:/tokens_per_second` |
| Generating | `llm:/generating` |
| Memory | `llm:/memory` |

score also sends them over OSC to 127.0.0.1, port 9997, for other software;
change the device's ports in the Device Explorer if 9996 or 9997 is taken.

The model path is relative to the project, `models/Qwen3-0.6B-Q8_0.gguf`.
Put the model there:

```sh
mkdir -p models
curl -L -o models/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
```

Open the project in score and press play. The node loads the model, then
streams the reply to its Partial output, one sentence at a time, and sends it
whole to Response. Status says which model runs where, and Memory how much
of the GPU's and the computer's memory is used, and by this node. Expand `llm` in the
Device Explorer to see them. score's log has one
`GGUF:` line for llama.cpp and one for the model, for instance:

```
GGUF: llama.cpp b12257 (17701e4) from <score>/lib; devices: CUDA0 (GPU, ...), CPU (CPU, ...)
GGUF: Qwen3 0.6B Instruct (qwen3 0.6B Q8_0, 604 MiB) | llama.cpp b12257 (17701e4) | CUDA0 (...) | 29/29 layers on GPU | context 2048 | 8 threads | loaded in 0.58 s | <project>/models/Qwen3-0.6B-Q8_0.gguf
```

Without a GUI:

```sh
ossia-score --no-gui --autoplay gguf-llm.score
```

With `SCORE_GGUF_VERBOSE=1`, each generation also logs its statistics:

```
GGUF: Qwen3 0.6B Instruct: prompt 33 tokens (0 cached) in 0.166 s, 25 tokens in 0.053 s (469.6 tokens/s)
```

`make-example.js` writes this project with score's scripting API.
