# score-addon-gguf

A **Language Model (GGUF)** node for [ossia score](https://ossia.io): it runs
local language models stored as GGUF files (Qwen, Llama, Gemma, Phi, Mistral,
SmolLM, DeepSeek...) with [llama.cpp](https://github.com/ggml-org/llama.cpp),
in real time, on the GPU when one is available.

Its ports are those of score-addon-onnx's Language Model node, in the same
order (minus Tokenizer: a GGUF file has its own), so a project can switch from
one to the other. Ports only this node has come after them.

| Inputs | | Default |
|---|---|---|
| Prompt | the user message | |
| Model | a `.gguf` file | |
| Temperature | 0 is greedy (deterministic) | 0.7 |
| Top P | 1 turns it off | 0.9 |
| Max tokens | | 512 |
| Top K | 0 turns it off | 40 |
| Manual mode | nothing runs until Trigger | off |
| Trigger | starts a generation | |
| Partial mode | Sentence, Word or Token | Sentence |
| Thinking | Show, Hide or Off: what a reasoning model (Qwen3, DeepSeek-R1) does with its `<think>` block | Show |
| System prompt | | |
| Context size | tokens of prompt + reply the model holds; 0 is the model's own | 4096 |
| GPU layers | with Run on: GPU + CPU, the layers on the GPU: -1 is as many as it has room for, 0 is none | -1 |
| Threads | CPU threads; 0 is half the cores, at most 8 | 0 |
| Seed | -1 is random | -1 |
| Stop | stops the generation | |
| Run on | GPU + CPU, GPU only or CPU only (see below) | GPU + CPU |
| GPU | which GPU, on a computer with several: 0 is the first | 0 |

| Outputs | |
|---|---|
| Response | the whole reply, when it is finished |
| Tokens/sec | generation speed |
| Generating | on while generating |
| Partial | the reply as it is generated, cut according to Partial mode |
| Status | loading, the model that runs and where, or why it cannot run |
| Memory | the memory of the GPU and of the computer, and this node's part of it |
| GPU memory | the part of the GPU's memory in use, 0 to 1 (a gauge) |
| RAM | the part of the computer's memory in use, 0 to 1 (a gauge) |

A change of the prompt or of a sampling parameter starts a new generation
(outside manual mode). The previous one is stopped first. A change of Model,
Context size, GPU layers, Run on or GPU reloads the model on a worker thread; the node
keeps answering with the previous one until then. Nothing blocks score's
audio or processing threads: loading and generation run on score's worker
threads, and the text streams back token by token.

Several nodes on the same file share one copy of the weights. Each node keeps
the tokens of its last request in its cache, so a prompt that starts like the
previous one (same system prompt, same chat template header) only has its end
read again.

### Where the model runs, and does it fit

Before loading a model, the node reads its shape from the file (layers,
attention heads, vocabulary) and estimates the memory it needs with the
node's Context size: its weights, its KV cache and llama.cpp's compute
buffers. It compares that with what the GPU and the computer have free, then:

- **GPU + CPU** puts as many layers on the GPU as it has room for, keeping
  some free for score's own rendering (1/32 of the GPU, at least 256 MiB), and
  the rest on the CPU. Status says so when not all of them fit ("19 of 31
  layers on the GPU, the rest on the CPU (slower): CUDA0 has 15.0 GiB free,
  the whole model needs ~22.8 GiB"). GPU layers set to a number puts that many
  there instead. Without a GPU, or if the GPU fails to load it after all, the
  model runs on the CPU, and Status says why.
- **GPU only** puts every layer on the GPU, or fails with the reason: no GPU
  (and why each GPU backend is not available), or a model larger than the GPU.
- **CPU only** uses no GPU at all.

A model that needs more RAM than the computer has available is not loaded:
the error says how much it needs and how much is available, rather than
letting the system swap to a crawl.

The Memory output reads, every 2 seconds and right after a model loads:

```
CUDA0 (NVIDIA GeForce RTX 5070 Ti): 13.7 GiB of 15.5 GiB used, this node 13.2 GiB (model 12.2 GiB, context 1.0 GiB) | RAM: 7.7 GiB of 62.5 GiB used, this node ~8.3 GiB (model file 7.6 GiB, context 704 MiB)
```

"Used" is by every program. The GPU part of this node is measured when the
model loads; its RAM part is estimated. The model's part of the RAM is its
file, which the system counts as cache rather than as used memory, so this
node's part can be more than what is used. A model shared with other nodes
says "shared with other nodes". Without a model, the Memory output shows the
computer's memory, and the GPU's once llama.cpp is loaded (by any node).
GPU memory and RAM are the same as gauges, from 0 to 1, as
[score-addon-sysinfo](https://github.com/ossia/score-addon-sysinfo)'s
`/memory/usage`.

## Building

The add-on is built as part of score: clone it (with its submodule) into
score's `src/addons` folder.

```sh
cd score/src/addons
git clone --recursive https://github.com/cbicari/score-addon-gguf
```

llama.cpp is the `3rdparty/llama.cpp` submodule, pinned to one commit
(**b12257**, `17701e48d7fa`). Nothing is downloaded at configure time.

By default llama.cpp is built as shared libraries that the node loads at run
time, with `ossia::dylib_loader` (dlopen / LoadLibrary). Neither score nor the
add-on has a link-time dependency on llama.cpp or on a GPU runtime: without
the libraries, the node only says so in its Status output. ggml's backends are
separate modules, loaded at run time from one folder
(`GGML_BACKEND_DL`). Several CPU variants are built (SSE4.2, AVX2, AVX-512...,
or the ARM levels), and ggml picks the best one for the machine.

| CMake option | Default | |
|---|---|---|
| `SCORE_GGUF_CUDA` | OFF | build ggml's CUDA backend |
| `SCORE_GGUF_CUDA_ARCHITECTURES` | (ggml's list) | e.g. `72` for Jetson Xavier, `120` for RTX 50xx |
| `SCORE_GGUF_VULKAN` | OFF | build ggml's Vulkan backend |
| `SCORE_GGUF_CPU_ALL_VARIANTS` | ON on x86 and on ARM Linux / macOS | one CPU backend per instruction set level |
| `SCORE_GGUF_STATIC` | ON for WebAssembly only | link llama.cpp into the add-on instead |
| `SCORE_GGUF_OPTIMIZE_DEBUG` | ON | in a Debug build of score, build llama.cpp optimized all the same (RelWithDebInfo's flags) |
| `SCORE_GGUF_LIBRARY_OUTPUT_DIR` | `<build>/lib` | where the libraries go in the build tree |
| `SCORE_ADDON_GGUF_TESTS` | OFF | build the tests |

Metal (macOS) is part of ggml's defaults on Apple platforms.

In a score deployment build (`SCORE_DEPLOYMENT_BUILD`) the libraries are
installed where score ships the other libraries it loads at run time:
`lib/` on Linux, next to `score.exe` on Windows, and
`ossia score.app/Contents/Frameworks` on macOS.

Built against score's SDK instead, as an add-on package for a released
score, the add-on installs them next to its plugin: the package then holds
the plugin, `localaddon.json`, llama.cpp's libraries and its backends.

## At run time

The node looks for `libllama` (and `libggml`, `libggml-base`) in these folders,
in order, never in the current folder:

1. the folders of `SCORE_GGUF_LIBRARY_PATH` (separated by `;`, or also `:`
   outside Windows)
2. the folder of the add-on's own plugin, for an add-on package installed in
   score's user library (`Documents/ossia/score/packages/score-addon-gguf`)
3. the score executable's folder, its `lib/`, `../lib`, `../lib64`, and
   `../Frameworks` on macOS
4. a development build's `SCORE_GGUF_LIBRARY_OUTPUT_DIR`

ggml then loads every backend in one folder: `SCORE_GGUF_BACKEND_PATH` if it
is set, otherwise the folder `libllama` came from. That folder must have a CPU
backend (`libggml-cpu*`). It may have GPU backends (`libggml-cuda`,
`libggml-vulkan`...). ggml keeps a GPU backend only if its runtime is on the
machine; otherwise the model runs on the CPU.

| Environment variable | |
|---|---|
| `SCORE_GGUF_LIBRARY_PATH` | folders to look for libllama in first |
| `SCORE_GGUF_BACKEND_PATH` | the folder of the backends |
| `GGML_BACKEND_PATH` | ggml's own: one more backend file to load |
| `SCORE_GGUF_VERBOSE` | `1`: all of llama.cpp's log, not only its warnings and errors |

score's log has one line when llama.cpp loads, and one per model loaded
(the second is also the node's Status):

```
GGUF: llama.cpp b12257 (17701e4) from /opt/score/lib; devices: CUDA0 (GPU, NVIDIA GeForce RTX 5070 Ti, 15.5 GiB), CPU (CPU, Intel(R) Core(TM) i7-14700)
GGUF: Qwen3 0.6B Instruct (qwen3 0.6B Q8_0, 604 MiB) | llama.cpp b12257 (17701e4) | CUDA0 (NVIDIA GeForce RTX 5070 Ti) | 29/29 layers on GPU | context 2048 | 8 threads | loaded in 0.58 s | /projects/demo/models/Qwen3-0.6B-Q8_0.gguf
```

A backend must be built from the same llama.cpp commit as the libraries that
load it. [docs/BACKENDS.md](docs/BACKENDS.md) explains how to build one
separately, for instance the CUDA backend of an embedded image (Jetson).

## Chat templates

The prompt is formatted with llama.cpp's built-in chat templates
(`llama_chat_apply_template`), which know the common model families (ChatML,
Llama 2/3, Gemma, Phi, Mistral, DeepSeek, LFM2...). A model whose template
they do not know gets its prompt as plain text, with a warning in the log:
this is the case of Gemma 4 at this llama.cpp version.

Compared with each model's own Jinja template, as Hugging Face renders it:
identical for Qwen3, Gemma 3 and LFM2. Qwen2.5 and SmolLM2 are identical when
a System prompt is set; without one, their Jinja templates add a default system
prompt ("You are Qwen, created by Alibaba Cloud..."), which the built-in
formatter leaves out. Llama 3.x's Jinja template also adds a "Cutting
Knowledge Date / Today Date" header. With Thinking set to Off, the node
closes an empty `<think>` block for a reasoning model, as Qwen3's template
does for `enable_thinking=false`.

## Tested

| Model | Architecture | Notes |
|---|---|---|
| Qwen3 0.6B Q8_0 | qwen3 | Thinking Show / Hide / Off |
| Qwen2.5 0.5B Instruct Q4_K_M | qwen2 | |
| Llama 3.2 1B Instruct Q4_K_M | llama | |
| Gemma 3 1B it Q4_K_M | gemma3 | sliding-window attention |
| SmolLM2 360M Instruct Q8_0 | llama | |
| LFM2 350M Q4_K_M | lfm2 | hybrid (convolution + attention): no prompt cache reuse |
| DeepSeek-R1-Distill-Qwen 1.5B Q4_K_M | qwen2 | always thinks |
| Gemma 4 26B-A4B it | gemma4 | loads; plain-text prompts (see above) |
| stories260K | llama | the tests' tiny model |

The seven chat models answer correctly ("Paris", "Tokyo") with a shared
system prompt, on the CPU and on CUDA. Their greedy generation, and that of
stories260K, is the same token for token as llama.cpp's own `llama-simple` at
the same commit, for raw and chat-formatted prompts, on the CPU and on CUDA. Generation speed (RTX 5070 Ti / i7-14700, 128 tokens, 8 CPU threads):

| | Node engine | llama-bench tg128 |
|---|---|---|
| Qwen3 0.6B Q8_0, GPU | 653 t/s | 703 t/s |
| Qwen3 0.6B Q8_0, CPU | 84 t/s | 82 to 89 t/s |
| Llama 3.2 1B Q4_K_M, GPU | 688 t/s | 733 t/s |
| Llama 3.2 1B Q4_K_M, CPU | 72 t/s | 75 t/s |

`llama-bench` measures decoding alone; the node also samples each token and
streams its text.

## Tests

```sh
cmake -DSCORE_ADDON_GGUF_TESTS=ON ...
ctest -L gguf -LE model         # no download needed
GGUF_TEST_MODELS=/path/to/models ctest -L model
```

- `score_addon_gguf_tests`: the helpers, without llama.cpp.
- `score_addon_gguf_node_tests`: the engine and the node, on the 1 MB model
  in `tests/data` (stories260K, MIT), on the CPU. Test cases tagged `[model]`
  use real models from the folder `GGUF_TEST_MODELS` names, found by a part of
  their file name (see `tests/test_models.cpp`), and are skipped without them.
- `score_addon_gguf_script` (Linux): score itself, headless. A
  `--script` builds a document with the node, plays it, and checks the reply.
- `score_addon_gguf_generate` is not a test. It runs the node's engine from the
  command line, to compare it with llama.cpp's own tools:

  ```sh
  score_addon_gguf_generate -m model.gguf -p "Once upon a time" -n 64 --raw
  llama-simple -m model.gguf -n 64 "Once upon a time"
  ```

## License

AGPL-3.0, as score. llama.cpp is MIT.
