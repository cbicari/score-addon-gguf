#pragma once
// The llama.cpp / ggml functions the add-on calls, as a table of function
// pointers. By default the table is filled at run time from the libllama,
// libggml and libggml-base shared libraries (see Library.hpp), so neither
// score nor the add-on links to them: a machine without them still runs score,
// and the node says what is missing. With SCORE_GGUF_STATIC (WebAssembly)
// llama.cpp is linked in and the table points at its functions directly.
//
// Only declarations are used from the headers, so in the run-time loaded case
// LLAMA_SHARED / GGML_SHARED are not defined: no dllimport on Windows.
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <llama.h>

namespace Gguf
{
// X(name) for every function of the table. Adding one here is all it takes.
#define SCORE_GGUF_LLAMA_FUNCTIONS(X)     \
  X(llama_backend_init)                   \
  X(llama_log_set)                        \
  X(llama_model_default_params)           \
  X(llama_context_default_params)         \
  X(llama_sampler_chain_default_params)   \
  X(llama_model_load_from_file)           \
  X(llama_model_free)                     \
  X(llama_init_from_model)                \
  X(llama_free)                           \
  X(llama_model_get_vocab)                \
  X(llama_model_n_layer)                  \
  X(llama_model_n_head)                   \
  X(llama_model_n_head_kv)                \
  X(llama_model_n_embd)                   \
  X(llama_vocab_n_tokens)                 \
  X(llama_model_n_ctx_train)              \
  X(llama_model_n_swa)                    \
  X(llama_model_desc)                     \
  X(llama_model_size)                     \
  X(llama_model_n_params)                 \
  X(llama_model_chat_template)            \
  X(llama_model_meta_val_str)             \
  X(llama_model_has_encoder)              \
  X(llama_model_has_decoder)              \
  X(llama_n_ctx)                          \
  X(llama_n_batch)                        \
  X(llama_get_memory)                     \
  X(llama_memory_clear)                   \
  X(llama_memory_seq_rm)                  \
  X(llama_memory_seq_pos_min)             \
  X(llama_memory_seq_pos_max)             \
  X(llama_batch_get_one)                  \
  X(llama_decode)                         \
  X(llama_set_n_threads)                  \
  X(llama_set_abort_callback)             \
  X(llama_tokenize)                       \
  X(llama_token_to_piece)                 \
  X(llama_vocab_is_eog)                   \
  X(llama_vocab_get_attr)                 \
  X(llama_chat_apply_template)            \
  X(llama_sampler_chain_init)             \
  X(llama_sampler_chain_add)              \
  X(llama_sampler_init_greedy)            \
  X(llama_sampler_init_dist)              \
  X(llama_sampler_init_top_k)             \
  X(llama_sampler_init_top_p)             \
  X(llama_sampler_init_temp)              \
  X(llama_sampler_sample)                 \
  X(llama_sampler_free)                   \
  X(ggml_backend_load_all_from_path)      \
  X(ggml_backend_reg_by_name)             \
  X(ggml_backend_reg_count)               \
  X(ggml_backend_reg_dev_count)           \
  X(ggml_backend_dev_count)               \
  X(ggml_backend_dev_get_props)           \
  X(ggml_backend_dev_get)                 \
  X(ggml_backend_dev_name)                \
  X(ggml_backend_dev_description)         \
  X(ggml_backend_dev_type)                \
  X(ggml_backend_dev_memory)              \
  X(ggml_commit)                          \
  X(ggml_backend_reg_get_proc_address)    \
  X(ggml_threadpool_params_default)       \
  X(llama_attach_threadpool)

struct LlamaApi
{
#define SCORE_GGUF_DECLARE(name) decltype(&::name) name{};
  SCORE_GGUF_LLAMA_FUNCTIONS(SCORE_GGUF_DECLARE)
#undef SCORE_GGUF_DECLARE

  // The CPU backend's thread pools: from the backend module itself, through
  // its registry (ggml_backend_reg_get_proc_address), once it is loaded.
  // Null if it does not have them: ggml then starts threads for each
  // computation.
  decltype(&::ggml_threadpool_new) ggml_threadpool_new{};
  decltype(&::ggml_threadpool_free) ggml_threadpool_free{};
};
}
