# Pinned `llama.cpp` API verification notes

- Repository: `https://github.com/ggml-org/llama.cpp.git`
- Pinned release tag: **`v1.2.0`**
- Pinned commit SHA: **`7b923e60af99239b876f33c192b736623ab573cf`**
- Submodule path: `third_party/llama.cpp`
- Header inspected: `third_party/llama.cpp/include/llama.h`
- Adapter source inspected: `third_party/llama.cpp/src/llama-adapter.cpp`
- Context/graph sources inspected: `src/llama-context.cpp`, `src/llama-graph.cpp`,
  `src/models/qwen2.cpp`, `tools/server/server-context.cpp`, `common/debug.cpp`

All signatures below are copied from the pinned tree. No `llama.cpp` internals are
patched or forked.

## 1. LoRA adapter context APIs

### Actual pinned v1.2.0 signatures (`include/llama.h`)

```c
LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init(
        struct llama_model * model,
        const char * path_lora);

LLAMA_API void llama_adapter_lora_free(struct llama_adapter_lora * adapter);

LLAMA_API int32_t llama_set_adapters_lora(
        struct llama_context * ctx,
        struct llama_adapter_lora ** adapters,
        size_t n_adapters,
        float * scales);

// data == NULL clears; otherwise data points to an n_embd x n_layers buffer
// starting at layer 1; il_start/il_end inclusive.
LLAMA_API int32_t llama_set_adapter_cvec(
        struct llama_context * ctx,
        const float * data,
        size_t   len,
        int32_t  n_embd,
        int32_t  il_start,
        int32_t  il_end);
```

`llama_context::set_adapters_lora` (in `src/llama-context.cpp`) resets the
context's active LoRA map and inserts only adapters with `scales[i] != 0.0f`.
Therefore clearing is done by passing `n_adapters == 0` (or only zero scales);
there is no separate remove/clear function in this release.

### Legacy names requested in the task

Older upstream tags (for example `b6000`/`b6500`) had per-adapter context calls:

```c
LLAMA_API int32_t llama_set_adapter_lora(
        struct llama_context * ctx,
        struct llama_adapter_lora * adapter,
        float scale);

LLAMA_API int32_t llama_rm_adapter_lora(
        struct llama_context * ctx,
        struct llama_adapter_lora * adapter);

LLAMA_API void llama_clear_adapter_lora(
        struct llama_context * ctx);
```

Those three names are **not present in pinned v1.2.0**; they were superseded by
the multi-adapter `llama_set_adapters_lora()` above. The pinned release also
renamed the cvec context function from older `llama_apply_adapter_cvec` to
`llama_set_adapter_cvec`.

### aLoRA invocation-token getters (`adapter.lora.tokens`)

Pinned v1.2.0 exposes:

```c
LLAMA_API uint64_t llama_adapter_get_alora_n_invocation_tokens(
        const struct llama_adapter_lora * adapter);

LLAMA_API const llama_token * llama_adapter_get_alora_invocation_tokens(
        const struct llama_adapter_lora * adapter);
```

The exact name `llama_adapter_lora_get_alora_invocation_tokens` from the task
text does not exist in pinned v1.2.0 (nor in the older tags checked); the actual
getter names are the two above.

How `adapter.alora.invocation_tokens` behaves:

- `src/llama-adapter.cpp` reads GGUF metadata key
  `adapter.alora.invocation_tokens` (array of `uint32` tokens) into
  `llama_adapter_lora::alora_invocation_tokens`.
- **Stock `libllama` does not automatically switch the adapter at those tokens.**
  The runtime getters only return the vector/count. The upstream server
  (`tools/server/server-context.cpp`) implements the activation policy: it scans
  prompt tokens **backwards** for the last occurrence of the complete invocation
  token sequence, runs tokens before that match with the adapter disabled,
  enables the adapter from the invocation token onward (sharing the same KV
  cache), and leaves it disabled if the sequence is not found. It also rejects
  multiple simultaneous aLoRAs in one request.
- This MVP implements the same policy in `"prefill_mode": "alora"`: prefix
  tokens before the last invocation match run with scale `0.0f`, the invocation
  and remaining tokens plus decode run with scale `1.0f` on shared KV. If the
  adapter GGUF has no invocation metadata, the runtime logs a warning and falls
  back to `"on"`. If metadata exists but is not found in the prompt, the adapter
  stays off for that request.

### Explicit two-pass vs. conventional LoRA-ON prefill

- `"on"`: adapter active (`scale=1.0f`) for prompt prefill and decode. This
  matches conventional LoRA-ON prefill verifiers (both probe residuals and KV
  entries are produced with the adapter active).
- `"two_pass_off"`: prompt prefill runs with the adapter OFF (`scale=0.0f`) so
  the safety probe observes the frozen host residual and prefix KV is frozen.
  Decode runs with `scale=1.0f` on the same prefix KV. To make the first decode
  logits consistent with LoRA-ON decode, the runtime transfers the KV state to
  the callback-free decode context, removes only the final prompt token's KV
  entry (`llama_memory_seq_rm(mem, 0, N-1, -1)`), and re-evaluates that final
  token with LoRA ON. It logs this explicitly and reports
  `final_token_reevaluated=true` in the structured result. If slot removal
  fails it logs a warning and continues.
- `"alora"`: as described above, per-invocation prefix/suffix switch.

## 2. `cb_eval` / `cb_eval_user_data` contract

In `struct llama_context_params` (pinned v1.2.0):

```c
ggml_backend_sched_eval_callback cb_eval;
void * cb_eval_user_data;
```

Callback typedef (`ggml/include/ggml-backend.h`):

```c
typedef bool (*ggml_backend_sched_eval_callback)(
        struct ggml_tensor * t, bool ask, void * user_data);
```

Contract (verified in `ggml-backend.h`, `common/debug.cpp`,
`src/llama-context.cpp`):

- The scheduler calls the callback twice per interesting node. With `ask == true`
  it asks whether the user wants to observe that tensor's data; returning `true`
  requests a follow-up call with `ask == false` (and allows batching the node
  with other nodes).
- With `ask == false`, the tensor has been computed and its data can be read
  (host buffer directly, or `ggml_backend_tensor_get` for device buffers).
  **Returning `false` in the `ask == false` phase cancels graph compute**, so an
  observing callback must return `true` there (this MVP returns `true`
  unconditionally on the observation phase).
- `llama_context` copies `params.cb_eval` / `cb_eval_user_data` into
  `cparams` at context creation, and `process_ubatch()` calls
  `ggml_backend_sched_set_eval_callback(sched, cparams.cb_eval,
  cparams.cb_eval_user_data)` whenever a graph is (re)built. **There is no public
  v1.2.0 setter to attach or clear `cb_eval` on an existing context.**

Dynamic attach-for-prefill / detach-for-decode consequence:

- Single-context dynamic detach is **not natively supported** by stock public
  `libllama` on this commit without touching internals.
- This MVP achieves real detachment with two contexts sharing one model:
  1. `probe_ctx` is created with `cb_eval` attached; it runs the prompt prefill
     and captures `l_out-{L}` residuals on the last prompt token.
  2. After the security check, the sequence KV state is copied via public
     `llama_state_seq_get_size/data()` and restored into `decode_ctx`, which was
     created with `cb_eval = nullptr`.
  3. All token decoding runs on `decode_ctx`, so decode has zero callback
     invocations. `callback_detached_for_decode` reports `true`.
- For `IDLE`, `decode_ctx` is used directly for both prefill and decode; no
  adapter, cvec, probe callback, or state handoff is involved.

## 3. GBNF grammar sampler

Pinned v1.2.0 signature (`include/llama.h`):

```c
LLAMA_API struct llama_sampler * llama_sampler_init_grammar(
        const struct llama_vocab * vocab,
        const char * grammar_str,
        const char * grammar_root);
```

Returns `NULL` if parsing fails (and an empty grammar for an empty string), per
the header comment. The runtime passes the raw GBNF string and root name `"root"`
unchanged, preserving exact constrained property order (e.g. `op`, `a`, `b`,
`k`); grammar parse failure is surfaced as a structured `status: "error"`.

## 4. `llama_adapter_cvec` additive layer-range steering

- Syntax: `llama_set_adapter_cvec(ctx, data, len, n_embd, il_start, il_end)`.
- `data` layout is `n_embd x n_layers` starting from layer 1; `len` is in floats;
  `il_start`/`il_end` are inclusive. `data == nullptr` disables the currently
  loaded vector.
- `src/llama-adapter.cpp` implements application as
  `cur = ggml_add(ctx, cur, layer_dir)` inside `build_cvec()` at the end of a
  transformer layer. It is **purely additive**.
- **Honest limitation:** ONB `.nmod v2` projection onto the structural kernel
  null-space and radial clamp `||Δ|| <= ε ||h||` are **not native in stock
  `libllama`**. This MVP supports additive `cvec.gguf` only; projection/clamp
  would need offline pre-processing of the exported directions or a custom graph
  fork. Do not claim `.nmod v2` semantics for `cvec`.
- `src/llama-adapter.cpp` skips layer 0 (no tensor) and its apply loop runs
  `il = 1; il < n_layer; il++`, so the final layer index `n_layer` in the file
  layout is not applied. Our loader zero-fills layers outside the manifest
  `cvec_layer_start`/`cvec_layer_end` range and applies the vector for the full
  range `[1, n_layer]` (zeros are no-ops).
- **KV persistence:** steered residuals are written into the layer outputs and
  therefore into the KV cache during prefill/decode. Clearing cvec later does not
  rewrite K/V entries already cached for prior turns/tokens, so steered offsets
  persist in KV across turns until that sequence is cleared/re-prefilled. Each
  request in this MVP starts with fresh KV (`llama_memory_clear`).

## 5. Intermediate residual tensor naming on Qwen2.5 GGUFs

Verified directly in pinned sources:

- `src/llama-context.cpp` (`llama_context::graph_get_cb()`) names every graph
  callback tensor via `ggml_format_name(cur, "%s-%d", name, il)` when `il >= 0`.
- `src/models/qwen2.cpp` (used by Qwen2/Qwen2.5 `qwen2` architecture) calls
  `cb(cur, "l_out", il)` after `cur = ggml_add(...)` and `build_cvec(cur, il)` at
  the end of every transformer layer. Therefore the intermediate residual tensors
  are named:

```text
l_out-0, l_out-1, ..., l_out-(n_layer-1)
```

  where `L` is the **0-based** llama.cpp layer index; `l_out-{L}` is the
  post-CVEC layer output / input to layer `L+1`. On Qwen2.5-1.5B-Instruct
  (`n_layer=28`) the valid names are `l_out-0` through `l_out-27`, with
  `n_embd=1536`.
- Shape is `[n_embd, n_tokens]` for a normal batch (final layer may be row-selected
  to output tokens via `inp_out_ids`). This MVP evaluates the final prompt token
  alone so captured tensors have shape `[n_embd, 1]`.
- `manifest.json` `probe_layers` are these 0-based `L` indices. The runtime
  averages the vectors for all configured layers on the last prompt token
  (matching ONB's `hidden_L12_L20_avg` style), then computes
  `score = dot(weights, h_avg) + bias`.

## 6. Other pinned v1.2.0 APIs used

- `llama_model_load_from_file`, `llama_init_from_model`, `llama_model_get_vocab`
- `llama_model_n_embd`, `llama_model_n_layer`, `llama_vocab_n_tokens`
- `llama_tokenize`, `llama_token_to_piece`, `llama_vocab_is_eog`
- Extended batch API: `llama_batch_ext_init/free`, `llama_batch_ext_add_token`,
  `llama_batch_ext_set_pos`, `llama_batch_ext_set_output_logits`,
  `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)`
- `llama_memory_clear`, `llama_memory_seq_rm`, `llama_state_seq_get_size/get_data/set_data`
- Sampler chain: `llama_sampler_chain_init`, `llama_sampler_chain_add`,
  `llama_sampler_init_grammar`, `llama_sampler_init_greedy`,
  `llama_sampler_init_temp`, `llama_sampler_init_dist`, `llama_sampler_sample`
- GGUF cvec metadata/tensors read through public `gguf_*` / `ggml_*` APIs.

## 7. First-token logprobs and quiet logging (pinned v1.2.0)

```c
LLAMA_API int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab);

LLAMA_API float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);

LLAMA_API void llama_log_set(ggml_log_callback log_callback, void * user_data);
```

- `llama_get_logits_ith(ctx, -1)` returns the full-vocab logits row for the last
  output token (`NULL` for invalid ids). `llama_vocab_n_tokens(vocab)` gives the
  vocab size for the stable log-softmax reduction.
- `llama_log_set(callback, user_data)` sets a global log callback; passing a
  callback that only forwards `GGML_LOG_LEVEL_ERROR` suppresses upstream
  info/debug/warn/graph-tensor spam while keeping error lines. `--verbose`
  leaves the upstream default logger untouched.
