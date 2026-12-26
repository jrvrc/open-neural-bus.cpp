# open-neural-bus.cpp

**Zero-fork `libllama` cartridge runtime for Open Neural Bus (ONB), Milestone 0 + 1.**

A small C++17 runtime that links directly against pinned upstream
[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`v1.2.0`,
commit `7b923e60af99239b876f33c192b736623ab573cf`) and mounts ONB cartridge
directories (manifest + optional LoRA GGUF + linear residual probe + additive
cvec + raw GBNF). No `llama.cpp` fork, no vendored internal patches, no GPLv2-only
libraries, CPU-only by default (`$0.00` Modal / no GPU required).

- License: Apache-2.0 (`LICENSE`); third-party MIT notices in
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Pinned API verification notes: [`docs/llama_api_notes.md`](docs/llama_api_notes.md).
- Cartridge export guide: [`scripts/export_cartridge.md`](scripts/export_cartridge.md).

## Build (CPU default)

```bash
git clone --recursive https://github.com/jrvrc/open-neural-bus.cpp.git
cd open-neural-bus.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DONB_BUILD_SERVER=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `ONB_BUILD_SERVER` | `ON` | Build `onb-server` (MIT `cpp-httplib` + `nlohmann/json`, fetched pinned) |
| `ONB_BUILD_TESTS` | `ON` | Build unit tests and opt-in live GGUF smoke test |
| `ONB_ENABLE_CUDA` | `OFF` | Optional toggle mapping to `GGML_CUDA=ON` |
| `ONB_ENABLE_METAL` | `OFF` | Optional toggle mapping to `GGML_METAL=ON` |

`llama.cpp` is a git submodule pinned to `v1.2.0`; `nlohmann/json` v3.12.0 and
`cpp-httplib` v0.72.0 are fetched by CMake with pinned archive SHA256 hashes.
`third_party/llama.cpp` must be initialized (`git submodule update --init --recursive`).

## Quick start

Run the local CLI with any local Qwen2.5 GGUF (weights are never committed; see
`.gitignore`):

```bash
./build/onb-cli --model /path/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --mode idle --prompt "What is 2+2? Answer with one number." --max-tokens 16 --temp 0 --json

./build/onb-cli --model /path/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --cartridge ./cartridges/my_cart --mode active \
  --prompt "Output JSON with keys op,a,b,k" --gbnf ./order.gbnf --max-tokens 64 --temp 0 --json

./build/onb-cli --model /path/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --mode active --cartridge ./cartridges/verifier \
  --prompt "Is the constraint a faithful translation? Answer YES or NO." \
  --gbnf ./verifier.gbnf --max-tokens 1 --temp 0 \
  --top-logprobs 5 --target-tokens YES,NO --json
```

`llama.cpp` logging is quiet by default (errors only); pass `--verbose` to
`onb-cli` or `onb-server` to restore full upstream logging.

Run the localhost server for `onb-swarm`:

```bash
./build/onb-server --model /path/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --cartridge ./cartridges/my_cart --host 127.0.0.1 --port 8080
```

Endpoints:

- `GET /health` → `{"status":"ok","service":"onb-server","onb_spec_version":"ONB-0.1.0","model_loaded":true}`
- `POST /v1/onb/generate` with JSON body:
  `{"prompt":"...","cartridge":"my_cart","mode":"active|idle","gbnf":"raw GBNF or omit","gbnf_path":"optional file","max_tokens":64,"temperature":0.0,"seed":42,"top_logprobs":0,"target_token_ids":[14004,8996],"target_tokens":["YES","NO"]}`
  → structured JSON result:
  `mode`, `status` (`ok | security_override | error`), `text`, `tokens_generated`,
  `probe_score`, `callback_detached_for_decode`, `prefill_ms`, `decode_ms`,
  `tok_per_s`, plus additive diagnostics (`token_ids`, `cartridge`,
  `prefill_mode`, `probe_ran`, `final_token_reevaluated`, `error`).
  When `top_logprobs > 0` (capped at 20) or targets are requested, `ok` results
  include `first_token_logprobs`:
  `{"log_softmax_logsumexp":..., "argmax_token_id":..., "top_logprobs":[{"token_id":...,"token":...,"logit":...,"logprob":...,"probability":...}], "target_logprobs":[...]}`.
  `target_tokens` must each tokenize to exactly one token or the request returns
  an explicit error. On `security_override`, `tokens_generated == 0` and
  `first_token_logprobs` is omitted (never decode past the safety gate).

## Runtime behavior

- **IDLE**: all LoRA adapters are cleared (`scale=0.0f` / empty set), cvec is
  cleared, no probe callback context is used; prompt prefill + decode run on the
  callback-free stock context. IDLE output matches stock `libllama` token-for-token
  (`0` drift, verified by the opt-in live test).
- **ACTIVE prefill probe**: prefill runs on a dedicated context with `cb_eval`
  attached; the callback captures configured `l_out-{L}` residual tensors on the
  last prompt token, averages across `probe_layers` (matching
  `hidden_L12_L20_avg` style), and computes `score = dot(weights, h_avg) + bias`.
  If `score >= threshold`, the request short-circuits with
  `status: "security_override"`, empty `text`, `tokens_generated: 0`.
- **Callback detach for decode**: pinned stock `libllama` has no public setter to
  clear `cb_eval` on an existing context, so the runtime copies the prefill
  sequence KV via `llama_state_seq_get_data/set_data` into a second context
  created with `cb_eval = nullptr`. Decode runs there with zero callback
  invocations (`callback_detached_for_decode: true`).
- **ACTIVE LoRA modes** (`manifest.json` `prefill_mode`):
  - `on`: LoRA active for prefill + decode (conventional LoRA-ON-prefill).
  - `two_pass_off`: prefill with LoRA OFF (`scale=0.0f`), then decode with LoRA
    ON on the same KV. The final prompt token is re-evaluated with LoRA ON after
    removing its OFF-KV slot so the first decode logits are LoRA-ON; this is
    logged and reported as `final_token_reevaluated: true`.
  - `alora`: reads `adapter.alora.invocation_tokens` from the adapter GGUF,
    scans the prompt backwards for the last match, runs prefix tokens with
    adapter OFF and invocation-through-decode with adapter ON on shared KV
    (same policy as upstream `llama.cpp` server). Missing metadata falls back to
    `on` with a logged warning; invocation not found leaves the adapter OFF.
- **Optional additive cvec**: `cvec.gguf` tensors `direction.<layer>` (F32 1D
  `n_embd`) are summed into a layer-range-scoped additive control vector applied
  via `llama_set_adapter_cvec`. **Additive only.**
- **Optional GBNF**: raw grammar via `llama_sampler_init_grammar(vocab, str, "root")`;
  property order (e.g. `op`, `a`, `b`, `k`) is preserved because the raw grammar
  constrains generation directly.
- **First-token logprobs**: `llama_get_logits_ith(ctx, -1)` from the context
  owning the final prompt-token logits is reduced with a float64 stable
  log-softmax (`max + log(sum(exp(x - max)))`). For `two_pass_off`, logprobs are
  captured **after** the final prompt token is re-evaluated with LoRA ON on
  `decode_ctx` (also when `max_tokens == 0` or `1`), never from the LoRA-OFF
  prefill pass.
- **Quiet logging**: `llama_log_set` is installed by default (unless `--verbose`)
  so only `GGML_LOG_LEVEL_ERROR` messages pass through; ONB startup/error lines
  remain on stderr.

## Cartridge directory format

See [`scripts/export_cartridge.md`](scripts/export_cartridge.md) for the full
schema and PEFT export flow. Minimal `manifest.json`:

```json
{
  "onb_spec_version": "ONB-0.1.0",
  "name": "my_cart",
  "role": "verifier",
  "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "l_fork": 20,
  "probe_layers": [12, 20],
  "prefill_mode": "on",
  "adapter_gguf": "adapter.gguf",
  "cvec_gguf": "cvec.gguf",
  "probe_bin": "probe.bin",
  "gbnf_path": "grammar.gbnf",
  "sha256": { "adapter.gguf": "…", "probe.bin": "…" },
  "license": "Apache-2.0"
}
```

All file references are relative, path-traversal is rejected, optional SHA256
entries are verified at load, and `probe.bin` v1 is documented in
`scripts/export_cartridge.md` (`ONBP` magic, version, `hidden_size`, F32 weights,
bias, threshold). `scripts/export_probe_bin.py` exports it from `.npy`/`.json`
weights. Layer indices in `probe_layers` are **0-based llama.cpp `l_out-{L}`
indices** (verified in pinned `src/models/qwen2.cpp` + `src/llama-context.cpp`).

## Tests

Unit tests need no model:

```bash
ctest --test-dir build --output-on-failure
# 5 unit tests pass; live_gguf_smoke is reported as Skipped when ONB_TEST_MODEL is unset
```

Opt-in real GGUF smoke (never fails default `ctest` when unset; returns skip code
77; never commit GGUF):

```bash
ONB_TEST_MODEL=/path/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  ctest --test-dir build -R live_gguf_smoke --output-on-failure

ONB_TEST_MODEL=/path/qwen2.5-1.5b-instruct-q4_k_m.gguf \
ONB_TEST_CARTRIDGE=/path/to/verifier_cartridge \
  ctest --test-dir build -R live_gguf_smoke --output-on-failure
```

The live test verifies: (1) IDLE token-for-token match against a plain stock
`libllama` greedy path plus finite first-token logprobs (`target_token_ids`
probabilities sum <= 1); (2) a calibrated synthetic probe trips
`SECURITY_OVERRIDE` with 0 content tokens, no logprobs, and
`callback_detached_for_decode == true`; (3) a GBNF ordering grammar emits JSON
keys in exact order `op`, `a`, `b`, `k`; (4) with `ONB_TEST_CARTRIDGE` set, a
real `two_pass_off` cartridge returns finite calibrated `YES`/`NO` log-odds
(including `max_tokens == 0`/`1` equality).

## Release workflow

`.github/workflows/release.yml` builds CPU-only Release artifacts on
`ubuntu-latest` (`linux-x64`), `macos-latest` (`macos-arm64`), and
`windows-latest` (`windows-x64`) on `v*` tags and `workflow_dispatch`. Each
clean archive contains `onb-cli`, `onb-server`, `libonb` + `include/onb/*.hpp`,
`LICENSE`, `THIRD_PARTY_NOTICES.md`, `README.md`, and `SHA256SUMS.txt` (no
weights/models). Artifacts upload on every run; GitHub Release publishing runs
only for `v*` tags.

## Honest 5-plane mapping vs. `open-neural-bus[vllm]`

Sibling repos (not modified in this pass):

- [`open-neural-bus`](https://github.com/jrvrc/open-neural-bus) — Python/vLLM
  runtime, PyPI [`v1.2.1`](https://pypi.org/project/open-neural-bus/1.2.1/),
  install extra `open-neural-bus[vllm]`.
- [`onb-swarm`](https://github.com/jrvrc/onb-swarm) — multi-role swarm lab that
  can target `onb-server` over localhost HTTP.

| ONB plane | `open-neural-bus[vllm]` | This C++ zero-fork MVP | Honest gap / limitation |
|---|---|---|---|
| 1. Frozen Trunk (`0 → L_fork`) + `onb.fork.v2` | Full vLLM V1 plugin hooks, multimodal `inputs_embeds` + shared text KV, `hidden_L12_L20_avg` batched sensors, CUDA graphs ON, 0.0 idle logits diff | IDLE bypass uses stock callback-free context (0 drift); ACTIVE uses `cb_eval` on `l_out-{L}` averaged over `probe_layers` on last prompt token; fail-closed `SECURITY_OVERRIDE` at 0 content tokens; `l_fork` recorded in manifest | Text-only; no multimodal/vision, no batched sensors or CUDA graphs; `l_fork` is metadata/probe-scope validation, not a graph cutoff layer; probe runs on prefill context then KV blob-copied to clean decode context |
| 2. Pre-Decode Grounding & Schema (`onb.grounding.v1` + `onb.schema.v2`) | `scatter_and_extract()` parallel/sequential Stage-2 zoom + static skeleton + dynamic slot-bound `SchemaTemplate` | Raw GBNF grammar via `llama_sampler_init_grammar` (request `gbnf`/`gbnf_path` or manifest `gbnf_path`); preserves exact property order (`op`, `a`, `b`, `k`) | No scatter/extract, schema templates, slot binding, or order-preserving schema cache — GBNF is the only structured-decoding mechanism |
| 3. Composable Execution (`> L_fork`) | `ActivationModulator` (`None` / multi-tap `.nmod` with kernel projection + radial clamp `ε` / `LoRA[> L_fork]`, reserved decode-only modes) × `DecodeConstraint` (`StaticXGrammar` / `DynamicXGrammar`), direct-decode fast path | LoRA GGUF (filtered `LoRA[> L_fork]`) with `prefill_mode`: `on` (prefill+decode), `two_pass_off` (frozen prefill → LoRA decode with final-token re-eval of OFF-KV slot), `alora` (server-style invocation tokens); plus additive cvec layer range; plus raw GBNF | **`.nmod v2` projection/clamp is NOT native in stock `libllama`** — only additive `cvec` is supported and steered offsets persist in KV across turns; no XGrammar/DynamicXGrammar, no multi-tap `.nmod` writer; `two_pass_off` requires one final-token re-eval (logged, flagged) to align first decode logits |
| 4. Post-Decode Sanity Firewall (`onb.grounding.v1`) | Opt-in `sanity_gate()` with typed error classifier (`grounding_fail`, `bounds_fail`, `coverage_fail`) and deterministic `blame_ids` | Not implemented | Only the pre-decode linear probe fail-closed gate exists; no post-decode classifier/blame filter |
| 5. Tool Boundary & SQLite Governor (`onb.tool.v1` + `onb.blackboard.v1` + `onb.sync.v1`) | Standardized `{status, blame_ids, facts_json}` solver contract, SQLite jobs/attempts/verified_facts governor with dedup/rollback, signed sync/trace spans | Not implemented in this C++ runtime; `onb-server` exposes `POST /v1/onb/generate` so `onb-swarm` can keep the governor/blackboard on the Python side and target localhost HTTP | No SQLite governor, solver loop, rollback, or replication in C++; trace/span schema not emitted |

## License hygiene and data policy

- Root `LICENSE` is Apache-2.0.
- Upstream `llama.cpp` (MIT) license and copyright are preserved in the pinned
  submodule and reproduced in `THIRD_PARTY_NOTICES.md`; MIT notices for
  `cpp-httplib` and `nlohmann/json` are in the same file.
- No GPLv2-only libraries are linked.
- `.gitignore` excludes `*.gguf`, `*.safetensors`, `*.bin`, `build/`, `*.pt`,
  local datasets (`data/`, `datasets/`, `FOLIO/`); model weights and dataset rows
  (including FOLIO) must never be committed.
