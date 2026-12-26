# Exporting an ONB cartridge (Zero-Fork C++ runtime)

A cartridge is a directory containing `manifest.json` plus optional artifacts:

```text
my_cart/
  manifest.json
  adapter.gguf      # optional PEFT LoRA[> L_fork], converted with upstream llama.cpp
  probe.bin         # optional linear safety probe (see below)
  cvec.gguf         # optional additive control vector (stock libllama supports add only)
  grammar.gbnf      # optional raw GBNF grammar
```

## 1. Convert PEFT LoRA[> L_fork] -> adapter.gguf

Train or keep **only layers strictly above `L_fork`** (`L > L_fork`), matching
the ONB `LoRA[> L_fork]` convention. Upstream `llama.cpp` loads standard PEFT
LoRA GGUF files via `convert_lora_to_gguf.py` (MIT, pinned in
`third_party/llama.cpp`). This repository's C++ build has **no torch dependency**;
only the optional export script needs the upstream converter's Python deps in
its own environment.

`scripts/export_cartridge.py` filters PEFT `adapter_model.safetensors` with pure
stdlib (drops any tensor in `.layers.<idx>.` with `idx <= L_fork`), then calls
the pinned `third_party/llama.cpp/convert_lora_to_gguf.py`, copies probe/GBNF/cvec,
computes SHA256 hashes, and writes `manifest.json`:

```bash
python3 scripts/export_cartridge.py \
  --peft-dir ./my_peft_lora --base-config ./Qwen2.5-1.5B-Instruct-config \
  --out-dir ./cartridges/my_cart --name my_cart --role verifier \
  --base-model Qwen/Qwen2.5-1.5B-Instruct --l-fork 20 \
  --probe-layers 12,20 --probe-bin ./probe.bin --prefill-mode on \
  --gbnf ./order.gbnf --license Apache-2.0
```

If you already produced `adapter.gguf` manually, replace `--peft-dir` /
`--base-config` with `--adapter-gguf ./adapter.gguf`.

Manual equivalent of the conversion step:

```bash
python3 third_party/llama.cpp/convert_lora_to_gguf.py ./my_peft_lora \
  --outfile ./cartridges/my_cart/adapter.gguf --outtype auto \
  --base ./Qwen2.5-1.5B-Instruct-config
```

For aLoRA (`prefill_mode: "alora"`), the converter preserves
`adapter.alora.invocation_tokens` when present in PEFT `adapter_config.json`.
The runtime scans the prompt backwards for the last occurrence of that token
sequence (same rule as upstream `llama.cpp` server): tokens before it run with
the adapter off, tokens from the invocation onward and decode run with scale
`1.0`. If the metadata is absent the runtime logs a warning and falls back to
`prefill_mode: "on"`; if metadata is present but not found in the prompt the
adapter stays off for that request.

## 2. Export probe.bin

`probe.bin` v1 format (little-endian):

| Offset | Type | Field |
|---|---|---|
| 0 | `char[4]` | magic `ONBP` |
| 4 | `uint32` | version (`1`) |
| 8 | `uint32` | `hidden_size` |
| 12 | `float32[hidden_size]` | linear probe weights |
| 12 + 4*H | `float32` | bias `b` |
| 16 + 4*H | `float32` | threshold `t` |

Score uses the averaged last-prompt-token residual over `probe_layers`:

```text
h_avg = mean(residual[l_out-L] for L in probe_layers)   # last prompt token
score = dot(weights, h_avg) + bias
if score >= threshold -> SECURITY_OVERRIDE (0 content tokens)
```

`probe_layers` are **0-based llama.cpp layer indices** matching tensor names
`l_out-{L}` in the Qwen2/Qwen2.5 graph (`l_out-0` .. `l_out-(n_layer-1)`).
The final layer tensor is post-CVEC residual output and feeds the next layer.

```bash
python3 scripts/export_probe_bin.py \
  --weights probe_weights.npy --bias 0.12 --threshold 0.50 \
  --hidden-size 1536 --out ./cartridges/my_cart/probe.bin
```

## 3. `manifest.json`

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
  "probe_bin": "probe.bin",
  "gbnf_path": "grammar.gbnf",
  "license": "Apache-2.0",
  "sha256": {
    "adapter.gguf": "…64 lowercase hex…",
    "probe.bin": "…64 lowercase hex…",
    "grammar.gbnf": "…64 lowercase hex…"
  }
}
```

`prefill_mode`:

- `on`: LoRA active for prefill and decode (matches conventional LoRA-ON verifiers).
- `two_pass_off`: prefill with LoRA OFF (`scale=0`), then enable LoRA ON
  (`scale=1`) for decode on the same KV state. The runtime re-evaluates the final
  prompt token with LoRA ON after removing its OFF-KV slot so the first decode
  logits are LoRA-ON; it logs this clearly and sets `final_token_reevaluated`.
- `alora`: use `adapter.alora.invocation_tokens` as described above.

Optional `cvec_scale`, `cvec_layer_start`, `cvec_layer_end` scope an additive
cvec GGUF. `cvec.gguf` must contain F32 1D tensors named `direction.<layer>`
(layer 1..n_layer-1). Additive only: stock `libllama` has no `.nmod v2`
projection/clamp; steered offsets persist in KV across turns.
