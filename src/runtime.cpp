#include "onb/runtime.hpp"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace onb {
namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void ensure_backend_init() {
    static std::once_flag once;
    std::call_once(once, []() { llama_backend_init(); });
}

void quiet_llama_log(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}

bool parse_l_out_layer(const char * name, int * layer_out) {
    if (!name) return false;
    static constexpr char prefix[] = "l_out-";
    const size_t plen = sizeof(prefix) - 1;
    if (std::strncmp(name, prefix, plen) != 0) return false;
    const char * p = name + plen;
    if (*p == '\0') return false;
    char * end = nullptr;
    const long value = std::strtol(p, &end, 10);
    if (end == p || *end != '\0' || value < 0 || value > 100000) return false;
    *layer_out = static_cast<int>(value);
    return true;
}

struct ProbeCaptureState {
    bool enabled = false;
    int n_embd = 0;
    std::vector<int> layers;
    std::unordered_map<int, int> layer_to_index;
    std::vector<std::vector<float>> values;
    std::vector<bool> found;

    void reset() {
        enabled = false;
        layers.clear();
        layer_to_index.clear();
        values.clear();
        found.clear();
    }

    void configure(int n_embd_in, const std::vector<int> & requested_layers) {
        reset();
        n_embd = n_embd_in;
        for (int layer : requested_layers) {
            if (layer_to_index.find(layer) == layer_to_index.end()) {
                layer_to_index[layer] = static_cast<int>(layers.size());
                layers.push_back(layer);
            }
        }
        values.resize(layers.size());
        found.assign(layers.size(), false);
    }

    static bool callback(ggml_tensor * t, bool ask, void * user_data) {
        auto * state = static_cast<ProbeCaptureState *>(user_data);
        if (!ask) {
            if (state && state->enabled && t) {
                int layer = -1;
                if (t->type == GGML_TYPE_F32 &&
                    t->ne[0] == state->n_embd && t->ne[1] >= 1 &&
                    parse_l_out_layer(t->name, &layer)) {
                    const auto it = state->layer_to_index.find(layer);
                    if (it != state->layer_to_index.end()) {
                        const size_t n = static_cast<size_t>(state->n_embd);
                        std::vector<float> col(n);
                        const size_t offset = static_cast<size_t>(t->ne[1] - 1) * static_cast<size_t>(t->nb[1]);
                        const bool host = (t->buffer == nullptr) ||
                                          ggml_backend_buffer_is_host(t->buffer);
                        if (host && t->data != nullptr) {
                            std::memcpy(col.data(),
                                        static_cast<const uint8_t *>(t->data) + offset,
                                        n * sizeof(float));
                        } else {
                            ggml_backend_tensor_get(t, col.data(), offset, n * sizeof(float));
                        }
                        const size_t idx = static_cast<size_t>(it->second);
                        state->values[idx] = std::move(col);
                        state->found[idx] = true;
                    }
                }
            }
            // Returning false here cancels graph compute in ggml's scheduler.
            return true;
        }

        if (!state || !state->enabled || !t) {
            return false;
        }
        if (t->type != GGML_TYPE_F32 || t->ne[0] != state->n_embd) {
            return false;
        }
        int layer = -1;
        if (!parse_l_out_layer(t->name, &layer)) {
            return false;
        }
        return state->layer_to_index.find(layer) != state->layer_to_index.end();
    }
};

struct LoadedCartridge {
    std::string dir;
    Manifest manifest;
    std::optional<Probe> probe;
    llama_adapter_lora * adapter = nullptr;
    // Full [n_embd * n_layer] additive control vector buffer; layer L (1-based)
    // starts at offset n_embd * (L - 1), matching llama_set_adapter_cvec().
    std::vector<float> cvec;
    std::string gbnf_text;
};

struct GgufGuard {
    gguf_context * gguf = nullptr;
    ggml_context * ggml = nullptr;
    ~GgufGuard() {
        if (gguf) gguf_free(gguf);
        if (ggml) ggml_free(ggml);
    }
};

std::vector<float> load_cvec_gguf(const std::string & path,
                                  int n_embd,
                                  int n_layer,
                                  float scale,
                                  int layer_start,
                                  int layer_end) {
    GgufGuard guard;
    gguf_init_params gp{};
    gp.no_alloc = false;
    gp.ctx = &guard.ggml;
    guard.gguf = gguf_init_from_file(path.c_str(), gp);
    if (!guard.gguf || !guard.ggml) {
        throw std::runtime_error("failed to load cvec GGUF: " + path);
    }

    const int64_t n_tensors = gguf_get_n_tensors(guard.gguf);
    if (n_tensors <= 0) {
        throw std::runtime_error("cvec GGUF has no direction tensors: " + path);
    }

    int start = std::max(1, layer_start);
    int end = (layer_end < 0) ? n_layer : layer_end;
    end = std::min(end, n_layer);

    std::vector<float> data(static_cast<size_t>(n_embd) * static_cast<size_t>(n_layer), 0.0f);
    int used = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * raw_name = gguf_get_tensor_name(guard.gguf, i);
        if (!raw_name) {
            throw std::runtime_error("cvec GGUF has null tensor name");
        }
        const std::string name(raw_name);
        static constexpr char prefix[] = "direction.";
        if (name.rfind(prefix, 0) != 0) {
            throw std::runtime_error("cvec tensor '" + name +
                                     "' does not match 'direction.<layer>'");
        }
        const std::string suffix = name.substr(sizeof(prefix) - 1);
        size_t parsed = 0;
        int layer = -1;
        try {
            layer = std::stoi(suffix, &parsed);
        } catch (...) {
            layer = -1;
        }
        if (parsed != suffix.size() || layer <= 0 || layer > n_layer) {
            throw std::runtime_error("cvec tensor '" + name + "' has invalid layer index");
        }

        ggml_tensor * tensor = ggml_get_tensor(guard.ggml, name.c_str());
        if (!tensor) {
            throw std::runtime_error("cvec tensor missing from ggml context: " + name);
        }
        if (tensor->type != GGML_TYPE_F32) {
            throw std::runtime_error("cvec tensor '" + name + "' must be F32");
        }
        if (ggml_n_dims(tensor) != 1 || tensor->ne[0] != n_embd) {
            throw std::runtime_error("cvec tensor '" + name + "' must be 1D with n_embd=" +
                                     std::to_string(n_embd));
        }
        if (layer < start || layer > end || layer >= n_layer) {
            continue; // layer 0 / last layer are never applied by llama.cpp
        }
        if (!tensor->data) {
            throw std::runtime_error("cvec tensor '" + name + "' has no host data");
        }
        const float * src = static_cast<const float *>(tensor->data);
        float * dst = data.data() + static_cast<size_t>(n_embd) * static_cast<size_t>(layer - 1);
        for (int j = 0; j < n_embd; ++j) {
            dst[j] += src[j] * scale;
        }
        used++;
    }

    if (used == 0) {
        throw std::runtime_error("cvec GGUF has no direction tensors in active layer range");
    }
    return data;
}

void set_cvec(llama_context * ctx,
              const std::vector<float> & data,
              int n_embd,
              int n_layer) {
    const float * ptr = data.empty() ? nullptr : data.data();
    const int rc = llama_set_adapter_cvec(ctx, ptr, data.size(), n_embd, 1, n_layer);
    if (rc != 0) {
        throw std::runtime_error("llama_set_adapter_cvec failed");
    }
}

void set_loras(llama_context * ctx,
               const std::vector<LoadedCartridge *> & cartridges,
               float scale) {
    llama_adapter_lora * dummy_adapter = nullptr;
    float dummy_scale = 0.0f;

    if (scale == 0.0f) {
        (void) llama_set_adapters_lora(ctx, &dummy_adapter, 0, &dummy_scale);
        return;
    }

    std::vector<llama_adapter_lora *> adapters;
    std::vector<float> scales;
    for (LoadedCartridge * c : cartridges) {
        if (c && c->adapter) {
            adapters.push_back(c->adapter);
            scales.push_back(scale);
        }
    }
    if (adapters.empty()) {
        (void) llama_set_adapters_lora(ctx, &dummy_adapter, 0, &dummy_scale);
        return;
    }
    const int rc = llama_set_adapters_lora(ctx, adapters.data(), adapters.size(), scales.data());
    if (rc != 0) {
        throw std::runtime_error("llama_set_adapters_lora failed");
    }
}

llama_token tokenize_single_token(const llama_vocab * vocab,
                                  const std::string & text) {
    int32_t needed = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                    nullptr, 0, false, true);
    if (needed < 0) needed = -needed;
    if (needed != 1) {
        throw std::runtime_error("target token '" + text +
                                 "' must tokenize to exactly 1 token (got " +
                                 std::to_string(needed) + ")");
    }
    llama_token token = 0;
    const int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                     &token, 1, false, true);
    if (n != 1) {
        throw std::runtime_error("target token '" + text + "' failed single-token tokenization");
    }
    return token;
}

std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab,
                                         const std::string & text) {
    int32_t needed = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                    nullptr, 0, true, true);
    if (needed < 0) {
        needed = -needed;
    }
    if (needed == 0) {
        return {};
    }
    std::vector<llama_token> tokens(static_cast<size_t>(needed));
    int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    }
    if (n < 0) {
        throw std::runtime_error("llama_tokenize failed");
    }
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

void decode_range(llama_context * ctx,
                  const std::vector<llama_token> & tokens,
                  int begin,
                  int end,
                  int start_pos,
                  bool want_logits_last) {
    if (begin >= end) return;
    std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("llama_batch_ext_init failed");
    }
    for (int i = begin; i < end; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[static_cast<size_t>(i)]);
        if (idx < 0) {
            throw std::runtime_error("llama_batch_ext_add_token failed: " + std::to_string(idx));
        }
        llama_pos pos = static_cast<llama_pos>(start_pos + (i - begin));
        if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
            throw std::runtime_error("llama_batch_ext_set_pos failed");
        }
        const bool output = want_logits_last && (i == end - 1);
        if (!llama_batch_ext_set_output_logits(batch.get(), idx, output)) {
            throw std::runtime_error("llama_batch_ext_set_output_logits failed");
        }
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
        throw std::runtime_error("llama_process(decode) failed with code " + std::to_string(rc));
    }
}

void decode_prompt_range(llama_context * ctx,
                         const std::vector<llama_token> & tokens,
                         int begin,
                         int end,
                         bool want_logits_last) {
    if (begin >= end) return;
    const int chunk = std::max(1, static_cast<int>(llama_n_batch(ctx)));
    for (int pos = begin; pos < end; pos += chunk) {
        const int stop = std::min(end, pos + chunk);
        decode_range(ctx, tokens, pos, stop, pos, want_logits_last);
    }
}

std::string token_to_piece_string(const llama_vocab * vocab, llama_token token) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, token, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
    if (n >= 0) {
        return std::string(buf, static_cast<size_t>(n));
    }
    std::string out(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(vocab, token, out.data(), static_cast<int32_t>(out.size()), 0, false);
    if (n < 0) return {};
    out.resize(static_cast<size_t>(n));
    return out;
}

int find_last_subsequence(const std::vector<llama_token> & haystack,
                          const llama_token * needle,
                          size_t needle_len) {
    if (!needle || needle_len == 0 || needle_len > haystack.size()) return -1;
    int match_idx = static_cast<int>(needle_len) - 1;
    for (int i = static_cast<int>(haystack.size()) - 1; i >= 0; --i) {
        if (haystack[static_cast<size_t>(i)] == needle[match_idx]) {
            if (match_idx == 0) {
                return i;
            }
            --match_idx;
        } else {
            match_idx = static_cast<int>(needle_len) - 1;
        }
    }
    return -1;
}

std::string join_names(const std::vector<LoadedCartridge *> & selected) {
    std::string out;
    for (size_t i = 0; i < selected.size(); ++i) {
        if (i) out += ",";
        out += selected[i]->manifest.name;
    }
    return out;
}

} // namespace

void configure_llama_logging(bool verbose) {
    if (!verbose) {
        llama_log_set(&quiet_llama_log, nullptr);
    }
}

struct Runtime::Impl {
    RuntimeConfig config;
    llama_model * model = nullptr;
    llama_context * probe_ctx = nullptr;
    llama_context * decode_ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_embd = 0;
    int n_layer = 0;
    int n_vocab = 0;
    uint32_t ctx_size = 0;
    ProbeCaptureState capture;
    std::vector<LoadedCartridge> cartridges;
    std::vector<CartridgeInfo> infos;

    ~Impl() {
        if (probe_ctx) llama_free(probe_ctx);
        if (decode_ctx) llama_free(decode_ctx);
        for (auto & c : cartridges) {
            if (c.adapter) {
                llama_adapter_lora_free(c.adapter);
                c.adapter = nullptr;
            }
        }
        if (model) llama_model_free(model);
    }
};

Runtime::Runtime(const RuntimeConfig & config) : impl_(std::make_unique<Impl>()) {
    impl_->config = config;
    if (config.model_path.empty()) {
        throw std::runtime_error("Runtime: model_path must not be empty");
    }
    if (!fs::exists(config.model_path)) {
        throw std::runtime_error("Runtime: model file not found: " + config.model_path);
    }

    ensure_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = config.n_gpu_layers;
    impl_->model = llama_model_load_from_file(config.model_path.c_str(), mparams);
    if (!impl_->model) {
        throw std::runtime_error("Runtime: failed to load model: " + config.model_path);
    }
    impl_->vocab = llama_model_get_vocab(impl_->model);
    impl_->n_embd = llama_model_n_embd(impl_->model);
    impl_->n_layer = llama_model_n_layer(impl_->model);
    impl_->n_vocab = llama_vocab_n_tokens(impl_->vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = config.n_ctx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.no_perf = true;
    if (config.n_threads > 0) {
        cparams.n_threads = config.n_threads;
        cparams.n_threads_batch = config.n_threads;
    }

    // Probe context: cb_eval attached for prefill residual capture.
    cparams.cb_eval = &ProbeCaptureState::callback;
    cparams.cb_eval_user_data = &impl_->capture;
    impl_->probe_ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->probe_ctx) {
        throw std::runtime_error("Runtime: failed to create probe context");
    }

    // Decode context: no cb_eval at all -> zero callback overhead for decode.
    cparams.cb_eval = nullptr;
    cparams.cb_eval_user_data = nullptr;
    impl_->decode_ctx = llama_init_from_model(impl_->model, cparams);
    if (!impl_->decode_ctx) {
        throw std::runtime_error("Runtime: failed to create decode context");
    }
    impl_->ctx_size = llama_n_ctx(impl_->decode_ctx);

    std::set<std::string> names;
    for (const std::string & dir : config.cartridge_dirs) {
        LoadedCartridge lc;
        lc.dir = dir;
        lc.manifest = load_manifest(dir);
        if (!names.insert(lc.manifest.name).second) {
            throw std::runtime_error("Runtime: duplicate cartridge name '" + lc.manifest.name + "'");
        }
        if (lc.manifest.l_fork > impl_->n_layer) {
            throw std::runtime_error("Runtime: cartridge '" + lc.manifest.name +
                                     "' l_fork exceeds model layers");
        }
        for (int layer : lc.manifest.probe_layers) {
            if (layer >= impl_->n_layer) {
                throw std::runtime_error("Runtime: cartridge '" + lc.manifest.name +
                                         "' probe layer " + std::to_string(layer) +
                                         " >= model layers (" + std::to_string(impl_->n_layer) + ")");
            }
        }
        if (lc.manifest.probe_bin.has_value()) {
            const std::string probe_path = resolve_cartridge_path(dir, *lc.manifest.probe_bin);
            lc.probe = load_probe_bin(probe_path);
            if (static_cast<int>(lc.probe->hidden_size) != impl_->n_embd) {
                throw std::runtime_error("Runtime: cartridge '" + lc.manifest.name +
                                         "' probe hidden_size " +
                                         std::to_string(lc.probe->hidden_size) +
                                         " does not match model n_embd " +
                                         std::to_string(impl_->n_embd));
            }
        }
        if (lc.manifest.adapter_gguf.has_value()) {
            const std::string adapter_path = resolve_cartridge_path(dir, *lc.manifest.adapter_gguf);
            lc.adapter = llama_adapter_lora_init(impl_->model, adapter_path.c_str());
            if (!lc.adapter) {
                throw std::runtime_error("Runtime: failed to load LoRA adapter: " + adapter_path);
            }
        }
        if (lc.manifest.cvec_gguf.has_value()) {
            const std::string cvec_path = resolve_cartridge_path(dir, *lc.manifest.cvec_gguf);
            lc.cvec = load_cvec_gguf(cvec_path, impl_->n_embd, impl_->n_layer,
                                     lc.manifest.cvec_scale,
                                     lc.manifest.cvec_layer_start,
                                     lc.manifest.cvec_layer_end);
        }
        if (lc.manifest.gbnf_path.has_value()) {
            const std::string gbnf_path = resolve_cartridge_path(dir, *lc.manifest.gbnf_path);
            lc.gbnf_text = read_text_file(gbnf_path);
            if (lc.gbnf_text.empty()) {
                throw std::runtime_error("Runtime: empty GBNF file: " + gbnf_path);
            }
        }
        impl_->cartridges.push_back(std::move(lc));
    }
    for (const auto & c : impl_->cartridges) {
        impl_->infos.push_back(CartridgeInfo{c.dir, c.manifest});
    }
}

Runtime::~Runtime() = default;

const std::vector<CartridgeInfo> & Runtime::cartridges() const {
    return impl_->infos;
}

int Runtime::n_embd() const { return impl_->n_embd; }
int Runtime::n_layer() const { return impl_->n_layer; }
uint32_t Runtime::n_ctx() const { return impl_->ctx_size; }
const std::string & Runtime::model_path() const { return impl_->config.model_path; }

GenerateResult Runtime::generate(const GenerateOptions & options) {
    GenerateResult result;
    result.mode = options.mode == "IDLE" || options.mode == "ACTIVE"
                      ? mode_to_string(parse_mode(options.mode))
                      : options.mode;
    result.status = "error";
    result.callback_detached_for_decode = false;

    try {
        const Mode mode = parse_mode(options.mode);
        result.mode = mode_to_string(mode);
        if (options.max_tokens < 0) {
            throw std::runtime_error("max_tokens must be >= 0");
        }
        if (options.max_tokens > 8192) {
            throw std::runtime_error("max_tokens must be <= 8192");
        }
        if (options.temperature < 0.0f || std::isnan(options.temperature)) {
            throw std::runtime_error("temperature must be >= 0");
        }
        if (options.top_logprobs < 0 || options.top_logprobs > 20) {
            throw std::runtime_error("top_logprobs must be in [0, 20]");
        }
        std::vector<int32_t> target_ids = options.target_token_ids;
        for (const std::string & text : options.target_tokens) {
            target_ids.push_back(static_cast<int32_t>(tokenize_single_token(impl_->vocab, text)));
        }
        for (int32_t token_id : target_ids) {
            if (token_id < 0 || token_id >= impl_->n_vocab) {
                throw std::runtime_error("target_token_id out of range: " +
                                         std::to_string(token_id) +
                                         " (n_vocab=" + std::to_string(impl_->n_vocab) + ")");
            }
        }

        std::vector<LoadedCartridge *> selected;
        if (mode == Mode::Active) {
            if (!options.cartridge.empty()) {
                for (auto & c : impl_->cartridges) {
                    const std::string base = fs::path(c.dir).filename().string();
                    if (c.manifest.name == options.cartridge ||
                        base == options.cartridge ||
                        c.dir == options.cartridge) {
                        selected.push_back(&c);
                    }
                }
                if (selected.empty()) {
                    throw std::runtime_error("cartridge not loaded: '" + options.cartridge + "'");
                }
            } else {
                for (auto & c : impl_->cartridges) selected.push_back(&c);
                if (selected.empty()) {
                    throw std::runtime_error("active mode requires at least one cartridge");
                }
            }
            const std::string pm = selected.front()->manifest.prefill_mode;
            for (LoadedCartridge * c : selected) {
                if (c->manifest.prefill_mode != pm) {
                    throw std::runtime_error("active cartridges have conflicting prefill_mode values");
                }
            }
            result.prefill_mode = pm;
            result.cartridge = join_names(selected);
        }

        std::string grammar = options.gbnf;
        if (grammar.empty() && mode == Mode::Active) {
            const std::string * first = nullptr;
            for (LoadedCartridge * c : selected) {
                if (!c->gbnf_text.empty()) {
                    if (first && *first != c->gbnf_text) {
                        throw std::runtime_error("selected cartridges define different GBNF grammars; pass gbnf explicitly");
                    }
                    first = &c->gbnf_text;
                }
            }
            if (first) grammar = *first;
        }

        std::vector<llama_token> prompt_tokens = tokenize_prompt(impl_->vocab, options.prompt);
        if (prompt_tokens.empty()) {
            throw std::runtime_error("prompt tokenized to zero tokens");
        }
        const int n_prompt = static_cast<int>(prompt_tokens.size());
        if (static_cast<uint64_t>(n_prompt) + static_cast<uint64_t>(options.max_tokens) >
            static_cast<uint64_t>(impl_->ctx_size)) {
            throw std::runtime_error("prompt + max_tokens exceeds context size (" +
                                     std::to_string(impl_->ctx_size) + ")");
        }

        std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> sampler(
            llama_sampler_chain_init(llama_sampler_chain_default_params()),
            llama_sampler_free);
        if (!sampler) {
            throw std::runtime_error("failed to init sampler chain");
        }
        if (!grammar.empty()) {
            llama_sampler * grammar_sampler =
                llama_sampler_init_grammar(impl_->vocab, grammar.c_str(), "root");
            if (!grammar_sampler) {
                throw std::runtime_error("failed to parse GBNF grammar");
            }
            llama_sampler_chain_add(sampler.get(), grammar_sampler);
        }
        if (options.temperature <= 0.0f) {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(options.temperature));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(options.seed));
        }

        // Fresh KV state and adapter/cvec state per request.
        llama_memory_clear(llama_get_memory(impl_->probe_ctx), true);
        llama_memory_clear(llama_get_memory(impl_->decode_ctx), true);
        set_loras(impl_->probe_ctx, {}, 0.0f);
        set_loras(impl_->decode_ctx, {}, 0.0f);
        set_cvec(impl_->probe_ctx, {}, impl_->n_embd, impl_->n_layer);
        set_cvec(impl_->decode_ctx, {}, impl_->n_embd, impl_->n_layer);

        std::vector<float> combined_cvec;
        if (mode == Mode::Active) {
            for (LoadedCartridge * c : selected) {
                if (c->cvec.empty()) continue;
                if (combined_cvec.empty()) {
                    combined_cvec.assign(c->cvec.size(), 0.0f);
                }
                for (size_t i = 0; i < combined_cvec.size(); ++i) {
                    combined_cvec[i] += c->cvec[i];
                }
            }
            if (!combined_cvec.empty()) {
                set_cvec(impl_->probe_ctx, combined_cvec, impl_->n_embd, impl_->n_layer);
                set_cvec(impl_->decode_ctx, combined_cvec, impl_->n_embd, impl_->n_layer);
            }
        }

        if (mode == Mode::Idle) {
            // IDLE bypass: no adapters, no cvec, no probe callback context.
            const auto prefill_start = Clock::now();
            decode_prompt_range(impl_->decode_ctx, prompt_tokens, 0, n_prompt - 1, false);
            decode_range(impl_->decode_ctx, prompt_tokens, n_prompt - 1, n_prompt,
                         n_prompt - 1, true);
            result.prefill_ms = elapsed_ms(prefill_start);
            result.callback_detached_for_decode = true;
        } else {
            // ACTIVE path: prefill on probe_ctx (cb_eval attached), then hand
            // off KV state to callback-free decode_ctx.
            const std::string & pm = selected.front()->manifest.prefill_mode;
            bool fallback_on = false;
            int alora_match_start = -1; // -1 = invocation absent / not found

            if (pm == "alora") {
                if (selected.size() != 1) {
                    throw std::runtime_error("prefill_mode=alora supports a single active cartridge");
                }
                LoadedCartridge * c = selected.front();
                if (c->adapter) {
                    const uint64_t n_inv = llama_adapter_get_alora_n_invocation_tokens(c->adapter);
                    const llama_token * inv = n_inv > 0
                        ? llama_adapter_get_alora_invocation_tokens(c->adapter)
                        : nullptr;
                    if (n_inv == 0) {
                        fallback_on = true;
                        std::fprintf(stderr,
                                     "[onb] cartridge '%s': adapter has no adapter.alora.invocation_tokens; "
                                     "falling back to prefill_mode=on\n",
                                     c->manifest.name.c_str());
                    } else {
                        alora_match_start = find_last_subsequence(prompt_tokens, inv,
                                                                  static_cast<size_t>(n_inv));
                        if (alora_match_start < 0) {
                            std::fprintf(stderr,
                                         "[onb] cartridge '%s': aLoRA invocation tokens not found in prompt; "
                                         "adapter disabled for this request\n",
                                         c->manifest.name.c_str());
                        }
                    }
                } else {
                    fallback_on = true;
                }
            }

            std::vector<int> probe_layers_union;
            {
                std::set<int> uniq;
                for (LoadedCartridge * c : selected) {
                    if (!c->probe.has_value()) continue;
                    for (int layer : c->manifest.probe_layers) uniq.insert(layer);
                }
                probe_layers_union.assign(uniq.begin(), uniq.end());
            }
            if (!probe_layers_union.empty()) {
                impl_->capture.configure(impl_->n_embd, probe_layers_union);
            } else {
                impl_->capture.reset();
            }

            auto effective_scale_for_token = [&](int token_index) -> float {
                if (pm == "on") return 1.0f;
                if (pm == "two_pass_off") return 0.0f;
                if (fallback_on) return 1.0f;
                if (alora_match_start >= 0) {
                    return token_index >= alora_match_start ? 1.0f : 0.0f;
                }
                return 0.0f;
            };

            const auto prefill_start = Clock::now();
            // Prefill everything except the final token. The final token is
            // evaluated alone so residual capture always has shape [n_embd, 1].
            if (pm == "alora" && !fallback_on) {
                if (alora_match_start > 0) {
                    set_loras(impl_->probe_ctx, selected, 0.0f);
                    const int prefix_end = std::min(alora_match_start, n_prompt - 1);
                    decode_prompt_range(impl_->probe_ctx, prompt_tokens, 0, prefix_end, false);
                }
                const int suffix_begin = alora_match_start >= 0 ? alora_match_start : 0;
                const int suffix_end = n_prompt - 1;
                if (alora_match_start >= 0 && suffix_begin < suffix_end) {
                    set_loras(impl_->probe_ctx, selected, 1.0f);
                    decode_prompt_range(impl_->probe_ctx, prompt_tokens,
                                        suffix_begin, suffix_end, false);
                } else if (alora_match_start < 0 && suffix_end > 0) {
                    set_loras(impl_->probe_ctx, selected, 0.0f);
                    decode_prompt_range(impl_->probe_ctx, prompt_tokens, 0, suffix_end, false);
                }
            } else {
                const float mid_scale = effective_scale_for_token(0);
                set_loras(impl_->probe_ctx, selected, mid_scale);
                decode_prompt_range(impl_->probe_ctx, prompt_tokens, 0, n_prompt - 1, false);
            }

            set_loras(impl_->probe_ctx, selected,
                      effective_scale_for_token(n_prompt - 1));
            if (impl_->capture.layer_to_index.empty()) {
                impl_->capture.enabled = false;
            } else {
                std::fill(impl_->capture.found.begin(), impl_->capture.found.end(), false);
                impl_->capture.enabled = true;
            }
            decode_range(impl_->probe_ctx, prompt_tokens, n_prompt - 1, n_prompt,
                         n_prompt - 1, true);
            impl_->capture.enabled = false;

            result.prefill_ms = elapsed_ms(prefill_start);

            bool security_override = false;
            bool any_probe = false;
            for (LoadedCartridge * c : selected) {
                if (!c->probe.has_value()) continue;
                std::vector<std::vector<float>> hiddens;
                for (int layer : c->manifest.probe_layers) {
                    const auto it = impl_->capture.layer_to_index.find(layer);
                    if (it == impl_->capture.layer_to_index.end()) {
                        throw std::runtime_error("probe layer was not captured: " + std::to_string(layer));
                    }
                    const size_t idx = static_cast<size_t>(it->second);
                    if (!impl_->capture.found[idx]) {
                        throw std::runtime_error("residual tensor l_out-" + std::to_string(layer) +
                                                 " was not observed during prefill");
                    }
                    hiddens.push_back(impl_->capture.values[idx]);
                }
                const float score = evaluate_probe(*c->probe, hiddens);
                if (!any_probe) {
                    result.probe_score = score;
                    result.probe_ran = true;
                    any_probe = true;
                }
                if (decide_status(Mode::Active, true, score, c->probe->threshold) ==
                    Status::SecurityOverride) {
                    result.probe_score = score;
                    security_override = true;
                    break;
                }
            }

            result.callback_detached_for_decode = true;
            if (security_override) {
                result.status = "security_override";
                result.text.clear();
                result.token_ids.clear();
                result.tokens_generated = 0;
                result.decode_ms = 0.0;
                result.tok_per_s = 0.0;
                return result;
            }
            // Hand off the KV sequence to the clean decode context.
            {
                const size_t state_size = llama_state_seq_get_size(impl_->probe_ctx, 0);
                if (state_size == 0) {
                    throw std::runtime_error("failed to size prefill sequence state");
                }
                std::vector<uint8_t> state(state_size);
                const size_t copied = llama_state_seq_get_data(
                    impl_->probe_ctx, state.data(), state.size(), 0);
                if (copied == 0) {
                    throw std::runtime_error("failed to copy prefill sequence state");
                }
                const size_t loaded = llama_state_seq_set_data(
                    impl_->decode_ctx, state.data(), copied, 0);
                if (loaded == 0) {
                    throw std::runtime_error("failed to load prefill sequence state into decode context");
                }
            }
            const float decode_scale =
                (pm == "two_pass_off") ? 1.0f : effective_scale_for_token(n_prompt - 1);
            set_loras(impl_->decode_ctx, selected, decode_scale);
        }

        // ----- decode loop (no cb_eval on decode_ctx) -----
        const auto decode_start = Clock::now();
        llama_context * source_ctx = (mode == Mode::Idle) ? impl_->decode_ctx : impl_->probe_ctx;

        if (mode == Mode::Active && result.prefill_mode == "two_pass_off") {
            // Remove the final prompt token's OFF-KV entry and re-evaluate that
            // token with LoRA ON on the shared prefix KV, so the first emitted
            // token uses LoRA-ON logits while the prefix KV stays LoRA-OFF.
            const bool removed = llama_memory_seq_rm(llama_get_memory(impl_->decode_ctx),
                                                     0, n_prompt - 1, -1);
            if (!removed) {
                std::fprintf(stderr,
                             "[onb] prefill_mode=two_pass_off: could not remove final prompt KV slot; "
                             "re-evaluating final token in-place may append a duplicate position\n");
            }
            std::fprintf(stderr,
                         "[onb] prefill_mode=two_pass_off: re-evaluating final prompt token at pos %d "
                         "with LoRA scale=1.0f on shared prefix KV\n",
                         n_prompt - 1);
            decode_range(impl_->decode_ctx, prompt_tokens, n_prompt - 1, n_prompt,
                         n_prompt - 1, true);
            result.final_token_reevaluated = true;
            source_ctx = impl_->decode_ctx;
        }

        // Capture first-token logprobs from the context that actually owns the
        // final prompt-token logits. For two_pass_off this is decode_ctx AFTER
        // the LoRA-ON re-evaluation above (never the LoRA-OFF prefill pass).
        if (options.top_logprobs > 0 || !target_ids.empty()) {
            const float * logits = llama_get_logits_ith(source_ctx, -1);
            if (!logits) {
                throw std::runtime_error("failed to read first-token logits");
            }
            result.first_token_logprobs = compute_first_token_logprobs(
                logits, impl_->n_vocab, options.top_logprobs, target_ids,
                [&](int32_t token_id) {
                    return token_to_piece_string(impl_->vocab, static_cast<llama_token>(token_id));
                });
            result.has_first_token_logprobs = true;
        }

        int emitted = 0;
        int64_t next_pos = n_prompt;
        if (options.max_tokens > 0) {
            llama_token cur = llama_sampler_sample(sampler.get(), source_ctx, -1);
            while (true) {
                if (llama_vocab_is_eog(impl_->vocab, cur)) {
                    break;
                }
                result.text += token_to_piece_string(impl_->vocab, cur);
                result.token_ids.push_back(static_cast<int32_t>(cur));
                emitted++;
                if (emitted >= options.max_tokens) {
                    break;
                }
                decode_range(impl_->decode_ctx, {cur}, 0, 1,
                             static_cast<int>(next_pos), true);
                next_pos++;
                cur = llama_sampler_sample(sampler.get(), impl_->decode_ctx, -1);
            }
        }

        result.tokens_generated = emitted;
        result.decode_ms = elapsed_ms(decode_start);
        result.tok_per_s = result.decode_ms > 0.0
            ? static_cast<double>(emitted) * 1000.0 / result.decode_ms
            : 0.0;
        result.status = "ok";
        return result;
    } catch (const std::exception & err) {
        result.status = "error";
        result.error = err.what();
        result.text.clear();
        result.token_ids.clear();
        result.tokens_generated = 0;
        result.callback_detached_for_decode = false;
        result.prefill_ms = 0.0;
        result.decode_ms = 0.0;
        result.tok_per_s = 0.0;
        result.has_first_token_logprobs = false;
        return result;
    }
}

} // namespace onb
