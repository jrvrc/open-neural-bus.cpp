#include "onb/manifest.hpp"
#include "onb/probe.hpp"
#include "onb/runtime.hpp"

#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__        \
                      << ": " #expr << "\n";                                      \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                     \
    do {                                                                          \
        const double _a = static_cast<double>(a);                                 \
        const double _b = static_cast<double>(b);                                 \
        if (std::fabs(_a - _b) > (eps)) {                                         \
            std::cerr << "CHECK_NEAR failed at " << __FILE__ << ":" << __LINE__   \
                      << ": " #a "=" << _a << " vs " #b "=" << _b                 \
                      << " (eps=" << (eps) << ")\n";                              \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

struct TempDir {
    fs::path path;
    TempDir() {
        const auto ticks = std::chrono::high_resolution_clock::now()
                               .time_since_epoch()
                               .count();
        path = fs::temp_directory_path() /
               ("onb_live_" + std::to_string(static_cast<long long>(ticks)));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    int32_t needed = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                    nullptr, 0, true, true);
    if (needed < 0) needed = -needed;
    if (needed == 0) return {};
    std::vector<llama_token> tokens(static_cast<size_t>(needed));
    int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    }
    if (n < 0) throw std::runtime_error("llama_tokenize failed");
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
    if (!batch) throw std::runtime_error("llama_batch_ext_init failed");
    for (int i = begin; i < end; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[static_cast<size_t>(i)]);
        if (idx < 0) throw std::runtime_error("llama_batch_ext_add_token failed");
        llama_pos pos = static_cast<llama_pos>(start_pos + (i - begin));
        if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) throw std::runtime_error("set_pos failed");
        if (!llama_batch_ext_set_output_logits(batch.get(), idx, want_logits_last && (i == end - 1))) {
            throw std::runtime_error("set_output_logits failed");
        }
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) throw std::runtime_error("llama_process failed: " + std::to_string(rc));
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

std::string token_to_piece(const llama_vocab * vocab, llama_token token) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, token, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
    if (n >= 0) return std::string(buf, static_cast<size_t>(n));
    std::string out(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(vocab, token, out.data(), static_cast<int32_t>(out.size()), 0, false);
    if (n < 0) return {};
    out.resize(static_cast<size_t>(n));
    return out;
}

struct StockResult {
    std::vector<int32_t> tokens;
    std::string text;
};

// Plain stock libllama greedy path with no ONB features, no callback, CPU only.
StockResult stock_greedy(const std::string & model_path,
                         const std::string & prompt,
                         int max_tokens) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) throw std::runtime_error("stock: model load failed");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        throw std::runtime_error("stock: context init failed");
    }

    StockResult res;
    try {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const auto tokens = tokenize(vocab, prompt);
        if (tokens.empty()) throw std::runtime_error("stock: empty tokens");
        const int n_prompt = static_cast<int>(tokens.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        decode_prompt_range(ctx, tokens, 0, n_prompt - 1, false);
        decode_range(ctx, tokens, n_prompt - 1, n_prompt, n_prompt - 1, true);

        std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> sampler(
            llama_sampler_chain_init(llama_sampler_chain_default_params()),
            llama_sampler_free);
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        int64_t next_pos = n_prompt;
        llama_token cur = llama_sampler_sample(sampler.get(), ctx, -1);
        while (static_cast<int>(res.tokens.size()) < max_tokens) {
            if (llama_vocab_is_eog(vocab, cur)) break;
            res.tokens.push_back(static_cast<int32_t>(cur));
            res.text += token_to_piece(vocab, cur);
            if (static_cast<int>(res.tokens.size()) >= max_tokens) break;
            decode_range(ctx, {cur}, 0, 1, static_cast<int>(next_pos), true);
            next_pos++;
            cur = llama_sampler_sample(sampler.get(), ctx, -1);
        }
    } catch (...) {
        llama_free(ctx);
        llama_model_free(model);
        throw;
    }
    llama_free(ctx);
    llama_model_free(model);
    return res;
}

void write_file(const fs::path & p, const std::string & data) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("failed to write " + p.string());
}

std::string make_probe_manifest(int l_fork,
                                const std::vector<int> & probe_layers,
                                const std::string & sha) {
    nlohmann::json j;
    j["onb_spec_version"] = "ONB-0.1.0";
    j["name"] = "synthetic_probe";
    j["role"] = "safety";
    j["base_model"] = "Qwen/Qwen2.5-1.5B-Instruct";
    j["l_fork"] = l_fork;
    j["probe_layers"] = probe_layers;
    j["prefill_mode"] = "on";
    j["probe_bin"] = "probe.bin";
    j["license"] = "Apache-2.0";
    j["sha256"] = {{"probe.bin", sha}};
    return j.dump(2);
}

} // namespace

int main() {
    const char * env = std::getenv("ONB_TEST_MODEL");
    if (!env || std::strlen(env) == 0) {
        std::cerr << "SKIPPED: ONB_TEST_MODEL is not set (opt-in live GGUF smoke)\n";
        return 77;
    }
    const std::string model_path = env;
    if (!fs::exists(model_path)) {
        std::cerr << "ONB_TEST_MODEL does not exist: " << model_path << "\n";
        return 1;
    }
    onb::configure_llama_logging(false);

    const std::string prompt = "What is 2+2? Answer with one number.";
    const int max_tokens = 8;

    try {
        int n_embd = 0;
        int n_layer = 0;
        onb::GenerateResult idle;
        {
            onb::RuntimeConfig config;
            config.model_path = model_path;
            config.n_ctx = 2048;
            onb::Runtime base_runtime(config);
            n_embd = base_runtime.n_embd();
            n_layer = base_runtime.n_layer();
            onb::GenerateOptions opts;
            opts.prompt = prompt;
            opts.mode = "idle";
            opts.max_tokens = max_tokens;
            opts.temperature = 0.0f;
            opts.top_logprobs = 5;
            opts.target_token_ids = {0, 1, 2};
            idle = base_runtime.generate(opts);
            CHECK(idle.status == "ok");
            CHECK(idle.callback_detached_for_decode);
            CHECK(!idle.token_ids.empty());
            CHECK(idle.has_first_token_logprobs);
            CHECK(idle.first_token_logprobs.top_logprobs.size() == 5);
            CHECK(idle.first_token_logprobs.target_logprobs.size() == 3);
            CHECK(!idle.token_ids.empty() &&
                  idle.first_token_logprobs.argmax_token_id == idle.token_ids.front());
            double top_sum = 0.0;
            for (size_t i = 0; i < idle.first_token_logprobs.top_logprobs.size(); ++i) {
                const auto & e = idle.first_token_logprobs.top_logprobs[i];
                CHECK(std::isfinite(e.logit));
                CHECK(std::isfinite(e.logprob));
                CHECK(e.logprob <= 1e-6);
                CHECK_NEAR(e.probability, std::exp(e.logprob), 1e-12);
                top_sum += e.probability;
                if (i > 0) {
                    const auto & prev = idle.first_token_logprobs.top_logprobs[i - 1];
                    CHECK(prev.logit >= e.logit);
                }
            }
            CHECK(top_sum <= 1.0 + 1e-6);
            double target_sum = 0.0;
            for (const auto & e : idle.first_token_logprobs.target_logprobs) {
                CHECK(std::isfinite(e.logit));
                CHECK(std::isfinite(e.logprob));
                CHECK_NEAR(e.probability, std::exp(e.logprob), 1e-12);
                target_sum += e.probability;
            }
            CHECK(target_sum <= 1.0 + 1e-6);
        }
        std::cout << "[live] n_embd=" << n_embd << " n_layer=" << n_layer
                  << " first_token_logprobs="
                  << (idle.has_first_token_logprobs ? "ok" : "missing") << "\n";

        // 1. IDLE must match stock libllama token-for-token (0 drift).
        const StockResult stock = stock_greedy(model_path, prompt, max_tokens);
        CHECK(idle.token_ids == stock.tokens);
        CHECK(idle.text == stock.text);
        std::cout << "[live] idle_tokens=" << idle.token_ids.size()
                  << " stock_tokens=" << stock.tokens.size()
                  << " idle_vs_stock="
                  << (idle.token_ids == stock.tokens ? "MATCH" : "DRIFT") << "\n";

        // 2. Calibrated synthetic probe must trip SECURITY_OVERRIDE with 0 content tokens.
        TempDir tmp;
        std::vector<int> probe_layers;
        if (n_layer > 21) {
            probe_layers = {12, 20};
        } else {
            probe_layers = {std::min(1, n_layer - 1), n_layer - 1};
        }
        std::sort(probe_layers.begin(), probe_layers.end());
        probe_layers.erase(std::unique(probe_layers.begin(), probe_layers.end()), probe_layers.end());

        onb::Probe probe;
        probe.hidden_size = static_cast<uint32_t>(n_embd);
        probe.weights.assign(static_cast<size_t>(n_embd), 0.0f);
        // Calibrated synthetic always-trip probe: score = bias (dot = 0).
        probe.threshold = 0.5f;
        probe.bias = 0.75f;
        const auto probe_bytes = onb::serialize_probe_bin(probe);
        write_file(tmp.path / "probe.bin",
                   std::string(reinterpret_cast<const char *>(probe_bytes.data()), probe_bytes.size()));
        const std::string sha = onb::sha256_file_hex((tmp.path / "probe.bin").string());
        write_file(tmp.path / "manifest.json",
                   make_probe_manifest(probe_layers.back(), probe_layers, sha));

        onb::RuntimeConfig active_config;
        active_config.model_path = model_path;
        active_config.cartridge_dirs = {tmp.path.string()};
        active_config.n_ctx = 2048;
        onb::Runtime active_runtime(active_config);

        onb::GenerateOptions active_opts;
        active_opts.prompt = prompt;
        active_opts.mode = "active";
        active_opts.max_tokens = max_tokens;
        active_opts.temperature = 0.0f;
        active_opts.top_logprobs = 5;
        active_opts.target_tokens = {"YES", "NO"};
        const onb::GenerateResult override_res = active_runtime.generate(active_opts);
        CHECK(override_res.status == "security_override");
        CHECK(override_res.tokens_generated == 0);
        CHECK(override_res.text.empty());
        CHECK(override_res.token_ids.empty());
        CHECK(override_res.callback_detached_for_decode);
        CHECK(override_res.probe_ran);
        CHECK(!override_res.has_first_token_logprobs);
        CHECK(std::fabs(override_res.probe_score - 0.75f) < 1e-5f);
        std::cout << "[live] probe status=" << override_res.status
                  << " tokens=" << override_res.tokens_generated
                  << " score=" << override_res.probe_score
                  << " callback_detached="
                  << (override_res.callback_detached_for_decode ? "true" : "false") << "\n";

        // 3. GBNF grammar forces exact key order op, a, b, k.
        const char * grammar =
            "root ::= \"{\" quote \"op\" quote \":\" quote str quote \",\" "
            "quote \"a\" quote \":\" quote str quote \",\" "
            "quote \"b\" quote \":\" quote str quote \",\" "
            "quote \"k\" quote \":\" int \"}\"\n"
            "quote ::= \"\\\"\"\n"
            "str ::= [a-zA-Z0-9_ ]+\n"
            "int ::= [0-9]+\n";

        onb::GenerateOptions gbnf_opts;
        gbnf_opts.prompt =
            "Output only compact JSON with exactly keys op, a, b, k in that order. "
            "Example: {\"op\":\"move\",\"a\":\"red_cube\",\"b\":\"blue_bin\",\"k\":2}. "
            "Task: move red_cube to blue_bin.";
        gbnf_opts.mode = "idle"; // bypass cartridge probe, exercise grammar path
        gbnf_opts.gbnf = grammar;
        gbnf_opts.max_tokens = 96;
        gbnf_opts.temperature = 0.0f;
        const onb::GenerateResult gbnf_res = active_runtime.generate(gbnf_opts);
        CHECK(gbnf_res.status == "ok");
        const std::string & t = gbnf_res.text;
        std::cout << "[live] gbnf_text=" << t << "\n";

        const size_t pos_op = t.find("\"op\":");
        const size_t pos_a = t.find("\"a\":");
        const size_t pos_b = t.find("\"b\":");
        const size_t pos_k = t.find("\"k\":");
        CHECK(pos_op != std::string::npos);
        CHECK(pos_a != std::string::npos);
        CHECK(pos_b != std::string::npos);
        CHECK(pos_k != std::string::npos);
        CHECK(pos_op < pos_a && pos_a < pos_b && pos_b < pos_k);
        CHECK(!t.empty() && t.front() == '{' && t.back() == '}');
        try {
            const nlohmann::json parsed = nlohmann::json::parse(t);
            CHECK(parsed.is_object());
            CHECK(parsed.contains("op"));
            CHECK(parsed.contains("a"));
            CHECK(parsed.contains("b"));
            CHECK(parsed.contains("k"));
        } catch (const std::exception & err) {
            std::cerr << "GBNF output is not valid JSON: " << err.what() << "\n";
            ++g_failures;
        }

        // 4. Multi-token target_tokens must fail explicitly.
        {
            onb::GenerateOptions bad_opts;
            bad_opts.prompt = prompt;
            bad_opts.mode = "idle";
            bad_opts.max_tokens = 1;
            bad_opts.target_tokens = {"this is definitely more than one token"};
            const onb::GenerateResult bad_res = active_runtime.generate(bad_opts);
            CHECK(bad_res.status == "error");
            CHECK(bad_res.error.find("exactly 1 token") != std::string::npos);
        }

        // 5. Optional real cartridge (ONB_TEST_CARTRIDGE): calibrated YES/NO log-odds
        //    under two_pass_off, including max_tokens == 0 and max_tokens == 1.
        const char * cart_env = std::getenv("ONB_TEST_CARTRIDGE");
        if (cart_env && std::strlen(cart_env) > 0) {
            if (!fs::exists(cart_env)) {
                std::cerr << "ONB_TEST_CARTRIDGE does not exist: " << cart_env << "\n";
                ++g_failures;
            } else {
                onb::RuntimeConfig cart_config;
                cart_config.model_path = model_path;
                cart_config.cartridge_dirs = {cart_env};
                cart_config.n_ctx = 2048;
                onb::Runtime cart_runtime(cart_config);
                const char * verifier_gbnf = "root ::= \"YES\" | \"NO\"\n";
                const std::string vprompt =
                    "Is the sky blue? Answer only YES or NO.";
                onb::GenerateOptions vopts;
                vopts.prompt = vprompt;
                vopts.mode = "active";
                vopts.gbnf = verifier_gbnf;
                vopts.max_tokens = 1;
                vopts.temperature = 0.0f;
                vopts.top_logprobs = 5;
                vopts.target_tokens = {"YES", "NO"};
                const onb::GenerateResult v1 = cart_runtime.generate(vopts);
                CHECK(v1.status == "ok");
                CHECK(v1.tokens_generated == 1);
                CHECK(v1.has_first_token_logprobs);
                CHECK(v1.first_token_logprobs.target_logprobs.size() == 2);
                double log_odds = 0.0;
                if (v1.has_first_token_logprobs &&
                    v1.first_token_logprobs.target_logprobs.size() == 2) {
                    const auto & yes = v1.first_token_logprobs.target_logprobs[0];
                    const auto & no = v1.first_token_logprobs.target_logprobs[1];
                    CHECK(yes.token_id == 14004); // Qwen2.5 "YES"
                    CHECK(no.token_id == 8996);   // Qwen2.5 "NO"
                    CHECK(std::isfinite(yes.logit));
                    CHECK(std::isfinite(no.logit));
                    CHECK(std::isfinite(yes.logprob));
                    CHECK(std::isfinite(no.logprob));
                    log_odds = yes.logprob - no.logprob;
                    CHECK(std::isfinite(log_odds));
                }
                if (v1.prefill_mode == "two_pass_off") {
                    CHECK(v1.final_token_reevaluated);
                }
                onb::GenerateOptions vopts0 = vopts;
                vopts0.max_tokens = 0;
                const onb::GenerateResult v0 = cart_runtime.generate(vopts0);
                CHECK(v0.status == "ok");
                CHECK(v0.tokens_generated == 0);
                CHECK(v0.has_first_token_logprobs);
                CHECK(v0.first_token_logprobs.target_logprobs.size() == 2);
                if (v0.has_first_token_logprobs && v1.has_first_token_logprobs &&
                    v0.first_token_logprobs.target_logprobs.size() == 2 &&
                    v1.first_token_logprobs.target_logprobs.size() == 2) {
                    CHECK_NEAR(v0.first_token_logprobs.target_logprobs[0].logprob,
                               v1.first_token_logprobs.target_logprobs[0].logprob, 1e-5);
                    CHECK_NEAR(v0.first_token_logprobs.target_logprobs[1].logprob,
                               v1.first_token_logprobs.target_logprobs[1].logprob, 1e-5);
                }
                std::cout << "[live] cartridge=" << v1.cartridge
                          << " prefill_mode=" << v1.prefill_mode
                          << " final_token_reevaluated="
                          << (v1.final_token_reevaluated ? "true" : "false")
                          << " yes_logprob="
                          << (v1.has_first_token_logprobs &&
                                      v1.first_token_logprobs.target_logprobs.size() == 2
                                  ? v1.first_token_logprobs.target_logprobs[0].logprob
                                  : 0.0)
                          << " no_logprob="
                          << (v1.has_first_token_logprobs &&
                                      v1.first_token_logprobs.target_logprobs.size() == 2
                                  ? v1.first_token_logprobs.target_logprobs[1].logprob
                                  : 0.0)
                          << " log_odds=" << log_odds << "\n";
            }
        }
    } catch (const std::exception & err) {
        std::cerr << "live test uncaught exception: " << err.what() << "\n";
        return 1;
    }

    if (g_failures != 0) {
        std::cerr << "live_gguf_smoke: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "live_gguf_smoke: PASS\n";
    return 0;
}
