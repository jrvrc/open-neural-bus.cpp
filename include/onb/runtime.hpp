#pragma once

#include "onb/logprobs.hpp"
#include "onb/manifest.hpp"
#include "onb/probe.hpp"
#include "onb/routing.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace onb {

struct RuntimeConfig {
    std::string model_path;
    std::vector<std::string> cartridge_dirs;
    uint32_t n_ctx = 2048;
    int n_threads = 0;    // 0 -> llama.cpp default
    int n_gpu_layers = 0; // 0 -> CPU only
};

struct GenerateOptions {
    std::string prompt;
    std::string mode = "idle"; // "idle" | "active"
    std::string cartridge;     // optional manifest name or directory selector
    std::string gbnf;          // raw GBNF grammar (overrides cartridge gbnf_path)
    int max_tokens = 64;
    float temperature = 0.0f;  // <= 0 -> greedy
    uint32_t seed = 42;
    int top_logprobs = 0;               // 0 disables; capped at 20
    std::vector<int32_t> target_token_ids;
    std::vector<std::string> target_tokens; // must each tokenize to exactly 1 token
};

struct GenerateResult {
    std::string mode;
    std::string status; // "ok" | "security_override" | "error"
    std::string text;
    int tokens_generated = 0;
    float probe_score = 0.0f;
    bool callback_detached_for_decode = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double tok_per_s = 0.0;

    // Extra diagnostic fields (additive; safe for JSON clients to ignore).
    std::vector<int32_t> token_ids;
    std::string cartridge;
    std::string prefill_mode;
    bool probe_ran = false;
    bool final_token_reevaluated = false;
    bool has_first_token_logprobs = false;
    FirstTokenLogprobs first_token_logprobs;
    std::string error;
};

struct CartridgeInfo {
    std::string dir;
    Manifest manifest;
};

// Default: suppress llama.cpp info/debug/warn/graph spam (keep errors only).
// verbose=true restores full upstream llama.cpp logging.
void configure_llama_logging(bool verbose);

class Runtime {
public:
    explicit Runtime(const RuntimeConfig & config);
    ~Runtime();

    Runtime(const Runtime &) = delete;
    Runtime & operator=(const Runtime &) = delete;

    GenerateResult generate(const GenerateOptions & options);

    const std::vector<CartridgeInfo> & cartridges() const;

    int n_embd() const;
    int n_layer() const;
    uint32_t n_ctx() const;
    const std::string & model_path() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace onb
