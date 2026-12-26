#pragma once

#include "onb/runtime.hpp"

#include <nlohmann/json.hpp>
#include <string>

namespace onb {

struct GenerateRequest {
    std::string prompt;
    std::string cartridge;
    std::string mode = "idle";
    std::string gbnf;
    std::string gbnf_path;
    int max_tokens = 64;
    float temperature = 0.0f;
    uint32_t seed = 42;
    int top_logprobs = 0;
    std::vector<int32_t> target_token_ids;
    std::vector<std::string> target_tokens;
};

GenerateRequest parse_generate_request_json(const nlohmann::json & j);
GenerateRequest parse_generate_request(const std::string & body);

nlohmann::json result_to_json(const GenerateResult & result);
nlohmann::json error_to_json(const std::string & message,
                             const std::string & mode = "idle");
nlohmann::json health_to_json(bool model_loaded = true);

// Resolve request.gbnf / request.gbnf_path into GenerateOptions.
void apply_request_gbnf(const GenerateRequest & request, GenerateOptions & options);

} // namespace onb
