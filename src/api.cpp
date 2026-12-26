#include "onb/api.hpp"

#include "onb/manifest.hpp"

#include <stdexcept>
#include <utility>

namespace onb {

GenerateRequest parse_generate_request_json(const nlohmann::json & j) {
    if (!j.is_object()) {
        throw std::runtime_error("request body must be a JSON object");
    }
    if (!j.contains("prompt") || !j.at("prompt").is_string()) {
        throw std::runtime_error("request requires string field 'prompt'");
    }

    GenerateRequest req;
    req.prompt = j.at("prompt").get<std::string>();

    if (j.contains("mode") && !j.at("mode").is_null()) {
        if (!j.at("mode").is_string()) {
            throw std::runtime_error("request field 'mode' must be a string");
        }
        req.mode = j.at("mode").get<std::string>();
        parse_mode(req.mode); // validate, throws on invalid
    }

    if (j.contains("cartridge") && !j.at("cartridge").is_null()) {
        if (!j.at("cartridge").is_string()) {
            throw std::runtime_error("request field 'cartridge' must be a string");
        }
        req.cartridge = j.at("cartridge").get<std::string>();
    }

    if (j.contains("gbnf") && !j.at("gbnf").is_null()) {
        if (!j.at("gbnf").is_string()) {
            throw std::runtime_error("request field 'gbnf' must be a raw GBNF string");
        }
        req.gbnf = j.at("gbnf").get<std::string>();
    }

    if (j.contains("gbnf_path") && !j.at("gbnf_path").is_null()) {
        if (!j.at("gbnf_path").is_string()) {
            throw std::runtime_error("request field 'gbnf_path' must be a string");
        }
        req.gbnf_path = j.at("gbnf_path").get<std::string>();
    }

    if (j.contains("max_tokens") && !j.at("max_tokens").is_null()) {
        if (!j.at("max_tokens").is_number_integer()) {
            throw std::runtime_error("request field 'max_tokens' must be an integer");
        }
        const int64_t value = j.at("max_tokens").get<int64_t>();
        if (value <= 0 || value > 8192) {
            throw std::runtime_error("request field 'max_tokens' must be in [1, 8192]");
        }
        req.max_tokens = static_cast<int>(value);
    }

    if (j.contains("temperature") && !j.at("temperature").is_null()) {
        if (!j.at("temperature").is_number()) {
            throw std::runtime_error("request field 'temperature' must be a number");
        }
        const double value = j.at("temperature").get<double>();
        if (value < 0.0 || value > 100.0) {
            throw std::runtime_error("request field 'temperature' must be in [0, 100]");
        }
        req.temperature = static_cast<float>(value);
    }

    if (j.contains("seed") && !j.at("seed").is_null()) {
        if (!j.at("seed").is_number_integer()) {
            throw std::runtime_error("request field 'seed' must be an integer");
        }
        const int64_t value = j.at("seed").get<int64_t>();
        if (value < 0 || value > 0xffffffffLL) {
            throw std::runtime_error("request field 'seed' must be in [0, 2^32-1]");
        }
        req.seed = static_cast<uint32_t>(value);
    }

    if (j.contains("top_logprobs") && !j.at("top_logprobs").is_null()) {
        if (!j.at("top_logprobs").is_number_integer()) {
            throw std::runtime_error("request field 'top_logprobs' must be an integer");
        }
        const int64_t value = j.at("top_logprobs").get<int64_t>();
        if (value < 0 || value > 20) {
            throw std::runtime_error("request field 'top_logprobs' must be in [0, 20]");
        }
        req.top_logprobs = static_cast<int>(value);
    }

    if (j.contains("target_token_ids") && !j.at("target_token_ids").is_null()) {
        if (!j.at("target_token_ids").is_array()) {
            throw std::runtime_error("request field 'target_token_ids' must be an array of integers");
        }
        for (const auto & item : j.at("target_token_ids")) {
            if (!item.is_number_integer()) {
                throw std::runtime_error("request field 'target_token_ids' must contain only integers");
            }
            const int64_t value = item.get<int64_t>();
            if (value < 0 || value > 0x7fffffffLL) {
                throw std::runtime_error("request field 'target_token_ids' entries must be >= 0");
            }
            req.target_token_ids.push_back(static_cast<int32_t>(value));
        }
    }

    if (j.contains("target_tokens") && !j.at("target_tokens").is_null()) {
        if (!j.at("target_tokens").is_array()) {
            throw std::runtime_error("request field 'target_tokens' must be an array of strings");
        }
        for (const auto & item : j.at("target_tokens")) {
            if (!item.is_string()) {
                throw std::runtime_error("request field 'target_tokens' must contain only strings");
            }
            req.target_tokens.push_back(item.get<std::string>());
        }
    }

    return req;
}

GenerateRequest parse_generate_request(const std::string & body) {
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(body);
    } catch (const std::exception & err) {
        throw std::runtime_error(std::string("invalid JSON: ") + err.what());
    }
    return parse_generate_request_json(j);
}

void apply_request_gbnf(const GenerateRequest & request, GenerateOptions & options) {
    if (!request.gbnf.empty()) {
        options.gbnf = request.gbnf;
        return;
    }
    if (!request.gbnf_path.empty()) {
        options.gbnf = read_text_file(request.gbnf_path);
    }
}

namespace {

nlohmann::json token_logprob_to_json(const TokenLogprob & entry) {
    nlohmann::json item;
    item["token_id"] = entry.token_id;
    item["token"] = entry.token;
    item["logit"] = entry.logit;
    item["logprob"] = entry.logprob;
    item["probability"] = entry.probability;
    return item;
}

} // namespace

nlohmann::json result_to_json(const GenerateResult & result) {
    nlohmann::json j;
    j["mode"] = result.mode;
    j["status"] = result.status;
    j["text"] = result.text;
    j["tokens_generated"] = result.tokens_generated;
    j["probe_score"] = result.probe_score;
    j["callback_detached_for_decode"] = result.callback_detached_for_decode;
    j["prefill_ms"] = result.prefill_ms;
    j["decode_ms"] = result.decode_ms;
    j["tok_per_s"] = result.tok_per_s;

    j["token_ids"] = result.token_ids;
    j["cartridge"] = result.cartridge;
    j["prefill_mode"] = result.prefill_mode;
    j["probe_ran"] = result.probe_ran;
    j["final_token_reevaluated"] = result.final_token_reevaluated;
    if (result.has_first_token_logprobs) {
        nlohmann::json lp;
        lp["log_softmax_logsumexp"] = result.first_token_logprobs.log_softmax_logsumexp;
        lp["argmax_token_id"] = result.first_token_logprobs.argmax_token_id;
        lp["top_logprobs"] = nlohmann::json::array();
        for (const auto & entry : result.first_token_logprobs.top_logprobs) {
            lp["top_logprobs"].push_back(token_logprob_to_json(entry));
        }
        lp["target_logprobs"] = nlohmann::json::array();
        for (const auto & entry : result.first_token_logprobs.target_logprobs) {
            lp["target_logprobs"].push_back(token_logprob_to_json(entry));
        }
        j["first_token_logprobs"] = std::move(lp);
    }
    if (!result.error.empty()) {
        j["error"] = result.error;
    }
    return j;
}

nlohmann::json error_to_json(const std::string & message, const std::string & mode) {
    nlohmann::json j;
    j["mode"] = mode;
    j["status"] = "error";
    j["text"] = "";
    j["tokens_generated"] = 0;
    j["probe_score"] = 0.0f;
    j["callback_detached_for_decode"] = false;
    j["prefill_ms"] = 0.0;
    j["decode_ms"] = 0.0;
    j["tok_per_s"] = 0.0;
    j["error"] = message;
    return j;
}

nlohmann::json health_to_json(bool model_loaded) {
    nlohmann::json j;
    j["status"] = "ok";
    j["service"] = "onb-server";
    j["onb_spec_version"] = "ONB-0.1.0";
    j["model_loaded"] = model_loaded;
    return j;
}

} // namespace onb
