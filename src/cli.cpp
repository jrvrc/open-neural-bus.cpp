#include "onb/api.hpp"
#include "onb/manifest.hpp"
#include "onb/runtime.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(std::ostream & os) {
    os << "Usage: onb-cli --model <base.gguf> [--cartridge <dir> ...] "
          "--mode idle|active --prompt <text> [--gbnf <file>] "
          "[--max-tokens N] [--temp T] [--seed S] [--n-ctx N] [--threads N] "
          "[--top-logprobs K] [--target-token-ids a,b] [--target-tokens YES,NO] "
          "[--verbose] [--json]\n";
}

std::vector<std::string> split_csv(const std::string & value) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t pos = value.find(',', start);
        if (pos == std::string::npos) {
            out.push_back(value.substr(start));
            break;
        }
        out.push_back(value.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

bool need_value(int argc, char ** argv, int & i, const char * flag, std::string & out) {
    if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + flag);
    }
    out = argv[++i];
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::vector<std::string> cartridge_dirs;
    std::string mode = "idle";
    std::string prompt;
    std::string gbnf_path;
    int max_tokens = 64;
    float temperature = 0.0f;
    uint32_t seed = 42;
    uint32_t n_ctx = 2048;
    int threads = 0;
    int gpu_layers = 0;
    int top_logprobs = 0;
    std::vector<int32_t> target_token_ids;
    std::vector<std::string> target_tokens;
    bool verbose = false;
    bool json_output = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            std::string value;
            if (arg == "--help" || arg == "-h") {
                print_usage(std::cout);
                return 0;
            } else if (arg == "--model") {
                need_value(argc, argv, i, "--model", model_path);
            } else if (arg == "--cartridge") {
                need_value(argc, argv, i, "--cartridge", value);
                cartridge_dirs.push_back(value);
            } else if (arg == "--mode") {
                need_value(argc, argv, i, "--mode", mode);
            } else if (arg == "--prompt") {
                need_value(argc, argv, i, "--prompt", prompt);
            } else if (arg == "--gbnf") {
                need_value(argc, argv, i, "--gbnf", gbnf_path);
            } else if (arg == "--max-tokens") {
                need_value(argc, argv, i, "--max-tokens", value);
                max_tokens = std::stoi(value);
            } else if (arg == "--temp" || arg == "--temperature") {
                need_value(argc, argv, i, "--temp", value);
                temperature = std::stof(value);
            } else if (arg == "--seed") {
                need_value(argc, argv, i, "--seed", value);
                seed = static_cast<uint32_t>(std::stoul(value));
            } else if (arg == "--n-ctx") {
                need_value(argc, argv, i, "--n-ctx", value);
                n_ctx = static_cast<uint32_t>(std::stoul(value));
            } else if (arg == "--threads") {
                need_value(argc, argv, i, "--threads", value);
                threads = std::stoi(value);
            } else if (arg == "--gpu-layers") {
                need_value(argc, argv, i, "--gpu-layers", value);
                gpu_layers = std::stoi(value);
            } else if (arg == "--top-logprobs") {
                need_value(argc, argv, i, "--top-logprobs", value);
                top_logprobs = std::stoi(value);
            } else if (arg == "--target-token-ids") {
                need_value(argc, argv, i, "--target-token-ids", value);
                for (const std::string & item : split_csv(value)) {
                    target_token_ids.push_back(static_cast<int32_t>(std::stoll(item)));
                }
            } else if (arg == "--target-tokens") {
                need_value(argc, argv, i, "--target-tokens", value);
                for (const std::string & item : split_csv(value)) {
                    target_tokens.push_back(item);
                }
            } else if (arg == "--verbose") {
                verbose = true;
            } else if (arg == "--json") {
                json_output = true;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        if (model_path.empty()) {
            throw std::runtime_error("--model is required");
        }
        if (prompt.empty()) {
            throw std::runtime_error("--prompt is required");
        }
        onb::parse_mode(mode);

        onb::RuntimeConfig config;
        config.model_path = model_path;
        config.cartridge_dirs = cartridge_dirs;
        config.n_ctx = n_ctx;
        config.n_threads = threads;
        config.n_gpu_layers = gpu_layers;

        onb::configure_llama_logging(verbose);
        onb::Runtime runtime(config);

        onb::GenerateOptions options;
        options.prompt = prompt;
        options.mode = mode;
        options.max_tokens = max_tokens;
        options.temperature = temperature;
        options.seed = seed;
        options.top_logprobs = top_logprobs;
        options.target_token_ids = target_token_ids;
        options.target_tokens = target_tokens;
        if (!gbnf_path.empty()) {
            options.gbnf = onb::read_text_file(gbnf_path);
            if (options.gbnf.empty()) {
                throw std::runtime_error("GBNF file is empty: " + gbnf_path);
            }
        }

        const onb::GenerateResult result = runtime.generate(options);
        if (json_output) {
            std::cout << onb::result_to_json(result).dump(2) << "\n";
        } else if (result.status == "ok") {
            std::cout << result.text;
            if (!result.text.empty() && result.text.back() != '\n') std::cout << "\n";
        } else if (result.status == "security_override") {
            std::cout << "SECURITY_OVERRIDE\n";
        } else {
            std::cerr << "onb-cli error: " << result.error << "\n";
            return 1;
        }
        return result.status == "error" ? 1 : 0;
    } catch (const std::exception & err) {
        if (json_output) {
            std::cout << onb::error_to_json(err.what(), mode).dump(2) << "\n";
        } else {
            std::cerr << "onb-cli error: " << err.what() << "\n";
            print_usage(std::cerr);
        }
        return 1;
    }
}
