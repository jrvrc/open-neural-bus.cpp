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
          "[--max-tokens N] [--temp T] [--seed S] [--n-ctx N] [--threads N] [--json]\n";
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

        onb::Runtime runtime(config);

        onb::GenerateOptions options;
        options.prompt = prompt;
        options.mode = mode;
        options.max_tokens = max_tokens;
        options.temperature = temperature;
        options.seed = seed;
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
