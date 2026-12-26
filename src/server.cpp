#include "onb/api.hpp"
#include "onb/runtime.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(std::ostream & os) {
    os << "Usage: onb-server --model <base.gguf> [--cartridge <dir> ...] "
          "[--host 127.0.0.1] [--port 8080] [--n-ctx 2048] [--threads N] [--verbose]\n";
}

std::string need_value(int argc, char ** argv, int & i, const char * flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + flag);
    }
    return argv[++i];
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::vector<std::string> cartridge_dirs;
    std::string host = "127.0.0.1";
    int port = 8080;
    uint32_t n_ctx = 2048;
    int threads = 0;
    int gpu_layers = 0;
    bool verbose = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(std::cout);
                return 0;
            } else if (arg == "--model") {
                model_path = need_value(argc, argv, i, "--model");
            } else if (arg == "--cartridge") {
                cartridge_dirs.push_back(need_value(argc, argv, i, "--cartridge"));
            } else if (arg == "--host") {
                host = need_value(argc, argv, i, "--host");
            } else if (arg == "--port") {
                port = std::stoi(need_value(argc, argv, i, "--port"));
            } else if (arg == "--n-ctx") {
                n_ctx = static_cast<uint32_t>(std::stoul(need_value(argc, argv, i, "--n-ctx")));
            } else if (arg == "--threads") {
                threads = std::stoi(need_value(argc, argv, i, "--threads"));
            } else if (arg == "--gpu-layers") {
                gpu_layers = std::stoi(need_value(argc, argv, i, "--gpu-layers"));
            } else if (arg == "--verbose") {
                verbose = true;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (model_path.empty()) {
            throw std::runtime_error("--model is required");
        }
        if (port <= 0 || port > 65535) {
            throw std::runtime_error("--port must be in [1, 65535]");
        }

        onb::RuntimeConfig config;
        config.model_path = model_path;
        config.cartridge_dirs = cartridge_dirs;
        config.n_ctx = n_ctx;
        config.n_threads = threads;
        config.n_gpu_layers = gpu_layers;

        onb::configure_llama_logging(verbose);
        onb::Runtime runtime(config);
        std::mutex runtime_mutex;

        httplib::Server server;
        server.set_payload_max_length(1 << 20);

        server.Get("/health", [](const httplib::Request &, httplib::Response & res) {
            res.status = 200;
            res.set_content(onb::health_to_json(true).dump(), "application/json");
        });

        server.Post("/v1/onb/generate", [&](const httplib::Request & req, httplib::Response & res) {
            try {
                const nlohmann::json body = nlohmann::json::parse(req.body);
                const onb::GenerateRequest parsed = onb::parse_generate_request_json(body);
                onb::GenerateOptions options;
                options.prompt = parsed.prompt;
                options.mode = parsed.mode;
                options.cartridge = parsed.cartridge;
                options.max_tokens = parsed.max_tokens;
                options.temperature = parsed.temperature;
                options.seed = parsed.seed;
                options.top_logprobs = parsed.top_logprobs;
                options.target_token_ids = parsed.target_token_ids;
                options.target_tokens = parsed.target_tokens;
                onb::apply_request_gbnf(parsed, options);

                onb::GenerateResult result;
                {
                    std::lock_guard<std::mutex> lock(runtime_mutex);
                    result = runtime.generate(options);
                }
                res.status = result.status == "error" ? 500 : 200;
                res.set_content(onb::result_to_json(result).dump(), "application/json");
            } catch (const std::exception & err) {
                res.status = 400;
                res.set_content(onb::error_to_json(err.what()).dump(), "application/json");
            }
        });

        std::cerr << "[onb-server] listening on http://" << host << ":" << port
                  << " (model=" << model_path << ", cartridges="
                  << runtime.cartridges().size() << ")\n";
        if (!server.listen(host, port)) {
            std::cerr << "[onb-server] failed to listen on " << host << ":" << port << "\n";
            return 1;
        }
        return 0;
    } catch (const std::exception & err) {
        std::cerr << "onb-server error: " << err.what() << "\n";
        print_usage(std::cerr);
        return 1;
    }
}
