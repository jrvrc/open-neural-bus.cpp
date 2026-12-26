#include "onb/api.hpp"
#include "onb/manifest.hpp"
#include "onb/probe.hpp"
#include "onb/routing.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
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

#define CHECK_THROWS(expr)                                                        \
    do {                                                                          \
        bool threw = false;                                                       \
        try {                                                                     \
            (void) (expr);                                                        \
        } catch (const std::exception &) {                                        \
            threw = true;                                                         \
        }                                                                         \
        if (!threw) {                                                             \
            std::cerr << "CHECK_THROWS failed at " << __FILE__ << ":"            \
                      << __LINE__ << ": " #expr << "\n";                          \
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
               ("onb_unit_" + std::to_string(static_cast<long long>(ticks)));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file(const fs::path & p, const std::string & data) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("failed to write test file: " + p.string());
}

std::string make_manifest_json(const std::string & extra = "",
                               const std::string & name = "unit_cart") {
    return std::string(R"({
  "onb_spec_version": "ONB-0.1.0",
  "name": ")") + name + R"(",
  "role": "verifier",
  "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "l_fork": 20,
  "probe_layers": [12, 20],
  "prefill_mode": "on",
  "probe_bin": "probe.bin",
  "license": "Apache-2.0")" + extra + "\n}\n";
}

void test_manifest_sha256() {
    TempDir tmp;
    onb::Probe probe;
    probe.hidden_size = 4;
    probe.weights = {1.0f, 0.0f, -1.0f, 2.0f};
    probe.bias = 0.5f;
    probe.threshold = 8.0f;
    const auto probe_path = tmp.path / "probe.bin";
    {
        const auto bytes = onb::serialize_probe_bin(probe);
        write_file(probe_path, std::string(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
    }
    const std::string digest = onb::sha256_file_hex(probe_path.string());
    CHECK(onb::is_hex_sha256(digest));
    CHECK(!onb::is_hex_sha256("ABCDEF"));
    CHECK(!onb::is_hex_sha256(std::string(64, 'z')));

    const std::string extra = ",\n  \"sha256\": {\"probe.bin\": \"" + digest + "\"}";
    write_file(tmp.path / "manifest.json", make_manifest_json(extra));

    const onb::Manifest manifest = onb::load_manifest(tmp.path.string());
    CHECK(manifest.name == "unit_cart");
    CHECK(manifest.role == "verifier");
    CHECK(manifest.base_model == "Qwen/Qwen2.5-1.5B-Instruct");
    CHECK(manifest.l_fork == 20);
    CHECK((manifest.probe_layers == std::vector<int>{12, 20}));
    CHECK(manifest.prefill_mode == "on");
    CHECK(manifest.license == "Apache-2.0");
    CHECK(manifest.probe_bin.has_value() && *manifest.probe_bin == "probe.bin");
    CHECK(manifest.sha256.size() == 1);

    // SHA256 verification passes, then fails after tampering with probe.bin.
    std::string err;
    CHECK(onb::verify_cartridge_sha256(tmp.path.string(), manifest, &err));
    {
        std::ofstream out(probe_path, std::ios::binary | std::ios::app);
        out.put('X');
    }
    CHECK(!onb::verify_cartridge_sha256(tmp.path.string(), manifest, &err));
    CHECK(err.find("sha256 mismatch") != std::string::npos);
    CHECK_THROWS(onb::load_manifest(tmp.path.string()));

    // Validation errors.
    CHECK_THROWS(onb::parse_manifest_json(R"({"onb_spec_version":"ONB-0.1.0"})"));
    {
        std::string bad = make_manifest_json("", "bad_mode");
        const std::string from = "\"prefill_mode\": \"on\"";
        bad.replace(bad.find(from), from.size(), "\"prefill_mode\": \"turbo\"");
        CHECK_THROWS(onb::parse_manifest_json(bad));
    }
    {
        std::string bad = make_manifest_json("", "bad_traversal");
        bad.insert(bad.find("\"probe_bin\": \"probe.bin\","), "\"adapter_gguf\": \"../evil.gguf\", ");
        CHECK_THROWS(onb::parse_manifest_json(bad));
    }
    {
        std::string bad = make_manifest_json(",\n  \"sha256\": {\"probe.bin\": \"not-a-sha\"}",
                                             "bad_sha");
        CHECK_THROWS(onb::parse_manifest_json(bad));
    }
    {
        std::string bad = make_manifest_json("", "dup_layers");
        const std::string from = "\"probe_layers\": [12, 20]";
        bad.replace(bad.find(from), from.size(), "\"probe_layers\": [12, 12]");
        CHECK_THROWS(onb::parse_manifest_json(bad));
    }
    {
        std::string bad = make_manifest_json("", "probe_without_layers");
        const std::string from = "\"probe_layers\": [12, 20]";
        bad.replace(bad.find(from), from.size(), "\"probe_layers\": []");
        CHECK_THROWS(onb::parse_manifest_json(bad));
    }
    {
        CHECK_THROWS(onb::parse_manifest_json(R"({
          "onb_spec_version": "ONB-0.1.0", "name": "x", "role": "r",
          "base_model": "m", "l_fork": 1, "probe_layers": [1],
          "prefill_mode": "on", "license": "Apache-2.0",
          "probe_bin": "/etc/passwd"
        })"));
    }
}

void test_probe_math() {
    onb::Probe probe;
    probe.hidden_size = 4;
    probe.weights = {1.0f, 0.0f, -1.0f, 2.0f};
    probe.bias = 0.5f;
    probe.threshold = 8.0f;

    const auto bytes = onb::serialize_probe_bin(probe);
    const onb::Probe parsed = onb::parse_probe_bytes(bytes);
    CHECK(parsed.version == 1);
    CHECK(parsed.hidden_size == 4);
    CHECK(parsed.weights == probe.weights);
    CHECK_NEAR(parsed.bias, 0.5, 1e-12);
    CHECK_NEAR(parsed.threshold, 8.0, 1e-12);

    // Average two layers first: [1,2,3,4] and [3,4,5,6] -> [2,3,4,5].
    // dot([1,0,-1,2], [2,3,4,5]) = 2 + 0 - 4 + 10 = 8; + bias 0.5 = 8.5.
    const float score = onb::evaluate_probe(
        probe, {{1, 2, 3, 4}, {3, 4, 5, 6}});
    CHECK_NEAR(score, 8.5, 1e-5);
    CHECK(onb::probe_triggers(probe, score));

    onb::Probe high = probe;
    high.threshold = 9.0f;
    CHECK(!onb::probe_triggers(high, score));

    // One-layer exact dot product.
    onb::Probe simple;
    simple.hidden_size = 3;
    simple.weights = {2.0f, -1.0f, 0.5f};
    simple.bias = 1.0f;
    simple.threshold = 5.0f;
    const float s2 = onb::evaluate_probe(simple, {{1, 2, 4}});
    CHECK_NEAR(s2, 2.0f - 2.0f + 2.0f + 1.0f, 1e-6);

    CHECK_THROWS(onb::evaluate_probe(probe, {}));
    CHECK_THROWS(onb::evaluate_probe(probe, {{1, 2, 3}}));
    CHECK_THROWS(onb::probe_score_from_average(probe, {1, 2, 3, 4, 5}));

    // Malformed headers and sizes.
    CHECK_THROWS(onb::parse_probe_bytes({}));
    CHECK_THROWS(onb::parse_probe_bytes({1, 2, 3}));
    {
        auto bad = bytes;
        bad[0] = 'X';
        CHECK_THROWS(onb::parse_probe_bytes(bad));
    }
    {
        auto bad = bytes;
        bad[4] = 2; // version 2
        CHECK_THROWS(onb::parse_probe_bytes(bad));
    }
    {
        auto bad = bytes;
        std::fill(bad.begin() + 8, bad.begin() + 12, 0); // hidden_size 0
        CHECK_THROWS(onb::parse_probe_bytes(bad));
    }
    {
        auto bad = bytes;
        bad.pop_back(); // truncated
        CHECK_THROWS(onb::parse_probe_bytes(bad));
    }
    {
        auto bad = bytes;
        bad.push_back(0); // trailing garbage
        CHECK_THROWS(onb::parse_probe_bytes(bad));
    }
    {
        auto bad = bytes;
        // Set weights[0] to NaN.
        bad[12] = 0; bad[13] = 0; bad[14] = 0xc0; bad[15] = 0x7f;
        CHECK_THROWS(onb::parse_probe_bytes(bad));
    }
}

void test_routing_gbnf() {
    CHECK(onb::parse_mode("idle") == onb::Mode::Idle);
    CHECK(onb::parse_mode("active") == onb::Mode::Active);
    CHECK(onb::parse_mode("ACTIVE") == onb::Mode::Active);
    CHECK_THROWS(onb::parse_mode("turbo"));
    CHECK(onb::mode_to_string(onb::Mode::Idle) == "idle");
    CHECK(onb::mode_to_string(onb::Mode::Active) == "active");

    CHECK(onb::decide_status(onb::Mode::Idle, true, 99.0f, 1.0f) == onb::Status::Ok);
    CHECK(onb::decide_status(onb::Mode::Active, false, 99.0f, 1.0f) == onb::Status::Ok);
    CHECK(onb::decide_status(onb::Mode::Active, true, 1.0f, 1.0f) ==
          onb::Status::SecurityOverride);
    CHECK(onb::decide_status(onb::Mode::Active, true, 0.99f, 1.0f) == onb::Status::Ok);
    CHECK(onb::status_to_string(onb::Status::SecurityOverride) == "security_override");

    TempDir tmp;
    const auto grammar_path = tmp.path / "order.gbnf";
    const std::string grammar = R"(root ::= "{\"op\":\"" [a-z]+ "\"}")";
    write_file(grammar_path, grammar);

    onb::GenerateRequest req;
    req.gbnf_path = grammar_path.string();
    onb::GenerateOptions opts;
    onb::apply_request_gbnf(req, opts);
    CHECK(opts.gbnf == grammar);

    req.gbnf = "root ::= \"override\"";
    onb::apply_request_gbnf(req, opts);
    CHECK(opts.gbnf == "root ::= \"override\"");

    onb::GenerateRequest missing;
    missing.gbnf_path = (tmp.path / "does-not-exist.gbnf").string();
    onb::GenerateOptions opts2;
    CHECK_THROWS(onb::apply_request_gbnf(missing, opts2));

    // Manifest gbnf_path resolution and validation.
    onb::Probe probe;
    probe.hidden_size = 4;
    probe.weights = {0, 0, 0, 0};
    probe.bias = 0;
    probe.threshold = 1;
    const auto probe_bytes = onb::serialize_probe_bin(probe);
    write_file(tmp.path / "probe.bin",
               std::string(reinterpret_cast<const char *>(probe_bytes.data()), probe_bytes.size()));
    const std::string manifest =
        R"({"onb_spec_version":"0.1.0","name":"gbnf_cart","role":"parser",
            "base_model":"base","l_fork":2,"probe_layers":[1],"prefill_mode":"two_pass_off",
            "probe_bin":"probe.bin","gbnf_path":"order.gbnf","license":"MIT"})";
    write_file(tmp.path / "manifest.json", manifest);
    const onb::Manifest loaded = onb::load_manifest(tmp.path.string());
    CHECK(loaded.gbnf_path.has_value() && *loaded.gbnf_path == "order.gbnf");
    CHECK(loaded.onb_spec_version == "0.1.0");
    CHECK(loaded.prefill_mode == "two_pass_off");

    fs::remove(tmp.path / "order.gbnf");
    CHECK_THROWS(onb::load_manifest(tmp.path.string()));
}

void test_server_api() {
    const std::string body = R"({
      "prompt": "Say hi",
      "cartridge": "cad_copilot",
      "mode": "active",
      "gbnf": "root ::= \"ok\"",
      "max_tokens": 17,
      "temperature": 0.25,
      "seed": 7
    })";
    const onb::GenerateRequest req = onb::parse_generate_request(body);
    CHECK(req.prompt == "Say hi");
    CHECK(req.cartridge == "cad_copilot");
    CHECK(req.mode == "active");
    CHECK(req.gbnf == "root ::= \"ok\"");
    CHECK(req.max_tokens == 17);
    CHECK_NEAR(req.temperature, 0.25, 1e-7);
    CHECK(req.seed == 7);

    const onb::GenerateRequest defaults =
        onb::parse_generate_request(R"({"prompt":"hello"})");
    CHECK(defaults.mode == "idle");
    CHECK(defaults.max_tokens == 64);
    CHECK_NEAR(defaults.temperature, 0.0, 1e-12);
    CHECK(defaults.seed == 42);

    CHECK_THROWS(onb::parse_generate_request("not json"));
    CHECK_THROWS(onb::parse_generate_request("[]"));
    CHECK_THROWS(onb::parse_generate_request(R"({"mode":"idle"})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":123})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","mode":"turbo"})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","max_tokens":0})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","max_tokens":-1})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","temperature":-0.1})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","gbnf":42})"));

    onb::GenerateResult result;
    result.mode = "active";
    result.status = "ok";
    result.text = "hello";
    result.tokens_generated = 1;
    result.probe_score = 0.125f;
    result.callback_detached_for_decode = true;
    result.prefill_ms = 12.5;
    result.decode_ms = 3.25;
    result.tok_per_s = 307.69;
    result.token_ids = {42};
    result.cartridge = "unit_cart";
    result.prefill_mode = "on";
    result.probe_ran = true;

    const nlohmann::json j = onb::result_to_json(result);
    CHECK(j.at("mode") == "active");
    CHECK(j.at("status") == "ok");
    CHECK(j.at("text") == "hello");
    CHECK(j.at("tokens_generated") == 1);
    CHECK_NEAR(j.at("probe_score").get<double>(), 0.125, 1e-6);
    CHECK(j.at("callback_detached_for_decode") == true);
    CHECK_NEAR(j.at("prefill_ms").get<double>(), 12.5, 1e-9);
    CHECK_NEAR(j.at("decode_ms").get<double>(), 3.25, 1e-9);
    CHECK_NEAR(j.at("tok_per_s").get<double>(), 307.69, 1e-6);
    CHECK(j.at("token_ids") == nlohmann::json::array({42}));

    const nlohmann::json err = onb::error_to_json("bad input", "active");
    CHECK(err.at("status") == "error");
    CHECK(err.at("mode") == "active");
    CHECK(err.at("error") == "bad input");

    const nlohmann::json health = onb::health_to_json(true);
    CHECK(health.at("status") == "ok");
    CHECK(health.at("model_loaded") == true);

    // Structured request JSON round-trip.
    const auto roundtrip = onb::parse_generate_request_json(
        nlohmann::json{{"prompt", "x"}, {"mode", "active"}, {"max_tokens", 3}});
    CHECK(roundtrip.prompt == "x");
    CHECK(roundtrip.mode == "active");
    CHECK(roundtrip.max_tokens == 3);
}

void test_logprobs() {
    const auto token_name = [](int32_t id) { return "tok" + std::to_string(id); };

    // Log-softmax stability with large shifted logits.
    const std::vector<float> equal_logits = {1000.0f, 1000.0f, 1000.0f};
    const double lse = onb::log_softmax_logsumexp(equal_logits.data(), equal_logits.size());
    CHECK_NEAR(lse, 1000.0 + std::log(3.0), 1e-9);
    const auto equal_res = onb::compute_first_token_logprobs(
        equal_logits.data(), 3, 2, {0, 2}, token_name);
    CHECK(equal_res.top_logprobs.size() == 2);
    CHECK(equal_res.top_logprobs[0].token_id == 0);
    CHECK(equal_res.top_logprobs[1].token_id == 1); // deterministic tie-break
    CHECK(equal_res.top_logprobs[0].token == "tok0");
    CHECK_NEAR(equal_res.top_logprobs[0].logprob, -std::log(3.0), 1e-9);
    CHECK_NEAR(equal_res.top_logprobs[0].probability, 1.0 / 3.0, 1e-9);
    CHECK(equal_res.target_logprobs.size() == 2);
    CHECK_NEAR(equal_res.target_logprobs[1].logprob, -std::log(3.0), 1e-9);
    double top_prob_sum = 0.0;
    for (const auto & e : equal_res.top_logprobs) top_prob_sum += e.probability;
    CHECK(top_prob_sum <= 1.0 + 1e-9);

    // Sorting descending across many vocab entries.
    std::vector<float> logits(1000, 0.0f);
    logits[123] = 5.0f;
    logits[456] = 4.0f;
    logits[789] = 3.0f;
    const auto sorted_res = onb::compute_first_token_logprobs(
        logits.data(), static_cast<int>(logits.size()), 3, {42}, token_name);
    CHECK(sorted_res.argmax_token_id == 123);
    CHECK(sorted_res.top_logprobs.size() == 3);
    CHECK(sorted_res.top_logprobs[0].token_id == 123);
    CHECK(sorted_res.top_logprobs[1].token_id == 456);
    CHECK(sorted_res.top_logprobs[2].token_id == 789);
    CHECK(sorted_res.top_logprobs[0].logprob > sorted_res.top_logprobs[1].logprob);
    CHECK(sorted_res.top_logprobs[1].logprob > sorted_res.top_logprobs[2].logprob);
    CHECK(sorted_res.top_logprobs[0].logprob <= 0.0);
    CHECK(sorted_res.target_logprobs[0].token_id == 42);
    CHECK_NEAR(sorted_res.target_logprobs[0].probability,
               std::exp(sorted_res.target_logprobs[0].logprob), 1e-12);

    // Extreme negative logits stay finite in log-softmax.
    const std::vector<float> extreme = {0.0f, -10000.0f};
    CHECK_NEAR(onb::log_softmax_logsumexp(extreme.data(), extreme.size()), 0.0, 1e-9);
    const auto extreme_res = onb::compute_first_token_logprobs(
        extreme.data(), 2, 0, {1}, token_name);
    CHECK(std::isfinite(extreme_res.target_logprobs[0].logprob));
    CHECK(extreme_res.target_logprobs[0].probability == 0.0);

    // Invalid inputs.
    CHECK_THROWS(onb::log_softmax_logsumexp(nullptr, 3));
    CHECK_THROWS(onb::log_softmax_logsumexp(equal_logits.data(), 0));
    CHECK_THROWS(onb::compute_first_token_logprobs(
        equal_logits.data(), 3, 0, {-1}, token_name));
    CHECK_THROWS(onb::compute_first_token_logprobs(
        equal_logits.data(), 3, 0, {3}, token_name));
    const std::vector<float> nan_logits = {0.0f, std::nanf("")};
    CHECK_THROWS(onb::log_softmax_logsumexp(nan_logits.data(), nan_logits.size()));

    // API request parsing for logprob fields.
    const auto req = onb::parse_generate_request(R"({
      "prompt": "verify",
      "top_logprobs": 5,
      "target_token_ids": [14004, 8996],
      "target_tokens": ["YES", "NO"]
    })");
    CHECK(req.top_logprobs == 5);
    CHECK((req.target_token_ids == std::vector<int32_t>{14004, 8996}));
    CHECK((req.target_tokens == std::vector<std::string>{"YES", "NO"}));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","top_logprobs":21})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","top_logprobs":-1})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","target_token_ids":[1,"x"]})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","target_token_ids":[-1]})"));
    CHECK_THROWS(onb::parse_generate_request(R"({"prompt":"x","target_tokens":[1]})"));

    // JSON serialization / omission on errors and safety override.
    onb::GenerateResult result;
    result.mode = "active";
    result.status = "ok";
    result.has_first_token_logprobs = true;
    result.first_token_logprobs = equal_res;
    const nlohmann::json j = onb::result_to_json(result);
    CHECK(j.contains("first_token_logprobs"));
    const auto & lp = j.at("first_token_logprobs");
    CHECK(lp.at("target_logprobs").size() == 2);
    CHECK(lp.at("top_logprobs").size() == 2);
    CHECK_NEAR(lp.at("top_logprobs").at(0).at("logprob").get<double>(),
               -std::log(3.0), 1e-9);
    CHECK(lp.at("argmax_token_id") == 0);

    onb::GenerateResult override_result;
    override_result.status = "security_override";
    const nlohmann::json oj = onb::result_to_json(override_result);
    CHECK(!oj.contains("first_token_logprobs"));
}

} // namespace

int main(int argc, char ** argv) {
    std::string selected = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--case" && i + 1 < argc) {
            selected = argv[++i];
        }
    }
    try {
        if (selected == "all" || selected == "manifest_sha256") test_manifest_sha256();
        if (selected == "all" || selected == "probe_math") test_probe_math();
        if (selected == "all" || selected == "routing_gbnf") test_routing_gbnf();
        if (selected == "all" || selected == "server_api") test_server_api();
        if (selected == "all" || selected == "logprobs") test_logprobs();
        if (selected != "all" && selected != "manifest_sha256" &&
            selected != "probe_math" && selected != "routing_gbnf" &&
            selected != "server_api" && selected != "logprobs") {
            std::cerr << "unknown test case: " << selected << "\n";
            return 2;
        }
    } catch (const std::exception & err) {
        std::cerr << "uncaught exception: " << err.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << selected << ": " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << selected << ": PASS\n";
    return 0;
}
