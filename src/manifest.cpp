#include "onb/manifest.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace onb {
namespace fs = std::filesystem;

namespace {

bool has_control_chars(const std::string & s) {
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7f) return true;
    }
    return false;
}

std::string get_required_string(const nlohmann::json & j, const char * key) {
    if (!j.contains(key) || !j.at(key).is_string()) {
        throw std::runtime_error(std::string("manifest: missing or non-string field '") + key + "'");
    }
    const std::string value = j.at(key).get<std::string>();
    if (value.empty()) {
        throw std::runtime_error(std::string("manifest: field '") + key + "' must be non-empty");
    }
    if (has_control_chars(value)) {
        throw std::runtime_error(std::string("manifest: field '") + key + "' contains control characters");
    }
    return value;
}

std::optional<std::string> get_optional_string(const nlohmann::json & j, const char * key) {
    if (!j.contains(key) || j.at(key).is_null()) return std::nullopt;
    if (!j.at(key).is_string()) {
        throw std::runtime_error(std::string("manifest: field '") + key + "' must be a string");
    }
    const std::string value = j.at(key).get<std::string>();
    if (value.empty()) {
        throw std::runtime_error(std::string("manifest: field '") + key + "' must be non-empty when present");
    }
    if (has_control_chars(value)) {
        throw std::runtime_error(std::string("manifest: field '") + key + "' contains control characters");
    }
    return value;
}

int get_required_int(const nlohmann::json & j, const char * key) {
    if (!j.contains(key) || !j.at(key).is_number_integer()) {
        throw std::runtime_error(std::string("manifest: missing or non-integer field '") + key + "'");
    }
    return j.at(key).get<int>();
}

} // namespace

std::string validate_relative_path(const std::string & rel) {
    if (rel.empty()) {
        throw std::runtime_error("manifest: path must not be empty");
    }
    if (has_control_chars(rel)) {
        throw std::runtime_error("manifest: path contains control characters: '" + rel + "'");
    }
    if (rel[0] == '/' || rel[0] == '\\') {
        throw std::runtime_error("manifest: absolute path is not allowed: '" + rel + "'");
    }
    if (rel.find(':') != std::string::npos && rel.size() >= 2 &&
        std::isalpha(static_cast<unsigned char>(rel[0])) && rel[1] == ':') {
        throw std::runtime_error("manifest: drive-qualified path is not allowed: '" + rel + "'");
    }
    fs::path p(rel);
    if (p.is_absolute()) {
        throw std::runtime_error("manifest: absolute path is not allowed: '" + rel + "'");
    }
    for (const auto & part : p) {
        if (part == "..") {
            throw std::runtime_error("manifest: parent traversal ('..') is not allowed: '" + rel + "'");
        }
    }
    return rel;
}

std::string resolve_cartridge_path(const std::string & cartridge_dir,
                                   const std::string & rel) {
    validate_relative_path(rel);
    return (fs::path(cartridge_dir) / fs::path(rel)).lexically_normal().string();
}

void validate_manifest(const Manifest & m) {
    if (m.onb_spec_version != "ONB-0.1.0" && m.onb_spec_version != "0.1.0") {
        throw std::runtime_error("manifest: unsupported onb_spec_version '" +
                                 m.onb_spec_version + "' (expected ONB-0.1.0)");
    }
    if (m.name.empty()) throw std::runtime_error("manifest: 'name' must be non-empty");
    if (m.role.empty()) throw std::runtime_error("manifest: 'role' must be non-empty");
    if (m.base_model.empty()) throw std::runtime_error("manifest: 'base_model' must be non-empty");
    if (m.license.empty()) throw std::runtime_error("manifest: 'license' must be non-empty");
    if (m.l_fork < 0) throw std::runtime_error("manifest: 'l_fork' must be >= 0");
    if (m.prefill_mode != "alora" && m.prefill_mode != "two_pass_off" &&
        m.prefill_mode != "on") {
        throw std::runtime_error("manifest: invalid prefill_mode '" + m.prefill_mode +
                                 "' (expected alora|two_pass_off|on)");
    }
    if (m.probe_layers.empty() && m.probe_bin.has_value()) {
        throw std::runtime_error("manifest: probe_layers must be non-empty when probe_bin is set");
    }
    std::set<int> seen;
    for (int layer : m.probe_layers) {
        if (layer < 0) {
            throw std::runtime_error("manifest: probe_layers entries must be >= 0");
        }
        if (!seen.insert(layer).second) {
            throw std::runtime_error("manifest: duplicate probe layer " + std::to_string(layer));
        }
    }
    if (m.cvec_scale < 0.0f || m.cvec_scale > 100.0f) {
        throw std::runtime_error("manifest: cvec_scale out of range [0, 100]");
    }
    if (m.cvec_layer_start < 0) {
        throw std::runtime_error("manifest: cvec_layer_start must be >= 0");
    }
    if (m.cvec_layer_end != -1 && m.cvec_layer_end < m.cvec_layer_start) {
        throw std::runtime_error("manifest: cvec_layer_end must be >= cvec_layer_start (or -1)");
    }
    for (const auto & [file, digest] : m.sha256) {
        validate_relative_path(file);
        if (!is_hex_sha256(digest)) {
            throw std::runtime_error("manifest: sha256 entry for '" + file +
                                     "' is not 64 lowercase hex chars");
        }
    }
    for (const auto * opt : {&m.adapter_gguf, &m.cvec_gguf, &m.probe_bin, &m.gbnf_path}) {
        if (opt->has_value()) {
            validate_relative_path(**opt);
        }
    }
}

Manifest parse_manifest_json(const std::string & json_text,
                             const std::string & cartridge_dir) {
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(json_text);
    } catch (const std::exception & err) {
        throw std::runtime_error(std::string("manifest: invalid JSON: ") + err.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error("manifest: root must be a JSON object");
    }

    Manifest m;
    m.onb_spec_version = get_required_string(j, "onb_spec_version");
    m.name = get_required_string(j, "name");
    m.role = get_required_string(j, "role");
    m.base_model = get_required_string(j, "base_model");
    m.l_fork = get_required_int(j, "l_fork");
    m.license = get_required_string(j, "license");
    m.prefill_mode = get_required_string(j, "prefill_mode");

    if (!j.contains("probe_layers") || !j.at("probe_layers").is_array()) {
        throw std::runtime_error("manifest: missing or non-array field 'probe_layers'");
    }
    for (const auto & item : j.at("probe_layers")) {
        if (!item.is_number_integer()) {
            throw std::runtime_error("manifest: probe_layers entries must be integers");
        }
        m.probe_layers.push_back(item.get<int>());
    }

    m.adapter_gguf = get_optional_string(j, "adapter_gguf");
    m.cvec_gguf = get_optional_string(j, "cvec_gguf");
    m.probe_bin = get_optional_string(j, "probe_bin");
    m.gbnf_path = get_optional_string(j, "gbnf_path");

    if (j.contains("sha256") && !j.at("sha256").is_null()) {
        if (!j.at("sha256").is_object()) {
            throw std::runtime_error("manifest: 'sha256' must be an object map");
        }
        for (auto it = j.at("sha256").begin(); it != j.at("sha256").end(); ++it) {
            if (!it.value().is_string()) {
                throw std::runtime_error("manifest: sha256 values must be strings");
            }
            m.sha256[it.key()] = it.value().get<std::string>();
        }
    }

    if (j.contains("cvec_scale")) {
        if (!j.at("cvec_scale").is_number()) {
            throw std::runtime_error("manifest: cvec_scale must be a number");
        }
        m.cvec_scale = j.at("cvec_scale").get<float>();
    }
    if (j.contains("cvec_layer_start")) {
        if (!j.at("cvec_layer_start").is_number_integer()) {
            throw std::runtime_error("manifest: cvec_layer_start must be an integer");
        }
        m.cvec_layer_start = j.at("cvec_layer_start").get<int>();
    }
    if (j.contains("cvec_layer_end")) {
        if (!j.at("cvec_layer_end").is_number_integer()) {
            throw std::runtime_error("manifest: cvec_layer_end must be an integer");
        }
        m.cvec_layer_end = j.at("cvec_layer_end").get<int>();
    }

    validate_manifest(m);

    if (!cartridge_dir.empty()) {
        for (const auto * opt : {&m.adapter_gguf, &m.cvec_gguf, &m.probe_bin, &m.gbnf_path}) {
            if (opt->has_value()) {
                const std::string path = resolve_cartridge_path(cartridge_dir, **opt);
                if (!fs::exists(path) || !fs::is_regular_file(path)) {
                    throw std::runtime_error("manifest: referenced file does not exist: '" + **opt + "'");
                }
            }
        }
        for (const auto & [file, digest] : m.sha256) {
            const std::string path = resolve_cartridge_path(cartridge_dir, file);
            if (!fs::exists(path) || !fs::is_regular_file(path)) {
                throw std::runtime_error("manifest: sha256 target does not exist: '" + file + "'");
            }
        }
    }

    return m;
}

Manifest load_manifest(const std::string & cartridge_dir) {
    const fs::path manifest_path = fs::path(cartridge_dir) / "manifest.json";
    const std::string text = read_text_file(manifest_path.string());
    Manifest m = parse_manifest_json(text, cartridge_dir);
    std::string err;
    if (!verify_cartridge_sha256(cartridge_dir, m, &err)) {
        throw std::runtime_error("manifest: " + err);
    }
    return m;
}

bool verify_cartridge_sha256(const std::string & cartridge_dir,
                             const Manifest & manifest,
                             std::string * error) {
    for (const auto & [file, expected] : manifest.sha256) {
        try {
            const std::string path = resolve_cartridge_path(cartridge_dir, file);
            const std::string actual = sha256_file_hex(path);
            if (actual != expected) {
                if (error) {
                    *error = "sha256 mismatch for '" + file + "': expected " + expected +
                             ", got " + actual;
                }
                return false;
            }
        } catch (const std::exception & err) {
            if (error) *error = err.what();
            return false;
        }
    }
    return true;
}

std::string read_text_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    if (in.bad()) {
        throw std::runtime_error("failed to read file: " + path);
    }
    return oss.str();
}

std::string read_binary_file(const std::string & path) {
    return read_text_file(path);
}

} // namespace onb
