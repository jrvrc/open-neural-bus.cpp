#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace onb {

struct Manifest {
    std::string onb_spec_version;
    std::string name;
    std::string role;
    std::string base_model;
    int l_fork = 0;
    std::vector<int> probe_layers;
    std::string prefill_mode; // "alora" | "two_pass_off" | "on"

    std::optional<std::string> adapter_gguf;
    std::optional<std::string> cvec_gguf;
    std::optional<std::string> probe_bin;
    std::optional<std::string> gbnf_path;

    std::map<std::string, std::string> sha256;
    std::string license;

    // Optional cvec controls (additive-only in stock libllama).
    float cvec_scale = 1.0f;
    int cvec_layer_start = 1;
    int cvec_layer_end = -1; // -1 -> model n_layer at runtime
};

Manifest parse_manifest_json(const std::string & json_text,
                             const std::string & cartridge_dir = "");
Manifest load_manifest(const std::string & cartridge_dir);
void validate_manifest(const Manifest & manifest);

// Reject absolute paths, parent traversal, and empty paths.
std::string validate_relative_path(const std::string & rel);

// Resolve a manifest-relative path inside cartridge_dir, enforcing path safety.
std::string resolve_cartridge_path(const std::string & cartridge_dir,
                                   const std::string & rel);

bool verify_cartridge_sha256(const std::string & cartridge_dir,
                             const Manifest & manifest,
                             std::string * error = nullptr);

std::string read_text_file(const std::string & path);
std::string read_binary_file(const std::string & path);

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & data);
std::string sha256_file_hex(const std::string & path);

bool is_hex_sha256(const std::string & value);

} // namespace onb
