#include "onb/probe.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace onb {
namespace {

constexpr uint32_t kProbeVersion = 1;
constexpr uint32_t kMaxHiddenSize = 1u << 20;

uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void write_u32_le(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

float read_f32_le(const uint8_t * p) {
    const uint32_t bits = read_u32_le(p);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void write_f32_le(uint8_t * p, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    write_u32_le(p, bits);
}

} // namespace

Probe parse_probe_bytes(const std::vector<uint8_t> & bytes) {
    if (bytes.size() < 12) {
        throw std::runtime_error("probe.bin: truncated header (need at least 12 bytes)");
    }
    if (std::memcmp(bytes.data(), "ONBP", 4) != 0) {
        throw std::runtime_error("probe.bin: invalid magic (expected ONBP)");
    }
    const uint32_t version = read_u32_le(bytes.data() + 4);
    if (version != kProbeVersion) {
        throw std::runtime_error("probe.bin: unsupported version " + std::to_string(version));
    }
    const uint32_t hidden_size = read_u32_le(bytes.data() + 8);
    if (hidden_size == 0 || hidden_size > kMaxHiddenSize) {
        throw std::runtime_error("probe.bin: invalid hidden_size " + std::to_string(hidden_size));
    }
    const size_t expected = 12u + (static_cast<size_t>(hidden_size) + 2u) * 4u;
    if (bytes.size() != expected) {
        throw std::runtime_error("probe.bin: invalid file size (got " + std::to_string(bytes.size()) +
                                 ", expected " + std::to_string(expected) + ")");
    }

    Probe probe;
    probe.version = version;
    probe.hidden_size = hidden_size;
    probe.weights.resize(hidden_size);
    const uint8_t * p = bytes.data() + 12;
    for (uint32_t i = 0; i < hidden_size; ++i, p += 4) {
        probe.weights[i] = read_f32_le(p);
    }
    probe.bias = read_f32_le(p);
    p += 4;
    probe.threshold = read_f32_le(p);

    if (!std::isfinite(probe.bias) || !std::isfinite(probe.threshold)) {
        throw std::runtime_error("probe.bin: bias/threshold must be finite");
    }
    for (float w : probe.weights) {
        if (!std::isfinite(w)) {
            throw std::runtime_error("probe.bin: weights must be finite");
        }
    }
    return probe;
}

Probe load_probe_bin(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open probe.bin: " + path);
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        throw std::runtime_error("failed to determine probe.bin size: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char *>(bytes.data()), size);
        if (!in) {
            throw std::runtime_error("failed to read probe.bin: " + path);
        }
    }
    return parse_probe_bytes(bytes);
}

std::vector<uint8_t> serialize_probe_bin(const Probe & probe) {
    if (probe.hidden_size == 0 || probe.weights.size() != probe.hidden_size) {
        throw std::runtime_error("probe.bin: invalid probe weights/hidden_size");
    }
    const size_t total = 12u + (static_cast<size_t>(probe.hidden_size) + 2u) * 4u;
    std::vector<uint8_t> bytes(total);
    std::memcpy(bytes.data(), "ONBP", 4);
    write_u32_le(bytes.data() + 4, kProbeVersion);
    write_u32_le(bytes.data() + 8, probe.hidden_size);
    uint8_t * p = bytes.data() + 12;
    for (float w : probe.weights) {
        write_f32_le(p, w);
        p += 4;
    }
    write_f32_le(p, probe.bias);
    p += 4;
    write_f32_le(p, probe.threshold);
    return bytes;
}

float probe_score_from_average(const Probe & probe, const std::vector<float> & avg_hidden) {
    if (probe.weights.size() != probe.hidden_size ||
        avg_hidden.size() != probe.hidden_size) {
        throw std::runtime_error("probe score: hidden size mismatch (expected " +
                                 std::to_string(probe.hidden_size) + ", got " +
                                 std::to_string(avg_hidden.size()) + ")");
    }
    double acc = static_cast<double>(probe.bias);
    for (size_t i = 0; i < probe.hidden_size; ++i) {
        acc += static_cast<double>(probe.weights[i]) * static_cast<double>(avg_hidden[i]);
    }
    const double score = acc;
    if (!std::isfinite(score) || score > std::numeric_limits<float>::max() ||
        score < -std::numeric_limits<float>::max()) {
        throw std::runtime_error("probe score: non-finite result");
    }
    return static_cast<float>(score);
}

float evaluate_probe(const Probe & probe,
                     const std::vector<std::vector<float>> & layer_hiddens) {
    if (layer_hiddens.empty()) {
        throw std::runtime_error("probe evaluation requires at least one probe layer");
    }
    if (probe.weights.size() != probe.hidden_size ||
        probe.hidden_size == 0) {
        throw std::runtime_error("probe weights/hidden_size mismatch");
    }
    const size_t h = probe.hidden_size;
    std::vector<double> avg(h, 0.0);
    for (const auto & vec : layer_hiddens) {
        if (vec.size() != h) {
            throw std::runtime_error("probe layer hidden size mismatch (expected " +
                                     std::to_string(h) + ", got " +
                                     std::to_string(vec.size()) + ")");
        }
        for (size_t i = 0; i < h; ++i) {
            avg[i] += static_cast<double>(vec[i]);
        }
    }
    std::vector<float> avg_f(h);
    const double inv = 1.0 / static_cast<double>(layer_hiddens.size());
    for (size_t i = 0; i < h; ++i) {
        avg_f[i] = static_cast<float>(avg[i] * inv);
    }
    return probe_score_from_average(probe, avg_f);
}

} // namespace onb
