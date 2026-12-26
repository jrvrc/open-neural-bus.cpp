#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace onb {

// ONB probe.bin v1 (all multi-byte values little-endian):
//   0..3   magic "ONBP"
//   4..7   uint32 version (1)
//   8..11  uint32 hidden_size (number of float32 weight entries)
//   12..   float32 weights[hidden_size]
//          float32 bias
//          float32 threshold
struct Probe {
    uint32_t version = 1;
    uint32_t hidden_size = 0;
    std::vector<float> weights;
    float bias = 0.0f;
    float threshold = 0.0f;
};

Probe parse_probe_bytes(const std::vector<uint8_t> & bytes);
Probe load_probe_bin(const std::string & path);
std::vector<uint8_t> serialize_probe_bin(const Probe & probe);

// layer_hiddens must contain one vector per configured probe layer, each of
// length probe.hidden_size. The runtime averages the layer vectors (matching
// the ONB hidden_L12_L20_avg convention), then returns dot(weights, avg) + bias.
float evaluate_probe(const Probe & probe,
                     const std::vector<std::vector<float>> & layer_hiddens);

float probe_score_from_average(const Probe & probe,
                               const std::vector<float> & avg_hidden);

inline bool probe_triggers(const Probe & probe, float score) {
    return score >= probe.threshold;
}

} // namespace onb
