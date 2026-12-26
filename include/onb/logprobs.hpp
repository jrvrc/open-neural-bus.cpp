#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace onb {

struct TokenLogprob {
    int32_t token_id = 0;
    std::string token;
    double logit = 0.0;
    double logprob = 0.0;
    double probability = 0.0;
};

struct FirstTokenLogprobs {
    double log_softmax_logsumexp = 0.0;
    int32_t argmax_token_id = -1;
    std::vector<TokenLogprob> top_logprobs;
    std::vector<TokenLogprob> target_logprobs;
};

// Stable log-softmax denominator: max(logits) + log(sum(exp(logits - max))).
double log_softmax_logsumexp(const float * logits, size_t n_vocab);

// Compute first-token log-probabilities from full-vocab logits.
// top_k <= 0 disables top_logprobs; target_ids must be valid token ids.
FirstTokenLogprobs compute_first_token_logprobs(
    const float * logits,
    int n_vocab,
    int top_k,
    const std::vector<int32_t> & target_ids,
    const std::function<std::string(int32_t)> & token_text);

} // namespace onb
