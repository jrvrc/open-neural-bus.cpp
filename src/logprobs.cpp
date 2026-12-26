#include "onb/logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace onb {

double log_softmax_logsumexp(const float * logits, size_t n_vocab) {
    if (!logits || n_vocab == 0) {
        throw std::runtime_error("log_softmax requires non-empty logits");
    }
    double max_logit = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n_vocab; ++i) {
        const double x = static_cast<double>(logits[i]);
        if (std::isnan(x) || (std::isinf(x) && x > 0.0)) {
            throw std::runtime_error("logits contain NaN or +inf");
        }
        if (x > max_logit) max_logit = x;
    }
    if (!std::isfinite(max_logit)) {
        throw std::runtime_error("logits contain no finite values");
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < n_vocab; ++i) {
        const double x = static_cast<double>(logits[i]);
        if (std::isfinite(x)) {
            sum_exp += std::exp(x - max_logit);
        }
    }
    return max_logit + std::log(sum_exp);
}

FirstTokenLogprobs compute_first_token_logprobs(
    const float * logits,
    int n_vocab,
    int top_k,
    const std::vector<int32_t> & target_ids,
    const std::function<std::string(int32_t)> & token_text) {
    if (!logits || n_vocab <= 0) {
        throw std::runtime_error("first-token logprobs require non-empty logits");
    }
    FirstTokenLogprobs out;
    out.log_softmax_logsumexp = log_softmax_logsumexp(logits, static_cast<size_t>(n_vocab));

    const auto make_entry = [&](int32_t token_id) {
        if (token_id < 0 || token_id >= n_vocab) {
            throw std::runtime_error("token id out of range: " + std::to_string(token_id) +
                                     " (n_vocab=" + std::to_string(n_vocab) + ")");
        }
        const double logit = static_cast<double>(logits[token_id]);
        TokenLogprob entry;
        entry.token_id = token_id;
        entry.token = token_text ? token_text(token_id) : std::string();
        entry.logit = logit;
        entry.logprob = logit - out.log_softmax_logsumexp;
        entry.probability = std::isfinite(entry.logprob) ? std::exp(entry.logprob) : 0.0;
        return entry;
    };

    int32_t argmax = 0;
    double best = static_cast<double>(logits[0]);
    for (int32_t i = 1; i < n_vocab; ++i) {
        const double x = static_cast<double>(logits[i]);
        if (x > best) {
            best = x;
            argmax = i;
        }
    }
    out.argmax_token_id = argmax;

    if (top_k > 0) {
        const int k = std::min(top_k, n_vocab);
        std::vector<int32_t> ids(static_cast<size_t>(n_vocab));
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                          [&](int32_t a, int32_t b) {
                              const double la = static_cast<double>(logits[a]);
                              const double lb = static_cast<double>(logits[b]);
                              if (la != lb) return la > lb;
                              return a < b;
                          });
        out.top_logprobs.reserve(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
            out.top_logprobs.push_back(make_entry(ids[static_cast<size_t>(i)]));
        }
    }

    out.target_logprobs.reserve(target_ids.size());
    for (int32_t token_id : target_ids) {
        out.target_logprobs.push_back(make_entry(token_id));
    }
    return out;
}

} // namespace onb
