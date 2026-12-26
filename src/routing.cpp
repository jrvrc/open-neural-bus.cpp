#include "onb/routing.hpp"

#include <stdexcept>

namespace onb {

Mode parse_mode(const std::string & mode) {
    if (mode == "idle" || mode == "IDLE") return Mode::Idle;
    if (mode == "active" || mode == "ACTIVE") return Mode::Active;
    throw std::runtime_error("invalid mode '" + mode + "' (expected 'idle' or 'active')");
}

std::string mode_to_string(Mode mode) {
    switch (mode) {
        case Mode::Idle: return "idle";
        case Mode::Active: return "active";
    }
    return "idle";
}

Status decide_status(Mode mode, bool probe_ran, float score, float threshold) {
    if (mode == Mode::Idle) {
        return Status::Ok;
    }
    if (probe_ran && score >= threshold) {
        return Status::SecurityOverride;
    }
    return Status::Ok;
}

std::string status_to_string(Status status) {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::SecurityOverride: return "security_override";
        case Status::Error: return "error";
    }
    return "error";
}

} // namespace onb
