#pragma once

#include <string>

namespace onb {

enum class Mode {
    Idle,
    Active,
};

enum class Status {
    Ok,
    SecurityOverride,
    Error,
};

Mode parse_mode(const std::string & mode);
std::string mode_to_string(Mode mode);

// Pure routing decision. IDLE always bypasses cartridges/probes; ACTIVE trips
// SECURITY_OVERRIDE when a configured probe score reaches its threshold.
Status decide_status(Mode mode, bool probe_ran, float score, float threshold);
std::string status_to_string(Status status);

} // namespace onb
