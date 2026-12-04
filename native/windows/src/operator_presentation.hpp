#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace simple_ai_trading::presentation {

// These describe observations, never financial readiness or order authority.
enum class Tone { unknown, observed, caution, critical, simulation };

struct Status {
    std::wstring label = L"Unavailable";
    Tone tone = Tone::unknown;
};

enum class SettingsSampleAction { refresh, merge, reconcile };

struct SettingsEdits {
    std::uint64_t profile = 0;
    std::uint64_t leverage = 0;
    std::uint64_t execution = 0;
    std::uint64_t ai = 0;
    std::uint64_t reinvest = 0;
};

constexpr void accept_overview_settings(
    SettingsEdits& accepted,
    const SettingsEdits& submitted,
    std::wstring_view command) {
    if (command.starts_with(L"strategy ")) {
        accepted.profile = submitted.profile;
        accepted.leverage = submitted.leverage;
        accepted.reinvest = submitted.reinvest;
    } else if (command.starts_with(L"ai ")) {
        accepted.ai = submitted.ai;
    } else if (command.starts_with(L"autonomous start ")) {
        accepted.execution = submitted.execution;
    }
}

constexpr std::uint64_t pending_settings_edit(
    std::uint64_t edit, std::uint64_t accepted, bool same_observed_value) {
    return edit == accepted || same_observed_value ? 0 : edit;
}

constexpr SettingsSampleAction settings_sample_action(
    std::uint64_t sample_revision,
    std::uint64_t current_revision,
    std::uint64_t reconciled_revision,
    bool initialized) {
    if (sample_revision != current_revision) return SettingsSampleAction::refresh;
    if (!initialized || sample_revision > reconciled_revision) {
        return SettingsSampleAction::reconcile;
    }
    return SettingsSampleAction::merge;
}

inline Status runtime_display(std::wstring_view venue, Status observation, bool simulated) {
    if (simulated) return {std::wstring(venue) + L" simulated", Tone::simulation};
    return observation;
}

inline std::wstring compact_status_value(std::wstring_view line, std::wstring_view key) {
    std::wstring prefix(key);
    prefix += L'=';
    std::wstring_view value;
    bool seen = false;
    while (!line.empty()) {
        const auto space = line.find(L' ');
        const auto field = line.substr(0, space);
        if (field.starts_with(prefix)) {
            if (seen) return {};
            seen = true;
            value = field.substr(prefix.size());
        }
        if (space == std::wstring_view::npos) break;
        line.remove_prefix(space + 1);
    }
    return std::wstring(value);
}

inline bool unsigned_count(std::wstring_view text, std::uint64_t& value) {
    if (text.empty()) return false;
    value = 0;
    for (wchar_t c : text) {
        if (c < L'0' || c > L'9') return false;
        const auto digit = static_cast<std::uint64_t>(c - L'0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) return false;
        value = value * 10 + digit;
    }
    return true;
}

inline Status api_budget(std::wstring_view line) {
    if (line.starts_with(L"dry-run: ")) return {L"Dry-run", Tone::simulation};
    constexpr std::wstring_view prefix = L"API budget: ";
    if (!line.starts_with(prefix)) return {};
    const auto body = line.substr(prefix.size());
    const auto state = body.substr(0, body.find(L' '));
    if (state == L"blocked") return {L"Blocked", Tone::critical};
    if (state != L"ok" && state != L"warn" && state != L"critical") return {};

    constexpr std::wstring_view marker = L" remaining=";
    const auto at = body.find(marker);
    if (at == std::wstring_view::npos) {
        if (state == L"critical") return {L"Critical", Tone::critical};
        if (state == L"warn") return {L"Low reserve", Tone::caution};
        return {};
    }
    const auto rest = body.substr(at + marker.size());
    const auto fraction = rest.substr(0, rest.find(L' '));
    const auto slash = fraction.find(L'/');
    std::uint64_t remaining = 0, limit = 0;
    if (slash == std::wstring_view::npos ||
        !unsigned_count(fraction.substr(0, slash), remaining) ||
        !unsigned_count(fraction.substr(slash + 1), limit) || limit == 0 || remaining > limit) {
        if (state == L"critical") return {L"Critical", Tone::critical};
        if (state == L"warn") return {L"Low reserve", Tone::caution};
        return {};
    }
    // A zero sample must remain conspicuous even if its upstream status conflicts.
    const auto tone = state == L"critical" || remaining == 0 ? Tone::critical
                      : state == L"warn" ? Tone::caution : Tone::observed;
    const std::wstring label = tone == Tone::critical ? L"Critical: "
                               : tone == Tone::caution ? L"Low: " : L"";
    return {label + std::wstring(fraction) + L" remaining", tone};
}

inline Status compute(std::wstring_view backend) {
    if (backend == L"cpu") return {L"CPU", Tone::observed};
    if (backend == L"directml") return {L"DirectML GPU", Tone::observed};
    if (backend == L"cuda") return {L"CUDA GPU", Tone::observed};
    if (backend == L"rocm") return {L"ROCm GPU", Tone::observed};
    if (backend == L"mps") return {L"MPS GPU", Tone::observed};
    if (backend == L"xpu") return {L"XPU GPU", Tone::observed};
    return {};
}

inline Status ledger(std::wstring_view state, std::wstring_view positions) {
    if (state == L"invalid") return {L"Integrity failure", Tone::critical};
    if (state == L"clear") {
        if (positions != L"0") return {};
        return {L"0 open records", Tone::observed};
    }
    if (state == L"tracked") {
        std::uint64_t count = 0;
        if (!unsigned_count(positions, count) || count == 0) return {};
        return {std::wstring(positions) + L" tracked", Tone::caution};
    }
    return {};
}

inline Status reconciliation(std::wstring_view state) {
    if (state == L"pending_open") return {L"Opening pending", Tone::caution};
    if (state == L"pending_close") return {L"Close pending", Tone::caution};
    if (state == L"pending_roundtrip") return {L"Roundtrip pending", Tone::caution};
    if (state == L"pending_multiple") return {L"Multiple pending", Tone::caution};
    if (state == L"none") return {L"No local pending", Tone::observed};
    return {};
}

inline Status runtime(std::wstring_view state) {
    if (state == L"running") return {L"Running state", Tone::observed};
    if (state == L"stopped") return {L"Stopped state", Tone::observed};
    if (state == L"paused") return {L"Paused", Tone::caution};
    if (state == L"stopping") return {L"Stopping", Tone::caution};
    if (state == L"stop_requested") return {L"Stop latched", Tone::caution};
    if (state == L"unconfigured") return {L"Unconfigured", Tone::unknown};
    if (state == L"control_unavailable") return {L"Control unavailable", Tone::critical};
    return {};
}

}  // namespace simple_ai_trading::presentation
