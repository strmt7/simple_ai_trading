#include "operator_presentation.hpp"
#include "workspace_layout.hpp"

#include <array>
#include <iostream>
#include <string_view>
#include <vector>

namespace view = simple_ai_trading::presentation;

int main() {
    struct StatusCase {
        std::wstring_view input;
        std::wstring_view label;
        view::Tone tone;
    };
    const std::vector<StatusCase> cases{
        {L"dry-run: simple-ai-trading api-budget --compact", L"Dry-run", view::Tone::simulation},
        {L"API budget: ok REQUEST_WEIGHT remaining=960/1200 used=240 window=1M", L"960/1200 remaining", view::Tone::observed},
        {L"API budget: warn ORDERS remaining=5/50 used=45 window=10S", L"Low: 5/50 remaining", view::Tone::caution},
        {L"API budget: critical REQUEST_WEIGHT remaining=0/1200 used=1200 window=1M", L"Critical: 0/1200 remaining", view::Tone::critical},
        {L"API budget: ok REQUEST_WEIGHT remaining=0/1200", L"Critical: 0/1200 remaining", view::Tone::critical},
        {L"API budget: blocked retry_after=2.5s", L"Blocked", view::Tone::critical},
        {L"API budget: critical used weight unknown", L"Critical", view::Tone::critical},
        {L"API budget: warn used weight unknown", L"Low reserve", view::Tone::caution},
        {L"API budget: critical remaining=NaN", L"Critical", view::Tone::critical},
        {L"API budget: warn remaining=NaN", L"Low reserve", view::Tone::caution},
    };
    int failures = 0;
    auto check = [&failures](bool condition, std::wstring_view description) {
        if (!condition) {
            ++failures;
            std::wcerr << L"FAIL: " << description << L'\n';
        }
    };
    using SettingsAction = view::SettingsSampleAction;
    check(view::settings_sample_action(2, 3, 1, true) == SettingsAction::refresh,
          L"superseded settings request a fresh observation");
    check(view::settings_sample_action(0, 1, 0, false) == SettingsAction::refresh,
          L"initialization waits for the current settings revision");
    check(view::settings_sample_action(3, 3, 1, true) == SettingsAction::reconcile,
          L"new persisted settings reconcile the controls");
    check(view::settings_sample_action(0, 0, 0, false) == SettingsAction::reconcile,
          L"first current settings observation initializes the controls");
    check(view::settings_sample_action(3, 3, 3, true) == SettingsAction::merge,
          L"repeat observations preserve local edits");
    const view::SettingsEdits submitted{3, 3, 4, 5, 6};
    view::SettingsEdits accepted;
    view::accept_overview_settings(accepted, submitted, L"strategy --profile regular");
    check(accepted.profile == 3 && accepted.leverage == 3 && accepted.reinvest == 6 &&
          accepted.ai == 0 && accepted.execution == 0,
          L"strategy completion acknowledges only the settings written by strategy");
    view::accept_overview_settings(accepted, submitted, L"ai --disable");
    view::accept_overview_settings(accepted, submitted, L"autonomous start --live");
    check(accepted.ai == 5 && accepted.execution == 4,
          L"AI and execution acknowledge their own successful step");
    check(view::pending_settings_edit(3, accepted.profile, false) == 0 &&
          view::pending_settings_edit(7, accepted.leverage, false) == 7 &&
          view::pending_settings_edit(7, accepted.leverage, true) == 0,
          L"authoritative read updates submitted edits and preserves newer differing edits");
    for (const auto venue : {L"Binance", L"Polymarket"}) {
        const auto simulated = view::runtime_display(venue, {L"Stopped state", view::Tone::observed}, true);
        check(simulated.label == std::wstring(venue) + L" simulated" && simulated.tone == view::Tone::simulation,
              L"simulation overrides an observed fixture on every page");
        const auto observed = view::runtime_display(venue, {L"Control unavailable", view::Tone::critical}, false);
        check(observed.label == L"Control unavailable" && observed.tone == view::Tone::critical,
              L"real observation and critical tone are preserved");
        const auto unknown = view::runtime_display(venue, {}, false);
        check(unknown.label == L"Unavailable" && unknown.tone == view::Tone::unknown,
              L"missing observation stays unknown");
    }
    for (const auto& c : cases) {
        const auto result = view::api_budget(c.input);
        check(result.label == c.label && result.tone == c.tone, c.input);
    }
    // Unknown/malformed/future protocol values must never become observed health.
    for (const auto input : {
             L"", L"API budget: no sample", L"API budget: unavailable",
             L"not an API budget: ok remaining=50/100", L"API budget: future remaining=50/100",
             L"API budget: unknown remaining=50/100", L"API budget: ok used weight unknown",
             L"API budget: ok remaining=1", L"API budget: ok remaining=1/0",
             L"API budget: ok remaining=2/1", L"API budget: ok remaining=-1/100",
             L"API budget: ok remaining=1/+100", L"API budget: ok remaining=1.0/100",
             L"API budget: ok remaining=/100", L"API budget: ok remaining=1/",
             L"API budget: ok remaining=1/100/200", L"API budget: ok notremaining=50/100",
             L"API budget: ok remaining=18446744073709551616/18446744073709551616"}) {
        const auto result = view::api_budget(input);
        check(result.tone == view::Tone::unknown && result.label == L"Unavailable", input);
    }
    for (const auto backend : {L"cpu", L"directml", L"cuda", L"rocm", L"mps", L"xpu"}) {
        check(view::compute(backend).tone == view::Tone::observed, backend);
    }
    for (const auto backend : {L"", L"auto", L"unknown", L"unavailable", L"new_gpu", L"CUDA"}) {
        check(view::compute(backend).tone == view::Tone::unknown, backend);
    }
    check(view::ledger(L"invalid", L"0").tone == view::Tone::critical, L"ledger integrity failure");
    check(view::ledger(L"clear", L"0").label == L"0 open records", L"record count has local scope");
    check(view::ledger(L"clear", L"0").tone == view::Tone::observed, L"clear ledger");
    check(view::ledger(L"clear", L"2").tone == view::Tone::unknown, L"contradictory clear ledger");
    check(view::ledger(L"clear", L"").tone == view::Tone::unknown, L"missing clear ledger count");
    const auto tracked = view::ledger(L"tracked", L"2");
    check(tracked.label == L"2 tracked" && tracked.tone == view::Tone::caution, L"open obligations");
    for (const auto count : {L"", L"0", L"-1", L"1.0", L"18446744073709551616"}) {
        check(view::ledger(L"tracked", count).tone == view::Tone::unknown, count);
    }
    check(view::ledger(L"future", L"1").tone == view::Tone::unknown, L"future ledger protocol");
    const std::array reconciliation_cases{
        StatusCase{L"pending_open", L"Opening pending", view::Tone::caution},
        StatusCase{L"pending_close", L"Close pending", view::Tone::caution},
        StatusCase{L"pending_roundtrip", L"Roundtrip pending", view::Tone::caution},
        StatusCase{L"pending_multiple", L"Multiple pending", view::Tone::caution},
        StatusCase{L"none", L"No local pending", view::Tone::observed},
        StatusCase{L"unavailable", L"Unavailable", view::Tone::unknown},
        StatusCase{L"", L"Unavailable", view::Tone::unknown},
        StatusCase{L"future", L"Unavailable", view::Tone::unknown},
    };
    for (const auto& c : reconciliation_cases) {
        const auto result = view::reconciliation(c.input);
        check(result.label == c.label && result.tone == c.tone, c.input);
    }
    check(view::compact_status_value(L"ledger=clear obligations=pending_open", L"obligations") == L"pending_open",
          L"reconciliation remains separate from the position ledger");
    check(view::compact_status_value(L"obligations=pending_close ledger=tracked", L"obligations") == L"pending_close",
          L"compact field at the start of the line");
    check(view::compact_status_value(L"previous_obligations=none", L"obligations").empty(),
          L"only exact compact field names match");
    check(view::compact_status_value(L"obligations=none obligations=pending_open", L"obligations").empty(),
          L"duplicate evidence is unavailable");
    check(view::runtime(L"running").label == L"Running state", L"running is a recorded state");
    check(view::runtime(L"stop_requested").label == L"Stop latched", L"durable Stop observation");
    check(view::runtime(L"stop_requested").tone == view::Tone::caution, L"Stop does not establish flatness");
    check(view::runtime(L"control_unavailable").tone == view::Tone::critical, L"lost control observation");
    for (const auto state : {L"", L"future", L"stale", L"STOPPED"}) {
        check(view::runtime(state).tone == view::Tone::unknown, L"unknown runtime evidence");
    }
    std::uint64_t maximum = 0;
    check(view::unsigned_count(L"18446744073709551615", maximum) &&
              maximum == std::numeric_limits<std::uint64_t>::max(), L"uint64 boundary");
    for (const auto dimensions : {std::array{1280, 860}, std::array{1313, 860},
                                  std::array{1314, 860}, std::array{1680, 1020},
                                  std::array{3840, 2160}}) {
        for (const int actions : {-1, 0, 1, 2, 3, 4, 99}) {
            const auto layout = view::workspace_layout(dimensions[0], dimensions[1], actions);
            check(layout.output_top + 90 <= layout.bottom - 12, L"readable output within client area");
            check(layout.output_card_top > layout.diagnostic_top + layout.safety_height,
                  L"output does not cover diagnostic controls");
            check(layout.output_label_top + 20 <= layout.output_top,
                  L"activity heading does not overlap output");
            check(layout.bottom < layout.footer_top && layout.footer_top < dimensions[1],
                  L"footer remains separate from output");
            check(layout.workflow_top > layout.command_top + layout.command_height,
                  L"workflows do not cover command help");
            check(layout.workflow_columns == (dimensions[0] >= 1314 ? 4 : 2),
                  L"workflow breakpoint uses available width");
            check(layout.workflow_rows >= 0 && layout.workflow_rows <= 2,
                  L"bounded workflow rows");
        }
    }
    check(view::workspace_layout(1280, 860, 0).workflow_rows == 0, L"no phantom empty workflow row");
    check(view::workspace_layout(1280, 860, 99).workflow_rows == 2, L"action count is bounded");
    check(view::workspace_layout(1280, 860, -1).workflow_rows == 0, L"negative action count is bounded");
    return failures == 0 ? 0 : 1;
}
