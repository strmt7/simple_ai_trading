#include "command_contract.hpp"
#include "operator_presentation.hpp"
#include "window_snapshot.hpp"
#include "workspace_layout.hpp"

#include <dwmapi.h>
#include <shellapi.h>
#include <windows.h>
#include <windowsx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cwchar>
#include <cwctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace app {
namespace presentation = simple_ai_trading::presentation;
using presentation::compact_status_value;
using simple_ai_trading::native_contract::CommandSpec;
using simple_ai_trading::native_contract::kCommandCount;
using simple_ai_trading::native_contract::kCommandContractSha256;
using simple_ai_trading::native_contract::kCommands;
using simple_ai_trading::native_contract::kWorkflowCommandCount;
using simple_ai_trading::native_contract::kWorkflowCommands;

constexpr int kInitialWidth = 1680;
constexpr int kInitialHeight = 1020;
constexpr int kMinWidth = 1280;
constexpr int kMinHeight = 860;
constexpr COLORREF kBg = RGB(18, 22, 25);
constexpr COLORREF kShell = RGB(24, 30, 34);
constexpr COLORREF kPanel = RGB(31, 38, 43);
constexpr COLORREF kPanel2 = RGB(40, 49, 55);
constexpr COLORREF kAccent = RGB(69, 168, 151);
constexpr COLORREF kDanger = RGB(139, 55, 60);
constexpr COLORREF kText = RGB(238, 242, 244);
constexpr COLORREF kMuted = RGB(172, 183, 190);
constexpr COLORREF kSubtle = RGB(115, 127, 135);
constexpr UINT_PTR kApiBudgetTimerId = 301;
constexpr UINT kApiBudgetRefreshMs = 90000;
constexpr ULONGLONG kStatusBackendTimeoutMs = 15000;
constexpr DWORD kStatusBackendPollMs = 20;

enum ControlId : int {
    kPageListId = 100,
    kCommandComboId = 101,
    kArgsEditId = 102,
    kOutputEditId = 103,
    kRunSelectedId = 104,
    kSelectedHelpId = 105,
    kBinanceStopId = 106,
    kAiPreflightId = 107,
    kRiskReportId = 108,
    kModelLabId = 109,
    kBacktestChartId = 110,
    kStatusBarId = 111,
    kProfileComboId = 112,
    kLeverageComboId = 113,
    kAiToggleId = 114,
    kReinvestToggleId = 115,
    kModeComboId = 116,
    kPolymarketStopId = 117,
    kPolymarketPauseId = 118,
    kPolymarketStartId = 119,
    kQuickBaseId = 200,
};

struct CommandEntry {
    std::wstring display;
    std::wstring command;
    int contract_index = -1;
};

struct QuickAction {
    std::wstring label;
    std::vector<std::wstring> commands;
};

struct CommandResult {
    std::wstring output;
    int exit_code = 2;
};

class OwnedHandle {
  public:
    OwnedHandle() = default;
    explicit OwnedHandle(HANDLE handle) : handle_(handle) {}
    ~OwnedHandle() { reset(); }

    OwnedHandle(const OwnedHandle&) = delete;
    OwnedHandle& operator=(const OwnedHandle&) = delete;

    OwnedHandle(OwnedHandle&& other) noexcept : handle_(other.release()) {}
    OwnedHandle& operator=(OwnedHandle&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    HANDLE get() const { return handle_; }
    bool valid() const {
        return handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE;
    }
    HANDLE release() {
        HANDLE handle = handle_;
        handle_ = nullptr;
        return handle;
    }
    void reset(HANDLE handle = nullptr) {
        if (valid()) {
            CloseHandle(handle_);
        }
        handle_ = handle;
    }

  private:
    HANDLE handle_{};
};

struct HiddenCommandResult {
    std::wstring output;
    int exit_code = 2;
    bool launched = false;
};

class MainWindow {
  public:
    explicit MainWindow(std::filesystem::path profile_directory)
        : profile_directory_(std::move(profile_directory)) {}

    int run(HINSTANCE instance, int show) {
        const auto smoke_mode = env_string(L"SIMPLE_AI_TRADING_GUI_SMOKE");
        input_dpi_smoke_ = smoke_mode == L"input-dpi";
        const bool preview = env_present(L"SIMPLE_AI_TRADING_GUI_PREVIEW_BMP");
        if ((preview || input_dpi_smoke_) && !env_present(L"SIMPLE_AI_TRADING_GUI_DRY_RUN")) return 2;
        if (preview && input_dpi_smoke_) return 2;
        if (preview) {
            show = SW_HIDE;
            const auto requested_page = env_string(L"SIMPLE_AI_TRADING_GUI_PREVIEW_PAGE");
            bool found = requested_page.empty();
            for (std::size_t i = 0; i < kPages.size(); ++i) {
                if (requested_page == kPages[i]) {
                    page_index_ = static_cast<int>(i);
                    found = true;
                    break;
                }
            }
            if (!found) return 2;
        }
        instance_ = instance;
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &MainWindow::window_proc;
        wc.hInstance = instance;
        wc.lpszClassName = L"SimpleAITradingNativeWindow";
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = CreateSolidBrush(kBg);
        if (!RegisterClassExW(&wc)) {
            log_startup_failure(L"RegisterClassExW");
            return 1;
        }

        RECT work_area{};
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &work_area, 0);
        const int work_width = static_cast<int>(work_area.right - work_area.left);
        const int work_height = static_cast<int>(work_area.bottom - work_area.top);
        const int system_dpi = GetDpiForSystem();
        int width = std::min(MulDiv(kInitialWidth, system_dpi, 96), std::max(MulDiv(kMinWidth, system_dpi, 96), work_width - 80));
        int height = std::min(MulDiv(kInitialHeight, system_dpi, 96), std::max(MulDiv(kMinHeight, system_dpi, 96), work_height - 80));
        if (work_width > 0) {
            width = std::min(width, std::max(640, work_width - 24));
        }
        if (work_height > 0) {
            height = std::min(height, std::max(560, work_height - 24));
        }
        if (env_present(L"SIMPLE_AI_TRADING_GUI_PREVIEW_BMP")) {
            std::uint64_t requested_width = 0, requested_height = 0;
            const auto preview_width = env_string(L"SIMPLE_AI_TRADING_GUI_PREVIEW_WIDTH_DIPS");
            const auto preview_height = env_string(L"SIMPLE_AI_TRADING_GUI_PREVIEW_HEIGHT_DIPS");
            if (!presentation::unsigned_count(preview_width, requested_width) ||
                !presentation::unsigned_count(preview_height, requested_height) ||
                requested_width < kMinWidth || requested_width > 3840 ||
                requested_height < kMinHeight || requested_height > 2160) return 2;
            width = MulDiv(static_cast<int>(requested_width), system_dpi, 96);
            height = MulDiv(static_cast<int>(requested_height), system_dpi, 96);
        }
        RECT frame{0, 0, width, height};
        AdjustWindowRectExForDpi(&frame, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, FALSE, 0, system_dpi);
        hwnd_ = CreateWindowExW(
            0,
            wc.lpszClassName,
            L"Simple AI Trading",
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            frame.right - frame.left,
            frame.bottom - frame.top,
            nullptr,
            nullptr,
            instance,
            this);
        if (!hwnd_) {
            log_startup_failure(L"CreateWindowExW");
            return 1;
        }

        BOOL dark = TRUE;
        COLORREF caption = RGB(27, 32, 36);
        COLORREF caption_text = kText;
        COLORREF border = RGB(63, 83, 89);
        DwmSetWindowAttribute(hwnd_, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));
        DwmSetWindowAttribute(hwnd_, DWMWA_CAPTION_COLOR, &caption, sizeof(caption));
        DwmSetWindowAttribute(hwnd_, DWMWA_TEXT_COLOR, &caption_text, sizeof(caption_text));
        DwmSetWindowAttribute(hwnd_, DWMWA_BORDER_COLOR, &border, sizeof(border));

        ShowWindow(hwnd_, smoke_ && !input_dpi_smoke_ ? SW_HIDE : show);
        UpdateWindow(hwnd_);
        if (input_dpi_smoke_) {
            const int result = exercise_input_and_dpi();
            DestroyWindow(hwnd_);
            return result;
        }
        if (smoke_) {
            const bool scoped_status = smoke_mode == L"profile-status";
            run_sequence({scoped_status ? L"status --compact" : L"compute"});
        }
        MSG msg{};
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            if (route_tab_message(msg)) continue;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        return static_cast<int>(msg.wParam);
    }

  private:
    const std::filesystem::path profile_directory_;
    HINSTANCE instance_{};
    HWND hwnd_{};
    HWND title_{};
    HWND subtitle_{};
    HWND safety_{};
    HWND page_title_{};
    HWND page_summary_{};
    HWND page_list_{};
    HWND command_label_{};
    HWND command_combo_{};
    HWND args_label_{};
    HWND args_edit_{};
    HWND help_label_{};
    HWND quick_label_{};
    HWND tools_label_{};
    HWND output_label_{};
    HWND output_edit_{};
    HWND run_selected_{};
    HWND selected_help_{};
    HWND stop_binance_{};
    HWND stop_polymarket_{};
    HWND start_polymarket_{};
    HWND pause_polymarket_{};
    HWND ai_preflight_{};
    HWND risk_report_{};
    HWND model_lab_{};
    HWND backtest_chart_{};
    HWND status_bar_{};
    HWND profile_combo_{};
    HWND leverage_combo_{};
    HWND mode_combo_{};
    HWND ai_toggle_{};
    HWND reinvest_toggle_{};
    std::array<HWND, 12> quick_buttons_{};
    HFONT title_font_{};
    HFONT body_font_{};
    HFONT small_font_{};
    HFONT mono_font_{};
    HBRUSH bg_brush_{};
    HBRUSH panel_brush_{};
    HBRUSH edit_brush_{};
    int dpi_ = 96;
    int page_index_ = 0;
    std::vector<CommandEntry> command_entries_;
    std::vector<QuickAction> quick_actions_;
    std::wstring output_{L"Ready.\r\n"};
    std::wstring api_budget_{L"API budget: loading"};
    std::mutex output_mutex_;
    std::mutex api_budget_mutex_;
    std::mutex operator_status_mutex_;
    std::atomic_bool running_{false};
    std::atomic_bool polymarket_start_running_{false};
    std::atomic_bool binance_control_running_{false};
    std::atomic_bool polymarket_control_running_{false};
    std::atomic_bool binance_pause_control_running_{false};
    std::atomic_bool polymarket_pause_control_running_{false};
    std::atomic_bool api_budget_running_{false};
    std::atomic_bool operator_status_running_{false};
    std::atomic_bool command_contract_synced_{false};
    std::atomic_bool close_requested_{false};
    std::atomic_uint32_t active_workers_{0};
    std::atomic_uint64_t workflow_generation_{0};
    std::atomic_uint64_t settings_revision_{0};
    std::atomic_uint64_t control_revision_{0};
    std::wstring environment_state_{L"Environment pending"};
    std::wstring bot_state_{L"Binance pending"};
    std::wstring polymarket_state_{L"Polymarket live pending"};
    presentation::Tone bot_state_tone_ = presentation::Tone::unknown;
    presentation::Tone polymarket_state_tone_ = presentation::Tone::unknown;
    std::wstring persisted_profile_{L"Conservative"};
    std::wstring persisted_leverage_{L"5x"};
    std::wstring persisted_execution_{L"Paper"};
    std::wstring persisted_ai_model_{L"unselected"};
    std::wstring compute_state_{L"Checking"};
    std::wstring ai_runtime_state_{L"unloaded"};
    std::wstring ai_assist_state_{L"gated"};
    std::wstring ledger_state_{L"Not checked"};
    presentation::Status reconciliation_status_{L"Not checked", presentation::Tone::unknown};
    std::wstring api_reserve_state_{L"Loading"};
    std::wstring network_state_{L"Not checked"};
    presentation::Tone api_reserve_tone_ = presentation::Tone::unknown;
    presentation::Tone compute_tone_ = presentation::Tone::unknown;
    presentation::Tone ledger_tone_ = presentation::Tone::unknown;
    std::wstring command_contract_state_{L"Contract checking"};
    bool persisted_ai_enabled_ = true;
    bool persisted_reinvest_ = false;
    bool operator_settings_observed_ = false;
    bool operator_status_initialized_ = false;
    presentation::SettingsEdits settings_edits_;
    std::uint64_t next_settings_edit_ = 0;
    presentation::SettingsEdits accepted_settings_edits_;
    std::uint64_t operator_status_revision_ = 0;
    std::uint64_t controls_reconciled_revision_ = 0;
    bool ai_enabled_ = true;
    bool reinvest_enabled_ = false;
    bool smoke_ = false;
    bool input_dpi_smoke_ = false;
    bool dry_run_ = false;
    int preview_exit_code_ = 0;
    std::wstring preview_path_;

    static constexpr std::array<const wchar_t*, 7> kPages{
        L"Overview",
        L"Trading",
        L"Research",
        L"Risk",
        L"Data",
        L"System",
        L"Settings",
    };

    static constexpr std::array<const wchar_t*, 7> kPageSummaries{
        L"Inspect performance evidence, bot-owned positions and independently verified safety state.",
        L"Launch guarded testnet runs and inspect autonomous lifecycle state.",
        L"Train, evaluate, review, and preserve optimization evidence artifacts.",
        L"Inspect universe eligibility, audits, signals, readiness, and risk controls.",
        L"Ingest archives, audit database health, monitor rate limits, and sync data.",
        L"Inspect compute, GPU, network, API budget, and data-pipeline health.",
        L"Configure trading defaults and use the generated expert command surface.",
    };

    static void log_startup_failure(const wchar_t* stage) {
        std::array<wchar_t, MAX_PATH> temp{};
        DWORD len = GetTempPathW(static_cast<DWORD>(temp.size()), temp.data());
        std::wstring path = (len > 0 && len < temp.size()) ? std::wstring(temp.data(), len) : L".\\";
        path += L"SimpleAITradingNativeStartup.log";
        std::wofstream log(std::filesystem::path(path), std::ios::app);
        log << stage << L" failed with GetLastError=" << GetLastError() << L"\n";
    }

    static LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
        MainWindow* self = nullptr;
        if (message == WM_NCCREATE) {
            auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
            self = static_cast<MainWindow*>(create->lpCreateParams);
            self->hwnd_ = hwnd;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<MainWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        return self ? self->handle(message, wparam, lparam) : DefWindowProcW(hwnd, message, wparam, lparam);
    }

    bool route_tab_message(MSG& message) const {
        return message.message == WM_KEYDOWN && message.wParam == VK_TAB &&
               (message.hwnd == hwnd_ || IsChild(hwnd_, message.hwnd)) &&
               IsDialogMessageW(hwnd_, &message);
    }

    int exercise_input_and_dpi() {
        const auto initial_output = output_;
        const HWND first = page_list_;
        const HWND second = GetNextDlgTabItem(hwnd_, first, FALSE);
        if (!first || !second || first == second) return 3;
        SetFocus(hwnd_);
        if (GetFocus() != first) return 3;
        MSG tab{};
        tab.hwnd = first;
        tab.message = WM_KEYDOWN;
        tab.wParam = VK_TAB;
        if (!route_tab_message(tab) || GetFocus() != second) return 3;

        std::array<BYTE, 256> saved_keys{};
        if (!GetKeyboardState(saved_keys.data())) return 4;
        auto shifted_keys = saved_keys;
        shifted_keys[VK_SHIFT] |= 0x80;
        if (!SetKeyboardState(shifted_keys.data())) return 4;
        tab.hwnd = second;
        const bool reverse = route_tab_message(tab) && GetFocus() == first;
        const bool restored = SetKeyboardState(saved_keys.data());
        if (!reverse || !restored || output_ != initial_output) return 4;

        RECT suggested{};
        if (!GetWindowRect(hwnd_, &suggested)) return 5;
        const UINT changed_dpi = dpi_ == 96 ? 120 : 96;
        const RECT minimum = minimum_window_frame(changed_dpi);
        OffsetRect(&suggested, 8, 8);
        suggested.right = std::max(suggested.right + 48, suggested.left + minimum.right - minimum.left);
        suggested.bottom = std::max(suggested.bottom + 32, suggested.top + minimum.bottom - minimum.top);
        SendMessageW(hwnd_, WM_DPICHANGED, MAKELONG(changed_dpi, changed_dpi),
                     reinterpret_cast<LPARAM>(&suggested));
        RECT actual{};
        return GetWindowRect(hwnd_, &actual) && EqualRect(&actual, &suggested) && dpi_ == changed_dpi ? 0 : 5;
    }

    static RECT minimum_window_frame(UINT dpi) {
        RECT frame{0, 0, MulDiv(kMinWidth, dpi, 96), MulDiv(kMinHeight, dpi, 96)};
        AdjustWindowRectExForDpi(&frame, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, FALSE, 0, dpi);
        return frame;
    }

    LRESULT handle(UINT message, WPARAM wparam, LPARAM lparam) {
        switch (message) {
        case WM_CREATE:
            on_create();
            return 0;
        case WM_SETFOCUS:
            if (page_list_) SetFocus(page_list_);
            return 0;
        case WM_SIZE:
            layout();
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        case WM_GETMINMAXINFO: {
            auto* info = reinterpret_cast<MINMAXINFO*>(lparam);
            const RECT frame = minimum_window_frame(dpi_);
            info->ptMinTrackSize.x = frame.right - frame.left;
            info->ptMinTrackSize.y = frame.bottom - frame.top;
            return 0;
        }
        case WM_DPICHANGED: {
            dpi_ = HIWORD(wparam);
            rebuild_fonts();
            if (const auto* suggested = reinterpret_cast<const RECT*>(lparam)) {
                SetWindowPos(hwnd_, nullptr, suggested->left, suggested->top,
                             suggested->right - suggested->left, suggested->bottom - suggested->top,
                             SWP_NOZORDER | SWP_NOACTIVATE);
            }
            layout();
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        case WM_COMMAND:
            on_command(LOWORD(wparam), HIWORD(wparam));
            return 0;
        case WM_TIMER:
            if (wparam == kApiBudgetTimerId) {
                refresh_api_budget_async(false);
                refresh_operator_status_async();
                return 0;
            }
            return DefWindowProcW(hwnd_, message, wparam, lparam);
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLOREDIT:
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLORBTN:
            return color_control(reinterpret_cast<HDC>(wparam), reinterpret_cast<HWND>(lparam), message);
        case WM_MEASUREITEM:
            return measure_item(reinterpret_cast<MEASUREITEMSTRUCT*>(lparam));
        case WM_DRAWITEM:
            return draw_item(static_cast<int>(wparam), reinterpret_cast<DRAWITEMSTRUCT*>(lparam));
        case WM_PAINT:
            paint();
            return 0;
        case WM_PRINTCLIENT:
            render(reinterpret_cast<HDC>(wparam));
            GdiFlush();
            return 0;
        case WM_APP + 1:
            sync_output();
            return 0;
        case WM_APP + 2:
            sync_api_budget();
            return 0;
        case WM_APP + 3:
            sync_operator_status();
            return 0;
        case WM_APP + 4:
            if (!preview_path_.empty() && active_workers_.load() == 0 && operator_status_initialized_) {
                preview_exit_code_ = presentation::save_hidden_snapshot(
                    hwnd_, preview_path_, [this](HDC dc) { render(dc); }) ? 0 : 2;
                if (preview_exit_code_ == 0) {
                    std::ofstream receipt(std::filesystem::path(preview_path_ + L".page"), std::ios::binary);
                    receipt << page_index_ << '\n';
                    receipt.flush();
                    if (!receipt.good()) preview_exit_code_ = 2;
                }
                preview_path_.clear();
                request_close();
            }
            try_complete_close();
            return 0;
        case WM_CLOSE:
            request_close();
            return 0;
        case WM_DESTROY:
            cleanup();
            PostQuitMessage(preview_exit_code_);
            return 0;
        default:
            return DefWindowProcW(hwnd_, message, wparam, lparam);
        }
    }

    void on_create() {
        dpi_ = GetDpiForWindow(hwnd_);
        bg_brush_ = CreateSolidBrush(kBg);
        panel_brush_ = CreateSolidBrush(kPanel);
        edit_brush_ = CreateSolidBrush(RGB(14, 18, 21));
        smoke_ = env_present(L"SIMPLE_AI_TRADING_GUI_SMOKE");
        dry_run_ = env_present(L"SIMPLE_AI_TRADING_GUI_DRY_RUN");
        preview_path_ = dry_run_ ? env_string(L"SIMPLE_AI_TRADING_GUI_PREVIEW_BMP") : L"";
        rebuild_fonts();
        create_controls();
        apply_fonts();
        populate_pages();
        refresh_page();
        output_ = dry_run_
            ? L"Dry-run preview. Commands and venue states are simulated.\r\nNo account or order requests are sent.\r\n"
            : L"Ready.\r\n" + runtime_summary() + L"\r\n";
        if (!profile_directory_.empty()) {
            output_ += L"Autonomous data directory " + profile_directory_.wstring() + L"\r\n";
        }
        sync_output();
        layout();
        if (!input_dpi_smoke_) {
            SetTimer(hwnd_, kApiBudgetTimerId, kApiBudgetRefreshMs, nullptr);
            refresh_api_budget_async(false);
            refresh_operator_status_async();
        }
    }

    void cleanup() {
        close_requested_ = true;
        KillTimer(hwnd_, kApiBudgetTimerId);
        DeleteObject(title_font_);
        DeleteObject(body_font_);
        DeleteObject(small_font_);
        DeleteObject(mono_font_);
        DeleteObject(bg_brush_);
        DeleteObject(panel_brush_);
        DeleteObject(edit_brush_);
    }

    int scale(int value) const {
        return MulDiv(value, dpi_, 96);
    }

    struct OverviewActionLayout {
        int binance_start_left;
        int binance_start_width;
        int binance_pause_left;
        int binance_pause_width;
        int binance_stop_left;
        int binance_stop_width;
        int polymarket_start_left;
        int polymarket_start_width;
        int polymarket_pause_left;
        int polymarket_pause_width;
        int polymarket_stop_left;
        int polymarket_stop_width;
    };

    OverviewActionLayout overview_action_layout(int right) const {
        const int action_gap = scale(8);
        OverviewActionLayout result{};
        result.binance_start_width = scale(118);
        result.binance_pause_width = scale(126);
        result.binance_stop_width = scale(122);
        result.polymarket_start_width = scale(142);
        result.polymarket_pause_width = scale(148);
        result.polymarket_stop_width = scale(148);
        result.polymarket_stop_left = right - result.polymarket_stop_width;
        result.polymarket_pause_left =
            result.polymarket_stop_left - action_gap - result.polymarket_pause_width;
        result.polymarket_start_left =
            result.polymarket_pause_left - action_gap - result.polymarket_start_width;
        result.binance_stop_left =
            result.polymarket_start_left - action_gap - result.binance_stop_width;
        result.binance_pause_left =
            result.binance_stop_left - action_gap - result.binance_pause_width;
        result.binance_start_left =
            result.binance_pause_left - action_gap - result.binance_start_width;
        return result;
    }

    HFONT make_font(int dip_height, int weight = FW_NORMAL, const wchar_t* face = L"Segoe UI") const {
        return CreateFontW(
            -scale(dip_height),
            0,
            0,
            0,
            weight,
            FALSE,
            FALSE,
            FALSE,
            DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY,
            DEFAULT_PITCH | FF_SWISS,
            face);
    }

    void rebuild_fonts() {
        if (title_font_) DeleteObject(title_font_);
        if (body_font_) DeleteObject(body_font_);
        if (small_font_) DeleteObject(small_font_);
        if (mono_font_) DeleteObject(mono_font_);
        title_font_ = make_font(24, FW_SEMIBOLD);
        body_font_ = make_font(15, FW_NORMAL);
        small_font_ = make_font(12, FW_NORMAL);
        mono_font_ = make_font(13, FW_NORMAL, L"Consolas");
        apply_fonts();
    }

    void apply_fonts() {
        for (HWND control : all_controls()) {
            if (control) {
                SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(body_font_), TRUE);
            }
        }
        if (subtitle_) SendMessageW(subtitle_, WM_SETFONT, reinterpret_cast<WPARAM>(small_font_), TRUE);
        if (safety_) SendMessageW(safety_, WM_SETFONT, reinterpret_cast<WPARAM>(small_font_), TRUE);
        if (page_title_) SendMessageW(page_title_, WM_SETFONT, reinterpret_cast<WPARAM>(title_font_), TRUE);
        if (page_summary_) SendMessageW(page_summary_, WM_SETFONT, reinterpret_cast<WPARAM>(small_font_), TRUE);
        if (output_edit_) SendMessageW(output_edit_, WM_SETFONT, reinterpret_cast<WPARAM>(mono_font_), TRUE);
        if (help_label_) SendMessageW(help_label_, WM_SETFONT, reinterpret_cast<WPARAM>(small_font_), TRUE);
    }

    std::vector<HWND> all_controls() const {
        std::vector<HWND> controls{
            title_,       subtitle_,      safety_,       page_title_,    page_summary_,  status_bar_,
            page_list_,   command_label_, command_combo_, args_label_,   args_edit_,     help_label_,
            quick_label_, tools_label_,   output_label_,
            output_edit_, run_selected_, selected_help_, stop_binance_, stop_polymarket_, start_polymarket_, pause_polymarket_,
            ai_preflight_, risk_report_, model_lab_, backtest_chart_,
            profile_combo_, leverage_combo_, mode_combo_, ai_toggle_, reinvest_toggle_,
        };
        for (HWND button : quick_buttons_) {
            controls.push_back(button);
        }
        return controls;
    }

    HWND create_control(const wchar_t* klass, const wchar_t* text, DWORD style, int id, DWORD ex_style = 0) {
        HWND control = CreateWindowExW(
            ex_style,
            klass,
            text,
            WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | style,
            0,
            0,
            10,
            10,
            hwnd_,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
            instance_,
            nullptr);
        SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(body_font_), TRUE);
        return control;
    }

    void create_controls() {
        title_ = create_control(L"STATIC", L"Simple AI Trading", SS_LEFT, 0);
        subtitle_ = create_control(L"STATIC", L"Day-trading workstation", SS_LEFT, 0);
        safety_ = create_control(
            L"STATIC",
            L"Conservative defaults: futures 5x; spot 1x. Testnet first.\r\nReinvestment off. Venue Stops are independent.",
            SS_LEFT | SS_NOPREFIX,
            0);
        page_title_ = create_control(L"STATIC", L"Home", SS_LEFT, 0);
        page_summary_ = create_control(L"STATIC", kPageSummaries[0], SS_LEFT | SS_NOPREFIX, 0);
        page_list_ = create_control(L"LISTBOX", L"", LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_HASSTRINGS | WS_TABSTOP, kPageListId);
        command_label_ = create_control(L"STATIC", L"Advanced Command", SS_LEFT, 0);
        command_combo_ = create_control(
            L"COMBOBOX",
            L"",
            CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS | WS_TABSTOP | WS_VSCROLL,
            kCommandComboId);
        args_label_ = create_control(L"STATIC", L"Extra Flags", SS_LEFT, 0);
        args_edit_ = create_control(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, kArgsEditId);
        help_label_ = create_control(
            L"EDIT", L"", ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_TABSTOP, 0);
        quick_label_ = create_control(L"STATIC", L"Recommended Workflows", SS_LEFT, 0);
        tools_label_ = create_control(L"STATIC", L"Safety Controls", SS_LEFT, 0);
        output_label_ = create_control(L"STATIC", L"Activity Log", SS_LEFT, 0);
        output_edit_ = create_control(
            L"EDIT",
            L"",
            ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_TABSTOP,
            kOutputEditId);
        run_selected_ = create_control(L"BUTTON", L"Run Command", BS_OWNERDRAW | WS_TABSTOP, kRunSelectedId);
        selected_help_ = create_control(L"BUTTON", L"Command Help", BS_OWNERDRAW | WS_TABSTOP, kSelectedHelpId);
        stop_binance_ = create_control(
            L"BUTTON",
            L"Stop Binance",
            BS_OWNERDRAW | WS_TABSTOP,
            kBinanceStopId);
        stop_polymarket_ = create_control(
            L"BUTTON",
            L"Stop Polymarket",
            BS_OWNERDRAW | WS_TABSTOP,
            kPolymarketStopId);
        start_polymarket_ = create_control(
            L"BUTTON",
            L"Start Polymarket",
            BS_OWNERDRAW | WS_TABSTOP,
            kPolymarketStartId);
        pause_polymarket_ = create_control(
            L"BUTTON",
            L"Pause Polymarket",
            BS_OWNERDRAW | WS_TABSTOP,
            kPolymarketPauseId);
        ai_preflight_ = create_control(L"BUTTON", L"Pause Binance", BS_OWNERDRAW | WS_TABSTOP, kAiPreflightId);
        risk_report_ = create_control(L"BUTTON", L"Risk Review", BS_OWNERDRAW | WS_TABSTOP, kRiskReportId);
        model_lab_ = create_control(L"BUTTON", L"Positions", BS_OWNERDRAW | WS_TABSTOP, kModelLabId);
        backtest_chart_ = create_control(L"BUTTON", L"Reconcile", BS_OWNERDRAW | WS_TABSTOP, kBacktestChartId);
        status_bar_ = create_control(L"STATIC", L"API budget: loading", SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS, kStatusBarId);
        profile_combo_ = create_control(
            L"COMBOBOX",
            L"",
            CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS | WS_TABSTOP | WS_VSCROLL,
            kProfileComboId);
        leverage_combo_ = create_control(
            L"COMBOBOX",
            L"",
            CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS | WS_TABSTOP | WS_VSCROLL,
            kLeverageComboId);
        mode_combo_ = create_control(
            L"COMBOBOX",
            L"",
            CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS | WS_TABSTOP | WS_VSCROLL,
            kModeComboId);
        ai_toggle_ = create_control(
            L"BUTTON",
            L"AI on (gated)",
            BS_AUTOCHECKBOX | BS_OWNERDRAW | WS_TABSTOP,
            kAiToggleId);
        reinvest_toggle_ = create_control(
            L"BUTTON",
            L"Reinvest off",
            BS_AUTOCHECKBOX | BS_OWNERDRAW | WS_TABSTOP,
            kReinvestToggleId);
        for (const wchar_t* value : {L"Conservative", L"Regular", L"Aggressive"}) {
            SendMessageW(profile_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(value));
        }
        for (const wchar_t* value : {L"1x", L"2x", L"3x", L"5x", L"10x", L"15x", L"20x"}) {
            SendMessageW(leverage_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(value));
        }
        for (const wchar_t* value : {L"Paper", L"Testnet live"}) {
            SendMessageW(mode_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(value));
        }
        SendMessageW(profile_combo_, CB_SETCURSEL, 0, 0);
        SendMessageW(leverage_combo_, CB_SETCURSEL, 3, 0);
        SendMessageW(mode_combo_, CB_SETCURSEL, 0, 0);
        SendMessageW(ai_toggle_, BM_SETCHECK, BST_CHECKED, 0);
        SendMessageW(reinvest_toggle_, BM_SETCHECK, BST_UNCHECKED, 0);
        ai_enabled_ = true;
        reinvest_enabled_ = false;
        for (int i = 0; i < static_cast<int>(quick_buttons_.size()); ++i) {
            quick_buttons_[static_cast<std::size_t>(i)] =
                create_control(L"BUTTON", L"", BS_OWNERDRAW | WS_TABSTOP, kQuickBaseId + i);
        }
    }

    void populate_pages() {
        SendMessageW(page_list_, LB_RESETCONTENT, 0, 0);
        SendMessageW(page_list_, LB_SETITEMHEIGHT, 0, static_cast<LPARAM>(scale(42)));
        for (const wchar_t* page : kPages) {
            SendMessageW(page_list_, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(page));
        }
        SendMessageW(page_list_, LB_SETCURSEL, static_cast<WPARAM>(page_index_), 0);
    }

    static void set_visible(HWND control, bool visible) {
        if (control) {
            ShowWindow(control, visible ? SW_SHOW : SW_HIDE);
        }
    }

    void layout_overview(const RECT& client) {
        const int sidebar = scale(220);
        const int header_h = scale(60);
        const int footer_h = scale(64);
        const int pad = scale(20);
        const int gap = scale(14);
        const int main_left = sidebar + scale(28);
        const int right = client.right - pad;
        const int footer_top = client.bottom - footer_h;
        const int settings_top = footer_top - scale(62);
        const int action_top = header_h + scale(82);

        MoveWindow(title_, scale(58), scale(13), sidebar - scale(76), scale(34), TRUE);
        MoveWindow(page_list_, scale(10), header_h + scale(18), sidebar - scale(20), footer_top - header_h - scale(36), TRUE);
        const int first_cell_right = scale(28) + telemetry_cell_width(client.right);
        MoveWindow(status_bar_, scale(148), footer_top + scale(18), std::max(scale(1), first_cell_right - scale(8) - scale(148)), scale(30), TRUE);

        const OverviewActionLayout actions = overview_action_layout(right);
        MoveWindow(
            run_selected_,
            actions.binance_start_left,
            action_top,
            actions.binance_start_width,
            scale(48),
            TRUE);
        MoveWindow(
            ai_preflight_,
            actions.binance_pause_left,
            action_top,
            actions.binance_pause_width,
            scale(48),
            TRUE);
        MoveWindow(
            stop_binance_,
            actions.binance_stop_left,
            action_top,
            actions.binance_stop_width,
            scale(48),
            TRUE);
        MoveWindow(
            start_polymarket_,
            actions.polymarket_start_left,
            action_top,
            actions.polymarket_start_width,
            scale(48),
            TRUE);
        MoveWindow(
            pause_polymarket_,
            actions.polymarket_pause_left,
            action_top,
            actions.polymarket_pause_width,
            scale(48),
            TRUE);
        MoveWindow(
            stop_polymarket_,
            actions.polymarket_stop_left,
            action_top,
            actions.polymarket_stop_width,
            scale(48),
            TRUE);

        const int control_top = settings_top + scale(10);
        MoveWindow(mode_combo_, main_left + scale(84), control_top, scale(120), scale(220), TRUE);
        MoveWindow(profile_combo_, main_left + scale(270), control_top, scale(160), scale(220), TRUE);
        MoveWindow(leverage_combo_, main_left + scale(514), control_top, scale(120), scale(220), TRUE);
        MoveWindow(ai_toggle_, main_left + scale(650), control_top, scale(140), scale(40), TRUE);
        MoveWindow(reinvest_toggle_, main_left + scale(810), control_top, scale(186), scale(40), TRUE);

        for (HWND control : {subtitle_, safety_, page_title_, page_summary_, command_label_, command_combo_,
                             args_label_, args_edit_, help_label_, quick_label_, tools_label_, output_label_,
                             output_edit_, selected_help_, risk_report_, model_lab_, backtest_chart_}) {
            set_visible(control, false);
        }
        for (HWND button : quick_buttons_) {
            set_visible(button, false);
        }
        for (HWND control : {title_, page_list_, run_selected_, ai_preflight_, stop_binance_,
                             start_polymarket_, pause_polymarket_,
                             stop_polymarket_, status_bar_,
                             profile_combo_, leverage_combo_, mode_combo_, ai_toggle_, reinvest_toggle_}) {
            set_visible(control, true);
        }
        SetWindowTextW(run_selected_, L"Start Binance");
        SetWindowTextW(ai_preflight_, L"Pause Binance");
        SetWindowTextW(start_polymarket_, L"Start Polymarket");
        SetWindowTextW(pause_polymarket_, L"Pause Polymarket");
        SetWindowTextW(stop_binance_, L"Stop Binance");
        SetWindowTextW(stop_polymarket_, L"Stop Polymarket");
        (void)gap;
    }

    presentation::WorkspaceLayout workspace_geometry(const RECT& client) const {
        return presentation::workspace_layout(
            MulDiv(client.right, 96, dpi_), MulDiv(client.bottom, 96, dpi_),
            static_cast<int>(quick_actions_.size()));
    }

    void place(HWND control, int left, int top, int width, int height) const {
        MoveWindow(control, scale(left), scale(top), scale(width), scale(height), TRUE);
    }

    void layout() {
        if (!hwnd_ || !title_) return;
        RECT client{};
        GetClientRect(hwnd_, &client);
        if (page_index_ == 0) {
            layout_overview(client);
            return;
        }
        for (HWND control : {title_, subtitle_, safety_, page_title_, page_summary_, page_list_, command_label_,
                             command_combo_, args_label_, args_edit_, help_label_, quick_label_, tools_label_,
                             output_label_, output_edit_, run_selected_, selected_help_, stop_binance_,
                             stop_polymarket_, pause_polymarket_, ai_preflight_,
                             risk_report_, model_lab_, backtest_chart_, status_bar_}) {
            set_visible(control, true);
        }
        for (HWND control : {profile_combo_, leverage_combo_, mode_combo_, ai_toggle_, reinvest_toggle_,
                             start_polymarket_}) {
            set_visible(control, false);
        }
        SetWindowTextW(run_selected_, L"Run Command");
        SetWindowTextW(ai_preflight_, L"Pause Binance");
        SetWindowTextW(pause_polymarket_, L"Pause Polymarket");
        SetWindowTextW(stop_binance_, L"Stop Binance");
        SetWindowTextW(stop_polymarket_, L"Stop Polymarket");
        const auto view = workspace_geometry(client);
        const int main_left = view.main_left;
        const int right = view.right;
        const int main_width = view.width;

        place(title_, 68, 20, 160, 28);
        place(subtitle_, 68, 52, 160, 24);
        place(safety_, main_left + 58, 24, main_width - 488, 54);
        place(page_list_, 14, 128, 208, view.bottom - 128);
        place(page_title_, main_left + 42, view.header_height + 8, main_width - 42, 38);
        place(page_summary_, main_left + 42, view.header_height + 50, main_width - 42, 24);

        const int command_inner_top = view.command_top + 18;
        const int action_w = 156;
        const int action_left = right - action_w - 22;
        const int field_left = main_left + 22;
        const int field_gap = 16;
        const int field_area_w = action_left - field_left - 18;
        const int combo_w = (field_area_w - field_gap) / 2;
        const int args_w = field_area_w - combo_w - field_gap;
        const int args_left = field_left + combo_w + field_gap;
        place(command_label_, field_left, command_inner_top, combo_w, 24);
        place(command_combo_, field_left, command_inner_top + 30, combo_w, 240);
        place(args_label_, args_left, command_inner_top, args_w, 24);
        place(args_edit_, args_left, command_inner_top + 30, args_w, 30);
        place(help_label_, field_left, command_inner_top + 74, field_area_w, 54);
        place(run_selected_, action_left, command_inner_top + 6, action_w, 42);
        place(selected_help_, action_left, command_inner_top + 62, action_w, 40);

        place(quick_label_, main_left, view.workflow_label_top, main_width, 24);
        const int quick_cols = view.workflow_columns;
        const int quick_w = (main_width - view.workflow_gap * (quick_cols - 1)) / quick_cols;
        for (int i = 0; i < static_cast<int>(quick_buttons_.size()); ++i) {
            const int col = i % quick_cols;
            const int row = i / quick_cols;
            place(
                quick_buttons_[static_cast<std::size_t>(i)],
                main_left + col * (quick_w + view.workflow_gap),
                view.workflow_top + row * (view.workflow_height + view.workflow_gap),
                quick_w, view.workflow_height);
        }

        place(tools_label_, main_left, view.safety_label_top, main_width, 24);
        const int tool_w = (main_width - view.safety_gap * 3) / 4;
        const std::array<HWND, 7> tools{
            ai_preflight_, stop_binance_, pause_polymarket_, stop_polymarket_,
            backtest_chart_, model_lab_, risk_report_};
        for (std::size_t i = 0; i < tools.size(); ++i) {
            place(tools[i], main_left + static_cast<int>(i % 4) * (tool_w + view.safety_gap),
                  i < 4 ? view.safety_top : view.diagnostic_top, tool_w, view.safety_height);
        }
        place(output_label_, main_left + 18, view.output_label_top, main_width - 36, 20);
        place(output_edit_, main_left + 18, view.output_top, main_width - 36, view.bottom - view.output_top - 12);
        place(status_bar_, 28, view.footer_top + 16, right - 36, 26);
    }

    int telemetry_cell_width(int client_width) const {
        return std::max(scale(1), (client_width - scale(146)) / 4);
    }

    void paint_overview(HDC dc, const RECT& client) {
        const int sidebar = scale(220);
        const int header_h = scale(60);
        const int footer_h = scale(64);
        const int footer_top = client.bottom - footer_h;
        const int main_left = sidebar + scale(28);
        const int right = client.right - scale(20);
        const int content_width = right - main_left;
        const int settings_top = footer_top - scale(62);

        fill_rect(dc, RECT{0, 0, sidebar, footer_top}, RGB(18, 26, 31));
        fill_rect(dc, RECT{0, 0, client.right, header_h}, RGB(15, 22, 27));
        fill_rect(dc, RECT{0, footer_top, client.right, client.bottom}, RGB(17, 25, 30));
        fill_rect(dc, RECT{0, header_h - scale(1), client.right, header_h}, RGB(48, 62, 69));
        fill_rect(dc, RECT{sidebar, header_h, sidebar + scale(1), footer_top}, RGB(48, 62, 69));
        fill_rect(dc, RECT{0, footer_top, client.right, footer_top + scale(1)}, RGB(48, 62, 69));

        RECT logo{scale(24), scale(17), scale(47), scale(40)};
        draw_simple_icon(dc, logo, RGB(67, 214, 211), 2);

        RECT state_band{
            main_left,
            header_h + scale(18),
            right,
            header_h + scale(66)};
        round_rect(dc, state_band, RGB(22, 31, 36), RGB(49, 65, 73), scale(4));
        std::wstring environment_state;
        std::wstring bot_state;
        std::wstring polymarket_state;
        std::wstring compute_state;
        std::wstring ai_runtime_state;
        std::wstring ai_assist_state;
        std::wstring ai_model_state;
        std::wstring ledger_state;
        presentation::Status reconciliation_status;
        std::wstring api_reserve_state;
        std::wstring network_state;
        std::wstring command_contract_state;
        presentation::Tone api_reserve_tone;
        presentation::Tone compute_tone;
        presentation::Tone ledger_tone;
        presentation::Tone bot_state_tone;
        presentation::Tone polymarket_state_tone;
        bool ai_enabled = false;
        {
            std::lock_guard lock(operator_status_mutex_);
            environment_state = environment_state_;
            bot_state = bot_state_;
            polymarket_state = polymarket_state_;
            compute_state = compute_state_;
            ai_runtime_state = ai_runtime_state_;
            ai_assist_state = ai_assist_state_;
            ai_model_state = persisted_ai_model_;
            ledger_state = ledger_state_;
            reconciliation_status = reconciliation_status_;
            api_reserve_state = api_reserve_state_;
            network_state = network_state_;
            command_contract_state = command_contract_state_;
            api_reserve_tone = api_reserve_tone_;
            compute_tone = compute_tone_;
            ledger_tone = ledger_tone_;
            bot_state_tone = bot_state_tone_;
            polymarket_state_tone = polymarket_state_tone_;
            ai_enabled = persisted_ai_enabled_;
        }
        const bool ai_gpu_resident = !dry_run_ && ai_enabled && ai_runtime_state == L"gpu";
        std::wstring ai_state = L"AI off";
        if (ai_enabled) {
            if (ai_assist_state == L"shadow_idle") {
                ai_state = L"AI shadow idle";
            } else if (ai_assist_state == L"shadow_pending") {
                ai_state = L"AI shadow pending";
            } else if (ai_assist_state == L"shadow_approve") {
                ai_state = L"AI shadow approve";
            } else if (ai_assist_state == L"shadow_veto") {
                ai_state = L"AI shadow veto";
            } else if (ai_assist_state == L"shadow_cooldown") {
                ai_state = L"AI shadow cooldown";
            } else if (ai_assist_state == L"shadow_failure") {
                ai_state = L"AI shadow failed";
            } else if (ai_gpu_resident) {
                ai_state = ai_model_state + L" / GPU";
            } else if (ai_runtime_state == L"hybrid") {
                ai_state = ai_model_state + L" / hybrid blocked";
            } else if (ai_runtime_state == L"cpu") {
                ai_state = ai_model_state + L" / CPU blocked";
            } else if (ai_runtime_state == L"unavailable") {
                ai_state = ai_model_state + L" / unavailable";
            } else {
                ai_state = ai_model_state + L" / gated";
            }
        }
        if (dry_run_) {
            environment_state = L"Dry-run preview";
            ai_state = L"AI simulated";
        }
        const auto binance_display = presentation::runtime_display(L"Binance", {bot_state, bot_state_tone}, dry_run_);
        const auto polymarket_display = presentation::runtime_display(L"Polymarket", {polymarket_state, polymarket_state_tone}, dry_run_);
        const std::array<std::wstring, 5> states{
            environment_state,
            binance_display.label,
            polymarket_display.label,
            command_contract_state,
            ai_state};
        const std::array<presentation::Tone, 5> state_tones{
            dry_run_ ? presentation::Tone::simulation : presentation::Tone::unknown,
            binance_display.tone,
            polymarket_display.tone,
            command_contract_synced_.load() ? presentation::Tone::observed : presentation::Tone::unknown,
            dry_run_ ? presentation::Tone::simulation : presentation::Tone::unknown};
        const int ai_state_index = static_cast<int>(states.size()) - 1;
        const int state_width = static_cast<int>(state_band.right - state_band.left) / static_cast<int>(states.size());
        for (int index = 0; index < static_cast<int>(states.size()); ++index) {
            RECT cell{state_band.left + index * state_width, state_band.top, state_band.left + (index + 1) * state_width, state_band.bottom};
            if (index > 0) {
                fill_rect(dc, RECT{cell.left, cell.top + scale(12), cell.left + scale(1), cell.bottom - scale(12)}, RGB(58, 72, 79));
            }
            RECT dot{cell.left + scale(14), cell.top + scale(19), cell.left + scale(22), cell.top + scale(27)};
            const auto state_color = index == ai_state_index && ai_gpu_resident
                ? RGB(68, 207, 137) : status_color(state_tones[static_cast<std::size_t>(index)]);
            HBRUSH dot_brush = CreateSolidBrush(state_color);
            HGDIOBJ old = SelectObject(dc, dot_brush);
            Ellipse(dc, dot.left, dot.top, dot.right, dot.bottom);
            SelectObject(dc, old);
            DeleteObject(dot_brush);
            RECT text_rect{cell.left + scale(30), cell.top, cell.right - scale(8), cell.bottom};
            draw_text(dc, states[static_cast<std::size_t>(index)], text_rect, body_font_, state_color,
                      DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }

        const int workspace_top = header_h + scale(154);
        const int available_height = std::max(scale(420), settings_top - workspace_top - scale(14));
        const int chart_height = std::max(scale(240), std::min(scale(330), available_height * 54 / 100));
        const int chart_width = content_width * 64 / 100;
        RECT chart{main_left, workspace_top, main_left + chart_width, workspace_top + chart_height};
        RECT gates{chart.right + scale(14), workspace_top, right, chart.bottom};
        round_rect(dc, chart, RGB(20, 29, 34), RGB(48, 64, 72), scale(4));
        round_rect(dc, gates, RGB(20, 29, 34), RGB(48, 64, 72), scale(4));

        draw_text(dc, L"Performance evidence", RECT{chart.left + scale(16), chart.top + scale(12), chart.right - scale(16), chart.top + scale(38)},
                  body_font_, kText, DT_LEFT | DT_SINGLELINE);
        fill_rect(dc, RECT{chart.left, chart.top + scale(48), chart.right, chart.top + scale(49)}, RGB(48, 64, 72));
        const int evidence_center = (chart.top + scale(49) + chart.bottom) / 2;
        RECT evidence_title{chart.left + scale(20), evidence_center - scale(28), chart.right - scale(20), evidence_center + scale(4)};
        draw_text(dc, L"No verified series loaded", evidence_title, body_font_, kText,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        draw_text(dc, L"Choose Research to review source-bound results.",
                  RECT{chart.left + scale(20), evidence_center + scale(8), chart.right - scale(20), evidence_center + scale(60)},
                  small_font_, kMuted, DT_CENTER | DT_WORDBREAK);

        draw_text(dc, L"Risk controls", RECT{gates.left + scale(16), gates.top + scale(12), gates.right - scale(16), gates.top + scale(38)},
                  body_font_, kText, DT_LEFT | DT_SINGLELINE);
        fill_rect(dc, RECT{gates.left, gates.top + scale(48), gates.right, gates.top + scale(49)}, RGB(48, 64, 72));
        const std::array<const wchar_t*, 5> gate_names{L"Bot ledger", L"Market regime", L"Data freshness", L"API reserve", L"Reconciliation"};
        const std::array<std::wstring, 5> gate_values{
            ledger_state, L"Not evaluated", L"Not checked", api_reserve_state, reconciliation_status.label};
        const std::array<presentation::Tone, 5> gate_tones{
            ledger_tone, presentation::Tone::unknown, presentation::Tone::unknown,
            api_reserve_tone, reconciliation_status.tone};
        const int gate_row_h = std::max(scale(36), static_cast<int>(gates.bottom - gates.top - scale(49)) / 5);
        for (int index = 0; index < 5; ++index) {
            int top = gates.top + scale(49) + index * gate_row_h;
            if (index > 0) fill_rect(dc, RECT{gates.left, top, gates.right, top + scale(1)}, RGB(43, 57, 64));
            RECT name_rect{gates.left + scale(18), top, gates.left + (gates.right - gates.left) * 62 / 100, top + gate_row_h};
            RECT value_rect{name_rect.right, top, gates.right - scale(14), top + gate_row_h};
            draw_text(dc, gate_names[static_cast<std::size_t>(index)], name_rect, small_font_, kText,
                      DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            draw_text(dc, gate_values[static_cast<std::size_t>(index)], value_rect, small_font_, status_color(gate_tones[static_cast<std::size_t>(index)]),
                      DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }

        RECT positions{main_left, chart.bottom + scale(14), right, settings_top - scale(12)};
        round_rect(dc, positions, RGB(20, 29, 34), RGB(48, 64, 72), scale(4));
        draw_text(dc, L"Bot-owned positions", RECT{positions.left + scale(16), positions.top + scale(10), positions.right - scale(16), positions.top + scale(36)},
                  body_font_, kText, DT_LEFT | DT_SINGLELINE);
        const int header_top = positions.top + scale(46);
        fill_rect(dc, RECT{positions.left, header_top, positions.right, header_top + scale(1)}, RGB(48, 64, 72));
        const std::array<const wchar_t*, 8> columns{L"Symbol", L"Side", L"Size", L"Entry", L"Mark", L"Stop", L"P&L", L"Age"};
        const int column_width = (positions.right - positions.left - scale(28)) / 8;
        for (int index = 0; index < 8; ++index) {
            RECT column{positions.left + scale(14) + index * column_width, header_top + scale(8),
                        positions.left + scale(14) + (index + 1) * column_width, header_top + scale(32)};
            draw_text(dc, columns[static_cast<std::size_t>(index)], column, small_font_, kMuted,
                      DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        }
        RECT empty{positions.left + scale(20), header_top + scale(34), positions.right - scale(20), positions.bottom - scale(12)};
        draw_text(dc, L"Position details not loaded", empty, body_font_, kMuted, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

        draw_text(dc, L"Binance mode", RECT{main_left, settings_top + scale(18), main_left + scale(80), settings_top + scale(44)}, small_font_, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        draw_text(dc, L"Profile", RECT{main_left + scale(216), settings_top + scale(18), main_left + scale(266), settings_top + scale(44)}, small_font_, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        draw_text(dc, L"Leverage", RECT{main_left + scale(440), settings_top + scale(18), main_left + scale(510), settings_top + scale(44)}, small_font_, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        const std::array<std::wstring, 4> telemetry_names{
            L"API budget", L"Compute backend", L"Network", L"Data freshness"};
        const std::array<std::wstring, 4> telemetry_values{
            api_reserve_state, compute_state, network_state, L"Not checked"};
        const std::array<presentation::Tone, 4> telemetry_tones{
            api_reserve_tone, compute_tone, presentation::Tone::unknown, presentation::Tone::unknown};
        const int telemetry_left = scale(28);
        const int telemetry_width = telemetry_cell_width(client.right);
        for (int index = 0; index < 4; ++index) {
            RECT cell{telemetry_left + index * telemetry_width, footer_top, telemetry_left + (index + 1) * telemetry_width, client.bottom};
            if (index > 0) fill_rect(dc, RECT{cell.left, cell.top + scale(16), cell.left + scale(1), cell.bottom - scale(16)}, RGB(54, 69, 76));
            RECT dot{cell.left + scale(4), cell.top + scale(27), cell.left + scale(12), cell.top + scale(35)};
            const std::wstring& value = telemetry_values[static_cast<std::size_t>(index)];
            const COLORREF color = status_color(telemetry_tones[static_cast<std::size_t>(index)]);
            HBRUSH brush = CreateSolidBrush(color);
            HGDIOBJ old = SelectObject(dc, brush);
            Ellipse(dc, dot.left, dot.top, dot.right, dot.bottom);
            SelectObject(dc, old);
            DeleteObject(brush);
            draw_text(dc, telemetry_names[static_cast<std::size_t>(index)],
                      RECT{cell.left + scale(20), cell.top, cell.left + telemetry_width * 62 / 100, cell.bottom}, small_font_, kText,
                      DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            if (index > 0) {
                draw_text(dc, value,
                          RECT{cell.left + telemetry_width * 62 / 100, cell.top, cell.right - scale(8), cell.bottom}, small_font_, color,
                          DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            }
        }
        draw_text(dc, L"Details  >", RECT{client.right - scale(110), footer_top, client.right - scale(20), client.bottom}, small_font_, kText,
                  DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    }

    void paint() {
        PAINTSTRUCT ps{};
        HDC dc = BeginPaint(hwnd_, &ps);
        render(dc);
        EndPaint(hwnd_, &ps);
    }

    void render(HDC dc) {
        RECT client{};
        GetClientRect(hwnd_, &client);
        fill_rect(dc, client, kBg);
        if (page_index_ == 0) {
            paint_overview(dc, client);
            return;
        }

        const int pad = scale(20);
        const int sidebar = scale(236);
        const auto view = workspace_geometry(client);
        const int header_h = scale(view.header_height);
        const int gap = scale(18);
        const int footer_top = scale(view.footer_top);
        const int main_left = sidebar + gap;
        const int right = client.right - pad;

        RECT sidebar_rect{0, 0, sidebar, footer_top};
        fill_rect(dc, sidebar_rect, RGB(20, 27, 32));
        RECT header_rect{sidebar, 0, client.right, header_h};
        fill_rect(dc, header_rect, RGB(18, 24, 29));
        RECT footer_rect{0, footer_top, client.right, client.bottom};
        fill_rect(dc, footer_rect, RGB(19, 27, 32));

        RECT logo{pad, scale(25), pad + scale(28), scale(53)};
        draw_simple_icon(dc, logo, RGB(60, 213, 218), 2);
        RECT shield{main_left + scale(16), scale(28), main_left + scale(42), scale(54)};
        draw_simple_icon(dc, shield, RGB(185, 196, 202), 0);

        RECT health_box{right - scale(414), scale(12), right - scale(148), scale(84)};
        RECT time_box{right - scale(132), scale(12), right, scale(84)};
        round_rect(dc, health_box, RGB(22, 30, 36), RGB(44, 58, 66), scale(8));
        round_rect(dc, time_box, RGB(22, 30, 36), RGB(44, 58, 66), scale(8));
        RECT health_title{health_box.left + scale(16), health_box.top + scale(10), health_box.right - scale(12), health_box.top + scale(31)};
        RECT health_status{health_box.left + scale(16), health_box.top + scale(30), health_box.right - scale(12), health_box.top + scale(48)};
        RECT polymarket_status{health_status.left, health_box.top + scale(48), health_status.right, health_box.bottom - scale(6)};
        std::wstring runtime_state, polymarket_state;
        presentation::Tone runtime_tone, polymarket_tone;
        {
            std::lock_guard lock(operator_status_mutex_);
            runtime_state = bot_state_;
            polymarket_state = polymarket_state_;
            runtime_tone = bot_state_tone_;
            polymarket_tone = polymarket_state_tone_;
        }
        const auto binance_display = presentation::runtime_display(L"Binance", {runtime_state, runtime_tone}, dry_run_);
        const auto polymarket_display = presentation::runtime_display(L"Polymarket", {polymarket_state, polymarket_tone}, dry_run_);
        draw_text(dc, L"Operator state", health_title, small_font_, kText, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        draw_text(dc, binance_display.label, health_status, small_font_, status_color(binance_display.tone), DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        draw_text(dc, polymarket_display.label, polymarket_status, small_font_, status_color(polymarket_display.tone), DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        SYSTEMTIME local_time{};
        GetLocalTime(&local_time);
        wchar_t time_value[16]{};
        swprintf_s(time_value, L"%02d:%02d:%02d", local_time.wHour, local_time.wMinute, local_time.wSecond);
        RECT time_main{time_box.left + scale(14), time_box.top + scale(10), time_box.right - scale(10), time_box.top + scale(32)};
        RECT time_caption{time_box.left + scale(14), time_box.top + scale(35), time_box.right - scale(10), time_box.bottom - scale(8)};
        draw_text(dc, time_value, time_main, body_font_, kText, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        draw_text(dc, L"Local Time", time_caption, small_font_, kMuted, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

        RECT page_icon{main_left + scale(2), header_h + scale(16), main_left + scale(28), header_h + scale(42)};
        draw_simple_icon(dc, page_icon, RGB(176, 190, 198), page_index_);

        RECT command_card{main_left, scale(view.command_top), right, scale(view.command_top + view.command_height)};
        round_rect(dc, command_card, RGB(22, 30, 36), RGB(43, 57, 65), scale(8));
        const int action_left = right - scale(156) - scale(22);
        RECT command_divider{action_left - scale(16), command_card.top + scale(18), action_left - scale(15), command_card.bottom - scale(18)};
        fill_rect(dc, command_divider, RGB(35, 45, 52));

        RECT output_card{main_left, scale(view.output_card_top), right, scale(view.bottom)};
        round_rect(dc, output_card, RGB(20, 27, 32), RGB(43, 57, 65), scale(8));

        RECT footer_line{pad, footer_top, client.right - pad, footer_top + scale(1)};
        fill_rect(dc, footer_line, RGB(37, 50, 58));
    }

    void fill_rect(HDC dc, const RECT& rect, COLORREF color) {
        HBRUSH brush = CreateSolidBrush(color);
        FillRect(dc, &rect, brush);
        DeleteObject(brush);
    }

    void round_rect(HDC dc, const RECT& rect, COLORREF fill, COLORREF border, int radius) {
        HBRUSH brush = CreateSolidBrush(fill);
        HPEN pen = CreatePen(PS_SOLID, scale(1), border);
        HGDIOBJ old_brush = SelectObject(dc, brush);
        HGDIOBJ old_pen = SelectObject(dc, pen);
        RoundRect(dc, rect.left, rect.top, rect.right, rect.bottom, radius, radius);
        SelectObject(dc, old_brush);
        SelectObject(dc, old_pen);
        DeleteObject(brush);
        DeleteObject(pen);
    }

    static COLORREF status_color(presentation::Tone tone) {
        switch (tone) {
        case presentation::Tone::observed: return RGB(118, 192, 218);
        case presentation::Tone::caution:
        case presentation::Tone::simulation: return RGB(239, 190, 99);
        case presentation::Tone::critical: return RGB(255, 120, 130);
        default: return kMuted;
        }
    }

    void draw_text(HDC dc, const std::wstring& value, RECT rect, HFONT font, COLORREF color, UINT format) {
        SelectObject(dc, font);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, color);
        DrawTextW(dc, value.c_str(), -1, &rect, format | DT_NOPREFIX);
    }

    LRESULT color_control(HDC dc, HWND control, UINT message) {
        SetTextColor(dc, kText);
        SetBkColor(dc, kBg);
        if (control == output_edit_ || control == args_edit_ || control == help_label_) {
            SetTextColor(dc, RGB(218, 228, 232));
            SetBkColor(dc, RGB(14, 18, 21));
            return reinterpret_cast<LRESULT>(edit_brush_);
        }
        if (message == WM_CTLCOLORSTATIC) {
            SetBkMode(dc, OPAQUE);
            SetBkColor(dc, kBg);
            SetTextColor(dc, control == status_bar_ ? kText : kText);
            return reinterpret_cast<LRESULT>(bg_brush_);
        }
        if (message == WM_CTLCOLORLISTBOX || control == page_list_ || control == command_combo_) {
            SetTextColor(dc, kText);
            SetBkColor(dc, kPanel);
            return reinterpret_cast<LRESULT>(panel_brush_);
        }
        if (message == WM_CTLCOLORBTN) {
            SetTextColor(dc, kText);
            SetBkColor(dc, kPanel2);
            return reinterpret_cast<LRESULT>(panel_brush_);
        }
        SetBkMode(dc, TRANSPARENT);
        return reinterpret_cast<LRESULT>(bg_brush_);
    }

    LRESULT measure_item(MEASUREITEMSTRUCT* item) {
        if (!item) {
            return FALSE;
        }
        if (item->CtlID == kPageListId) {
            item->itemHeight = scale(42);
            return TRUE;
        }
        if (item->CtlType == ODT_COMBOBOX) {
            item->itemHeight = scale(24);
            return TRUE;
        }
        return FALSE;
    }

    LRESULT draw_item(int id, DRAWITEMSTRUCT* item) {
        if (!item) {
            return FALSE;
        }
        if (item->CtlType == ODT_LISTBOX && id == kPageListId) {
            return draw_page_item(item);
        }
        if (item->CtlType == ODT_COMBOBOX) {
            return draw_combo_item(item);
        }
        if (item->CtlType != ODT_BUTTON) {
            return FALSE;
        }
        return draw_button_item(id, item);
    }

    LRESULT draw_combo_item(DRAWITEMSTRUCT* item) {
        const bool focused = (item->itemState & ODS_FOCUS) != 0;
        const bool disabled = (item->itemState & ODS_DISABLED) != 0;
        const bool selected = (item->itemState & ODS_SELECTED) != 0;
        fill_rect(item->hDC, item->rcItem, selected ? kPanel2 : kPanel);
        int index = static_cast<int>(item->itemID);
        if (index < 0) index = static_cast<int>(SendMessageW(item->hwndItem, CB_GETCURSEL, 0, 0));
        std::wstring value = L"Select an option";
        if (index >= 0) {
            const auto length = SendMessageW(item->hwndItem, CB_GETLBTEXTLEN, index, 0);
            if (length >= 0 && length < 4096) {
                value.resize(static_cast<std::size_t>(length) + 1);
                const auto copied = SendMessageW(item->hwndItem, CB_GETLBTEXT, index, reinterpret_cast<LPARAM>(value.data()));
                value.resize(copied >= 0 ? static_cast<std::size_t>(copied) : 0);
            }
        }
        RECT text = item->rcItem;
        InflateRect(&text, -scale(8), 0);
        draw_text(item->hDC, value, text, body_font_, disabled ? kSubtle : kText,
                  DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        if (focused) DrawFocusRect(item->hDC, &item->rcItem);
        return TRUE;
    }

    LRESULT draw_page_item(DRAWITEMSTRUCT* item) {
        if (item->itemID >= kPages.size()) {
            return TRUE;
        }
        const bool selected = (item->itemState & ODS_SELECTED) != 0;
        RECT rect = item->rcItem;
        InflateRect(&rect, -scale(8), -scale(3));
        fill_rect(item->hDC, item->rcItem, kPanel);
        if (selected) {
            RECT accent{rect.left, rect.top + scale(6), rect.left + scale(3), rect.bottom - scale(6)};
            fill_rect(item->hDC, accent, RGB(60, 213, 218));
            RECT selected_rect{rect.left + scale(4), rect.top, rect.right, rect.bottom};
            round_rect(item->hDC, selected_rect, RGB(36, 46, 53), RGB(45, 58, 66), scale(8));
        }

        RECT icon{rect.left + scale(14), rect.top + scale(11), rect.left + scale(28), rect.top + scale(25)};
        draw_simple_icon(item->hDC, icon, selected ? RGB(60, 213, 218) : RGB(160, 174, 182), static_cast<int>(item->itemID));

        RECT label{rect.left + scale(42), rect.top, rect.right - scale(8), rect.bottom};
        draw_text(item->hDC, kPages[item->itemID], label, body_font_, selected ? kText : RGB(218, 226, 230), DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        if ((item->itemState & (ODS_FOCUS | ODS_NOFOCUSRECT)) == ODS_FOCUS) {
            DrawFocusRect(item->hDC, &rect);
        }
        return TRUE;
    }

    LRESULT draw_button_item(int id, DRAWITEMSTRUCT* item) {
        const bool selected = (item->itemState & ODS_SELECTED) != 0;
        const bool disabled = (item->itemState & ODS_DISABLED) != 0;
        const bool focused = (item->itemState & ODS_FOCUS) != 0;
        const bool danger = id == kBinanceStopId || id == kPolymarketStopId;
        const bool primary = id == kRunSelectedId || id == kPolymarketStartId;
        const bool toggle = id == kAiToggleId || id == kReinvestToggleId;
        const bool checked = id == kAiToggleId ? ai_enabled_ : (id == kReinvestToggleId ? reinvest_enabled_ : false);
        const bool workflow_card = id >= kQuickBaseId;
        const bool safety_card =
            id == kBinanceStopId || id == kPolymarketStopId ||
            id == kAiPreflightId || id == kPolymarketPauseId || id == kRiskReportId ||
            id == kModelLabId || id == kBacktestChartId;
        const bool compact_overview_action =
            page_index_ == 0 &&
            (primary || id == kBinanceStopId ||
             id == kPolymarketStopId || id == kAiPreflightId || id == kPolymarketPauseId);
        COLORREF fill = danger ? RGB(57, 31, 36) : (primary ? RGB(29, 86, 80) : (checked ? RGB(24, 76, 72) : RGB(28, 36, 42)));
        if (selected) {
            fill = danger ? RGB(80, 38, 43) : (primary ? RGB(38, 103, 96) : RGB(36, 46, 53));
        }
        if (disabled) {
            fill = RGB(24, 30, 34);
        }
        COLORREF border = focused ? RGB(60, 213, 218) : (danger ? RGB(169, 73, 82) : (checked ? RGB(61, 189, 180) : RGB(57, 72, 82)));
        COLORREF text = disabled ? kSubtle : kText;
        round_rect(item->hDC, item->rcItem, fill, border, scale(workflow_card || safety_card ? 8 : 4));
        RECT label = item->rcItem;
        InflateRect(&label, -scale(12), 0);
        if (selected) {
            OffsetRect(&label, scale(1), scale(1));
        }
        std::wstring text_value = edit_text(item->hwndItem);
        if (toggle) {
            RECT indicator{label.left + scale(8), label.top + scale(12), label.left + scale(34), label.bottom - scale(12)};
            round_rect(item->hDC, indicator, checked ? RGB(56, 196, 184) : RGB(48, 58, 64), checked ? RGB(102, 230, 218) : RGB(86, 99, 106), scale(12));
            if (checked) {
                HPEN mark_pen = CreatePen(PS_SOLID, scale(2), RGB(10, 45, 43));
                HGDIOBJ previous_pen = SelectObject(item->hDC, mark_pen);
                MoveToEx(item->hDC, indicator.left + scale(6), indicator.top + scale(9), nullptr);
                LineTo(item->hDC, indicator.left + scale(11), indicator.bottom - scale(6));
                LineTo(item->hDC, indicator.right - scale(5), indicator.top + scale(6));
                SelectObject(item->hDC, previous_pen);
                DeleteObject(mark_pen);
            }
            label.left += scale(44);
            draw_text(item->hDC, text_value, label, small_font_, text, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        } else if ((workflow_card || safety_card) && !compact_overview_action) {
            const int icon_top = label.top + (label.bottom - label.top - scale(24)) / 2;
            RECT icon{label.left + scale(10), icon_top, label.left + scale(34), icon_top + scale(24)};
            draw_simple_icon(item->hDC, icon, danger ? RGB(255, 92, 104) : (primary ? RGB(61, 210, 184) : RGB(67, 188, 220)), id);
            label.left += scale(54);
            draw_text(item->hDC, text_value, label, body_font_, text, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        } else {
            draw_text(item->hDC, text_value, label, body_font_, text, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }
        if (focused) {
            RECT focus = item->rcItem;
            InflateRect(&focus, -scale(4), -scale(4));
            DrawFocusRect(item->hDC, &focus);
        }
        return TRUE;
    }

    void draw_simple_icon(HDC dc, RECT rect, COLORREF color, int seed) {
        HPEN pen = CreatePen(PS_SOLID, scale(2), color);
        HBRUSH brush = CreateSolidBrush(RGB(25, 34, 40));
        HGDIOBJ old_pen = SelectObject(dc, pen);
        HGDIOBJ old_brush = SelectObject(dc, brush);
        const int mode = std::abs(seed) % 5;
        if (mode == 0) {
            MoveToEx(dc, rect.left + (rect.right - rect.left) / 2, rect.top, nullptr);
            LineTo(dc, rect.right, rect.top + scale(7));
            LineTo(dc, rect.right - scale(4), rect.bottom);
            LineTo(dc, rect.left + scale(4), rect.bottom);
            LineTo(dc, rect.left, rect.top + scale(7));
            LineTo(dc, rect.left + (rect.right - rect.left) / 2, rect.top);
        } else if (mode == 1) {
            Rectangle(dc, rect.left, rect.top, rect.right, rect.bottom);
            MoveToEx(dc, rect.left + scale(4), rect.top + scale(7), nullptr);
            LineTo(dc, rect.right - scale(4), rect.top + scale(7));
            MoveToEx(dc, rect.left + scale(4), rect.top + scale(14), nullptr);
            LineTo(dc, rect.right - scale(4), rect.top + scale(14));
        } else if (mode == 2) {
            MoveToEx(dc, rect.left, rect.bottom, nullptr);
            LineTo(dc, rect.left + scale(6), rect.top + scale(10));
            LineTo(dc, rect.left + scale(13), rect.top + scale(15));
            LineTo(dc, rect.right - scale(3), rect.top);
            MoveToEx(dc, rect.right - scale(4), rect.top, nullptr);
            LineTo(dc, rect.right - scale(4), rect.top + scale(8));
            MoveToEx(dc, rect.right - scale(4), rect.top, nullptr);
            LineTo(dc, rect.right - scale(12), rect.top);
        } else if (mode == 3) {
            MoveToEx(dc, rect.left + (rect.right - rect.left) / 2, rect.top, nullptr);
            LineTo(dc, rect.right, rect.bottom);
            LineTo(dc, rect.left, rect.bottom);
            LineTo(dc, rect.left + (rect.right - rect.left) / 2, rect.top);
            MoveToEx(dc, rect.left + (rect.right - rect.left) / 2, rect.top + scale(8), nullptr);
            LineTo(dc, rect.left + (rect.right - rect.left) / 2, rect.bottom - scale(5));
        } else {
            Ellipse(dc, rect.left, rect.top, rect.right, rect.bottom);
            MoveToEx(dc, rect.left + (rect.right - rect.left) / 2, rect.top + scale(4), nullptr);
            LineTo(dc, rect.left + (rect.right - rect.left) / 2, rect.bottom - scale(4));
        }
        SelectObject(dc, old_brush);
        SelectObject(dc, old_pen);
        DeleteObject(brush);
        DeleteObject(pen);
    }

    void frame_rect(HDC dc, const RECT& rect, COLORREF color) {
        HBRUSH brush = CreateSolidBrush(color);
        FrameRect(dc, &rect, brush);
        DeleteObject(brush);
    }

    void on_command(int id, int notification) {
        if (id == kPageListId && notification == LBN_SELCHANGE) {
            int next = static_cast<int>(SendMessageW(page_list_, LB_GETCURSEL, 0, 0));
            if (next >= 0 && next < static_cast<int>(kPages.size())) {
                page_index_ = next;
                refresh_page();
            }
            return;
        }
        if (id == kCommandComboId && notification == CBN_SELCHANGE) {
            update_selected_help();
            return;
        }
        if (id == kProfileComboId && notification == CBN_SELCHANGE) {
            int profile = static_cast<int>(SendMessageW(profile_combo_, CB_GETCURSEL, 0, 0));
            const int leverage_index = profile == 1 ? 4 : (profile == 2 ? 5 : 3);
            SendMessageW(leverage_combo_, CB_SETCURSEL, leverage_index, 0);
            settings_edits_.profile = settings_edits_.leverage = ++next_settings_edit_;
            InvalidateRect(hwnd_, nullptr, FALSE);
            return;
        }
        if (id == kLeverageComboId && notification == CBN_SELCHANGE) {
            settings_edits_.leverage = ++next_settings_edit_;
            InvalidateRect(hwnd_, nullptr, FALSE);
            return;
        }
        if (id == kModeComboId && notification == CBN_SELCHANGE) {
            settings_edits_.execution = ++next_settings_edit_;
            InvalidateRect(hwnd_, nullptr, FALSE);
            return;
        }
        if (notification != BN_CLICKED) {
            return;
        }
        if (id == kAiToggleId) {
            ai_enabled_ = !ai_enabled_;
            settings_edits_.ai = ++next_settings_edit_;
            SendMessageW(ai_toggle_, BM_SETCHECK, ai_enabled_ ? BST_CHECKED : BST_UNCHECKED, 0);
            SetWindowTextW(ai_toggle_, ai_enabled_ ? L"AI on (gated)" : L"AI off");
            InvalidateRect(ai_toggle_, nullptr, TRUE);
            InvalidateRect(hwnd_, nullptr, FALSE);
            return;
        }
        if (id == kReinvestToggleId) {
            bool enabled = !reinvest_enabled_;
            if (enabled && !dry_run_enabled()) {
                const int answer = MessageBoxW(
                    hwnd_,
                    L"Reinvesting profits compounds both gains and losses and increases capital at risk. Continue?",
                    L"Enable profit reinvestment",
                    MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2);
                if (answer != IDYES) {
                    SendMessageW(reinvest_toggle_, BM_SETCHECK, BST_UNCHECKED, 0);
                    enabled = false;
                }
            }
            if (enabled != reinvest_enabled_) {
                settings_edits_.reinvest = ++next_settings_edit_;
            }
            reinvest_enabled_ = enabled;
            SendMessageW(reinvest_toggle_, BM_SETCHECK, enabled ? BST_CHECKED : BST_UNCHECKED, 0);
            SetWindowTextW(reinvest_toggle_, enabled ? L"Reinvest on" : L"Reinvest off");
            InvalidateRect(reinvest_toggle_, nullptr, TRUE);
            return;
        }
        switch (id) {
        case kRunSelectedId:
            if (page_index_ == 0) {
                run_overview_start();
            } else {
                run_selected();
            }
            return;
        case kSelectedHelpId:
            run_selected_help();
            return;
        case kBinanceStopId:
            control_revision_.fetch_add(1);
            {
                std::lock_guard lock(operator_status_mutex_);
                bot_state_ = L"Binance Sending Stop";
                bot_state_tone_ = presentation::Tone::caution;
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            run_control_sequence(
                binance_control_running_,
                L"Binance",
                true,
                {L"autonomous stop"});
            return;
        case kPolymarketStopId:
            control_revision_.fetch_add(1);
            {
                std::lock_guard lock(operator_status_mutex_);
                polymarket_state_ = L"Polymarket Sending Stop";
                polymarket_state_tone_ = presentation::Tone::caution;
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            run_control_sequence(
                polymarket_control_running_,
                L"Polymarket",
                false,
                {L"polymarket-live --action stop"});
            return;
        case kPolymarketStartId:
            run_polymarket_start();
            return;
        case kPolymarketPauseId:
            if (polymarket_control_running_.load()) {
                append_output(L"\r\nPolymarket Stop is in progress; Pause was not sent.\r\n");
                return;
            }
            control_revision_.fetch_add(1);
            {
                std::lock_guard lock(operator_status_mutex_);
                polymarket_state_ = L"Polymarket Sending Pause";
                polymarket_state_tone_ = presentation::Tone::caution;
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            run_control_sequence(
                polymarket_pause_control_running_,
                L"Polymarket",
                false,
                {L"polymarket-live --action pause"});
            return;
        case kAiPreflightId:
            if (binance_control_running_.load()) {
                append_output(L"\r\nBinance Stop is in progress; Pause was not sent.\r\n");
                return;
            }
            control_revision_.fetch_add(1);
            {
                std::lock_guard lock(operator_status_mutex_);
                bot_state_ = L"Binance Sending Pause";
                bot_state_tone_ = presentation::Tone::caution;
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            run_control_sequence(
                binance_pause_control_running_,
                L"Binance",
                true,
                {L"autonomous pause"});
            return;
        case kRiskReportId:
            run_sequence({L"risk --paper"});
            return;
        case kModelLabId:
            run_sequence({L"positions"});
            return;
        case kBacktestChartId:
            run_sequence({L"reconcile"});
            return;
        default:
            if (id >= kQuickBaseId && id < kQuickBaseId + static_cast<int>(quick_buttons_.size())) {
                int index = id - kQuickBaseId;
                if (index >= 0 && index < static_cast<int>(quick_actions_.size())) {
                    run_sequence(quick_actions_[static_cast<std::size_t>(index)].commands);
                }
            }
            return;
        }
    }

    void refresh_page() {
        if (page_title_ && page_index_ >= 0 && page_index_ < static_cast<int>(kPages.size())) {
            SetWindowTextW(page_title_, kPages[static_cast<std::size_t>(page_index_)]);
        }
        if (page_summary_ && page_index_ >= 0 && page_index_ < static_cast<int>(kPageSummaries.size())) {
            SetWindowTextW(page_summary_, kPageSummaries[static_cast<std::size_t>(page_index_)]);
        }
        refresh_command_combo();
        refresh_quick_actions();
        update_selected_help();
        layout();
        InvalidateRect(hwnd_, nullptr, TRUE);
    }

    void refresh_command_combo() {
        command_entries_.clear();
        SendMessageW(command_combo_, CB_RESETCONTENT, 0, 0);
        if (page_index_ > 0 && page_index_ < static_cast<int>(kPages.size()) - 1) {
            const std::wstring page = kPages[static_cast<std::size_t>(page_index_)];
            for (int i = 0; i < kWorkflowCommandCount; ++i) {
                const auto& item = kWorkflowCommands[i];
                if (page == item.page) {
                    add_command_entry(item.group, item.command);
                }
            }
        } else if (page_index_ == static_cast<int>(kPages.size()) - 1) {
            for (int i = 0; i < kWorkflowCommandCount; ++i) {
                const auto& item = kWorkflowCommands[i];
                const std::wstring group = std::wstring(item.page) + L" - " + item.group;
                add_command_entry(group.c_str(), item.command);
            }
        }
        for (std::size_t i = 0; i < command_entries_.size(); ++i) {
            LRESULT item = SendMessageW(command_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(command_entries_[i].display.c_str()));
            SendMessageW(command_combo_, CB_SETITEMDATA, static_cast<WPARAM>(item), static_cast<LPARAM>(i));
        }
        if (!command_entries_.empty()) {
            SendMessageW(command_combo_, CB_SETCURSEL, 0, 0);
        }
    }

    void add_command_entry(const wchar_t* group, const wchar_t* name) {
        int contract_index = command_index(name);
        if (contract_index < 0) {
            return;
        }
        CommandEntry entry{};
        entry.display = std::wstring(group) + L" / " + name;
        entry.command = name;
        entry.contract_index = contract_index;
        command_entries_.push_back(entry);
    }

    int command_index(const std::wstring& name) const {
        for (int i = 0; i < kCommandCount; ++i) {
            if (name == kCommands[i].name) {
                return i;
            }
        }
        return -1;
    }

    void refresh_quick_actions() {
        quick_actions_.clear();
        if (page_index_ == 0) {
            quick_actions_ = {
                {L"System Check", {L"compute", L"api-budget --compact", L"doctor"}},
                {L"Paper Trial", {L"live --paper --steps 1"}},
                {L"Research Run", {L"model-lab --objective conservative --max-symbols 3 --max-scan 20 --limit 500"}},
                {L"Backtest Graph", {L"backtest-chart"}},
            };
        } else if (page_index_ == 1) {
            quick_actions_ = {
                {L"Paper Step", {L"live --paper --steps 1"}},
                {L"Guarded Start", {L"autonomous start --paper --iterations 1"}},
                {L"Run Status", {L"autonomous status"}},
                {L"Connect", {L"connect"}},
            };
        } else if (page_index_ == 2) {
            quick_actions_ = {
                {L"Conservative Lab", {L"model-lab --objective conservative --max-symbols 3 --max-scan 20 --limit 500"}},
                {L"Regular Futures Lab", {L"model-lab --objective regular --max-symbols 3 --max-scan 20 --limit 500 --market futures"}},
                {L"Aggressive Futures", {L"model-lab --objective aggressive --max-symbols 3 --max-scan 20 --limit 500 --market futures"}},
                {L"AI Review", {L"ai-review --report data/model_lab/model_lab_report.json"}},
            };
        } else if (page_index_ == 3) {
            quick_actions_ = {
                {L"Universe Gate", {L"universe"}},
                {L"Audit Trail", {L"audit"}},
                {L"Signal Health", {L"signals"}},
                {L"Source Grades", {L"source-grades"}},
            };
        } else if (page_index_ == 4) {
            quick_actions_ = {
                {L"Data Health", {L"data-health --interval 1s --market spot --json"}},
                {L"Rate Limit Detail", {L"api-budget --compact"}},
                {L"L2 Feed Probe", {L"impact-capture --mode probe --duration-seconds 30"}},
                {L"L2 Evidence Audit", {L"impact-audit"}},
            };
        } else if (page_index_ == 5) {
            quick_actions_ = {
                {L"Compute Backend", {L"compute"}},
                {L"API Budget", {L"api-budget --compact"}},
                {L"System Doctor", {L"doctor"}},
                {L"Runtime Status", {L"status"}},
            };
        } else {
            quick_actions_ = {
                {L"Configure", {L"configure"}},
                {L"Strategy", {L"strategy --help"}},
                {L"AI Settings", {L"ai"}},
                {L"CLI Shell", {L"shell --help"}},
            };
        }
        for (int i = 0; i < static_cast<int>(quick_buttons_.size()); ++i) {
            HWND button = quick_buttons_[static_cast<std::size_t>(i)];
            if (i < static_cast<int>(quick_actions_.size())) {
                SetWindowTextW(button, quick_actions_[static_cast<std::size_t>(i)].label.c_str());
                ShowWindow(button, SW_SHOW);
                EnableWindow(button, TRUE);
            } else {
                SetWindowTextW(button, L"");
                ShowWindow(button, SW_HIDE);
            }
        }
    }

    void update_selected_help() {
        CommandEntry* entry = selected_entry();
        if (!entry) {
            SetWindowTextW(help_label_, L"No command selected.");
            return;
        }
        const CommandSpec& spec = kCommands[entry->contract_index];
        std::wstring help = spec.help;
        help += L"\r\n";
        help += option_preview(spec);
        SetWindowTextW(help_label_, help.c_str());
    }

    CommandEntry* selected_entry() {
        int sel = static_cast<int>(SendMessageW(command_combo_, CB_GETCURSEL, 0, 0));
        if (sel < 0) {
            return nullptr;
        }
        LRESULT data = SendMessageW(command_combo_, CB_GETITEMDATA, static_cast<WPARAM>(sel), 0);
        if (data == CB_ERR || data < 0 || data >= static_cast<LRESULT>(command_entries_.size())) {
            return nullptr;
        }
        return &command_entries_[static_cast<std::size_t>(data)];
    }

    static std::wstring option_preview(const CommandSpec& command) {
        if (command.option_count <= 0 || command.options == nullptr) {
            return L"No CLI options.";
        }
        std::wstring preview = L"Options: ";
        const int shown = std::min(command.option_count, 8);
        for (int i = 0; i < shown; ++i) {
            if (i > 0) {
                preview += L", ";
            }
            preview += command.options[i].flags;
            if (command.options[i].repeatable) {
                preview += L" (repeatable)";
            }
        }
        if (command.option_count > shown) {
            preview += L", ... +";
            preview += std::to_wstring(command.option_count - shown);
        }
        return preview;
    }

    static std::wstring combo_text(HWND combo) {
        const int selection = static_cast<int>(SendMessageW(combo, CB_GETCURSEL, 0, 0));
        if (selection < 0) {
            return L"";
        }
        const int length = static_cast<int>(SendMessageW(combo, CB_GETLBTEXTLEN, selection, 0));
        if (length < 0) {
            return L"";
        }
        std::wstring value(static_cast<std::size_t>(length) + 1, L'\0');
        SendMessageW(combo, CB_GETLBTEXT, selection, reinterpret_cast<LPARAM>(value.data()));
        value.resize(static_cast<std::size_t>(length));
        return value;
    }

    void run_overview_start() {
        if (binance_control_running_.load()) {
            append_output(L"\r\nBinance Stop is in progress; Start was not sent.\r\n");
            return;
        }
        control_revision_.fetch_add(1);
        std::wstring profile = combo_text(profile_combo_);
        std::transform(profile.begin(), profile.end(), profile.begin(), [](wchar_t value) {
            return static_cast<wchar_t>(towlower(value));
        });
        if (profile.empty()) {
            profile = L"conservative";
        }
        std::wstring leverage = combo_text(leverage_combo_);
        if (!leverage.empty() && leverage.back() == L'x') {
            leverage.pop_back();
        }
        if (leverage.empty()) {
            leverage = L"5";
        }
        const bool testnet_live = combo_text(mode_combo_) == L"Testnet live";
        if (testnet_live && !dry_run_enabled()) {
            const int answer = MessageBoxW(
                hwnd_,
                L"Testnet live mode submits real orders to the configured Binance testnet account. Continue?",
                L"Start testnet trading",
                MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2);
            if (answer != IDYES) {
                return;
            }
        }
        const bool ai_enabled = ai_enabled_;
        const bool reinvest = reinvest_enabled_;
        std::wstring strategy_command = L"strategy --profile " + profile + L" --leverage " + leverage;
        strategy_command += reinvest ? L" --reinvest-profits" : L" --no-reinvest-profits";
        {
            std::lock_guard lock(operator_status_mutex_);
            bot_state_ = L"Binance Start requested";
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
        run_sequence({
            strategy_command,
            ai_enabled ? L"ai --enable" : L"ai --disable",
            L"autonomous start --objective " + profile + (testnet_live ? L" --live" : L" --paper"),
        }, settings_edits_);
    }

    void run_polymarket_start() {
        if (polymarket_control_running_.load()) {
            append_output(L"\r\nPolymarket Stop is in progress; Start was not sent.\r\n");
            return;
        }
        control_revision_.fetch_add(1);
        if (!dry_run_enabled()) {
            const int answer = MessageBoxW(
                hwnd_,
                L"Polymarket autonomous mode can submit real orders from its dedicated wallet. "
                L"Start only with a current hash-verified activation bundle?",
                L"Start Polymarket trading",
                MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2);
            if (answer != IDYES) {
                return;
            }
        }
        {
            std::lock_guard lock(operator_status_mutex_);
            polymarket_state_ = L"Polymarket live Start requested";
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
        run_polymarket_start_sequence();
    }

    void run_selected() {
        CommandEntry* entry = selected_entry();
        if (!entry) {
            return;
        }
        std::wstring command = entry->command;
        std::wstring extra = edit_text(args_edit_);
        extra = trim(extra);
        if (!extra.empty()) {
            command += L" ";
            command += extra;
        }
        if (
            entry->command == L"polymarket-model" &&
            !has_command_switch(command, L"--enable-ai") &&
            !has_command_switch(command, L"--disable-ai")) {
            command += ai_enabled_ ? L" --enable-ai" : L" --disable-ai";
        }
        run_sequence({command});
    }

    void run_selected_help() {
        CommandEntry* entry = selected_entry();
        if (!entry) {
            return;
        }
        run_sequence({entry->command + L" --help"});
    }

    static std::wstring edit_text(HWND control) {
        int len = GetWindowTextLengthW(control);
        std::wstring value(static_cast<std::size_t>(len) + 1, L'\0');
        if (len > 0) {
            GetWindowTextW(control, value.data(), len + 1);
        }
        value.resize(static_cast<std::size_t>(len));
        return value;
    }

    static std::wstring trim(const std::wstring& value) {
        const auto first = value.find_first_not_of(L" \t\r\n");
        if (first == std::wstring::npos) {
            return L"";
        }
        const auto last = value.find_last_not_of(L" \t\r\n");
        return value.substr(first, last - first + 1);
    }

    static bool has_command_switch(
        const std::wstring& command,
        const std::wstring& switch_name) {
        std::size_t position = 0;
        while ((position = command.find(switch_name, position)) != std::wstring::npos) {
            const bool starts_token =
                position == 0 || std::iswspace(command[position - 1]);
            const std::size_t end = position + switch_name.size();
            const bool ends_token =
                end == command.size() || std::iswspace(command[end]) || command[end] == L'=';
            if (starts_token && ends_token) {
                return true;
            }
            position = end;
        }
        return false;
    }

    static bool mutates_operator_settings(const std::wstring& command) {
        const std::size_t token_end = command.find_first_of(L" \t\r\n");
        const std::wstring name = command.substr(0, token_end);
        if (name == L"configure" || name == L"connect") {
            return true;
        }
        if (name == L"compute") {
            return has_command_switch(command, L"--backend");
        }
        if (name == L"ai") {
            return has_command_switch(command, L"--enable") ||
                has_command_switch(command, L"--disable") ||
                has_command_switch(command, L"--provider") ||
                has_command_switch(command, L"--model") ||
                has_command_switch(command, L"--require-gpu") ||
                has_command_switch(command, L"--no-require-gpu") ||
                has_command_switch(command, L"--min-free-vram-gb") ||
                has_command_switch(command, L"--min-free-ram-gb") ||
                has_command_switch(command, L"--min-model-parameters-b") ||
                has_command_switch(command, L"--allow-paper-fallback") ||
                has_command_switch(command, L"--no-paper-fallback");
        }
        if (name == L"strategy") {
            return has_command_switch(command, L"--profile") ||
                has_command_switch(command, L"--leverage") ||
                has_command_switch(command, L"--reinvest-profits") ||
                has_command_switch(command, L"--no-reinvest-profits");
        }
        return false;
    }

    template <typename Work>
    bool launch_worker(
        std::atomic_bool& gate,
        UINT completion_message,
        Work work) {
        active_workers_.fetch_add(1);
        try {
            std::thread([this, &gate, completion_message, work = std::move(work)]() mutable {
                try {
                    work();
                } catch (const std::exception&) {
                    append_output(
                        L"\r\nBackground operation failed unexpectedly; the operation was stopped.\r\n");
                } catch (...) {
                    append_output(
                        L"\r\nBackground operation failed with an unknown error; the operation was stopped.\r\n");
                }
                gate = false;
                const HWND target = hwnd_;
                active_workers_.fetch_sub(1);
                PostMessageW(target, completion_message, 0, 0);
                PostMessageW(target, WM_APP + 4, 0, 0);
            }).detach();
        } catch (const std::exception&) {
            active_workers_.fetch_sub(1);
            gate = false;
            append_output(L"\r\nUnable to start the background operation.\r\n");
            PostMessageW(hwnd_, completion_message, 0, 0);
            PostMessageW(hwnd_, WM_APP + 4, 0, 0);
            return false;
        }
        return true;
    }

    void request_close() {
        if (!close_requested_.exchange(true)) {
            KillTimer(hwnd_, kApiBudgetTimerId);
            workflow_generation_.fetch_add(1);
            if (active_workers_.load() > 0) {
                append_output(
                    L"\r\nExit pending: active work is finishing. Use the venue-specific Stop for "
                    L"an autonomous run; the app will not abandon an in-flight worker.\r\n");
            }
        }
        try_complete_close();
    }

    void try_complete_close() {
        if (!close_requested_.load()) {
            return;
        }
        if (
            active_workers_.load() != 0 || running_.load() ||
            polymarket_start_running_.load() ||
            binance_control_running_.load() ||
            polymarket_control_running_.load() ||
            binance_pause_control_running_.load() ||
            polymarket_pause_control_running_.load() ||
            api_budget_running_.load() ||
            operator_status_running_.load()) {
            return;
        }
        if (IsWindow(hwnd_)) {
            DestroyWindow(hwnd_);
        }
    }

    void run_sequence(
        std::vector<std::wstring> commands,
        std::optional<presentation::SettingsEdits> submitted_edits = std::nullopt) {
        if (commands.empty()) {
            run_selected_help();
            return;
        }
        if (close_requested_.load()) {
            append_output(L"\r\nThe app is closing; no new workflow was started.\r\n");
            return;
        }
        if (!smoke_ && !command_contract_synced_.load()) {
            {
                std::lock_guard lock(operator_status_mutex_);
                bot_state_ = L"Workflow blocked - command contract differs";
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            append_output(
                L"\r\nWorkflow blocked: the native app and Python backend command contracts "
                L"are not verified as identical. Pause and Stop remain available.\r\n");
            return;
        }
        if (running_.exchange(true)) {
            append_output(L"\r\nA command is already running.\r\n");
            return;
        }
        const std::uint64_t generation = workflow_generation_.fetch_add(1) + 1;
        EnableWindow(run_selected_, FALSE);
        SetWindowTextW(output_label_, L"Output - running");
        launch_worker(running_, WM_APP + 1, [this, commands = std::move(commands), generation, submitted_edits] {
            bool workflow_failed = false;
            for (const std::wstring& command : commands) {
                if (workflow_generation_.load() != generation) {
                    append_output(
                        L"\r\nWorkflow cancelled by a safety control. No later command was started.\r\n");
                    break;
                }
                append_output(L"\r\n> simple-ai-trading " + command + L"\r\n");
                const bool mutates_settings = mutates_operator_settings(command) ||
                    (submitted_edits && command.starts_with(L"autonomous start "));
                CommandResult result = execute_cli(command);
                if (mutates_settings) {
                    std::lock_guard lock(operator_status_mutex_);
                    if (submitted_edits && result.exit_code == 0) {
                        presentation::accept_overview_settings(
                            accepted_settings_edits_, *submitted_edits, command);
                    }
                    settings_revision_.fetch_add(1);
                }
                append_output(result.output);
                if (result.exit_code != 0) {
                    {
                        std::lock_guard lock(operator_status_mutex_);
                        if (command.starts_with(L"polymarket-live")) {
                            polymarket_state_ =
                                L"Polymarket live blocked - open Trading for details";
                        } else {
                            bot_state_ = L"Workflow failed - open its page for details";
                        }
                    }
                    InvalidateRect(hwnd_, nullptr, FALSE);
                    workflow_failed = true;
                    append_output(
                        L"\r\nWorkflow stopped after failed command (exit " +
                        std::to_wstring(result.exit_code) + L"). No later command was started.\r\n");
                    break;
                }
            }
            refresh_api_budget_async(true);
            if (!workflow_failed) {
                refresh_operator_status_async();
            }
            if (smoke_) {
                write_smoke_log();
            }
            PostMessageW(hwnd_, WM_APP + 1, 0, 0);
            if (smoke_) {
                PostMessageW(hwnd_, WM_CLOSE, 0, 0);
            }
        });
    }

    void run_polymarket_start_sequence() {
        const std::wstring command =
            L"polymarket-live --action autonomous --activation "
            L"data/polymarket/live-activation.json";
        if (close_requested_.load()) {
            append_output(L"\r\nThe app is closing; Polymarket was not started.\r\n");
            return;
        }
        if (!smoke_ && !command_contract_synced_.load()) {
            {
                std::lock_guard lock(operator_status_mutex_);
                polymarket_state_ = L"Polymarket live blocked - command contract differs";
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
            append_output(
                L"\r\nPolymarket Start blocked: the native app and Python backend command "
                L"contracts are not verified as identical. Pause and Stop remain available.\r\n");
            return;
        }
        if (polymarket_start_running_.exchange(true)) {
            append_output(L"\r\nPolymarket autonomous start is already running.\r\n");
            return;
        }
        EnableWindow(start_polymarket_, FALSE);
        launch_worker(polymarket_start_running_, WM_APP + 1, [this, command] {
            append_output(L"\r\n> simple-ai-trading " + command + L"\r\n");
            CommandResult result = execute_cli(command);
            append_output(result.output);
            if (result.exit_code != 0) {
                {
                    std::lock_guard lock(operator_status_mutex_);
                    polymarket_state_ =
                        L"Polymarket live blocked - open Trading for details";
                }
                InvalidateRect(hwnd_, nullptr, FALSE);
                append_output(
                    L"\r\nPolymarket Start failed (exit " +
                    std::to_wstring(result.exit_code) + L").\r\n");
            } else {
                refresh_operator_status_async();
            }
            refresh_api_budget_async(true);
            if (smoke_) {
                write_smoke_log();
            }
        });
    }

    void run_control_sequence(
        std::atomic_bool& control_gate,
        const std::wstring& venue,
        bool cancel_regular_workflow,
        std::vector<std::wstring> commands) {
        if (cancel_regular_workflow) {
            workflow_generation_.fetch_add(1);
        }
        if (commands.empty()) {
            return;
        }
        if (control_gate.exchange(true)) {
            append_output(
                L"\r\nA " + venue +
                L" safety control is already being processed.\r\n");
            return;
        }
        launch_worker(control_gate, WM_APP + 1, [this, commands = std::move(commands), venue] {
            for (const std::wstring& command : commands) {
                append_output(L"\r\n> simple-ai-trading " + command + L"\r\n");
                CommandResult result = execute_cli(command);
                append_output(result.output);
                if (result.exit_code != 0) {
                    append_output(
                        L"\r\n" + venue + L" safety control failed (exit " +
                        std::to_wstring(result.exit_code) +
                        L").\r\n");
                }
            }
            refresh_api_budget_async(true);
            refresh_operator_status_async();
        });
    }

    void append_output(const std::wstring& text) {
        {
            std::lock_guard lock(output_mutex_);
            output_ += text;
            constexpr std::size_t kMaxOutput = 120000;
            if (output_.size() > kMaxOutput) {
                output_ = L"...\r\n" + output_.substr(output_.size() - kMaxOutput);
            }
        }
        PostMessageW(hwnd_, WM_APP + 1, 0, 0);
    }

    void sync_output() {
        std::wstring snapshot;
        {
            std::lock_guard lock(output_mutex_);
            snapshot = output_;
        }
        SetWindowTextW(output_edit_, snapshot.c_str());
        SendMessageW(output_edit_, EM_SETSEL, static_cast<WPARAM>(-1), static_cast<LPARAM>(-1));
        SendMessageW(output_edit_, EM_SCROLLCARET, 0, 0);
        EnableWindow(run_selected_, !running_);
        EnableWindow(start_polymarket_, !polymarket_start_running_);
        SetWindowTextW(output_label_, running_ ? L"Activity Log - running" : L"Activity Log");
    }

    void refresh_api_budget_async(bool cached_only) {
        if (close_requested_.load()) {
            return;
        }
        if (api_budget_running_.exchange(true)) {
            return;
        }
        launch_worker(api_budget_running_, WM_APP + 2, [this, cached_only] {
            std::wstring command = cached_only ? L"api-budget --compact --cached-only" : L"api-budget --compact";
            std::wstring text = execute_cli_first_line(command);
            if (text.empty()) {
                text = L"API budget: unavailable";
            }
            const auto reserve = dry_run_enabled()
                ? presentation::Status{L"Dry-run", presentation::Tone::simulation}
                : presentation::api_budget(text);
            {
                std::lock_guard lock(api_budget_mutex_);
                api_budget_ = text;
            }
            {
                std::lock_guard lock(operator_status_mutex_);
                api_reserve_state_ = reserve.label;
                api_reserve_tone_ = reserve.tone;
                // The compact budget can be cached; it does not verify connectivity.
                network_state_ = L"Not checked";
            }
        });
    }

    void sync_api_budget() {
        std::wstring snapshot;
        {
            std::lock_guard lock(api_budget_mutex_);
            snapshot = api_budget_;
        }
        if (page_index_ == 0) {
            std::lock_guard lock(operator_status_mutex_);
            snapshot = api_reserve_state_;
        }
        SetWindowTextW(status_bar_, snapshot.c_str());
        InvalidateRect(hwnd_, nullptr, FALSE);
    }

    static std::wstring display_token(std::wstring value) {
        if (!value.empty()) {
            value.front() = static_cast<wchar_t>(towupper(value.front()));
        }
        return value;
    }

    void refresh_operator_status_async() {
        if (close_requested_.load()) {
            return;
        }
        if (operator_status_running_.exchange(true)) {
            return;
        }
        const std::uint64_t settings_revision = settings_revision_.load();
        const std::uint64_t control_revision = control_revision_.load();
        launch_worker(operator_status_running_, WM_APP + 3, [this, settings_revision, control_revision] {
            const std::wstring line = execute_cli_first_line(L"status --compact");
            const std::wstring polymarket_line =
                execute_cli_first_line(L"polymarket-live --action status");
            const std::wstring environment = compact_status_value(line, L"environment");
            const std::wstring state = compact_status_value(line, L"bot_state");
            const std::wstring polymarket_runtime =
                compact_status_value(polymarket_line, L"runtime_state");
            const std::wstring profile = compact_status_value(line, L"risk");
            const std::wstring leverage = compact_status_value(line, L"leverage");
            const std::wstring ai = compact_status_value(line, L"ai");
            const std::wstring ai_model = compact_status_value(line, L"ai_model");
            const std::wstring ai_runtime = compact_status_value(line, L"ai_runtime");
            const std::wstring ai_assist = compact_status_value(line, L"ai_assist");
            const std::wstring reinvest = compact_status_value(line, L"reinvest");
            const std::wstring execution = compact_status_value(line, L"execution");
            const std::wstring positions = compact_status_value(line, L"positions");
            const std::wstring ledger = compact_status_value(line, L"ledger");
            const std::wstring obligations = compact_status_value(line, L"obligations");
            const std::wstring ui_contract = compact_status_value(line, L"ui_contract");
            const std::wstring compute = compact_status_value(line, L"compute");
            const bool command_contract_synced = ui_contract == kCommandContractSha256;
            {
                std::lock_guard lock(operator_status_mutex_);
                environment_state_ = environment.empty() ? L"Environment unavailable" : display_token(environment);
                const bool current_control_sample = control_revision == control_revision_.load();
                if (current_control_sample && !binance_control_running_.load() && !binance_pause_control_running_.load()) {
                    const auto observed = presentation::runtime(state);
                    bot_state_ = L"Binance " + observed.label;
                    bot_state_tone_ = observed.tone;
                }
                if (current_control_sample && !polymarket_control_running_.load() && !polymarket_pause_control_running_.load()) {
                    const bool preserve_blocked =
                        polymarket_runtime == L"unconfigured" &&
                        polymarket_state_.starts_with(L"Polymarket live blocked");
                    const bool preserve_starting =
                        polymarket_runtime == L"unconfigured" &&
                        polymarket_start_running_.load();
                    if (!preserve_blocked && !preserve_starting) {
                        const auto observed = presentation::runtime(polymarket_runtime);
                        polymarket_state_ = L"Polymarket " + observed.label;
                        polymarket_state_tone_ = observed.tone;
                    }
                }
                if (!profile.empty()) persisted_profile_ = display_token(profile);
                if (!leverage.empty()) persisted_leverage_ = leverage + L"x";
                if (!ai.empty()) persisted_ai_enabled_ = ai == L"enabled";
                persisted_ai_model_ = ai_model.empty() ? L"unselected" : ai_model;
                ai_runtime_state_ = ai_runtime.empty() ? L"unavailable" : ai_runtime;
                ai_assist_state_ = ai_assist.empty() ? L"gated" : ai_assist;
                if (!reinvest.empty()) persisted_reinvest_ = reinvest == L"on";
                if (!execution.empty()) persisted_execution_ = execution == L"live" ? L"Testnet live" : L"Paper";
                operator_settings_observed_ =
                    !profile.empty() && !leverage.empty() && !execution.empty() &&
                    !ai.empty() && !reinvest.empty();
                const auto ledger_view = dry_run_enabled()
                    ? presentation::Status{L"Simulated ledger", presentation::Tone::simulation}
                    : presentation::ledger(ledger, positions);
                ledger_state_ = ledger_view.label;
                ledger_tone_ = ledger_view.tone;
                reconciliation_status_ = dry_run_enabled()
                    ? presentation::Status{L"Simulated", presentation::Tone::simulation}
                    : presentation::reconciliation(obligations);
                const auto compute_view = dry_run_enabled()
                    ? presentation::Status{L"Simulated", presentation::Tone::simulation}
                    : presentation::compute(compute);
                compute_state_ = compute_view.label;
                compute_tone_ = compute_view.tone;
                if (ui_contract.empty()) {
                    command_contract_state_ = L"Contract unavailable";
                } else if (command_contract_synced) {
                    command_contract_state_ = L"Contract synced";
                } else {
                    command_contract_state_ = L"Contract mismatch";
                }
                operator_status_revision_ = settings_revision;
            }
            command_contract_synced_.store(command_contract_synced);
        });
    }

    void sync_operator_status() {
        std::wstring profile;
        std::wstring leverage;
        std::wstring execution;
        bool ai = true;
        bool reinvest = false;
        bool settings_observed = false;
        presentation::SettingsEdits accepted;
        std::uint64_t status_revision = 0;
        {
            std::lock_guard lock(operator_status_mutex_);
            profile = persisted_profile_;
            leverage = persisted_leverage_;
            execution = persisted_execution_;
            ai = persisted_ai_enabled_;
            reinvest = persisted_reinvest_;
            settings_observed = operator_settings_observed_;
            accepted = accepted_settings_edits_;
            status_revision = operator_status_revision_;
        }
        // During a workflow, a matching value alone may predate the write.
        const bool compare_to_observed = !running_.load();
        const auto action = presentation::settings_sample_action(
            status_revision, settings_revision_.load(), controls_reconciled_revision_,
            operator_status_initialized_);
        if (action == presentation::SettingsSampleAction::refresh) {
            refresh_operator_status_async();
            return;
        }
        if (settings_observed) {
            settings_edits_.profile = presentation::pending_settings_edit(
                settings_edits_.profile, accepted.profile,
                compare_to_observed && settings_edits_.profile && combo_text(profile_combo_) == profile);
            settings_edits_.leverage = presentation::pending_settings_edit(
                settings_edits_.leverage, accepted.leverage,
                compare_to_observed && settings_edits_.leverage && combo_text(leverage_combo_) == leverage);
            settings_edits_.execution = presentation::pending_settings_edit(
                settings_edits_.execution, accepted.execution,
                compare_to_observed && settings_edits_.execution && combo_text(mode_combo_) == execution);
            settings_edits_.ai = presentation::pending_settings_edit(
                settings_edits_.ai, accepted.ai, compare_to_observed && ai_enabled_ == ai);
            settings_edits_.reinvest = presentation::pending_settings_edit(
                settings_edits_.reinvest, accepted.reinvest,
                compare_to_observed && reinvest_enabled_ == reinvest);
        }
        if (!settings_edits_.profile) {
            const int profile_index = static_cast<int>(SendMessageW(
                profile_combo_, CB_FINDSTRINGEXACT, static_cast<WPARAM>(-1), reinterpret_cast<LPARAM>(profile.c_str())));
            if (profile_index >= 0) SendMessageW(profile_combo_, CB_SETCURSEL, profile_index, 0);
        }
        if (!settings_edits_.leverage) {
            const int leverage_index = static_cast<int>(SendMessageW(
                leverage_combo_, CB_FINDSTRINGEXACT, static_cast<WPARAM>(-1), reinterpret_cast<LPARAM>(leverage.c_str())));
            if (leverage_index >= 0) SendMessageW(leverage_combo_, CB_SETCURSEL, leverage_index, 0);
        }
        if (!settings_edits_.execution) {
            const int execution_index = static_cast<int>(SendMessageW(
                mode_combo_, CB_FINDSTRINGEXACT, static_cast<WPARAM>(-1), reinterpret_cast<LPARAM>(execution.c_str())));
            if (execution_index >= 0) SendMessageW(mode_combo_, CB_SETCURSEL, execution_index, 0);
        }
        if (!settings_edits_.ai) {
            ai_enabled_ = ai;
            SendMessageW(ai_toggle_, BM_SETCHECK, ai_enabled_ ? BST_CHECKED : BST_UNCHECKED, 0);
            SetWindowTextW(ai_toggle_, ai_enabled_ ? L"AI on (gated)" : L"AI off");
        }
        if (!settings_edits_.reinvest) {
            reinvest_enabled_ = reinvest;
            SendMessageW(reinvest_toggle_, BM_SETCHECK, reinvest_enabled_ ? BST_CHECKED : BST_UNCHECKED, 0);
            SetWindowTextW(reinvest_toggle_, reinvest_enabled_ ? L"Reinvest on" : L"Reinvest off");
        }
        if (action == presentation::SettingsSampleAction::reconcile) {
            controls_reconciled_revision_ = status_revision;
            operator_status_initialized_ = true;
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
        InvalidateRect(ai_toggle_, nullptr, TRUE);
        InvalidateRect(reinvest_toggle_, nullptr, TRUE);
    }

    CommandResult execute_cli(const std::wstring& args) {
        if (dry_run_enabled()) {
            const std::wstring delay_command =
                env_string(L"SIMPLE_AI_TRADING_GUI_DRY_RUN_DELAY_COMMAND");
            if (
                (!delay_command.empty() && args == delay_command) ||
                (delay_command.empty() && args.rfind(L"autonomous start", 0) == 0)) {
                const std::wstring delay_text = env_string(L"SIMPLE_AI_TRADING_GUI_DRY_RUN_DELAY_MS");
                if (!delay_text.empty()) {
                    try {
                        const int delay_ms = std::clamp(std::stoi(delay_text), 0, 10000);
                        Sleep(static_cast<DWORD>(delay_ms));
                    } catch (const std::exception&) {
                        // Invalid test-hook values intentionally behave like zero delay.
                    }
                }
            }
            const std::wstring failed_command =
                env_string(L"SIMPLE_AI_TRADING_GUI_DRY_RUN_FAIL_COMMAND");
            const int exit_code = !failed_command.empty() && args == failed_command ? 2 : 0;
            return {
                L"dry-run: simple-ai-trading " + args + L"\r\n\r\n(exit " +
                    std::to_wstring(exit_code) + L")\r\n",
                exit_code,
            };
        }
        HiddenCommandResult result = run_hidden_cli(args);
        if (!result.launched) {
            return {L"Failed to launch command.\r\n\r\n(exit 2)\r\n", 2};
        }
        result.output +=
            L"\r\n(exit " + std::to_wstring(result.exit_code) + L")\r\n";
        return {std::move(result.output), result.exit_code};
    }

    std::wstring execute_cli_first_line(const std::wstring& args) {
        if (dry_run_enabled()) {
            if (args == L"status --compact") {
                std::wstring status =
                    L"environment=testnet bot_state=stopped risk=conservative leverage=5 ai=enabled ai_model=qwen3:8b ai_runtime=gpu compute=directml reinvest=off "
                    L"symbol=BTCUSDT market=futures execution=paper positions=0 ledger=clear ui_contract=";
                const std::wstring contract_override =
                    env_string(L"SIMPLE_AI_TRADING_GUI_DRY_RUN_CONTRACT_SHA256");
                status += contract_override.empty() ? kCommandContractSha256 : contract_override;
                return status;
            }
            return L"API budget: dry-run";
        }
        HiddenCommandResult result = run_hidden_cli(args, &close_requested_);
        if (!result.launched || result.exit_code != 0) {
            return L"";
        }
        const std::size_t newline = result.output.find_first_of(L"\r\n");
        return trim(result.output.substr(0, newline));
    }

    static std::wstring decode_command_output(const std::string& bytes) {
        if (bytes.empty()) {
            return L"";
        }
        int length = MultiByteToWideChar(
            CP_UTF8,
            0,
            bytes.data(),
            static_cast<int>(bytes.size()),
            nullptr,
            0);
        UINT code_page = CP_UTF8;
        if (length <= 0) {
            code_page = CP_ACP;
            length = MultiByteToWideChar(
                code_page,
                0,
                bytes.data(),
                static_cast<int>(bytes.size()),
                nullptr,
                0);
        }
        if (length <= 0) {
            return L"Command output could not be decoded.\r\n";
        }
        std::wstring decoded(static_cast<std::size_t>(length), L'\0');
        MultiByteToWideChar(
            code_page,
            0,
            bytes.data(),
            static_cast<int>(bytes.size()),
            decoded.data(),
            length);
        return decoded;
    }

    HiddenCommandResult run_hidden_cli(
        const std::wstring& args, const std::atomic_bool* status_cancel = nullptr) {
        const ULONGLONG started_at = GetTickCount64();
        const auto status_stopped = [&] {
            return status_cancel &&
                (status_cancel->load() || GetTickCount64() - started_at >= kStatusBackendTimeoutMs);
        };
        if (status_stopped()) {
            return {};
        }
        const auto root = repo_root();
        const std::wstring command =
            python_invocation(root) + L" -m simple_ai_trading.entrypoint " + args;
        auto environment = cli_environment(root);
        if ((!root.empty() || !profile_directory_.empty()) && environment.empty()) {
            return {};
        }
        SECURITY_ATTRIBUTES security{};
        security.nLength = sizeof(security);
        security.bInheritHandle = TRUE;

        HANDLE raw_read = nullptr;
        HANDLE raw_write = nullptr;
        if (!CreatePipe(&raw_read, &raw_write, &security, 0)) {
            return {};
        }
        OwnedHandle read_pipe(raw_read);
        OwnedHandle write_pipe(raw_write);
        if (!SetHandleInformation(read_pipe.get(), HANDLE_FLAG_INHERIT, 0)) {
            return {};
        }

        OwnedHandle null_input(CreateFileW(
            L"NUL",
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            &security,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr));
        if (!null_input.valid()) {
            return {};
        }

        OwnedHandle status_job;
        if (status_cancel) {
            status_job.reset(CreateJobObjectW(nullptr, nullptr));
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (!status_job.valid() || !SetInformationJobObject(
                    status_job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
                return {};
            }
        }

        const DWORD attribute_count = status_cancel ? 2 : 1;
        SIZE_T attribute_bytes = 0;
        InitializeProcThreadAttributeList(nullptr, attribute_count, 0, &attribute_bytes);
        if (attribute_bytes == 0) {
            return {};
        }
        std::vector<unsigned char> attribute_storage(attribute_bytes);
        auto* raw_attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(
            attribute_storage.data());
        if (!InitializeProcThreadAttributeList(raw_attributes, attribute_count, 0, &attribute_bytes)) {
            return {};
        }
        std::array<HANDLE, 2> child_handles{null_input.get(), write_pipe.get()};
        HANDLE child_job = status_job.get();
        using AttributeList = std::remove_pointer_t<LPPROC_THREAD_ATTRIBUTE_LIST>;
        std::unique_ptr<AttributeList, decltype(&DeleteProcThreadAttributeList)>
            attributes(raw_attributes, &DeleteProcThreadAttributeList);
        if (!UpdateProcThreadAttribute(
                attributes.get(), 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                child_handles.data(), sizeof(child_handles), nullptr, nullptr)) {
            return {};
        }
        if (status_cancel && (status_stopped() || !UpdateProcThreadAttribute(
                attributes.get(), 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                &child_job, sizeof(child_job), nullptr, nullptr))) {
            return {};
        }

        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        startup.StartupInfo.wShowWindow = SW_HIDE;
        startup.StartupInfo.hStdInput = null_input.get();
        startup.StartupInfo.hStdOutput = write_pipe.get();
        startup.StartupInfo.hStdError = write_pipe.get();
        startup.lpAttributeList = attributes.get();

        PROCESS_INFORMATION process_info{};
        std::vector<wchar_t> mutable_command(command.begin(), command.end());
        mutable_command.push_back(L'\0');
        const BOOL launched = CreateProcessW(
                nullptr,
                mutable_command.data(),
                nullptr,
                nullptr,
                TRUE,
                CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
                environment.empty() ? nullptr : environment.data(),
                root.empty() ? nullptr : root.c_str(),
                &startup.StartupInfo,
                &process_info);
        attributes.reset();
        if (!launched) {
            return {};
        }
        OwnedHandle process(process_info.hProcess);
        OwnedHandle thread(process_info.hThread);
        write_pipe.reset();
        null_input.reset();

        constexpr std::size_t kMaximumCommandOutputBytes = 1U << 20;
        std::string bytes;
        bytes.reserve(8192);
        bool truncated = false;
        DWORD read_error = ERROR_SUCCESS;
        std::array<char, 4096> buffer{};
        while (true) {
            DWORD limit = static_cast<DWORD>(buffer.size());
            if (status_cancel) {
                if (status_stopped()) {
                    break;
                }
                // Check process exit before peeking so the child's final output is visible.
                const DWORD state = WaitForSingleObject(process.get(), 0);
                if (state == WAIT_FAILED) {
                    read_error = GetLastError();
                    break;
                }
                DWORD available = 0;
                if (!PeekNamedPipe(read_pipe.get(), nullptr, 0, nullptr, &available, nullptr)) {
                    read_error = GetLastError();
                    break;
                }
                if (available == 0) {
                    if (state == WAIT_OBJECT_0) {
                        break;
                    }
                    Sleep(kStatusBackendPollMs);
                    continue;
                }
                limit = std::min(limit, available);
            }
            DWORD read = 0;
            if (!ReadFile(
                    read_pipe.get(),
                    buffer.data(),
                    limit,
                    &read,
                    nullptr)) {
                read_error = GetLastError();
                break;
            }
            if (read == 0) {
                break;
            }
            const std::size_t count = static_cast<std::size_t>(read);
            if (bytes.size() + count > kMaximumCommandOutputBytes) {
                bytes.erase(
                    0,
                    bytes.size() + count - kMaximumCommandOutputBytes);
                truncated = true;
            }
            bytes.append(buffer.data(), count);
        }
        DWORD wait_result = WAIT_TIMEOUT;
        if (status_cancel) {
            while (!status_stopped() && wait_result == WAIT_TIMEOUT) {
                wait_result = WaitForSingleObject(process.get(), kStatusBackendPollMs);
            }
            status_job.reset();
            if (wait_result != WAIT_OBJECT_0 || status_stopped()) {
                WaitForSingleObject(process.get(), 2000);
                return {};
            }
        } else {
            wait_result = WaitForSingleObject(process.get(), INFINITE);
        }
        DWORD raw_exit_code = 2;
        if (
            wait_result != WAIT_OBJECT_0 ||
            !GetExitCodeProcess(process.get(), &raw_exit_code) ||
            raw_exit_code == STILL_ACTIVE) {
            raw_exit_code = 2;
        }

        std::wstring output = decode_command_output(bytes);
        if (read_error != ERROR_SUCCESS && read_error != ERROR_BROKEN_PIPE) {
            output +=
                L"\r\nBackend output capture failed (Win32 error " +
                std::to_wstring(read_error) + L").\r\n";
            raw_exit_code = 2;
        }
        if (truncated) {
            output =
                L"... command output truncated to the most recent 1 MiB ...\r\n" +
                output;
        }
        return {
            std::move(output),
            static_cast<int>(raw_exit_code),
            true,
        };
    }

    static bool env_present(const wchar_t* name) {
        std::array<wchar_t, 8> value{};
        DWORD size = GetEnvironmentVariableW(name, value.data(), static_cast<DWORD>(value.size()));
        return size > 0;
    }

    bool dry_run_enabled() const {
        return dry_run_ || env_present(L"SIMPLE_AI_TRADING_GUI_DRY_RUN");
    }

    static std::wstring env_string(const wchar_t* name) {
        DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
        if (size == 0) {
            return L"";
        }
        std::wstring value(size, L'\0');
        GetEnvironmentVariableW(name, value.data(), size);
        while (!value.empty() && value.back() == L'\0') {
            value.pop_back();
        }
        return value;
    }

    static std::filesystem::path module_dir() {
        std::array<wchar_t, MAX_PATH> path{};
        DWORD len = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (len == 0 || len >= path.size()) {
            return std::filesystem::current_path();
        }
        return std::filesystem::path(std::wstring(path.data(), len)).parent_path();
    }

    static bool has_source_checkout(const std::filesystem::path& candidate) {
        return std::filesystem::exists(candidate / L"src" / L"simple_ai_trading" / L"__init__.py");
    }

    static bool looks_like_application_root(const std::filesystem::path& candidate) {
        return has_source_checkout(candidate) || (
            std::filesystem::is_regular_file(candidate / L"pyproject.toml") &&
            std::filesystem::is_regular_file(candidate / L"bin" / L"SimpleAITrading.exe"));
    }

    static std::filesystem::path repo_root() {
        std::wstring env_root = env_string(L"SIMPLE_AI_TRADING_REPO_ROOT");
        if (!env_root.empty()) {
            std::filesystem::path candidate(env_root);
            if (looks_like_application_root(candidate)) {
                return std::filesystem::absolute(candidate);
            }
        }
        std::vector<std::filesystem::path> starts;
        starts.push_back(module_dir());
        starts.push_back(std::filesystem::current_path());
        for (std::filesystem::path start : starts) {
            for (int depth = 0; depth < 8 && !start.empty(); ++depth) {
                if (looks_like_application_root(start)) {
                    return start;
                }
                start = start.parent_path();
            }
        }
        return {};
    }

    static std::wstring quote_executable(const std::wstring& value) {
        std::wstring quoted = L"\"";
        for (wchar_t ch : value) {
            quoted += ch == L'"' ? L' ' : ch;
        }
        quoted += L"\"";
        return quoted;
    }

    static std::wstring python_invocation(const std::filesystem::path& root) {
        std::wstring env_python = env_string(L"SIMPLE_AI_TRADING_PYTHON");
        if (!env_python.empty()) {
            return quote_executable(env_python);
        }
        if (!root.empty()) {
            std::array<std::filesystem::path, 2> candidates{
                root / L".venv" / L"Scripts" / L"python.exe",
                root / L".venv311" / L"Scripts" / L"python.exe",
            };
            for (const auto& candidate : candidates) {
                if (std::filesystem::exists(candidate)) {
                    return quote_executable(candidate.wstring());
                }
            }
        }
        return L"py -3.11";
    }

    static std::wstring runtime_summary() {
        std::filesystem::path root = repo_root();
        std::wstring summary = L"Runtime: repo=";
        summary += root.empty() ? L"<not found>" : root.wstring();
        summary += L"; python=";
        summary += python_invocation(root);
        return summary;
    }

    struct EnvironmentNameLess {
        bool operator()(const std::wstring& left, const std::wstring& right) const {
            return CompareStringOrdinal(
                left.c_str(), -1, right.c_str(), -1, TRUE) == CSTR_LESS_THAN;
        }
    };

    std::vector<wchar_t> cli_environment(const std::filesystem::path& root) const {
        if (root.empty() && profile_directory_.empty()) {
            return {};
        }
        std::unique_ptr<wchar_t, decltype(&FreeEnvironmentStringsW)> inherited(
            GetEnvironmentStringsW(), &FreeEnvironmentStringsW);
        if (!inherited) {
            return {};
        }
        std::map<std::wstring, std::wstring, EnvironmentNameLess> variables;
        for (const wchar_t* item = inherited.get(); *item; item += std::wcslen(item) + 1) {
            const std::wstring entry(item);
            // Drive-current-directory entries have names such as "=C:".
            const auto separator = entry.find(L'=', 1);
            if (separator != std::wstring::npos) {
                variables.insert_or_assign(
                    entry.substr(0, separator), entry.substr(separator + 1));
            }
        }
        if (!root.empty()) {
            variables[L"SIMPLE_AI_TRADING_REPO_ROOT"] = root.wstring();
        }
        constexpr auto profile_name = L"SIMPLE_AI_TRADING_GUI_AUTONOMOUS_DATA_DIR";
        if (profile_directory_.empty()) {
            variables.erase(profile_name);
        } else {
            variables[profile_name] = profile_directory_.wstring();
        }
        variables[L"PYTHONUTF8"] = L"1";
        if (has_source_checkout(root)) {
            auto& python_path = variables[L"PYTHONPATH"];
            const std::wstring sources = (root / L"src").wstring();
            python_path = python_path.empty() ? sources : sources + L";" + python_path;
        }

        std::vector<wchar_t> block;
        for (const auto& [name, value] : variables) {
            block.insert(block.end(), name.begin(), name.end());
            block.push_back(L'=');
            block.insert(block.end(), value.begin(), value.end());
            block.push_back(L'\0');
        }
        block.push_back(L'\0');
        return block;
    }

    void write_smoke_log() {
        std::array<wchar_t, MAX_PATH> temp{};
        DWORD len = GetTempPathW(static_cast<DWORD>(temp.size()), temp.data());
        std::filesystem::path path =
            (len > 0 && len < temp.size())
                ? std::filesystem::path(std::wstring(temp.data(), len))
                : module_dir();
        path /= L"SimpleAITradingGuiSmoke.log";
        std::wstring snapshot;
        {
            std::lock_guard lock(output_mutex_);
            snapshot = output_;
        }
        std::wofstream log(path, std::ios::trunc);
        log << snapshot;
    }
};
} // namespace app

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    int count = 0;
    std::unique_ptr<wchar_t*, decltype(&LocalFree)> arguments(
        CommandLineToArgvW(GetCommandLineW(), &count), &LocalFree);
    if (!arguments) return 2;
    std::filesystem::path profile;
    if (count != 1) {
        if (count == 3 && std::wcscmp(arguments.get()[1], L"--data-dir") == 0) {
            profile = std::filesystem::path(arguments.get()[2]);
        }
        if (!profile.is_absolute()) {
            MessageBoxW(nullptr, L"Supply an absolute autonomous directory with --data-dir.",
                        L"Simple AI Trading", MB_OK | MB_ICONERROR);
            return 2;
        }
    }
    arguments.reset();
    app::MainWindow window(profile.lexically_normal());
    return window.run(instance, show);
}
