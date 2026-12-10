// SPDX-License-Identifier: GPL-2.0-or-later
#include "controls_ui.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ui/gow3_ui_theme.h"
#include "ui/imgui_core.h"
#include "ui/imgui_layer.h"
#include "ui/imgui_std.h"
#include "ui/settings.h"
#include "ui/translation.h"
#include "input/input_handler.h"
#include "main/host.h"
#include "patches/extras.h"
#include "present/fps_overlay.h"
#include "present/presenter.h"
#include "present/window.h"

namespace Gow3::ControlsUi {
namespace {
using Glyph = UI::PadGlyph;
using UI::Fade;
using UI::Tr;
namespace Theme = UI::Theme;
using namespace ImGui;

// The name of a resting row: under the focused card's white and the gold titles, over the muted reading text.
constexpr ImU32 RestText = IM_COL32(190, 181, 163, 255);

// What the game reads: each action is a PlayStation output of the input config. `fallback` is the controller input bound to
// it by default (empty for the analog directions, which the stick itself drives). The keyboard keys of an output are its
// lines of the config.
struct Action { const char* name; const char* output; const char* fallback; Glyph glyph; };
constexpr Action actions[]{
    {"Light Attack", "square", "square", Glyph::Square},
    {"Heavy Attack", "triangle", "triangle", Glyph::Triangle},
    {"Jump", "cross", "cross", Glyph::Cross},
    {"Grab", "circle", "circle", Glyph::Circle},
    {"Block", "l1", "l1", Glyph::L1},
    {"Interact", "r1", "r1", Glyph::R1},
    {"Prepare Item", "l2", "l2", Glyph::L2},
    {"Magic", "r2", "r2", Glyph::R2},
    {"Pause", "touchpad_right", "back", Glyph::Touchpad},
    {"Power Up Menu", "options", "options", Glyph::Options},
    {"L3", "l3", "l3", Glyph::L3},
    {"R3", "r3", "r3", Glyph::R3},
    {"Left Analog Up", "axis_left_y_minus", "", Glyph::StickUp},
    {"Left Analog Down", "axis_left_y_plus", "", Glyph::StickDown},
    {"Left Analog Left", "axis_left_x_minus", "", Glyph::StickLeft},
    {"Left Analog Right", "axis_left_x_plus", "", Glyph::StickRight},
    {"Right Analog Up", "axis_right_y_minus", "", Glyph::StickUp},
    {"Right Analog Down", "axis_right_y_plus", "", Glyph::StickDown},
    {"Right Analog Left", "axis_right_x_minus", "", Glyph::StickLeft},
    {"Right Analog Right", "axis_right_x_plus", "", Glyph::StickRight},
    // The port's own output: while held, the right stick follows the left one's direction (input_handler.cpp, ApplyDodge).
    {"Evade", "dodge", "", Glyph::R3},
    {"D-Pad Up", "pad_up", "pad_up", Glyph::DpadUp},
    {"D-Pad Down", "pad_down", "pad_down", Glyph::DpadDown},
    {"D-Pad Left", "pad_left", "pad_left", Glyph::DpadLeft},
    {"D-Pad Right", "pad_right", "pad_right", Glyph::DpadRight},
};
constexpr int action_count = int(std::size(actions));

// The controller inputs a binding can take, by their name in the input config, and the key ImGui reports them as. Xbox and
// PlayStation controllers both arrive as these PlayStation buttons.
struct PadInput { std::string_view token; Glyph glyph; ImGuiKey key; };
constexpr PadInput pad_inputs[]{
    {"cross", Glyph::Cross, ImGuiKey_GamepadFaceDown}, {"circle", Glyph::Circle, ImGuiKey_GamepadFaceRight},
    {"square", Glyph::Square, ImGuiKey_GamepadFaceLeft}, {"triangle", Glyph::Triangle, ImGuiKey_GamepadFaceUp},
    {"l1", Glyph::L1, ImGuiKey_GamepadL1}, {"r1", Glyph::R1, ImGuiKey_GamepadR1},
    {"l2", Glyph::L2, ImGuiKey_GamepadL2}, {"r2", Glyph::R2, ImGuiKey_GamepadR2},
    {"l3", Glyph::L3, ImGuiKey_GamepadL3}, {"r3", Glyph::R3, ImGuiKey_GamepadR3},
    {"options", Glyph::Options, ImGuiKey_GamepadStart}, {"back", Glyph::Touchpad, ImGuiKey_GamepadBack},
    {"pad_up", Glyph::DpadUp, ImGuiKey_GamepadDpadUp}, {"pad_down", Glyph::DpadDown, ImGuiKey_GamepadDpadDown},
    {"pad_left", Glyph::DpadLeft, ImGuiKey_GamepadDpadLeft}, {"pad_right", Glyph::DpadRight, ImGuiKey_GamepadDpadRight},
};

// The keyboard keys and mouse buttons a binding can take, by their name in the input config, the key (or mouse button, when
// there is no key) ImGui reports them as and the label of their cap.
struct KeyInput { std::string token; ImGuiKey key; std::string label; int mouse = -1; };
const std::vector<KeyInput>& KeyInputs() {
    static const std::vector<KeyInput> keys = [] {
        std::vector<KeyInput> list;
        list.reserve(106);
        for (int i = 0; i < 26; ++i) list.push_back({std::string(1, char('a' + i)), ImGuiKey(ImGuiKey_A + i), std::string(1, char('A' + i))});
        for (int i = 0; i < 10; ++i) {
            list.push_back({std::to_string(i), ImGuiKey(ImGuiKey_0 + i), std::to_string(i)});
            list.push_back({"kp" + std::to_string(i), ImGuiKey(ImGuiKey_Keypad0 + i), "NUM " + std::to_string(i)});
        }
        // F1 opens and closes this screen, so it is not bound.
        for (int i = 2; i <= 12; ++i) list.push_back({"f" + std::to_string(i), ImGuiKey(ImGuiKey_F1 + i - 1), "F" + std::to_string(i)});
        list.insert(list.end(), {
            {"space", ImGuiKey_Space, "SPACE"}, {"enter", ImGuiKey_Enter, "ENTER"}, {"tab", ImGuiKey_Tab, "TAB"},
            {"backspace", ImGuiKey_Backspace, "BACKSPACE"}, {"delete", ImGuiKey_Delete, "DELETE"}, {"insert", ImGuiKey_Insert, "INSERT"},
            {"home", ImGuiKey_Home, "HOME"}, {"end", ImGuiKey_End, "END"}, {"pgup", ImGuiKey_PageUp, "PAGE UP"}, {"pgdown", ImGuiKey_PageDown, "PAGE DOWN"},
            {"up", ImGuiKey_UpArrow, "UP"}, {"down", ImGuiKey_DownArrow, "DOWN"}, {"left", ImGuiKey_LeftArrow, "LEFT"}, {"right", ImGuiKey_RightArrow, "RIGHT"},
            {"lshift", ImGuiKey_LeftShift, "L SHIFT"}, {"rshift", ImGuiKey_RightShift, "R SHIFT"}, {"lctrl", ImGuiKey_LeftCtrl, "L CTRL"},
            {"rctrl", ImGuiKey_RightCtrl, "R CTRL"}, {"lalt", ImGuiKey_LeftAlt, "L ALT"}, {"ralt", ImGuiKey_RightAlt, "R ALT"},
            {"lwin", ImGuiKey_LeftSuper, "L WIN"}, {"rwin", ImGuiKey_RightSuper, "R WIN"}, {"capslock", ImGuiKey_CapsLock, "CAPS LOCK"},
            {"printscreen", ImGuiKey_PrintScreen, "PRINT SCR"}, {"scrolllock", ImGuiKey_ScrollLock, "SCROLL LOCK"}, {"pausebreak", ImGuiKey_Pause, "PAUSE"},
            {"grave", ImGuiKey_GraveAccent, "`"}, {"minus", ImGuiKey_Minus, "-"}, {"equals", ImGuiKey_Equal, "="}, {"lbracket", ImGuiKey_LeftBracket, "["},
            {"rbracket", ImGuiKey_RightBracket, "]"}, {"backslash", ImGuiKey_Backslash, "\\"}, {"semicolon", ImGuiKey_Semicolon, ";"},
            {"apostrophe", ImGuiKey_Apostrophe, "'"}, {"comma", ImGuiKey_Comma, ","}, {"period", ImGuiKey_Period, "."}, {"slash", ImGuiKey_Slash, "/"},
            {"kpperiod", ImGuiKey_KeypadDecimal, "NUM ."}, {"kpslash", ImGuiKey_KeypadDivide, "NUM /"}, {"kpasterisk", ImGuiKey_KeypadMultiply, "NUM *"},
            {"kpminus", ImGuiKey_KeypadSubtract, "NUM -"}, {"kpplus", ImGuiKey_KeypadAdd, "NUM +"}, {"kpenter", ImGuiKey_KeypadEnter, "NUM ENTER"},
            {"kpequals", ImGuiKey_KeypadEqual, "NUM ="},
            {"leftbutton", ImGuiKey_None, "MOUSE 1", ImGuiMouseButton_Left}, {"rightbutton", ImGuiKey_None, "MOUSE 2", ImGuiMouseButton_Right},
            {"middlebutton", ImGuiKey_None, "MOUSE 3", ImGuiMouseButton_Middle}, {"sidebuttonback", ImGuiKey_None, "MOUSE 4", 3}});
        return list;
    }();
    return keys;
}

using Settings::Setting;
using Settings::SettingInfo;
using Settings::Values;
using Settings::ExtraItem;
using Settings::ExtraOf;
using Settings::kSliderStep;
using Settings::Stepped;
using Settings::Cycled;
using Settings::ToggleFpsCounter;

std::string Upper(std::string_view text) {
    std::string upper(text);
    for (char& c : upper) c = char(std::toupper(static_cast<unsigned char>(c)));
    return upper;
}

constexpr float kCard = 50.0f; // a card's height at 1080p, before the focus grows it

// Text with the soft shadow of the titles.
void ShadowText(ImDrawList* list, ImFont* font, float size, ImVec2 pos, ImU32 color, const char* text) {
    list->AddText(font, size, pos + ImVec2{1.5f, 1.5f}, IM_COL32(0, 0, 0, 220), text);
    list->AddText(font, size, pos, color, text);
}

// Draws the text wrapped to the width from `pos` down; returns the y below the last line.
float WrapText(ImDrawList* list, ImFont* font, float size, ImVec2 pos, float width, ImU32 color, const char* text) {
    const char* end = text + std::strlen(text);
    for (const char* s = text; s < end;) {
        const char* next = font->CalcWordWrapPosition(size, s, end, width);
        if (next <= s) next = s + 1;
        const char* trim = next;
        while (trim > s && (trim[-1] == ' ' || trim[-1] == '\n')) --trim;
        list->AddText(font, size, pos, color, s, trim);
        pos.y += size * 1.4f;
        for (s = next; s < end && (*s == ' ' || *s == '\n'); ++s) {}
    }
    return pos.y;
}

// A key's cap centered at c, the arrow keys with arrows, at most `max_w` wide; a mouse button as the mouse with it lit; an
// empty token is "none".
void DrawKey(ImDrawList* list, ImVec2 c, float h, float max_w, const std::string& token, ImFont* font) {
    const auto& keys = KeyInputs();
    const auto key = std::ranges::find(keys, token, &KeyInput::token);
    if (key != keys.end() && key->mouse >= 0) return UI::DrawMouseGlyph(list, c, h * 1.1f, key->mouse);
    if (token.empty()) {
        const auto* none = Tr("None");
        const ImVec2 extent = font->CalcTextSizeA(h * 0.5f, FLT_MAX, 0.0f, none);
        return list->AddText(font, h * 0.5f, c - extent * 0.5f, Theme::TextMuted, none);
    }
    const ImVec2 dir = token == "up" ? ImVec2{0, -1} : token == "down" ? ImVec2{0, 1} : token == "left" ? ImVec2{-1, 0} : token == "right" ? ImVec2{1, 0} : ImVec2{0, 0};
    const auto unknown = key == keys.end() ? Upper(token) : std::string{};
    UI::DrawKeyCap(list, c, h, key != keys.end() ? Tr(key->label.c_str()) : unknown.c_str(), font, max_w, dir);
}

bool AnyPadButtonHeld() {
    for (int key = ImGuiKey_GamepadStart; key <= ImGuiKey_GamepadR3; ++key)
        if (IsKeyDown(ImGuiKey(key))) return true;
    return false;
}

// Whether a pad button, a key the list navigates with or a mouse button is down.
bool AnyInputHeld() {
    for (const ImGuiKey key : {ImGuiKey_UpArrow, ImGuiKey_DownArrow, ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_Enter, ImGuiKey_KeypadEnter,
                               ImGuiKey_W, ImGuiKey_A, ImGuiKey_S, ImGuiKey_D, ImGuiKey_Space, ImGuiKey_Escape, ImGuiKey_Tab})
        if (IsKeyDown(key)) return true;
    for (int button = 0; button < 5; ++button)
        if (IsMouseDown(button)) return true;
    return AnyPadButtonHeld();
}

enum class Act { None, Close, PrevTab, NextTab, Reassign, Reset, Toggle, Adjust, ResetCheats, Compile, Import, ResetSettings };
struct Tool { const char* name; const char* text; const char* button; Act action; };
enum ToolId : u32 { CompileTool, ImportTool, ResetTool };
constexpr Tool tools[]{
    {"Compile shaders", "Forces shader precompilation on the next restart to prevent stutters.", "Schedule compilation", Act::Compile},
    {"Import saves", "Import saves from SpartanPort or shadPS4 to continue playing here.", "Choose source", Act::Import},
    {"Reset settings", "Resets ReVulkan settings. Saves are preserved.", "Reset to defaults", Act::ResetSettings},
};

// A row of a tab: `id` is a Setting, an Extras::Toggle (Count: vibration) or a ToolId, by kind. A new section name starts a
// heading.
enum class Kind { Setting, Extra, Tool, FpsCounter, Sharpness };
struct Item { const char* section; Kind kind; u32 id; };
constexpr Item Option(const char* section, Setting setting) { return {section, Kind::Setting, u32(setting)}; }
constexpr Item Extra(const char* section, Extras::Toggle toggle) { return {section, Kind::Extra, u32(toggle)}; }
constexpr Item Run(const char* section, ToolId tool) { return {section, Kind::Tool, tool}; }
constexpr Item FpsCounterRow(const char* section) { return {section, Kind::FpsCounter, 0}; }
constexpr Item SharpnessRow(const char* section) { return {section, Kind::Sharpness, 0}; }

using Extras::Toggle;
constexpr Item graphics_items[]{
    Option("Graphics", Setting::Msaa), Option("Graphics", Setting::Filtering), Option("Graphics", Setting::PostEffects),
    Option("Graphics", Setting::Scaler), Option("Graphics", Setting::Shadows), SharpnessRow("Graphics"),
    Extra("Visual", Toggle::RemoveMotionBlur), Extra("Visual", Toggle::RemoveDofSpartan),
};
constexpr Item display_items[]{
    Option("Display", Setting::Resolution), Option("Display", Setting::Fps), Option("Display", Setting::DisplayMode),
    Option("Display", Setting::Vrr), Option("Display", Setting::Vsync), Option("Display", Setting::Reflex),
};
constexpr Item control_items[]{Extra("Controller", Toggle::Count), Option("Controller", Setting::ButtonIcons)};
constexpr Item extra_items[]{
    Extra("Cheats", Toggle::InfiniteHealth), Extra("Cheats", Toggle::InfiniteMagic), Extra("Cheats", Toggle::InfiniteItem),
    Extra("Cheats", Toggle::InfiniteRage), Extra("Cheats", Toggle::MaxRedOrbs), Extra("Cheats", Toggle::InfiniteDoubleJumps),
    Extra("Cheats", Toggle::UnlockChaos), Extra("Cheats", Toggle::AutoQte),
    Option("Other", Setting::SkipIntro), Option("Other", Setting::SkipVideos), Option("Other", Setting::Cinematics4K),
};
constexpr Item save_items[]{Run(nullptr, ImportTool)};
constexpr Item diagnostic_items[]{
    FpsCounterRow("Display"),
    Option("Other", Setting::Mechanism), Option("Other", Setting::Recompilation), Option("Other", Setting::LazyAot),
    Run("Tools", CompileTool), Run("Tools", ResetTool),
};

// `bindings`: the controls' rows come before the items.
struct Page { const char* name; std::span<const Item> items; bool bindings{}; };
constexpr Page pages[]{
    {"Graphics", graphics_items},
    {"Display", display_items},
    {"Controls", control_items, true},
    {"Extras / Patches", extra_items},
    {"Saves", save_items},
    {"Diagnostics", diagnostic_items},
};
constexpr int tab_count = int(std::size(pages));

class Screen final : public ImGui::Layer {
public:
    void Configure(const Config& config) { boot_config = config; }
    bool Open() {
        if (shown.exchange(true)) return false;
        ImGui::Core::AcquireGamepadInputCapture(); // the game does not see the pad while this is up
        restart = true;
        AddLayer(this);
        return true;
    }
    void Draw() override;

private:
    struct Layout { float cqw, pad_x, right_edge, pad_y, grid_top, grid_h, left_w, right_x, right_w, footer_y; };
    struct Hint { UI::PS4Symbol symbol; const char* label; Act act; bool dpad_horiz = false; };

    void Start();
    int BindingRows() const { return pages[tab].bindings ? action_count : 0; }
    int Rows() const { return BindingRows() + int(pages[tab].items.size()); }
    // The focused item; nullptr on a control binding.
    const Item* Focused() const {
        const int row = focus[tab] - BindingRows();
        return row < 0 || pages[tab].items.empty() ? nullptr : &pages[tab].items[std::min(row, int(pages[tab].items.size()) - 1)];
    }
    void MoveKeyboardFocus();
    void DrawHeader(const Layout& L, ImDrawList* list, ImFont* font);
    Act DrawPage(const Layout& L, ImDrawList* list, ImFont* font);
    void DrawControlsPane(const Layout& L, ImDrawList* list, ImFont* font);
    void DrawSettingPane(const Layout& L, ImDrawList* list, ImFont* font, Setting setting);
    void DrawFpsPane(const Layout& L, ImDrawList* list, ImFont* font);
    void DrawSharpnessPane(const Layout& L, ImDrawList* list, ImFont* font);
    void DrawExtraPane(const Layout& L, ImDrawList* list, ImFont* font, const ExtraItem& entry);
    Act DrawToolPane(const Layout& L, ImDrawList* list, ImFont* font, const Tool& tool);
    void BeginList(const char* id, const Layout& L);
    void EndList();
    float BeginRow(int id, float height, ImRect& bb);
    void Heading(const char* text, ImFont* font, bool spaced, const char* badge = nullptr);
    void ControlRow(int index, ImFont* font);
    void ItemRow(int row, const Item& item, ImFont* font);
    void SettingRow(int row, Setting setting, ImFont* font);
    void FpsRow(int row, ImFont* font);
    void SharpnessSliderRow(int row, ImFont* font);
    // The value a click or drag on a slider's arrows or track asks for, or `value`.
    u32 SliderValue(int row, const UI::SliderHits& hits, u32 value);
    void ExtraRow(int row, const ExtraItem& item, ImFont* font);
    void DrawCard(ImFont* font, const ImRect& bb, float right, float t, const std::string& name, bool disabled = false);
    float DrawPaneTitle(const Layout& L, ImDrawList* list, ImFont* font, const char* title);
    Act DrawFooter(const Layout& L, ImDrawList* list, ImFont* font);
    void Bind(int index, std::string_view token);
    void BindKey(int index, const std::string& token);
    void Reset(int index);
    bool ToolAvailable(Act action) const;
    u32 Value(Setting setting) const { return values[size_t(setting)]; }
    const char* Locked(Setting setting) const; // why the option cannot change now, or nullptr
    void Step(Setting setting, int direction);
    void SetExtra(const ExtraItem& item, bool on);
    void StepVibration(bool up);
    void SetVibration(u32 percent);
    void SetSharpness(u32 percent);
    void Adjust(const Item& item, bool right);
    void Activate(const Item& item);
    void ResetCheats();
    Config Selected() const;
    void SaveLive(); // the options that apply at once

    // Where a row puts its card, arrow and the two input boxes (gamepad, then keyboard), from the row's right edge.
    struct Columns { float card_right, pad_min, pad_max, key_min, key_max, glyph_h; };
    Columns ColumnsOf(const ImRect& bb) const {
        Columns c;
        c.glyph_h = kCard * S * 0.52f;
        const float pad_w = UI::PadGlyphWidth(Glyph::Touchpad, c.glyph_h) + 22.0f * S, key_w = pad_w * 1.15f;
        c.key_max = bb.Max.x, c.key_min = c.key_max - key_w, c.pad_max = c.key_min - 10.0f * S, c.pad_min = c.pad_max - pad_w;
        c.card_right = c.pad_min - 36.0f * S; // the arrow sits between the card and the gamepad box
        return c;
    }

    std::atomic<bool> shown{}, restart{};
    bool from_title{};   // set before publishing the layer; the boot options change only from the title menu
    Config boot_config;  // set once, before the game runs
    // Only the drawing thread from here on.
    bool closing{}, armed{}, first{}, pin{}, swallow{}, extras_dirty{}, sharpness_dirty{}, dragging_slider{}; // swallow: the input that ended a capture is still held
    bool compile_scheduled{};
    bool box_click{}; // a press on a row's control, handled at once: its release must not activate the row as well
    Act tool_error{Act::None};
    int tab{}, focus[tab_count]{}, scroll_to{-1}, activated{-1}, capturing{-1};
    float S{1.0f};
    ImRect tab_rects[tab_count]{};
    Values values{}, boot_values{};
    std::string bound[action_count];            // the controller input of each action; empty is the default
    std::vector<std::string> keys[action_count]; // its keyboard keys, in the order of the config
};
Screen screen;

void Screen::Start() {
    closing = false, armed = false, first = true, pin = true, swallow = false, extras_dirty = false, sharpness_dirty = false;
    dragging_slider = false, box_click = false;
    tab = 0, scroll_to = -1, activated = -1, capturing = -1;
    std::ranges::fill(focus, 0);
    tool_error = Act::None;
    values = boot_values = Settings::ValuesOf(boot_config);
    for (int i = 0; i < action_count; ++i) {
        bound[i] = Input::ControllerBinding(actions[i].output);
        keys[i] = Input::KeyboardBindings(actions[i].output);
    }
    // Older configs put the keyboard's pause on the touchpad's left half, which the game does not read: it moves to the right.
    const auto pause = std::ranges::find_if(actions, [](const Action& a) { return !std::strcmp(a.output, "touchpad_right"); });
    if (const auto old = Input::KeyboardBindings("touchpad_left"); keys[pause - std::begin(actions)].empty() && !old.empty()) {
        keys[pause - std::begin(actions)] = old;
        Input::SetKeyboardBindings("touchpad_right", old);
        Input::SetKeyboardBindings("touchpad_left", {});
    }
}

void Screen::Bind(int index, std::string_view token) {
    bound[index] = token;
    Input::SetControllerBinding(actions[index].output, token);
}

// A key another action has goes to it from this one's first key (or it is left without), so the two never fire together.
void Screen::BindKey(int index, const std::string& token) {
    const std::string previous = keys[index].empty() ? std::string{} : keys[index].front();
    for (int k = 0; k < action_count; ++k) {
        const auto at = std::ranges::find(keys[k], token);
        if (k == index || at == keys[k].end()) continue;
        if (previous.empty() || std::ranges::find(keys[k], previous) != keys[k].end()) keys[k].erase(at);
        else *at = previous;
        Input::SetKeyboardBindings(actions[k].output, keys[k]);
    }
    keys[index] = {token};
    Input::SetKeyboardBindings(actions[index].output, keys[index]);
}

// Both columns of the action go back to what a fresh config has.
void Screen::Reset(int index) {
    Bind(index, actions[index].fallback);
    keys[index] = Input::DefaultKeyboardBindings(actions[index].output);
    Input::SetKeyboardBindings(actions[index].output, keys[index]);
}

const char* Screen::Locked(Setting setting) const { return Settings::Locked(setting, values, from_title); }

void Screen::Step(Setting setting, int direction) {
    if (!Locked(setting)) Settings::Step(setting, direction > 0, values);
}

void Screen::SetExtra(const ExtraItem& item, bool on) {
    if (!Extras::Available(item.toggle) || Extras::Enabled(item.toggle) == on) return;
    Extras::SetEnabled(item.toggle, on);
    extras_dirty = true;
}

void Screen::SetVibration(u32 percent) {
    if (percent == Extras::Vibration()) return;
    Extras::SetVibration(percent);
    extras_dirty = true;
}

void Screen::SetSharpness(u32 percent) {
    if (percent == Presenter::Sharpness()) return;
    Presenter::SetSharpness(percent);
    sharpness_dirty = true;
}

void Screen::StepVibration(bool up) { SetVibration(Stepped(Extras::Vibration(), up)); }

void Screen::Adjust(const Item& item, bool right) {
    if (item.kind == Kind::Sharpness) {
        SetSharpness(Stepped(Presenter::Sharpness(), right));
    } else if (item.kind == Kind::FpsCounter) {
        if (FpsOverlay::Shown() != right) ToggleFpsCounter();
    } else if (item.kind == Kind::Setting) {
        Step(Setting(item.id), right ? 1 : -1);
    } else if (item.kind == Kind::Extra) {
        const ExtraItem& extra = ExtraOf(item.id);
        if (extra.slider) StepVibration(right);
        else SetExtra(extra, right);
    }
}

void Screen::Activate(const Item& item) {
    if (item.kind == Kind::Sharpness) {
        SetSharpness(Cycled(Presenter::Sharpness()));
    } else if (item.kind == Kind::FpsCounter) {
        ToggleFpsCounter();
    } else if (item.kind == Kind::Setting) {
        Step(Setting(item.id), 1);
    } else if (item.kind == Kind::Extra) {
        const ExtraItem& extra = ExtraOf(item.id);
        if (!extra.slider) return SetExtra(extra, !Extras::Enabled(extra.toggle));
        SetVibration(Cycled(Extras::Vibration()));
    }
}

void Screen::ResetCheats() {
    for (const Item& item : pages[tab].items) {
        if (item.kind != Kind::Extra) continue;
        const ExtraItem& extra = ExtraOf(item.id);
        if (extra.slider) SetVibration(Config{}.vibration);
        else SetExtra(extra, false);
    }
}

Config Screen::Selected() const {
    Config config = boot_config;
    Settings::Apply(values, config);
    Extras::WriteToConfig(config);
    config.rcas_sharpness = Presenter::Sharpness();
    return config;
}

void Screen::SaveLive() {
    if (extras_dirty) Extras::Save();
    if (sharpness_dirty) {
        try {
            SaveConfigValue(PortDirectory() / PortDir::Settings / "config.cfg", "rcas_sharpness", std::to_string(Presenter::Sharpness()));
        } catch (const std::exception& error) {
            Log(fmt::format("Cannot save the sharpening: {}", error.what()));
        }
    }
    extras_dirty = sharpness_dirty = false;
}

void Screen::MoveKeyboardFocus() {
    if (!armed || capturing >= 0 || swallow || dragging_slider) return;
    const ImGuiIO& io = GetIO();
    if (io.KeyCtrl || io.KeyAlt || io.KeySuper || !IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) return;
    const bool up = IsKeyPressed(ImGuiKey_UpArrow, true) || IsKeyPressed(ImGuiKey_W, true);
    const bool down = IsKeyPressed(ImGuiKey_DownArrow, true) || IsKeyPressed(ImGuiKey_S, true);
    // Consume ImGui's move while the list handles the same arrow, including between repeats.
    if (up || down || IsKeyDown(ImGuiKey_UpArrow) || IsKeyDown(ImGuiKey_DownArrow)) NavMoveRequestCancel();
    if (up == down) return;
    const int next = std::clamp(focus[tab] + (up ? -1 : 1), 0, Rows() - 1);
    if (next != focus[tab]) focus[tab] = next, pin = true;
}

// The scroll area of a list: the rows stop short of its scrollbar.
void Screen::BeginList(const char* id, const Layout& L) {
    SetCursorPos({L.pad_x, L.grid_top});
    PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{16.0f * S, 8.0f * S});
    PushStyleVar(ImGuiStyleVar_ScrollbarSize, std::max(10.0f, 0.85f * L.cqw));
    PushStyleVar(ImGuiStyleVar_ScrollbarRounding, 2.0f);
    PushStyleColor(ImGuiCol_ScrollbarBg, IM_COL32(20, 12, 10, 200));
    PushStyleColor(ImGuiCol_ScrollbarGrab, IM_COL32(131, 102, 57, 230));
    PushStyleColor(ImGuiCol_ScrollbarGrabHovered, IM_COL32(177, 140, 73, 245));
    PushStyleColor(ImGuiCol_ScrollbarGrabActive, Theme::GoldBronze);
    BeginChild(id, {L.left_w, L.grid_h}, ImGuiChildFlags_NavFlattened, ImGuiWindowFlags_NoBackground);
    // The rows' ids belong to this child. While a button is being captured the focus stays where it was, whatever the pad does.
    if (pin || capturing >= 0 || swallow) {
        SetItemCurrentNavFocus(GetID(focus[tab]));
        if (pin) scroll_to = focus[tab];
        pin = false;
    } else if (const Item* item = Focused(); item && item->kind != Kind::Tool &&
               (IsKeyDown(ImGuiKey_LeftArrow) || IsKeyDown(ImGuiKey_RightArrow) ||
                IsKeyDown(ImGuiKey_GamepadDpadLeft) || IsKeyDown(ImGuiKey_GamepadDpadRight))) {
        NavMoveRequestCancel();
    }
}

void Screen::EndList() {
    EndChild();
    PopStyleColor(4);
    PopStyleVar(3);
}

// Takes the room of a row; returns how much the focus has grown it (0 to 1), or -1 when it is out of sight.
float Screen::BeginRow(int id, float height, ImRect& bb) {
    auto& ctx = *GetCurrentContext();
    auto& window = *ctx.CurrentWindow;
    const ImGuiID item = GetID(id);
    bb = ImRect{window.DC.CursorPos, window.DC.CursorPos + ImVec2{GetContentRegionAvail().x - 16.0f * S, height}};
    ItemSize(bb.GetSize());
    if (scroll_to == id) {
        ScrollToRect(&window, bb, ImGuiScrollFlags_KeepVisibleEdgeY | ImGuiScrollFlags_NoScrollParent);
        scroll_to = -1;
    }
    if (!ItemAdd(bb, item)) return -1.0f;

    bool hovered = false, held = false;
    const bool pressed = ButtonBehavior(bb, item, &hovered, &held), free = capturing < 0 && !swallow && !dragging_slider, nav_here = ctx.NavId == item;
    // The pointer takes the focus only when it moves, and the gamepad's focus follows it, so neither fights the other.
    if (free && hovered && (ctx.IO.MouseDelta.x != 0.0f || ctx.IO.MouseDelta.y != 0.0f)) {
        if (!nav_here) SetFocusID(item, &window);
        focus[tab] = id;
    } else if (free && nav_here) {
        focus[tab] = id;
    }
    if (pressed && free) { // a click or Cross on the row in focus; a click on another only moves the focus to it
        if (nav_here || focus[tab] == id) activated = id;
        focus[tab] = id;
    }
    const float target = focus[tab] == id ? 1.0f : 0.0f;
    float& amount = *GetStateStorage()->GetFloatRef(item, target);
    amount += (target - amount) * std::min(1.0f, ctx.IO.DeltaTime * 16.0f);
    if (std::abs(target - amount) < 0.01f) amount = target;
    return amount;
}

// The title of a group of rows, outside their cards; every group after the first has room above to set it apart.
void Screen::Heading(const char* text, ImFont* font, bool spaced, const char* badge) {
    const ImVec2 pos = GetCurrentWindow()->DC.CursorPos;
    const float width = GetContentRegionAvail().x - 16.0f * S, size = 19.0f * S, top = spaced ? 41.0f * S : 10.0f * S;
    ItemSize(ImVec2{width, top + size * 1.25f + 1.0f * S});
    auto* draw = GetWindowDrawList();
    draw->AddText(font, size, {pos.x + 8.0f * S, pos.y + top}, Theme::GoldBronze, text);
    if (badge && *badge) {
        const float badge_size = 14.0f * S;
        const ImVec2 ext = font->CalcTextSizeA(badge_size, FLT_MAX, 0.0f, badge);
        draw->AddText(font, badge_size, {pos.x + width - 8.0f * S - ext.x, pos.y + top + size * 1.25f - ext.y - 2.0f * S},
                      Theme::GoldMuted, badge);
    }
}

// A row's card, which the focus t grows, from the row's left to `right`, with the name centered in it.
void Screen::DrawCard(ImFont* font, const ImRect& bb, float right, float t, const std::string& name, bool disabled) {
    const float rest = 1.0f - t;
    const ImVec2 min{bb.Min.x + rest * 8.0f * S, bb.Min.y + (6.0f - 4.0f * t) * S};
    const ImVec2 max{right - rest * 8.0f * S, min.y + (kCard + 8.0f * t) * S};
    auto* draw = GetWindowDrawList();
    UI::DrawFocusCard(draw, min, max, t, S);
    float size = (21.0f + 3.0f * t) * S;
    ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, name.c_str());
    const float max_w = std::max(40.0f * S, (max.x - min.x) - 24.0f * S);
    if (extent.x > max_w) {
        size *= max_w / extent.x;
        extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, name.c_str());
    }
    const ImVec2 at{(min.x + max.x - extent.x) * 0.5f, (min.y + max.y - extent.y) * 0.5f};
    if (t > 0.0f) draw->AddText(font, size, at + ImVec2{1.0f, 1.0f}, Fade(IM_COL32(0, 0, 0, 200), t), name.c_str());
    const ImU32 base_col = disabled ? IM_COL32(109, 101, 90, 255) : RestText;
    const ImVec4 focus_col = disabled ? ColorConvertU32ToFloat4(IM_COL32(158, 148, 134, 255)) : ImVec4{1, 1, 1, 1};
    draw->AddText(font, size, at, ColorConvertFloat4ToU32(ImLerp(ColorConvertU32ToFloat4(base_col), focus_col, t)), name.c_str());
}

// The pane at the right: its title over a gold line; returns where its text starts.
float Screen::DrawPaneTitle(const Layout& L, ImDrawList* list, ImFont* font, const char* title) {
    const float base_size = std::max(18.0f, 1.45f * L.cqw);
    float size = base_size;
    if (const ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, title); extent.x > L.right_w) {
        size *= L.right_w / extent.x;
    }
    const float line = L.grid_top + base_size + 0.8f * L.cqw;
    ShadowText(list, font, size, {L.right_x, L.grid_top + (base_size - size) * 0.5f}, Theme::GoldLight, title);
    list->AddLine({L.right_x, line}, {L.right_x + L.right_w, line}, IM_COL32(201, 158, 75, 55), 1.0f);
    return line + 1.2f * L.cqw;
}

// An action, its arrow and the two boxes of the inputs it takes: the gamepad's and the keyboard's, each its own column.
void Screen::ControlRow(int index, ImFont* font) {
    const float base = kCard * S;
    ImRect bb;
    const float t = BeginRow(index, base + 12.0f * S, bb);
    if (t < 0.0f) return;
    auto* draw = GetWindowDrawList();

    const Columns c = ColumnsOf(bb);
    DrawCard(font, bb, c.card_right, t, Tr(actions[index].name));

    // The arrow stays centered between the card's edge and the gamepad box; the focus grows the card and pushes it to the right.
    const float top = bb.Min.y + 6.0f * S, mid_y = top + base * 0.5f, edge = c.card_right - (1.0f - t) * 8.0f * S;
    const float len = 18.0f * S, head = 8.0f * S, x1 = (edge + c.pad_min + len) * 0.5f, x0 = x1 - len;
    for (const auto [color, alpha] : {std::pair{Theme::GoldMuted, 1.0f - t}, std::pair{Theme::GoldLight, t}}) {
        draw->AddLine({x0, mid_y}, {x1 - head * 0.5f, mid_y}, Fade(color, alpha), 2.2f * S);
        draw->AddTriangleFilled({x1, mid_y}, {x1 - head, mid_y - head * 0.62f}, {x1 - head, mid_y + head * 0.62f}, Fade(color, alpha));
    }

    const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(GetTime()) * 7.5f);
    for (const bool pad : {true, false}) { // waiting for an input, both boxes pulse
        const ImVec2 box_min{pad ? c.pad_min : c.key_min, top}, box_max{pad ? c.pad_max : c.key_max, top + base}, center = (box_min + box_max) * 0.5f;
        if (capturing == index) {
            draw->AddRectFilled(box_min, box_max, Fade(Theme::GoldBronze, 0.10f + 0.28f * pulse), 3.0f * S);
            draw->AddRect(box_min, box_max, Fade(Theme::GoldLight, 0.35f + 0.65f * pulse), 3.0f * S, 0, 2.0f);
            continue;
        }
        draw->AddRectFilled(box_min, box_max, IM_COL32(18, 5, 5, 255), 3.0f * S);
        draw->AddRect(box_min, box_max, Fade(Theme::GoldBronze, 0.35f + 0.4f * t), 3.0f * S, 0, 1.2f);
        if (!pad) {
            DrawKey(draw, center, c.glyph_h, box_max.x - box_min.x - 12.0f * S, keys[index].empty() ? std::string{} : keys[index].front(), font);
            continue;
        }
        const std::string_view token = bound[index].empty() ? std::string_view(actions[index].fallback) : std::string_view(bound[index]);
        if (const auto input = std::ranges::find(pad_inputs, token, &PadInput::token); input != std::end(pad_inputs)) {
            UI::DrawPadGlyph(draw, center, c.glyph_h, input->glyph);
        } else if (token.empty() && !std::strcmp(actions[index].output, "dodge")) { // on a gamepad the right stick itself evades
            const char* stick = Tr("Right stick");
            float size = 15.0f * S;
            ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, stick);
            if (extent.x > box_max.x - box_min.x - 8.0f * S) size *= (box_max.x - box_min.x - 8.0f * S) / extent.x, extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, stick);
            draw->AddText(font, size, center - extent * 0.5f, Theme::GoldMuted, stick);
        } else if (token.empty()) { // the analog directions the stick drives
            UI::DrawPadGlyph(draw, center, c.glyph_h, actions[index].glyph);
        } else { // an input that has no picture
            const std::string name = Upper(token);
            const ImVec2 extent = font->CalcTextSizeA(15.0f * S, FLT_MAX, 0.0f, name.c_str());
            draw->AddText(font, 15.0f * S, center - extent * 0.5f, Theme::GoldLight, name.c_str());
        }
    }
}

void Screen::ItemRow(int row, const Item& item, ImFont* font) {
    if (item.kind == Kind::Setting) return SettingRow(row, Setting(item.id), font);
    if (item.kind == Kind::Extra) return ExtraRow(row, ExtraOf(item.id), font);
    if (item.kind == Kind::FpsCounter) return FpsRow(row, font);
    if (item.kind == Kind::Sharpness) return SharpnessSliderRow(row, font);
    ImRect bb;
    const float t = BeginRow(row, (kCard + 12.0f) * S, bb);
    if (t >= 0.0f) DrawCard(font, bb, bb.Max.x, t, Tr(tools[item.id].name));
}

void Screen::SettingRow(int row, Setting setting, ImFont* font) {
    const float base = kCard * S;
    ImRect bb;
    const float t = BeginRow(row, base + 12.0f * S, bb);
    if (t < 0.0f) return;
    auto* draw = GetWindowDrawList();
    const SettingInfo& info = Settings::settings[size_t(setting)];
    const bool available = !Locked(setting);
    const ImVec2 box_min{bb.Max.x - 270.0f * S, bb.Min.y + 6.0f * S}, box_max{bb.Max.x, bb.Min.y + 6.0f * S + base};
    DrawCard(font, bb, box_min.x - 22.0f * S, t, Tr(info.name), !available);
    draw->AddRectFilled(box_min, box_max, IM_COL32(18, 5, 5, 255), 3.0f * S);
    draw->AddRect(box_min, box_max, Fade(Theme::GoldBronze, available ? (0.35f + 0.40f * t) : 0.18f), 3.0f * S, 0, 1.2f);
    const UI::SelectorHits hits = UI::DrawSelector(draw, box_min, box_max, S, t, Tr(info.values[Value(setting)]), false, available, font);
    if (!armed || !available || !IsMouseClicked(ImGuiMouseButton_Left)) return;
    const bool left = ImRect{hits.left_min, hits.left_max}.Contains(GetIO().MousePos);
    if (!left && !ImRect{box_min, box_max}.Contains(GetIO().MousePos)) return;
    focus[tab] = row;
    box_click = true;
    Step(setting, left ? -1 : 1);
}

void Screen::FpsRow(int row, ImFont* font) {
    const float base = kCard * S;
    ImRect bb;
    const float t = BeginRow(row, base + 12.0f * S, bb);
    if (t < 0.0f) return;
    auto* draw = GetWindowDrawList();
    const ImVec2 box_min{bb.Max.x - 214.0f * S, bb.Min.y + 6.0f * S}, box_max{bb.Max.x, bb.Min.y + 6.0f * S + base};
    DrawCard(font, bb, box_min.x - 22.0f * S, t, Tr("FPS Counter"));
    draw->AddRectFilled(box_min, box_max, IM_COL32(18, 5, 5, 255), 3.0f * S);
    draw->AddRect(box_min, box_max, Fade(Theme::GoldBronze, 0.35f + 0.40f * t), 3.0f * S, 0, 1.2f);
    UI::DrawToggleSelector(draw, box_min, box_max, S, t, FpsOverlay::Shown(), true, font);
    if (armed && IsMouseClicked(ImGuiMouseButton_Left) && ImRect{box_min, box_max}.Contains(GetIO().MousePos)) {
        focus[tab] = row;
        box_click = true;
        ToggleFpsCounter();
    }
}

u32 Screen::SliderValue(int row, const UI::SliderHits& hits, u32 value) {
    if (!armed) return value;
    const ImVec2 mouse = GetIO().MousePos;
    if (IsMouseClicked(ImGuiMouseButton_Left)) {
        const bool left = ImRect{hits.left_min, hits.left_max}.Contains(mouse), right = ImRect{hits.right_min, hits.right_max}.Contains(mouse);
        const bool track = ImRect{{hits.track_min.x - 6.0f * S, hits.track_min.y}, {hits.track_max.x + 6.0f * S, hits.track_max.y}}.Contains(mouse);
        if (!left && !right && !track) return value;
        focus[tab] = row;
        box_click = true;
        if (left || right) return Stepped(value, right);
        dragging_slider = true;
    }
    if (!dragging_slider || focus[tab] != row || !IsMouseDown(ImGuiMouseButton_Left)) return value;
    NavMoveRequestCancel();
    const float norm = std::clamp((mouse.x - hits.track_min.x) / std::max(1.0f, hits.track_max.x - hits.track_min.x), 0.0f, 1.0f);
    return u32(std::lround(norm * 100.0f / kSliderStep)) * kSliderStep;
}

void Screen::SharpnessSliderRow(int row, ImFont* font) {
    const float base = kCard * S;
    ImRect bb;
    const float t = BeginRow(row, base + 12.0f * S, bb);
    if (t < 0.0f) return;
    auto* draw = GetWindowDrawList();
    const ImVec2 box_min{bb.Max.x - 214.0f * S, bb.Min.y + 6.0f * S}, box_max{bb.Max.x, bb.Min.y + 6.0f * S + base};
    DrawCard(font, bb, box_min.x - 22.0f * S, t, Tr("RCAS Sharpening"));
    draw->AddRectFilled(box_min, box_max, IM_COL32(18, 5, 5, 255), 3.0f * S);
    draw->AddRect(box_min, box_max, Fade(Theme::GoldBronze, 0.35f + 0.40f * t), 3.0f * S, 0, 1.2f);
    const UI::SliderHits hits = UI::DrawDiamondSlider(draw, box_min, box_max, S, t, Presenter::Sharpness(), font);
    SetSharpness(SliderValue(row, hits, Presenter::Sharpness()));
}

void Screen::ExtraRow(int row, const ExtraItem& item, ImFont* font) {
    const float base = kCard * S;
    ImRect bb;
    const float t = BeginRow(row, base + 12.0f * S, bb);
    if (t < 0.0f) return;
    auto* draw = GetWindowDrawList();
    const bool avail = item.slider || Extras::Available(item.toggle);

    const float box_w = 214.0f * S;
    const float top = bb.Min.y + 6.0f * S;
    const ImVec2 box_min{bb.Max.x - box_w, top};
    const ImVec2 box_max{bb.Max.x, top + base};
    const float card_right = box_min.x - 22.0f * S;

    std::string label = Tr(item.name);
    if (!avail) label += fmt::format(" ({})", Tr("Unavailable"));
    DrawCard(font, bb, card_right, t, label, !avail);

    draw->AddRectFilled(box_min, box_max, IM_COL32(18, 5, 5, 255), 3.0f * S);
    draw->AddRect(box_min, box_max, Fade(Theme::GoldBronze, avail ? (0.35f + 0.40f * t) : 0.18f), 3.0f * S, 0, 1.2f);

    if (item.slider) {
        const UI::SliderHits hits = UI::DrawDiamondSlider(draw, box_min, box_max, S, t, Extras::Vibration(), font);
        SetVibration(SliderValue(row, hits, Extras::Vibration()));
        return;
    }

    const ImVec2 mouse = GetIO().MousePos;
    const bool clicked = armed && IsMouseClicked(ImGuiMouseButton_Left);
    const auto in_rect = [&](ImVec2 rmin, ImVec2 rmax) {
        return mouse.x >= rmin.x && mouse.x <= rmax.x && mouse.y >= rmin.y && mouse.y <= rmax.y;
    };

    const bool on = avail && Extras::Enabled(item.toggle);
    UI::DrawToggleSelector(draw, box_min, box_max, S, t, on, avail, font);
    if (clicked && avail && in_rect(box_min, box_max)) {
        focus[tab] = row;
        box_click = true;
        SetExtra(item, !on);
    }
}

Act Screen::DrawPage(const Layout& L, ImDrawList* list, ImFont* font) {
    const Page& page = pages[tab];
    PushID(tab); // each tab keeps its own scroll position
    BeginList("##List", L);
    if (page.bindings) {
        { // the titles of the two columns, over their boxes
            const ImVec2 pos = GetCurrentWindow()->DC.CursorPos;
            const float width = GetContentRegionAvail().x - 16.0f * S, size = 18.0f * S;
            ItemSize(ImVec2{width, size * 1.25f + 6.0f * S});
            const Columns c = ColumnsOf(ImRect{pos, pos + ImVec2{width, 0.0f}});
            auto* draw = GetWindowDrawList();
            const struct { const char* name; float min, max; } columns[]{{Tr("Gamepad"), c.pad_min, c.pad_max}, {Tr("Mouse & keys"), c.key_min, c.key_max}};
            for (const auto& column : columns) {
                const float text_width = font->CalcTextSizeA(size, FLT_MAX, 0.0f, column.name).x;
                const float fit = std::min(1.0f, (column.max - column.min - 4.0f * S) / text_width);
                draw->AddText(font, size * fit, {(column.min + column.max - text_width * fit) * 0.5f, pos.y},
                              Theme::GoldBronze, column.name);
            }
        }
        for (int i = 0; i < action_count; ++i) ControlRow(i, font);
    }
    const char* section = nullptr;
    for (int i = 0; i < int(page.items.size()); ++i) {
        const Item& item = page.items[i];
        if (item.section && (!section || std::strcmp(section, item.section))) {
            int active = 0;
            for (const Item& other : page.items) {
                if (other.kind != Kind::Extra || std::strcmp(other.section, item.section)) continue;
                const ExtraItem& extra = ExtraOf(other.id);
                active += !extra.slider && Extras::Available(extra.toggle) && Extras::Enabled(extra.toggle);
            }
            const std::string badge = active > 0 ? fmt::format(fmt::runtime(Tr("Active: {}")), active) : std::string{};
            Heading(Tr(item.section), font, section != nullptr || page.bindings, badge.empty() ? nullptr : badge.c_str());
            section = item.section;
        }
        ItemRow(BindingRows() + i, item, font);
    }
    EndList();
    PopID();

    const Item* item = Focused();
    if (!item) DrawControlsPane(L, list, font);
    else if (item->kind == Kind::Setting) DrawSettingPane(L, list, font, Setting(item->id));
    else if (item->kind == Kind::Extra) DrawExtraPane(L, list, font, ExtraOf(item->id));
    else if (item->kind == Kind::FpsCounter) DrawFpsPane(L, list, font);
    else if (item->kind == Kind::Sharpness) DrawSharpnessPane(L, list, font);
    else return DrawToolPane(L, list, font, tools[item->id]);
    return Act::None;
}

void Screen::DrawControlsPane(const Layout& L, ImDrawList* list, ImFont* font) {
    const float body = std::max(17.0f, 1.24f * L.cqw);
    auto* text_font = UI::g_font_body ? UI::g_font_body : font;
    float y = DrawPaneTitle(L, list, font, Tr("Reassign controls"));
    y = WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted,
                 Tr("Select an action, then press the controller/keyboard/mouse key you want to map."));
    y = WrapText(list, text_font, body, {L.right_x, y + body * 0.6f}, L.right_w, Theme::TextMuted,
                 Tr("Evade: press it while moving to roll that way, like a flick of the right stick. With no direction held, Kratos rolls back."));
    WrapText(list, text_font, body, {L.right_x, y + body * 0.6f}, L.right_w, Theme::TextMuted,
             Tr("Shortcuts: F10 shows the frame rate, F11 switches full screen, F8 reloads the controls and Ctrl + Shift + End quits."));
}

void Screen::DrawSettingPane(const Layout& L, ImDrawList* list, ImFont* font, Setting setting) {
    const SettingInfo& info = Settings::settings[size_t(setting)];
    const float body = std::max(17.0f, 1.24f * L.cqw);
    auto* text_font = UI::g_font_body ? UI::g_font_body : font;
    float y = DrawPaneTitle(L, list, font, Tr(info.name));
    y = WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted, Tr(info.text)) + body * 0.6f;
    const char* reason = Locked(setting);
    WrapText(list, text_font, body, {L.right_x, y}, L.right_w, reason ? Theme::GoldMuted : Theme::TextMuted,
             Tr(reason ? reason : "Settings are applied automatically when you leave the menu, and the game restarts."));
}

void Screen::DrawFpsPane(const Layout& L, ImDrawList* list, ImFont* font) {
    const float body = std::max(17.0f, 1.24f * L.cqw);
    auto* text_font = UI::g_font_body ? UI::g_font_body : font;
    float y = DrawPaneTitle(L, list, font, Tr("FPS Counter"));
    y = WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted,
                 Tr("Shows the game's frame rate and frame times in the window's top-left corner."));
    WrapText(list, text_font, body, {L.right_x, y + body * 0.6f}, L.right_w, Theme::TextMuted,
             Tr("Shortcuts: F10 shows the frame rate, F11 switches full screen, F8 reloads the controls and Ctrl + Shift + End quits."));
}

void Screen::DrawSharpnessPane(const Layout& L, ImDrawList* list, ImFont* font) {
    const float body = std::max(17.0f, 1.24f * L.cqw);
    auto* text_font = UI::g_font_body ? UI::g_font_body : font;
    const float y = DrawPaneTitle(L, list, font, Tr("RCAS Sharpening"));
    WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted,
             Tr("AMD FidelityFX RCAS sharpens the image after any upscaling, at once. 0% turns it off and uses no extra video memory."));
}

void Screen::DrawExtraPane(const Layout& L, ImDrawList* list, ImFont* font, const ExtraItem& entry) {
    float y = DrawPaneTitle(L, list, font, Tr(entry.name));
    const float body = std::max(17.0f, 1.24f * L.cqw);
    auto* text_font = UI::g_font_body ? UI::g_font_body : font;
    y = WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted, Tr(entry.p1));
    if (entry.p2) {
        y = WrapText(list, text_font, body, {L.right_x, y + body * 0.55f}, L.right_w, Theme::TextMuted, Tr(entry.p2));
    }
    if (entry.meta_key && entry.meta_val) {
        y += body * 0.55f;
        const float key_size = std::max(12.0f, 0.8f * L.cqw);
        const float val_size = std::max(14.0f, 1.05f * L.cqw);
        const float row_pad = std::max(6.0f, 0.46f * L.cqw);
        const ImU32 sep_col = IM_COL32(201, 158, 75, 31);
        list->AddLine({L.right_x, y}, {L.right_x + L.right_w, y}, sep_col, 1.0f);
        y += row_pad;
        list->AddText(font, key_size, {L.right_x, y + (val_size * 1.2f - key_size) * 0.5f}, Theme::GoldBronze, Tr(entry.meta_key));
        const float val_x = L.right_x + 9.6f * L.cqw;
        const float val_end = WrapText(list, text_font, val_size, {val_x, y}, std::max(60.0f, L.right_w - 9.6f * L.cqw),
                                       IM_COL32(207, 196, 176, 255), entry.meta_val);
        y = std::max(y + key_size * 1.4f, val_end - val_size * 0.25f) + row_pad;
        list->AddLine({L.right_x, y}, {L.right_x + L.right_w, y}, sep_col, 1.0f);
    }
    if (entry.note) {
        y += body * 0.65f;
        const float label_size = std::max(12.0f, 0.8f * L.cqw);
        const float note_size = std::max(15.0f, 1.1f * L.cqw);
        const float indent = 0.9f * L.cqw;
        const float note_top = y;
        list->AddText(font, label_size, {L.right_x + indent, y}, Theme::GoldBronze, Tr("Note"));
        y += label_size * 1.35f;
        y = WrapText(list, text_font, note_size, {L.right_x + indent, y}, std::max(60.0f, L.right_w - indent),
                     IM_COL32(180, 168, 146, 255), Tr(entry.note));
        list->AddLine({L.right_x, note_top}, {L.right_x, y - note_size * 0.35f}, Fade(Theme::GoldBronze, 0.55f),
                      std::max(1.8f, 0.12f * L.cqw));
    }
    y += body * 0.6f;
    WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted,
             Tr("Cheats and patches apply as soon as you change them, and stay as you left them for the next launch."));
}

bool Screen::ToolAvailable(Act action) const {
    return (action != Act::Import || from_title) && (action != Act::Compile || !compile_scheduled);
}

Act Screen::DrawToolPane(const Layout& L, ImDrawList* list, ImFont* font, const Tool& tool) {
    const bool available = ToolAvailable(tool.action);
    auto* text_font = UI::g_font_body ? UI::g_font_body : font;
    const float body = std::max(17.0f, 1.24f * L.cqw);
    float y = DrawPaneTitle(L, list, font, Tr(tool.name));
    y = WrapText(list, text_font, body, {L.right_x, y}, L.right_w, Theme::TextMuted, Tr(tool.text));

    const float gap = body * 0.8f;
    y += gap;
    list->AddLine({L.right_x, y}, {L.right_edge, y}, Fade(Theme::GoldBronze, 0.23f), S);
    y += gap;

    const char* label = Tr(tool.action == Act::Compile && compile_scheduled ? "Compilation scheduled" : tool.button);
    float size = std::max(16.0f, 1.15f * L.cqw);
    const float padding = 13.0f * S, height = 2.3f * size;
    const float width = font->CalcTextSizeA(size, FLT_MAX, 0.0f, label).x;
    const ImRect button{{L.right_x, y}, {L.right_x + std::min(L.right_w, width + padding * 2.0f), y + height}};
    const ImGuiID id = GetID("##ToolAction");
    bool hovered = false, held = false, pressed = false;
    if (available && ItemAdd(button, id, nullptr, ImGuiItemFlags_NoNav))
        pressed = ButtonBehavior(button, id, &hovered, &held, ImGuiButtonFlags_NoNavFocus);
    list->AddRectFilled(button.Min, button.Max, available ? (hovered || held ? Theme::BloodMid : Theme::BloodDeep) : Theme::BloodTrenchMid, 2.0f * S);
    list->AddRect(button.Min, button.Max, Fade(Theme::GoldBronze, available ? 0.75f : 0.32f), 2.0f * S);
    if (width > button.GetWidth() - padding * 2.0f) size *= std::max(1.0f, button.GetWidth() - padding * 2.0f) / width;
    list->AddText(font, size, {button.Min.x + padding, button.Min.y + (height - size) * 0.5f},
                  available ? Theme::GoldLight : Theme::TextMuted, label);

    const char* note = tool.action == Act::Import && !available ? "Available from the title menu." :
                       tool_error == tool.action ? "Could not complete the action. Try again." : nullptr;
    if (note) WrapText(list, text_font, body, {L.right_x, button.Max.y + gap}, L.right_w, Theme::TextMuted, Tr(note));
    return pressed && armed ? tool.action : Act::None;
}

// Omega, title and tabs, with shoulder buttons or Page Up and Page Down.
void Screen::DrawHeader(const Layout& L, ImDrawList* list, ImFont* font) {
    const float omega_r = std::max(16.0f, 1.4f * L.cqw), cy = L.pad_y + omega_r;
    const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(GetTime()) * 2.1f);
    UI::DrawOmegaSymbol(list, {L.pad_x + omega_r, cy}, omega_r, Theme::GoldBronze, pulse, true);

    const float size = std::max(22.0f, 2.0f * L.cqw), x = L.pad_x + omega_r * 2.0f + 1.2f * L.cqw;
    const auto* title = "ReVulkan";
    const char* names[tab_count];
    for (int i = 0; i < tab_count; ++i) names[i] = Tr(pages[i].name);
    const float base_tab_size = std::max(16.0f, 1.5f * L.cqw);
    const float base_glyph_h = base_tab_size * 1.3f, base_cap_h = base_glyph_h * 0.85f;
    // The shoulder buttons that switch the tabs, or Page Up and Page Down.
    const bool pad = ImGui::Core::GamepadPrompts();
    const char* page_up = Tr("PG UP");
    const char* page_down = Tr("PG DN");
    const float base_shoulder = pad ? UI::PadGlyphWidth(Glyph::L1, base_glyph_h)
        : std::max(UI::KeyCapWidth(page_up, base_cap_h, font), UI::KeyCapWidth(page_down, base_cap_h, font));
    float widths[tab_count]{};
    const float base_gap = base_tab_size * 0.75f, base_between = base_tab_size * 1.2f;
    float nav_width = base_shoulder * 2.0f + base_gap * 2.0f + base_between * (tab_count - 1);
    for (int i = 0; i < tab_count; ++i) {
        widths[i] = font->CalcTextSizeA(base_tab_size, FLT_MAX, 0.0f, names[i]).x;
        nav_width += widths[i];
    }
    const float title_width = font->CalcTextSizeA(size, FLT_MAX, 0.0f, title).x;
    const float scale = std::min(1.0f, std::max(1.0f, L.right_edge - x) / (title_width + base_gap + nav_width));
    const float tab_size = base_tab_size * scale, glyph_h = base_glyph_h * scale, cap_h = base_cap_h * scale;
    const float gap = base_gap * scale, between = base_between * scale, shoulder = base_shoulder * scale;
    const auto shoulder_glyph = [&](float x, bool next) {
        if (pad) UI::DrawPadGlyph(list, {x, cy}, glyph_h, next ? Glyph::R1 : Glyph::L1);
        else UI::DrawKeyCap(list, {x, cy}, cap_h, next ? page_down : page_up, font);
    };
    float at = L.right_edge - nav_width * scale;
    const float fitted = size * scale;
    ShadowText(list, font, fitted, {x, cy - fitted * 0.5f}, Theme::GoldLight, title);
    shoulder_glyph(at + shoulder * 0.5f, false);
    at += shoulder + gap;
    for (int i = 0; i < tab_count; ++i) {
        const bool active = tab == i;
        if (active) ShadowText(list, font, tab_size, {at, cy - tab_size * 0.5f}, Theme::GoldLight, names[i]);
        else list->AddText(font, tab_size, {at, cy - tab_size * 0.5f}, Theme::TextMuted, names[i]);
        const float width = widths[i] * scale;
        if (active) list->AddLine({at, cy + tab_size * 0.62f}, {at + width, cy + tab_size * 0.62f}, Theme::GoldBronze, 2.0f);
        tab_rects[i] = ImRect{{at, cy - tab_size * 0.7f}, {at + width, cy + tab_size * 0.8f}};
        at += width + between;
    }
    shoulder_glyph(at - between + gap + shoulder * 0.5f, true);

    const float meander_y = L.pad_y + 3.4f * L.cqw;
    UI::DrawGreekMeander(list, {L.pad_x, meander_y}, L.right_edge - L.pad_x, std::max(10.0f, 1.15f * L.cqw), Theme::GoldBronze, 1.8f);
}

// The buttons that work now, from the right edge inwards; while a button is awaited, what to press instead. Returns the
// action of the one clicked.
Act Screen::DrawFooter(const Layout& L, ImDrawList* list, ImFont* font) {
    const float radius = std::max(11.0f, 0.95f * L.cqw), size = std::max(15.0f, 1.06f * L.cqw);
    if (capturing >= 0) {
        const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(GetTime()) * 7.5f);
        const std::string message = fmt::format(fmt::runtime(Tr("Press a button or key for {} · Esc cancels")), Tr(actions[capturing].name));
        list->AddText(font, size, {L.pad_x, L.footer_y - size * 0.55f}, Fade(Theme::GoldLight, 0.55f + 0.45f * pulse), message.c_str());
        return Act::None;
    }
    Hint hints[3];
    int count = 0;
    const Item* item = Focused();
    if (!item) {
        hints[count++] = {UI::PS4Symbol::Cross, Tr("Reassign"), Act::Reassign};
        hints[count++] = {UI::PS4Symbol::Triangle, Tr("Reset to defaults"), Act::Reset};
    } else if (item->kind == Kind::Setting) {
        if (!Locked(Setting(item->id))) hints[count++] = {UI::PS4Symbol::Cross, Tr("Adjust"), Act::Adjust, true};
    } else if (item->kind == Kind::Sharpness) {
        hints[count++] = {UI::PS4Symbol::Cross, Tr("Adjust"), Act::Adjust, true};
    } else if (item->kind == Kind::FpsCounter) {
        hints[count++] = {UI::PS4Symbol::Cross, Tr("Toggle"), Act::Toggle};
    } else if (item->kind == Kind::Extra) {
        if (ExtraOf(item->id).slider) hints[count++] = {UI::PS4Symbol::Cross, Tr("Adjust"), Act::Adjust, true};
        else hints[count++] = {UI::PS4Symbol::Cross, Tr("Toggle"), Act::Toggle};
        hints[count++] = {UI::PS4Symbol::Triangle, Tr("Reset all"), Act::ResetCheats};
    }
    hints[count++] = {UI::PS4Symbol::Circle, Tr("Back"), Act::Close};

    const bool pad = ImGui::Core::GamepadPrompts();
    if (!pad) {
        const char* keys = "↑ / ↓ · W / S";
        const float height = radius * 1.7f;
        UI::DrawKeyCap(list, {L.pad_x + UI::KeyCapWidth(keys, height, font) * 0.5f, L.footer_y}, height, keys, font);
    }
    const auto glyph_w = [&](const Hint& h) {
        if (h.dpad_horiz) return pad ? radius * 2.0f : UI::KeyCapWidth("← / →", radius * 1.7f, font);
        return UI::HintGlyphWidth(h.symbol, radius, font);
    };
    const auto hint_w = [&](const Hint& h) {
        return glyph_w(h) + (h.label && *h.label ? size * 0.55f + font->CalcTextSizeA(size, FLT_MAX, 0.0f, h.label).x : 0.0f);
    };

    ImRect rects[3];
    float right = L.right_edge;
    for (int i = count - 1; i >= 0; --i) {
        const Hint& h = hints[i];
        const float left = right - hint_w(h);
        if (!h.dpad_horiz) {
            UI::DrawHint(list, left, L.footer_y, radius, h.symbol, h.label, font, size);
        } else {
            const float w = glyph_w(h);
            if (pad) UI::DrawDpadHorizontalGlyph(list, {left + radius, L.footer_y}, radius * 2.0f);
            else UI::DrawKeyCap(list, {left + w * 0.5f, L.footer_y}, radius * 1.7f, "← / →", font);
            if (h.label && *h.label) list->AddText(font, size, {left + w + size * 0.55f, L.footer_y - size * 0.55f}, Theme::GoldLight, h.label);
        }
        rects[i] = ImRect{{left, L.footer_y - radius}, {right, L.footer_y + radius}};
        right = left - size * 0.95f;
    }
    if (armed && IsMouseClicked(ImGuiMouseButton_Left)) {
        for (int i = 0; i < count; ++i)
            if (rects[i].Contains(GetIO().MousePos)) return hints[i].act;
    }
    return Act::None;
}

void Screen::Draw() {
    if (restart.exchange(false)) Start();
    if (closing) { // Keep the input that closed this screen from reaching the menu behind it.
        if (AnyInputHeld()) return;
        closing = false;
        ImGui::Core::ReleaseGamepadInputCapture();
        RemoveLayer(this);
        shown = false;
        return;
    }

    const ImGuiIO& io = GetIO();
    Layout L;
    L.cqw = std::min(io.DisplaySize.x / 100.0f, io.DisplaySize.y / 56.25f);
    S = std::max(0.6f, L.cqw / 19.2f);
    // The screen is laid out in 100 cqw of width; a wider display keeps that block centered.
    const float layout_w = std::min(io.DisplaySize.x, 100.0f * L.cqw), layout_x = (io.DisplaySize.x - layout_w) * 0.5f;
    L.pad_x = layout_x + 5.5f * L.cqw;
    L.right_edge = layout_x + layout_w - 5.5f * L.cqw;
    L.pad_y = 3.5f * L.cqw;
    L.grid_top = L.pad_y + 3.4f * L.cqw + std::max(10.0f, 1.15f * L.cqw) + 1.6f * L.cqw;
    L.grid_h = io.DisplaySize.y - L.grid_top - 4.2f * L.cqw;
    L.left_w = 55.0f * L.cqw;
    L.right_x = L.pad_x + L.left_w + 3.2f * L.cqw;
    L.right_w = L.right_edge - L.right_x;
    L.footer_y = io.DisplaySize.y - 2.8f * L.cqw;

    SetNextWindowPos({0, 0});
    SetNextWindowSize(io.DisplaySize);
    SetNextWindowCollapsed(false);
    if (first || !io.NavActive) SetNextWindowFocus();
    first = false;
    PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    PushStyleColor(ImGuiCol_WindowBg, IM_COL32(0, 0, 0, 0));
    if (!IsMouseDown(ImGuiMouseButton_Left)) dragging_slider = false;

    Act act = Act::None;
    if (Begin("ReVulkan##Options", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus)) {
        auto* list = GetWindowDrawList();
        auto* font = UI::g_font_cinzel ? UI::g_font_cinzel : GetFont();
        UI::DrawBasaltBackground(list, {0, 0}, io.DisplaySize);
        MoveKeyboardFocus();
        DrawHeader(L, list, font);
        act = DrawPage(L, list, font);
        if (const Act footer = DrawFooter(L, list, font); footer != Act::None) act = footer;
    }
    End();
    PopStyleColor();
    PopStyleVar(2);

    if (box_click) activated = -1, box_click = IsMouseDown(ImGuiMouseButton_Left);
    // The press that opened the screen must not answer it: input counts once the pad has been let go.
    if (!armed) {
        armed = !AnyPadButtonHeld() && !IsKeyDown(ImGuiKey_Enter) && !IsKeyDown(ImGuiKey_Space);
        activated = -1;
        return;
    }
    // While an input is awaited, and until what ended it is let go, it belongs to the capture: the list's own navigation, the
    // activation of a row and the close of the screen all stay quiet.
    if (capturing >= 0 || swallow) {
        NavMoveRequestCancel();
        activated = -1;
        if (capturing < 0) {
            swallow = AnyInputHeld();
            return;
        }
        const auto finish = [&] { capturing = -1, swallow = true; };
        if (IsKeyPressed(ImGuiKey_Escape, false)) { // the mouse buttons can be bound, so only Escape cancels
            finish();
            return;
        }
        for (const PadInput& input : pad_inputs) {
            if (!IsKeyPressed(input.key, false)) continue;
            // An input another action has takes the one this action leaves, so the two swap instead of both firing.
            const auto effective = [&](int k) { return bound[k].empty() ? std::string(actions[k].fallback) : bound[k]; };
            const std::string previous = effective(capturing);
            for (int k = 0; k < action_count; ++k)
                if (k != capturing && !previous.empty() && effective(k) == input.token) Bind(k, previous);
            Bind(capturing, input.token);
            finish();
            return;
        }
        for (const KeyInput& input : KeyInputs()) {
            if (input.mouse >= 0 ? !IsMouseClicked(input.mouse) : !IsKeyPressed(input.key, false)) continue;
            BindKey(capturing, input.token);
            finish();
            return;
        }
        return;
    }

    if (IsMouseClicked(ImGuiMouseButton_Left)) {
        for (int i = 0; i < tab_count; ++i)
            if (tab_rects[i].Contains(io.MousePos) && tab != i) tab = i, pin = true, dragging_slider = false;
    }
    const bool confirm = IsKeyPressed(ImGuiKey_GamepadFaceDown, false) || IsKeyPressed(ImGuiKey_Enter, false) ||
                         IsKeyPressed(ImGuiKey_KeypadEnter, false) || IsKeyPressed(ImGuiKey_Space, false);
    const bool triangle = IsKeyPressed(ImGuiKey_GamepadFaceUp, false) || IsKeyPressed(ImGuiKey_Insert, false);
    const Item* item = Focused();
    if (IsKeyPressed(ImGuiKey_GamepadFaceRight, false) || IsKeyPressed(ImGuiKey_Escape, false) || IsKeyPressed(ImGuiKey_F1, false)) act = Act::Close; // no repeat: holding Escape after a cancelled capture must not close
    else if (IsKeyPressed(ImGuiKey_GamepadL1, false) || IsKeyPressed(ImGuiKey_PageUp, false)) act = Act::PrevTab;
    else if (IsKeyPressed(ImGuiKey_GamepadR1, false) || IsKeyPressed(ImGuiKey_PageDown, false)) act = Act::NextTab;
    else if (!item) {
        if (triangle) act = Act::Reset;
        else if (act == Act::None && (activated >= 0 || confirm)) act = Act::Reassign;
    } else if (item->kind == Kind::Tool) {
        if (act == Act::None && confirm && ToolAvailable(tools[item->id].action)) act = tools[item->id].action;
    } else if (item->kind == Kind::Extra && triangle) {
        act = Act::ResetCheats;
    } else if (act == Act::None) {
        if (IsKeyDown(ImGuiKey_LeftArrow) || IsKeyDown(ImGuiKey_RightArrow) || IsKeyDown(ImGuiKey_GamepadDpadLeft) ||
            IsKeyDown(ImGuiKey_GamepadDpadRight)) NavMoveRequestCancel();
        const bool repeat = item->kind == Kind::Sharpness || (item->kind == Kind::Extra && ExtraOf(item->id).slider);
        const bool left = IsKeyPressed(ImGuiKey_LeftArrow, repeat) || IsKeyPressed(ImGuiKey_A, repeat) ||
                          IsKeyPressed(ImGuiKey_GamepadDpadLeft, repeat);
        const bool right = IsKeyPressed(ImGuiKey_RightArrow, repeat) || IsKeyPressed(ImGuiKey_D, repeat) ||
                           IsKeyPressed(ImGuiKey_GamepadDpadRight, repeat);
        if (left || right) Adjust(*item, right);
        else if (activated >= 0 || confirm) Activate(*item);
    }
    activated = -1;

    switch (act) {
    case Act::Close:
        SaveLive();
        if (from_title && values != boot_values && !Window::RequestSettingsRestart(Selected())) Log("Cannot request settings restart");
        closing = true;
        break;
    case Act::PrevTab: case Act::NextTab: {
        const int next = std::clamp(tab + (act == Act::NextTab ? 1 : -1), 0, tab_count - 1);
        if (next != tab) tab = next, pin = true, dragging_slider = false;
        break;
    }
    case Act::Reassign: capturing = focus[tab]; break;
    case Act::Reset: Reset(focus[tab]); break;
    case Act::Toggle: case Act::Adjust:
        if (const Item* focused = Focused()) Activate(*focused);
        break;
    case Act::ResetCheats: ResetCheats(); break;
    case Act::Compile:
        compile_scheduled = ScheduleAotBuild();
        tool_error = compile_scheduled ? Act::None : act;
        break;
    case Act::Import: case Act::ResetSettings:
        SaveLive();
        // The import restarts the game: the options changed here go to config.cfg first, or they would be lost.
        if (act == Act::Import && values != boot_values) {
            try {
                SaveMenuConfig(PortDirectory() / PortDir::Settings / "config.cfg", Selected());
            } catch (const std::exception& error) {
                Log(fmt::format("Cannot save the settings before the import: {}", error.what()));
                tool_error = act;
                break;
            }
        }
        if (act == Act::Import ? Window::RequestSaveImport() : Window::RequestResetSettings()) closing = true;
        else tool_error = act;
        break;
    case Act::None: break;
    }
}
} // namespace

void Configure(const Config& config) { screen.Configure(config); }
bool Open() { return screen.Open(); }
} // namespace Gow3::ControlsUi
