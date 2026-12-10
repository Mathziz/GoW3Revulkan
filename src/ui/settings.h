// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <array>
#include <span>
#include <string>

#include "main/config.h"
#include "patches/extras.h"

// The options the menus change, apart from how each menu draws them.
namespace Gow3::Settings {
// The options read at boot: a change restarts the game. Each value is an index into the option's `values`, in the order of
// its Config enum or list (config.h).
enum class Setting : u32 {
    Resolution, Fps, DisplayMode, Vrr, Vsync, Reflex, Msaa, Filtering, PostEffects, Scaler, Shadows,
    SkipIntro, SkipVideos, Cinematics4K, ButtonIcons, Mechanism, Recompilation, LazyAot, Count
};
inline constexpr size_t kSettingCount = size_t(Setting::Count);

inline constexpr const char* on_off_values[]{"Off", "On"};
inline constexpr const char* resolution_values[]{"480p", "720p", "1080p", "1440p", "1800p", "4K"};
inline constexpr const char* fps_values[]{"30 FPS", "40 FPS", "60 FPS", "120 FPS", "240 FPS", "480 FPS"};
inline constexpr const char* display_values[]{"Windowed", "Borderless", "Exclusive"};
inline constexpr const char* vsync_values[]{"FIFO", "Mailbox", "Off"};
inline constexpr const char* msaa_values[]{"Off", "2x", "4x"};
inline constexpr const char* filtering_values[]{"Trilinear", "4x", "8x", "16x"};
inline constexpr const char* post_values[]{"Off", "FXAA", "CMAA2", "GoW3 AA", "GoW3 AA x2", "GoW3 AA x4"};
inline constexpr const char* scaler_values[]{"Bilinear / Bilinear", "FSR 1 / Lanczos 2"};
inline constexpr const char* shadow_values[]{"Off", "Low", "Medium", "High"};
inline constexpr const char* icon_values[]{"Auto", "PlayStation", "Keyboard"};
inline constexpr const char* mechanism_values[]{"JIT", "AOT"};
inline constexpr const char* compilation_values[]{"Sync", "Async"};
static_assert(std::size(resolution_values) == Resolutions.size() && std::size(fps_values) == FrameRates.size());
static_assert(std::size(msaa_values) == MsaaLevels.size() && std::size(filtering_values) == AnisotropyLevels.size());

struct SettingInfo { const char* name; std::span<const char* const> values; };
inline constexpr SettingInfo settings[]{
    {"Resolution", resolution_values},
    {"Frame Rate", fps_values},
    {"Display Mode", display_values},
    {"VRR", on_off_values},
    {"VSync", vsync_values},
    {"NVIDIA Reflex", on_off_values},
    {"MSAA", msaa_values},
    {"Texture Filtering", filtering_values},
    {"Post Effects", post_values},
    {"Scaler", scaler_values},
    {"Shadows", shadow_values},
    {"Skip Opening Logos", on_off_values},
    {"Skip Videos with X", on_off_values},
    {"4K Cinematics", on_off_values},
    {"Button Icons", icon_values},
    {"Shader Mechanism", mechanism_values},
    {"Shader Recompilation", compilation_values},
    {"Lazy AOT", on_off_values},
};
static_assert(std::size(settings) == kSettingCount);

using Values = std::array<u32, kSettingCount>;

Values ValuesOf(const Config& config);
void Apply(const Values& values, Config& config);
// Why the option cannot change now, or nullptr: the boot options change only from the title menu.
const char* Locked(Setting setting, const Values& values, bool from_title);
// The next or previous value, wrapping around.
void Step(Setting setting, bool forward, Values& values);

struct ExtraItem { const char* name; Extras::Toggle toggle; };
inline constexpr ExtraItem extras[]{
    {"Infinite Health", Extras::Toggle::InfiniteHealth},
    {"Infinite Magic", Extras::Toggle::InfiniteMagic},
    {"Infinite Item Meter", Extras::Toggle::InfiniteItem},
    {"Infinite Rage of Sparta", Extras::Toggle::InfiniteRage},
    {"Max Red Orbs", Extras::Toggle::MaxRedOrbs},
    {"Infinite Double Jumps", Extras::Toggle::InfiniteDoubleJumps},
    {"Unlock Chaos Difficulty", Extras::Toggle::UnlockChaos},
    {"Automatic QTE", Extras::Toggle::AutoQte},
    {"Remove Motion Blur", Extras::Toggle::RemoveMotionBlur},
    {"Remove Depth of Field", Extras::Toggle::RemoveDofSpartan},
};
const ExtraItem& ExtraOf(u32 toggle);

// The percentages (vibration, sharpening) move by this much.
inline constexpr u32 kSliderStep = 10;
u32 Stepped(u32 value, bool up);
u32 Cycled(u32 value); // Cross alone walks the whole range

// The counter belongs to the window's thread: it switches (and saves the choice) as F10 does.
void ToggleFpsCounter();

// The page the pause options' PC Settings row opens, drawn with the game's own list (src/patches/hooks.cpp). Row 0 picks
// the category, the rows below are its options. Only the game's script thread calls these.
namespace Page {
inline constexpr u32 kRows = 8;
// The boot configuration; before the game runs.
void Configure(const Config& config);
// The options start from the boot configuration; the boot options change only when the options were opened from the title.
void Enter(bool from_title);
// From the title, a changed boot option restarts the game with it.
void Leave();
bool Selectable(u32 row);
// Empty past the category's options.
std::string Label(u32 row);
std::string Value(u32 row);
// `cycle`: Cross walks a percentage around instead of stopping at 100%. The options that apply at once are saved here.
void Step(u32 row, bool forward, bool cycle);
} // namespace Page
} // namespace Gow3::Settings
