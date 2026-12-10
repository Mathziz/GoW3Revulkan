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

struct SettingInfo { const char* name; const char* text; std::span<const char* const> values; };
inline constexpr SettingInfo settings[]{
    {"Resolution", "The resolution the game renders at. 1080p is the original. Higher looks sharper and needs more GPU power and video memory.", resolution_values},
    {"Frame Rate", "The game keeps its normal speed at every rate. Higher rates need more CPU and GPU power. 40 FPS suits a 120 Hz or 240 Hz display, or VRR.", fps_values},
    {"Display Mode", "Windowed: a resizable window. Borderless: full screen at the desktop's resolution and refresh rate. Exclusive: full screen, switching the display to the game's resolution and frame rate, or the closest it supports.", display_values},
    {"VRR", "For G-SYNC and FreeSync displays. The display runs at its highest refresh rate and follows the game, so drops below the selected FPS stay smooth. Full screen only.", on_off_values},
    {"VSync", "FIFO: no tearing, more input lag. Mailbox: no tearing, less lag, more GPU work. Off: least lag, may tear.", vsync_values},
    {"NVIDIA Reflex", "Lowers input lag when the GPU is the limit, at a small cost in FPS and frame pacing. Requires a compatible NVIDIA GPU and driver.", on_off_values},
    {"MSAA", "Smooths jagged edges. 2x is the original. 4x is smoother and needs more GPU power and video memory.", msaa_values},
    {"Texture Filtering", "Trilinear is the original. 4x to 16x anisotropic keeps textures sharp at steep angles, at a small GPU cost.", filtering_values},
    {"Post Effects", "FXAA is the lightest and softens textures a little. CMAA2 keeps textures sharper. GoW3 AA, made for this game, smooths only the edges of its geometry, found in its depth: textures, subtitles and HUD stay sharp. x2 smooths those edges more strongly; x4 also draws the scene with 4x MSAA, which needs more GPU power and video memory.", post_values},
    {"Scaler", "How the image is resized to your display. Bilinear is the fastest. FSR 1 (enlarging) and Lanczos 2 (shrinking) keep more detail.", scaler_values},
    {"Shadows", "High is the original. Medium and Low draw the shadow maps at 1536 and 1024 instead of 2048: faster, with softer edges. Off removes the sun's shadows, the largest GPU saving.", shadow_values},
    {"Skip Opening Logos", "Starts the game at the title menu.", on_off_values},
    {"Skip Videos with X", "Press Cross to skip any video or cutscene.", on_off_values},
    {"4K Cinematics", "Plays your own 4K versions of the cinematics: files with the original names (OPENINGINT.BSF, for example) in the EXEC/CINEMATICS/4K folder. The others play as they are.", on_off_values},
    {"Button Icons", "The game's own prompts: tutorials, move list and quick-time events. Keyboard shows the keys and mouse buttons of your controls. Auto does so when no gamepad is connected at startup.", icon_values},
    {"Shader Mechanism", "AOT prepares the shaders before you play, so stutter is rare. JIT translates each shader when it first appears, which can stutter.", mechanism_values},
    {"Shader Recompilation", "How shaders are translated during gameplay. Async: no stutter, but an object can appear a moment late. Sync: nothing appears late, but a hitch is possible.", compilation_values},
    {"Lazy AOT", "On: the first shader preparation is split over up to four launches. Off: it is done in one.", on_off_values},
};
static_assert(std::size(settings) == kSettingCount);

using Values = std::array<u32, kSettingCount>;

Values ValuesOf(const Config& config);
void Apply(const Values& values, Config& config);
// Why the option cannot change now, or nullptr: the boot options change only from the title menu.
const char* Locked(Setting setting, const Values& values, bool from_title);
// The next or previous value, wrapping around.
void Step(Setting setting, bool forward, Values& values);

struct ExtraItem {
    const char* section;
    const char* name;
    bool slider;
    Extras::Toggle toggle;
    const char* meta_key;
    const char* meta_val;
    const char* p1;
    const char* p2;
    const char* note;
};
inline constexpr ExtraItem extras[]{
    {
        "Controller", "Vibration", true, Extras::Toggle::Count, nullptr, nullptr,
        "Strength of the controller's vibration. 100% is the game's own.",
        "0% turns it off.",
        nullptr,
    },
    {
        "Cheats", "Infinite Health", false, Extras::Toggle::InfiniteHealth, "Author", "Celogamez",
        "Kratos's health stays full, whatever hits him. Enemies are not affected.",
        nullptr,
        "Turning it off does not take back health that was already refilled.",
    },
    {
        "Cheats", "Infinite Magic", false, Extras::Toggle::InfiniteMagic, "Author", "Celogamez",
        "The magic meter stays full, so magic attacks can be used back to back.",
        nullptr,
        nullptr,
    },
    {
        "Cheats", "Infinite Item Meter", false, Extras::Toggle::InfiniteItem, "Author", "Celogamez",
        "The item meter stays full: the Bow of Apollo, the Head of Helios and the Boots of Hermes never run dry.",
        nullptr,
        nullptr,
    },
    {
        "Cheats", "Infinite Rage of Sparta", false, Extras::Toggle::InfiniteRage, "Author", "Celogamez",
        "The Rage of Sparta meter stays full, so the Blade of Olympus can be drawn at any time.",
        nullptr,
        nullptr,
    },
    {
        "Cheats", "Max Red Orbs", false, Extras::Toggle::MaxRedOrbs, "Author", "Celogamez",
        "Red orbs stay at the maximum, so every weapon and magic upgrade can be bought.",
        nullptr,
        "Turning it off keeps the orbs you have at that moment.",
    },
    {
        "Cheats", "Infinite Double Jumps", false, Extras::Toggle::InfiniteDoubleJumps, "Author", "SpartanPort",
        "Kratos can jump again in the air as many times as you like, without landing.",
        nullptr,
        "Some gaps can be flown over. Turn it off if a scripted jump behaves oddly.",
    },
    {
        "Cheats", "Unlock Chaos Difficulty", false, Extras::Toggle::UnlockChaos, "Author", "SpartanPort",
        "Chaos, the hardest difficulty, can be chosen in New Game without finishing the game first.",
        nullptr,
        "Turn it on before New Game. It does not change the difficulty of an existing save.",
    },
    {
        "Cheats", "Automatic QTE", false, Extras::Toggle::AutoQte, "Author", "SpartanPort",
        "Quick-time prompts answer themselves: single presses, repeated presses, holds and stick rotations.",
        nullptr,
        nullptr,
    },
    {
        "Visual", "Remove Motion Blur", false, Extras::Toggle::RemoveMotionBlur, "Research", "SpartanPort",
        "Removes the blur the game adds to the camera and to fast-moving objects, so the image stays sharp in motion.",
        "Slightly lighter on the GPU.",
        nullptr,
    },
    {
        "Visual", "Remove Depth of Field", false, Extras::Toggle::RemoveDofSpartan, "Research", "SpartanPort",
        "Removes the background blur of cutscenes and close camera shots at the renderer level, keeping the whole picture sharp.",
        nullptr,
        nullptr,
    },
};
// `toggle` is an Extras::Toggle; Count is the vibration.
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
