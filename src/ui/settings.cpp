// SPDX-License-Identifier: GPL-2.0-or-later
#include "settings.h"

#include <algorithm>
#include <array>
#include <format>
#include <span>

#include "gpu/device.h"
#include "input/input_handler.h"
#include "main/config.h"
#include "main/host.h"
#include "patches/extras.h"
#include "present/fps_overlay.h"
#include "present/presenter.h"
#include "present/window.h"
#include "ui/translation.h"

namespace Gow3::Settings {
namespace {
// The options read at boot: a change restarts the game. Each value is an index into the option's `values`, in the order of
// its Config enum or list (config.h).
enum class Setting : u32 {
    Resolution, Fps, DisplayMode, Vrr, Vsync, Reflex, Msaa, Filtering, PostEffects, Scaler, Shadows,
    SkipIntro, SkipVideos, Cinematics4K, ButtonIcons, Mechanism, Recompilation, LazyAot, Count
};
constexpr size_t kSettingCount = size_t(Setting::Count);

constexpr const char* on_off_values[]{"Off", "On"};
constexpr const char* resolution_values[]{"480p", "720p", "1080p", "1440p", "1800p", "4K"};
constexpr const char* fps_values[]{"30 FPS", "40 FPS", "60 FPS", "120 FPS", "240 FPS", "480 FPS"};
constexpr const char* display_values[]{"Windowed", "Borderless", "Exclusive"};
constexpr const char* vsync_values[]{"FIFO", "Mailbox", "Off"};
constexpr const char* msaa_values[]{"Off", "2x", "4x"};
constexpr const char* filtering_values[]{"Trilinear", "4x", "8x", "16x"};
constexpr const char* post_values[]{"Off", "FXAA", "CMAA2", "GoW3 AA", "GoW3 AA x2", "GoW3 AA x4"};
constexpr const char* scaler_values[]{"Bilinear / Bilinear", "FSR 1 / Lanczos 2"};
constexpr const char* shadow_values[]{"Off", "Low", "Medium", "High"};
constexpr const char* icon_values[]{"Auto", "PlayStation", "Keyboard"};
constexpr const char* mechanism_values[]{"JIT", "AOT"};
constexpr const char* compilation_values[]{"Sync", "Async"};
static_assert(std::size(resolution_values) == Resolutions.size() && std::size(fps_values) == FrameRates.size());
static_assert(std::size(msaa_values) == MsaaLevels.size() && std::size(filtering_values) == AnisotropyLevels.size());
static_assert(std::size(display_values) == size_t(DisplayMode::Fullscreen) + 1 && std::size(vsync_values) == size_t(VSync::Off) + 1);
static_assert(std::size(post_values) == size_t(AntiAliasing::Gow3x4) + 1 && std::size(shadow_values) == size_t(ShadowQuality::High) + 1);
static_assert(std::size(scaler_values) == size_t(ScalingFilter::Fsr1) + 1 && std::size(compilation_values) == size_t(ShaderRecompilation::Async) + 1);
static_assert(std::size(mechanism_values) == size_t(ShaderMechanism::Aot) + 1 && std::size(icon_values) == size_t(ButtonIcons::Keyboard) + 1);

struct SettingInfo { const char* name; std::span<const char* const> values; };
constexpr SettingInfo settings[]{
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

struct ExtraItem { const char* name; Extras::Toggle toggle; };
constexpr ExtraItem extras[]{
    {"Infinite Health", Extras::Toggle::InfiniteHealth},
    {"Infinite Magic", Extras::Toggle::InfiniteMagic},
    {"Infinite Item Meter", Extras::Toggle::InfiniteItem},
    {"Infinite Rage of Sparta", Extras::Toggle::InfiniteRage},
    {"Max Red Orbs", Extras::Toggle::MaxRedOrbs},
    {"Infinite Double Jumps", Extras::Toggle::InfiniteDoubleJumps},
    {"Unlock Chaos Difficulty", Extras::Toggle::UnlockChaos},
    {"Automatic QTE", Extras::Toggle::AutoQte},
    {"Motion Blur", Extras::Toggle::RemoveMotionBlur},
    {"Depth of Field", Extras::Toggle::RemoveDofSpartan},
    {"Reduced Effects", Extras::Toggle::ReducedEffects},
};

// The percentages (vibration, sharpening) move by this much.
constexpr u32 kSliderStep = 10;

Values ValuesOf(const Config& config) {
    Values values{};
    const auto set = [&](Setting setting, auto value) { values[size_t(setting)] = u32(value); };
    set(Setting::Resolution, config.resolution);
    set(Setting::Fps, std::ranges::find(FrameRates, config.fps, &FrameRate::nominal) - FrameRates.begin());
    set(Setting::DisplayMode, config.display_mode);
    set(Setting::Vrr, config.vrr);
    set(Setting::Vsync, config.vsync);
    set(Setting::Reflex, config.nvidia_reflex);
    set(Setting::Msaa, std::ranges::find(MsaaLevels, config.msaa) - MsaaLevels.begin());
    set(Setting::Filtering, std::ranges::find(AnisotropyLevels, config.anisotropy) - AnisotropyLevels.begin());
    set(Setting::PostEffects, config.anti_aliasing);
    set(Setting::Scaler, config.scaling_filter);
    set(Setting::Shadows, config.shadows);
    set(Setting::SkipIntro, config.skip_intro);
    set(Setting::SkipVideos, config.skip_videos);
    set(Setting::Cinematics4K, config.cinematics_4k);
    set(Setting::ButtonIcons, config.button_icons);
    set(Setting::Mechanism, config.shader_mechanism);
    set(Setting::Recompilation, config.shader_recompilation);
    set(Setting::LazyAot, config.lazy_aot);
    return values;
}

void Apply(const Values& values, Config& config) {
    const auto get = [&](Setting setting) { return values[size_t(setting)]; };
    config.resolution = get(Setting::Resolution);
    config.fps = FrameRates[get(Setting::Fps)].nominal;
    config.display_mode = Gow3::DisplayMode(get(Setting::DisplayMode));
    config.vrr = get(Setting::Vrr);
    config.vsync = VSync(get(Setting::Vsync));
    config.nvidia_reflex = get(Setting::Reflex);
    config.msaa = MsaaLevels[get(Setting::Msaa)];
    config.anisotropy = AnisotropyLevels[get(Setting::Filtering)];
    config.anti_aliasing = AntiAliasing(get(Setting::PostEffects));
    config.scaling_filter = ScalingFilter(get(Setting::Scaler));
    config.shadows = ShadowQuality(get(Setting::Shadows));
    config.skip_intro = get(Setting::SkipIntro);
    config.skip_videos = get(Setting::SkipVideos);
    config.cinematics_4k = get(Setting::Cinematics4K);
    config.button_icons = Gow3::ButtonIcons(get(Setting::ButtonIcons));
    config.shader_mechanism = ShaderMechanism(get(Setting::Mechanism));
    config.shader_recompilation = ShaderRecompilation(get(Setting::Recompilation));
    config.lazy_aot = get(Setting::LazyAot);
}

// Why the option cannot change now, or nullptr: the boot options change only from the title menu.
const char* Locked(Setting setting, const Values& values, bool from_title) {
    const auto value = [&](Setting other) { return values[size_t(other)]; };
    if (!from_title) return "Can only be changed from the title menu.";
    if (setting == Setting::Reflex && !Vulkan::Get().reflex) return "Unavailable";
    if (setting == Setting::Vrr && value(Setting::DisplayMode) == u32(Gow3::DisplayMode::Windowed)) return "Full Screen only";
    if (setting == Setting::LazyAot && value(Setting::Mechanism) != u32(ShaderMechanism::Aot)) return "AOT only";
    return nullptr;
}

// The next or previous value, wrapping around.
void Step(Setting setting, bool forward, Values& values) {
    const u32 count = u32(settings[size_t(setting)].values.size());
    u32& value = values[size_t(setting)];
    value = (value + (forward ? 1 : count - 1)) % count;
}

const ExtraItem& ExtraOf(u32 toggle) { return *std::ranges::find(extras, Extras::Toggle(toggle), &ExtraItem::toggle); }

u32 Stepped(u32 value, bool up) { return up ? std::min(100u, value + kSliderStep) : value >= kSliderStep ? value - kSliderStep : 0u; }
u32 Cycled(u32 value) { return value >= 100u ? 0u : std::min(100u, value + kSliderStep); } // Cross alone walks the whole range

// The counter belongs to the window's thread: it switches (and saves the choice) as F10 does.
void ToggleFpsCounter() {
    SDL_Event event{};
    event.type = SDL_EVENT_TOGGLE_SIMPLE_FPS;
    if (!SDL_PushEvent(&event)) Log("Cannot switch the frame rate counter");
}
} // namespace

namespace Page {
namespace {
// Effect: a switch whose On means the effect is drawn; the toggle behind it (and config.cfg) still says "remove".
// Brightness: the row that opens the game's own brightness and screen position menu.
enum class Kind : u8 { Setting, Extra, Effect, Vibration, Sharpness, FpsCounter, Brightness };
struct Item { Kind kind; u32 id; };
constexpr Item Option(Setting setting) { return {Kind::Setting, u32(setting)}; }
constexpr Item Cheat(Extras::Toggle toggle) { return {Kind::Extra, u32(toggle)}; }
constexpr Item Effect(Extras::Toggle toggle) { return {Kind::Effect, u32(toggle)}; }

using Extras::Toggle;
constexpr Item display[]{
    {Kind::Brightness, 0}, Option(Setting::Resolution), Option(Setting::Fps), Option(Setting::DisplayMode),
    Option(Setting::Vrr), Option(Setting::Vsync), Option(Setting::Reflex), {Kind::FpsCounter, 0},
};
constexpr Item image[]{
    Option(Setting::Msaa), Option(Setting::Filtering), Option(Setting::PostEffects), Option(Setting::Scaler),
    {Kind::Sharpness, 0}, Option(Setting::Shadows),
};
constexpr Item effects[]{Effect(Toggle::RemoveMotionBlur), Effect(Toggle::RemoveDofSpartan), Cheat(Toggle::ReducedEffects)};
constexpr Item controls[]{{Kind::Vibration, 0}, Option(Setting::ButtonIcons), Cheat(Toggle::AutoQte)};
constexpr Item cheats[]{
    Cheat(Toggle::InfiniteHealth), Cheat(Toggle::InfiniteMagic), Cheat(Toggle::InfiniteItem), Cheat(Toggle::InfiniteRage),
    Cheat(Toggle::MaxRedOrbs), Cheat(Toggle::InfiniteDoubleJumps), Cheat(Toggle::UnlockChaos),
};
constexpr Item other[]{
    Option(Setting::SkipIntro), Option(Setting::SkipVideos), Option(Setting::Cinematics4K),
    Option(Setting::Mechanism), Option(Setting::Recompilation), Option(Setting::LazyAot),
};
struct Category { const char* name; std::span<const Item> items; };
constexpr Category categories[]{
    {"Display", display}, {"Image", image}, {"Effects", effects}, {"Controls", controls}, {"Cheats", cheats}, {"Other", other},
};
// A page shows `count` categories starting at `first`; with more than one, row 0 picks the category.
struct PageInfo { const char* name; u32 first, count; };
constexpr PageInfo pages[kCount]{{"Display", 0, 1}, {"Graphics", 1, 2}, {"Extras", 3, 3}};
static_assert(std::ranges::all_of(pages, [](const PageInfo& info) {
    return std::ranges::all_of(std::span(categories).subspan(info.first, info.count),
                               [&](const Category& c) { return c.items.size() + (info.count > 1) <= kRows; });
}));

Config boot_config;
Values values{}, boot_values{};
bool from_title{}, fps_counter{};
u32 page{};
u32 chosen[kCount]{}; // the category of each page, kept between visits

u32 Offset() { return pages[page].count > 1; } // the category row
const Category& Shown() { return categories[pages[page].first + chosen[page]]; }

const Item* ItemAt(u32 row) {
    const auto items = Shown().items;
    return row >= Offset() && row - Offset() < items.size() ? &items[row - Offset()] : nullptr;
}

void SaveSharpness() {
    try {
        SaveConfigValue(PortDirectory() / PortDir::Settings / "config.cfg", "rcas_sharpness", std::to_string(Presenter::Sharpness()));
    } catch (const std::exception& error) {
        Log(std::format("Cannot save the sharpening: {}", error.what()));
    }
}
} // namespace

void Configure(const Config& config) { boot_config = config; }

void Enter(bool title, u32 index) {
    page = index;
    from_title = title;
    values = boot_values = ValuesOf(boot_config);
    fps_counter = FpsOverlay::Shown(); // the window's thread switches it later
}

void Leave() {
    if (!from_title || values == boot_values) return;
    Config config = boot_config;
    Apply(values, config);
    Extras::WriteToConfig(config);
    config.rcas_sharpness = Presenter::Sharpness();
    if (!Window::RequestSettingsRestart(config)) Log("Cannot request settings restart");
}

bool Selectable(u32 row) {
    if (Offset() && row == 0) return true;
    const Item* item = ItemAt(row);
    if (!item) return false;
    if (item->kind == Kind::Setting) return !Locked(Setting(item->id), values, from_title);
    return (item->kind != Kind::Extra && item->kind != Kind::Effect) || Extras::Available(Toggle(item->id));
}

bool IsLink(u32 row) {
    const Item* item = ItemAt(row);
    return item && item->kind == Kind::Brightness;
}

std::string Title() { return UI::Tr(pages[page].name); }

std::string Label(u32 row) {
    if (Offset() && row == 0) return UI::Tr("Category");
    const Item* item = ItemAt(row);
    if (!item) return {};
    const char* name = "FPS Counter";
    const char* reason = nullptr;
    switch (item->kind) {
    case Kind::Setting:
        name = settings[item->id].name;
        // The list has no room for the whole sentence Locked gives.
        reason = from_title ? Locked(Setting(item->id), values, true) : "Title menu only";
        break;
    case Kind::Extra:
    case Kind::Effect:
        name = ExtraOf(item->id).name;
        if (!Extras::Available(Toggle(item->id))) reason = "Unavailable";
        break;
    case Kind::Vibration: name = "Vibration"; break;
    case Kind::Sharpness: name = "RCAS Sharpening"; break;
    case Kind::Brightness: name = "Brightness and Position"; break;
    case Kind::FpsCounter: break;
    }
    return reason ? std::format("{} ({})", UI::Tr(name), UI::Tr(reason)) : std::string(UI::Tr(name));
}

std::string Value(u32 row) {
    if (Offset() && row == 0) return std::format("{} {}/{}", UI::Tr(Shown().name), chosen[page] + 1, pages[page].count);
    const Item* item = ItemAt(row);
    if (!item) return {};
    switch (item->kind) {
    case Kind::Setting: return UI::Tr(settings[item->id].values[values[item->id]]);
    case Kind::Extra: return UI::Tr(on_off_values[Extras::Available(Toggle(item->id)) && Extras::Enabled(Toggle(item->id))]);
    case Kind::Effect: return UI::Tr(on_off_values[Extras::Available(Toggle(item->id)) && !Extras::Enabled(Toggle(item->id))]);
    case Kind::Vibration: return std::format("{}%", Extras::Vibration());
    case Kind::Sharpness: return std::format("{}%", Presenter::Sharpness());
    case Kind::FpsCounter: return UI::Tr(on_off_values[fps_counter]);
    case Kind::Brightness: break;
    }
    return {};
}

void Step(u32 row, bool forward, bool cycle) {
    if (!Selectable(row)) return;
    if (Offset() && row == 0) {
        const u32 count = pages[page].count;
        chosen[page] = (chosen[page] + (forward ? 1 : count - 1)) % count;
        return;
    }
    const Item& item = *ItemAt(row);
    const auto percent = [&](u32 value) { return cycle ? Cycled(value) : Stepped(value, forward); };
    switch (item.kind) {
    case Kind::Setting: Settings::Step(Setting(item.id), forward, values); break;
    case Kind::Extra:
    case Kind::Effect:
        Extras::SetEnabled(Toggle(item.id), !Extras::Enabled(Toggle(item.id)));
        Extras::Save();
        break;
    case Kind::Vibration:
        if (const u32 value = percent(Extras::Vibration()); value != Extras::Vibration()) {
            Extras::SetVibration(value);
            Extras::Save();
        }
        break;
    case Kind::Sharpness:
        if (const u32 value = percent(Presenter::Sharpness()); value != Presenter::Sharpness()) {
            Presenter::SetSharpness(value);
            SaveSharpness();
        }
        break;
    case Kind::FpsCounter:
        fps_counter = !fps_counter;
        ToggleFpsCounter();
        break;
    case Kind::Brightness: break;
    }
}
} // namespace Page
} // namespace Gow3::Settings
