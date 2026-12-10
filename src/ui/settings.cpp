// SPDX-License-Identifier: GPL-2.0-or-later
#include "settings.h"

#include <algorithm>

#include "gpu/device.h"
#include "input/input_handler.h"
#include "main/host.h"

namespace Gow3::Settings {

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

const char* Locked(Setting setting, const Values& values, bool from_title) {
    const auto value = [&](Setting other) { return values[size_t(other)]; };
    if (!from_title) return "Can only be changed from the title menu.";
    if (setting == Setting::Reflex && !Vulkan::Get().reflex) return "Unavailable";
    if (setting == Setting::Vrr && value(Setting::DisplayMode) == u32(Gow3::DisplayMode::Windowed)) return "Full Screen only";
    if (setting == Setting::LazyAot && value(Setting::Mechanism) != u32(ShaderMechanism::Aot)) return "AOT only";
    return nullptr;
}

void Step(Setting setting, bool forward, Values& values) {
    const u32 count = u32(settings[size_t(setting)].values.size());
    u32& value = values[size_t(setting)];
    value = (value + (forward ? 1 : count - 1)) % count;
}

const ExtraItem& ExtraOf(u32 toggle) { return *std::ranges::find(extras, Extras::Toggle(toggle), &ExtraItem::toggle); }

u32 Stepped(u32 value, bool up) { return up ? std::min(100u, value + kSliderStep) : value >= kSliderStep ? value - kSliderStep : 0u; }
u32 Cycled(u32 value) { return value >= 100u ? 0u : std::min(100u, value + kSliderStep); }

void ToggleFpsCounter() {
    SDL_Event event{};
    event.type = SDL_EVENT_TOGGLE_SIMPLE_FPS;
    if (!SDL_PushEvent(&event)) Log("Cannot switch the frame rate counter");
}
} // namespace Gow3::Settings
