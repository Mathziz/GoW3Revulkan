// SPDX-License-Identifier: GPL-2.0-or-later
// Cinematic paths, the color correction LUT and the light array.
#include "patches/hooks_internal.h"
#include "main/config.h"
#include "main/host.h"
#include "orbis/common/util.h"
#include "orbis/core/file_sys/fs.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Gow3::Hooks {
namespace {

using CinematicPathFn = char*(PS4_SYSV_ABI*)(const char*, char*, int, u64);
CinematicPathFn original_cinematic_path;
// 011EB770 builds the path of a cinematic's stream. A video (NAME.BSF) with a 4K version of the same name in the 4K folder next
// to it plays that version; the others, and the subtitles and sound, are the original files.
char* PS4_SYSV_ABI CinematicPath(const char* name, char* output, int size, u64 flags) {
    const size_t length = name ? std::strlen(name) : 0;
    if (length > 4 && length < 200 && (flags & 0x80) && !(flags & 0x40) && !std::strchr(name, '/') &&
        CompareCaseInsensitive(name + length - 4, ".bsf") == 0) {
        thread_local std::string chosen;
        const bool opening = CompareCaseInsensitive(name, "OPENINGINT.BSF") == 0;
        for (const std::string& candidate : {"4K/" + std::string(name), std::string(opening ? "4K/OPENINGINT_nomos8k_30.0fps_3840x2160.bsf" : "")}) {
            if (candidate.empty()) continue;
            char guest[512]{};
            original_cinematic_path(candidate.c_str(), guest, int(sizeof(guest)), flags);
            if (!*guest || !Common::Singleton<Core::FileSys::MntPoints>::Instance()->Exists(guest)) continue;
            chosen = candidate;
            if (DebugEnabled()) Log(std::format("4K cinematics: {} plays {}", name, guest));
            return original_cinematic_path(chosen.c_str(), output, size, flags);
        }
    }
    return original_cinematic_path(name, output, size, flags);
}

// 01165AC0 refills the color correction LUT on every frame its blend stack is active, also while the stack holds still: it
// flips effect+0x160 to the other half of the 0x40000 buffer at effect+0x1C0 and starts the group at 0146A5C0 with 32 jobs of
// 011E08C0, one 4 KiB slice of the 32^3 RGBA8 lattice each (~1.5 ms of worker CPU per frame). 011E08C0 depends only on the
// 0xE0-byte block at effect+0x1B8 and the slice, the effect lives for the session (010B1F40) and only these jobs write the
// buffer. A half last filled from the same block (by a group the previous start completed) already holds those bytes: the
// group starts empty, and 01166090 draws without waiting.
void PS4_SYSV_ABI FillColorLattice(const u8* effect) {
    static struct { u64 lut; u8 block[0xe0]; } filled[2];
    const u64 base = *reinterpret_cast<const u64*>(effect + 0x1c0), lut = *reinterpret_cast<const u64*>(effect + 0x160);
    const auto* block = *reinterpret_cast<const u8* const*>(effect + 0x1b8);
    auto& half = filled[(lut - base) >> 17 & 1];
    const bool kept = half.lut == lut && !std::memcmp(half.block, block, sizeof(half.block));
    half.lut = lut, std::memcpy(half.block, block, sizeof(half.block));
    Guest<u8(PS4_SYSV_ABI*)(void*, s32)>(0x2c61f0)(Guest<void*>(0x46a5c0), kept ? 0 : 32);
}

// 011B6E60: the frame's light array (DAT_025c4810: base +0x180, count +0x174; 0x50 bytes per light, color and intensity at
// +0x20, the light object at +0x40), rebuilt from the light objects 60 times a second; every mesh copies its lights from
// it (FUN_012135e0). Some lights flicker by animation clip, jumping between dark and bright (the portal's and Pandora's
// torch's blue light, ~40% RMS around their average: harsh on the eyes). A light seen turning around 3+ times within
// ~0.6 s with a 20%+ swing is marked for good: its swing around its 2 s average is capped to 25% RMS and every rise and
// fall eased over ~100 ms. Gentle flicker and the flashes and fades of other lights pass unchanged.
using LightArrayFn = void(PS4_SYSV_ABI*)(uintptr_t);
LightArrayFn original_light_array;
void PS4_SYSV_ABI BuildLightArray(uintptr_t lights) {
    original_light_array(lights);
    struct Light { float mean[4], mid[4], out[4], level, average, var, turns; s32 trend; u32 seen; bool harsh; };
    static std::unordered_map<uintptr_t, Light> state;
    static std::mutex lock;
    static u32 pass;
    static auto last = std::chrono::steady_clock::now();
    std::scoped_lock hold(lock);
    const auto now = std::chrono::steady_clock::now();
    const float dt = std::min(std::chrono::duration<float>(now - last).count(), 0.1f);  // a pause or a load: as one step
    last = now, ++pass;
    const auto rate = [dt](float tau) { return 1 - std::exp(-dt / tau); };
    // The swing is measured over ~3 s, so a calm stretch doesn't let the next jump through. The ease: two low-passes in a
    // row (S-shaped, no sudden start), 10-90% in 3.36 time constants.
    const float slow = rate(2), spread = rate(3), ease = rate(0.1f / 3.36f), decay = std::exp(-dt / 0.6f);
    auto* record = *reinterpret_cast<u8**>(lights + 0x180);
    for (u32 i = 0, n = *reinterpret_cast<const u32*>(lights + 0x174); i < n; ++i, record += 0x50) {
        auto* color = reinterpret_cast<float*>(record + 0x20);
        const float level = color[3] * (color[0] + color[1] + color[2]);
        auto [it, fresh] = state.try_emplace(*reinterpret_cast<const uintptr_t*>(record + 0x40));
        Light& s = it->second;
        if (fresh) {
            for (float* v : {s.mean, s.mid, s.out}) std::copy_n(color, 4, v);
            s.level = s.average = level, s.seen = pass;
            continue;
        }
        // Turns of the intensity (a rise after a fall or the reverse), fading over ~0.6 s: a flicker keeps several.
        const float d = level - s.level;
        s.level = level, s.seen = pass, s.turns *= decay;
        if (const s32 trend = std::abs(d) > 1e-3f * std::max(std::abs(level), 1e-3f) ? (d > 0 ? 1 : -1) : 0) {
            if (s.trend && trend != s.trend) s.turns += 1;
            s.trend = trend;
        }
        s.average += (level - s.average) * slow;
        s.var += ((level - s.average) * (level - s.average) - s.var) * spread;
        const float swing = std::sqrt(s.var) / std::max(std::abs(s.average), 1e-6f);
        s.harsh |= s.turns >= 3 && swing > 0.2f;  // marked for good: its next jump eased too
        const float k = s.harsh ? ease : 1, gain = s.harsh ? std::min(0.25f / std::max(swing, 1e-6f), 1.f) : 1;
        for (int c = 0; c < 4; ++c) {
            s.mean[c] += (color[c] - s.mean[c]) * slow;
            s.mid[c] += (s.mean[c] + (color[c] - s.mean[c]) * gain - s.mid[c]) * k, color[c] = s.out[c] += (s.mid[c] - s.out[c]) * k;
        }
    }
    // Lights gone for ~1 s forgotten; marked ones after ~1 min, so a flickering light out of view stays marked.
    if (pass % 1024 == 0) std::erase_if(state, [](const auto& e) { return e.second.seen + (e.second.harsh ? 4096 : 64) < pass; });
}

} // namespace

void AddDisplayHooks(Detours& detours, const Config& config) {
    constexpr u8 light_array[]{0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50, 0x49, 0x89, 0xfe};
    original_light_array = reinterpret_cast<LightArrayFn>(PrepareTrampoline(0x1b6e60, light_array));
    detours.emplace_back(0x1b6e60, reinterpret_cast<const void*>(BuildLightArray));
    if (config.cinematics_4k && Cinematics4KAvailable()) {
        constexpr u8 path[]{0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6,
                            0x48, 0x89, 0xfb, 0x31, 0xc0};
        original_cinematic_path = reinterpret_cast<CinematicPathFn>(PrepareTrampoline(0x1eb770, path));
        detours.emplace_back(0x1eb770, reinterpret_cast<const void*>(CinematicPath));
    }
}

void AddDisplayPatches(std::vector<MemoryPatch>& patches) {
    // 01166003, the LUT refill's `lea rdi, [0146A5C0]; mov esi, 32; call 012C61F0`: `mov rdi, rbx (the effect);
    // mov rax, FillColorLattice; call rax`. Only callee-saved registers are live past it.
    std::vector<u8> lattice{0x48, 0x89, 0xdf, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0, 0x66, 0x90};
    const auto lattice_target = reinterpret_cast<u64>(&FillColorLattice);
    std::memcpy(lattice.data() + 5, &lattice_target, sizeof(lattice_target));
    patches.push_back({0x166003, {0x48, 0x8d, 0x3d, 0xb6, 0x45, 0x30, 0x00, 0xbe, 0x20, 0x00, 0x00, 0x00, 0xe8, 0xdc, 0x01, 0x16, 0x00},
                       std::move(lattice)});
}

} // namespace Gow3::Hooks
