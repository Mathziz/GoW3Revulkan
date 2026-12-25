// SPDX-License-Identifier: GPL-2.0-or-later
// The pipelines a run made and used, written to logs/pipelines.bin (tools/plstat reads it).
#include "gpu/shaders/shader_runtime.h"
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <limits>
#include <system_error>
#ifndef _WIN32
#include <csignal>
#endif
#include <zstd.h>
#include "gpu/shaders/shader_aot.h"
#include "gpu/renderer_impl.h"
#include "main/host.h"

namespace Gpu {

void Renderer::Impl::TempPlUse(const GraphicsPipelineKey& k, u64 rh) {
    TempPlLocal& l = temp_pl_local[rh];
    const u32 now = frame;
    if (!l.s) {
        const ShaderCache& sc = ShaderCache::Instance();
        const u32 flags = u32(sc.Contains(k.vs_key)) | u32(k.ps_key && sc.Contains(k.ps_key)) << 1;
        GraphicsPipelineKey canon = k;
        canon.state.Canonicalize(caps);
        std::scoped_lock lock(temp_pl_lock);
        TempPlState*& s = temp_pl_by_raw[rh];
        if (!s) s = &temp_pl_states.emplace_back(TempPlState{k.vs_key, k.ps_key, k.gs_mask, canon.Hash(), k.state, now, 0, ~0u, flags, 0});
        l = {s, ~0u, 0};
    }
    if (l.frame == now) return void(++l.draws);
    std::atomic_ref(l.s->draws).fetch_add(l.draws + 1, std::memory_order_relaxed);
    if (std::atomic_ref(l.s->last_frame).exchange(now, std::memory_order_relaxed) != now) std::atomic_ref(l.s->frames).fetch_add(1, std::memory_order_relaxed);
    l.frame = now, l.draws = 0;
}

void Renderer::Impl::TempPlOrigin(u64 h, PlOrigin origin, u32 us) {
    std::scoped_lock lock(temp_pl_lock);
    TempPlMade& m = temp_pl_made[h];
    m.origin = origin, m.us = us, m.made_frame = frame;
}

void Renderer::Impl::TempPlWait(u64 h) {
    std::scoped_lock lock(temp_pl_lock);
    if (TempPlMade& m = temp_pl_made[h]; !m.waits++) m.wait_frame = frame;
}

// Header, the draw states, then each made pipeline as its canonical key and TempPlMade; a summary in gow3.log. One file,
// logs/pipelines.bin, replaced whole: a crash keeps the previous run's.
void Renderer::Impl::TempPlWrite() {
    if (!temp_pipelog) return;
    static_assert(sizeof(TempPlState) == 168 && sizeof(TempPlMade) == 24);
    // Copied under the lock, everything else after it. The recorders go on counting a state's frames and draws through
    // atomic_ref, so those three fields are loaded one by one instead of copying the struct.
    std::vector<TempPlState> states;
    std::vector<std::pair<u64, TempPlMade>> made_list;
    {
        std::scoped_lock lock(temp_pl_lock);
        states.reserve(temp_pl_states.size());
        for (TempPlState& s : temp_pl_states) {
            TempPlState& c = states.emplace_back();
            c.vs = s.vs, c.ps = s.ps, c.gs = s.gs, c.canon = s.canon, c.raw = s.raw, c.first_frame = s.first_frame, c.flags = s.flags;
            c.frames = std::atomic_ref(s.frames).load(std::memory_order_relaxed);
            c.last_frame = std::atomic_ref(s.last_frame).load(std::memory_order_relaxed);
            c.draws = std::atomic_ref(s.draws).load(std::memory_order_relaxed);
        }
        made_list.assign(temp_pl_made.begin(), temp_pl_made.end());
    }
    if (states.empty()) return;
    const u32 capbits = u32(caps.depth_clip_negative_one_to_one) | u32(caps.depth_clamp_enable) << 1 | u32(caps.rasterization_samples) << 2 |
                        u32(caps.alpha_to_coverage_enable) << 3 | u32(caps.color_blend_enable) << 4 | u32(caps.color_blend_equation) << 5 |
                        u32(caps.color_write_mask) << 6 | u32(caps.unrestricted_topology) << 7;
    // Format 2: the pipeline recipes as this GPU draws them follow (raw keys).
    const auto recipes = Recipes::Instance().Pipelines(!caps.storage_image_read_without_format, blend_interlock);
    const u32 head[8]{0x4C503347, 2, u32(caps.path), capbits, u32(states.size()), u32(made_list.size()), u32(recipes.size()), 0};  // "G3PL"
    std::vector<u8> out;
    const auto append = [&](const void* p, size_t n) { out.insert(out.end(), (const u8*)p, (const u8*)p + n); };
    append(head, sizeof(head));
    std::unordered_map<u64, u64> draws;  // canonical key -> draws
    u64 total = 0;
    for (const TempPlState& s : states) append(&s, sizeof(s)), draws[s.canon] += s.draws, total += s.draws;
    static constexpr const char* names[]{"unknown", "warm", "hit", "ahead-hit", "ahead", "miss", "gpl-lto", "gpl-link", "trace"};
    u32 made[9]{}, used[9]{}, waited = 0;
    u64 us[9]{}, waits = 0;
    for (const auto& [h, m] : made_list) {
        append(&h, 8), append(&m, sizeof(m));
        const u32 o = std::min<u32>(m.origin, 8);
        ++made[o], used[o] += draws.contains(h), us[o] += m.us, waited += m.waits != 0, waits += m.waits;
    }
    if (!recipes.empty()) append(recipes.data(), recipes.size() * sizeof(recipes[0]));
    std::string line = std::format("TEMP pipelines: {} draw states over {} pipelines in {} draws; made (used):", states.size(), draws.size(), total);
    for (u32 o = 0; o < 9; ++o)
        if (made[o]) line += std::format(" {} {} ({}{})", names[o], made[o], used[o], us[o] ? std::format(", {:.0f} ms", us[o] / 1e3) : "");
    const auto dir = Gow3::PortDirectory() / Gow3::PortDir::Logs;
    const auto path = dir / "pipelines.bin", tmp = dir / "pipelines.tmp";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    bool written;
    {
        std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
        file.write((const char*)out.data(), std::streamsize(out.size()));
        file.flush();
        written = file.good();
    }
    if (!written || !Gow3::ReplaceFile(tmp, path)) {
        std::filesystem::remove(tmp, ec);
        return Gow3::Log(std::format("TEMP pipelines: cannot write {}", path.string()));
    }
    Gow3::Log(line + std::format("; {} draws waited for {} pipelines; {}", waits, waited, path.filename().string()));
}

} // namespace Gpu
