// SPDX-License-Identifier: GPL-2.0-or-later
// The AOT build's last phase: the pipelines of the recipes and of the game's data, checked against the manifest and made.
#include "gpu/shaders/aot_internal.h"

namespace Gpu {
using namespace AotDetail;

void Renderer::Impl::AotPipelines(const std::vector<ContractedPipeline>& derived, std::vector<u64> compute_keys,
                                  const std::unordered_set<u64>& met_keys, const std::unordered_set<u64>& met_ps) {
    using Clock = std::chrono::steady_clock;
    ShaderCache& cache = ShaderCache::Instance();
    const bool no_srnf = !caps.storage_image_read_without_format;
    Aot::SetPhase(Aot::Phase::Pipelines);
    const auto pl_start = std::chrono::steady_clock::now();
    struct PlJob {
        GraphicsPipelineKey gkey;
        u32 rank = 0;                      // 0: the recipes' and embedded pipelines; 1 + group: a WAD's, in the lazy budget's order
        u64 vs_content = 0, ps_content = 0;  // what the slices are sorted by
    };
    std::vector<PlJob> pl_jobs;
    std::unordered_set<u64> pl_seen;
    // 1: queued; 0: new, its programs not in the cache yet; -1: queued or counted before.
    auto push_pl = [&](const GraphicsPipelineKey& raw, u32 rank) -> int {
        const bool has_ps = (raw.state.flags & FixedPipelineState::kHasPs) != 0;
        const GraphicsPipelineKey gk = RenderedKey(caps, raw);
        if (!pl_seen.insert(gk.Hash()).second) return -1;
        if (!gk.vs_key || (gk.vs_key != kClearRectVsKey && !cache.Contains(gk.vs_key)) || (has_ps && (!gk.ps_key || !cache.Contains(gk.ps_key)))) return 0;
        pl_jobs.push_back({gk, rank});
        return 1;
    };
    for (const GraphicsPipelineKey& r : Recipes::Instance().Pipelines(no_srnf, blend_interlock)) push_pl(r, 0);
    // The derived pipelines as this launch builds them: one gated on a PS program waits until the recipes meet its code.
    size_t gated = 0;
    const auto push_derived = [&](const ContractedPipeline& cp, u32 rank) {
        if (cp.gate && !met_ps.contains(cp.gate)) return ++gated, -1;
        return push_pl(SceneKey(cp), rank);
    };
    for (const ContractedPipeline& cp : derived)
        if (cp.file == ~0u) push_derived(cp, 0);
    // Lazy AOT compiles a quarter of the WAD pipelines the gates let through (with their programs built or not yet) per
    // launch, the likeliest first: the VS variant and the PS program the recipes met, then a met VS with another PS, then
    // the rest; parse order within each.
    const auto group = [&](const ContractedPipeline& cp) {
        if (cp.vs_key != kClearRectVsKey && !met_keys.contains(cp.vs_key)) return 2;
        return !cp.ps_key || met_keys.contains(cp.ps_key) ? 0 : 1;
    };
    size_t by_group[3]{};
    for (int g = 0; g < 3; ++g)
        for (const ContractedPipeline& cp : derived)
            if (cp.file != ~0u && group(cp) == g) by_group[g] += push_derived(cp, 1 + u32(g)) >= 0;
    const size_t wad_pl_total = by_group[0] + by_group[1] + by_group[2];
    const size_t wad_pl_budget = Aot::lazy ? (wad_pl_total + 3) / 4 : SIZE_MAX;
    Say("AOT: pipelines: %zu WAD derived (%zu of programs the recipes met, %zu of a met VS, %zu other), %zu wait for their PS in "
        "the recipes; %zu queued now (programs built)%s\n", wad_pl_total, by_group[0], by_group[1], by_group[2], gated,
        size_t(std::ranges::count_if(pl_jobs, [](const PlJob& j) { return j.rank != 0; })), Aot::lazy ? ", lazy: up to 25% of the WAD derived compiled" : "");

    {
        std::unordered_set<u64> cs_seen;
        std::vector<u64> cs_filtered;
        for (u64 k : compute_keys)
            if (cache.Contains(k) && cs_seen.insert(k).second) cs_filtered.push_back(k);
        compute_keys = std::move(cs_filtered);
    }
    // What the manifest lists, the pipeline cache creates without compiling (the load drops it when anything that decides
    // that changed): only the rest is checked, so a launch with nothing new creates no library at all.
    size_t pl_known = 0, cs_known = 0;
    {
        std::scoped_lock l(manifest_lock);
        pl_known = std::erase_if(pl_jobs, [&](const PlJob& j) { return manifest_gfx.contains(j.gkey.Hash()); });
        cs_known = std::erase_if(compute_keys, [&](u64 k) { return manifest_cs.contains(cache.ContentOf(k)); });
    }
    Say("AOT: pipelines: %zu graphics and %zu compute in the manifest; %zu graphics and %zu compute to check\n", pl_known, cs_known,
        pl_jobs.size(), compute_keys.size());
    // Within a rank, by programs: a slice's jobs share their VS libraries and modules (a PS met in several slices is made
    // again from the pipeline cache, a load).
    for (PlJob& j : pl_jobs) {
        j.vs_content = j.gkey.vs_key == kClearRectVsKey ? kClearRectVsKey : cache.ContentOf(j.gkey.vs_key);
        j.ps_content = j.gkey.ps_key ? cache.ContentOf(j.gkey.ps_key) : 0;
    }
    std::ranges::stable_sort(pl_jobs, {}, [](const PlJob& j) { return std::tuple(j.rank, j.vs_content, j.ps_content); });
    for (size_t i = 0; i < compute_keys.size() + pl_jobs.size(); ++i) cache.PipelineQueued();
    // The check creates libraries and pipelines in the driver even when all are cached: a crash there trips the breaker too.
    if (!compute_keys.empty() || !pl_jobs.empty()) Gow3::BeginAotBuild();

    struct AotCleanup {
        explicit AotCleanup(VkDevice device) : dev(device) {}
        AotCleanup(const AotCleanup&) = delete;
        AotCleanup& operator=(const AotCleanup&) = delete;
        VkDevice dev;
        std::unordered_map<u64, VkPipeline> prerast, frag, foi;
        std::unordered_map<u64, VkShaderModule> mods;
        ~AotCleanup() {
            for (auto& [k, p] : prerast) if (p) vkDestroyPipeline(dev, p, nullptr);
            for (auto& [k, p] : frag) if (p) vkDestroyPipeline(dev, p, nullptr);
            for (auto& [k, p] : foi) if (p) vkDestroyPipeline(dev, p, nullptr);
            for (auto& [k, m] : mods) if (m) vkDestroyShaderModule(dev, m, nullptr);
        }
    };
    auto owner = std::make_unique<AotCleanup>(dev);
    auto& temp = *owner;
    std::mutex aot_lock;
    std::atomic<u32> cs_cached{0}, cs_compiled{0}, cs_failed{0};
    std::atomic<u32> pl_cached{0}, pl_compiled{0}, pl_skipped{0}, pl_failed{0};
    std::atomic<size_t> wad_compiled{0};

    // A compute pipeline the renderer already holds (made ready for an open WAD) is not asked of the driver again: the Intel
    // UHD 620 driver (101.2145) crashes looking up a pipeline while one made from the same cache entry is alive.
    std::unordered_set<u64> held;
    {
        std::shared_lock lock(prog_lock);
        for (const auto& [k, ref] : shaders)
            if (ref.pl) held.insert(cache.ContentOf(k));
    }
    held.erase(0);
    RunParallel(compute_keys.size(), [&](size_t i) {
        const u64 key = compute_keys[i];
        if (held.contains(cache.ContentOf(key))) {
            ++cs_cached;
        } else if (const auto hit = cache.Find(key); hit && !hit->spirv.empty()) {
            VkPipeline pl = caps.cache_control ? CreateComputePipeline(hit->spirv, true) : VK_NULL_HANDLE;
            if (pl) {
                vkDestroyPipeline(dev, pl, nullptr);
                ++cs_cached;
            } else {
                pl = CreateComputePipeline(hit->spirv, false);
                if (pl) {
                    vkDestroyPipeline(dev, pl, nullptr);
                    ++cs_compiled;
                } else {
                    ++cs_failed;
                }
            }
            if (pl) ManifestAdd(manifest_cs, ShaderCache::ContentHash(hit->spirv, hit->out_mask));
        } else {
            ++cs_failed;
        }
        cache.PipelineCompleted();
    });

    auto resolve_mod = [&](u64 key, u64& out_content) -> VkShaderModule {
        if (key == kClearRectVsKey) return out_content = kClearRectVsKey, clear_rect_ref.mod;
        out_content = cache.ContentOf(key);
        if (!out_content) return VK_NULL_HANDLE;
        {
            std::scoped_lock l(aot_lock);
            if (auto it = temp.mods.find(out_content); it != temp.mods.end()) return it->second;
        }
        const auto hit = cache.Find(key);
        if (!hit || hit->spirv.empty()) return VK_NULL_HANDLE;
        const VkShaderModule mod = CreateShaderModule(hit->spirv);
        if (!mod) return VK_NULL_HANDLE;
        std::scoped_lock l(aot_lock);
        auto [it, inserted] = temp.mods.try_emplace(out_content, mod);
        if (!inserted) vkDestroyShaderModule(dev, mod, nullptr);
        return it->second;
    };

    auto aot_gpl_prerast = [&](u64 vs_content, VkShaderModule vs_mod, VkShaderModule gs_mod, u64 gs_mask, const FixedPipelineState& st) -> VkPipeline {
        const bool neg_one = !caps.depth_clip_negative_one_to_one && (st.flags & FixedPipelineState::kNegOne);
        const bool depth_clamp = !caps.depth_clamp_enable && (st.flags & FixedPipelineState::kDepthClamp);
        const bool has_gs = (st.flags & FixedPipelineState::kHasGs) != 0;
        const GplPreKey pk = MakeGplPreKey(vs_content, gs_mask, neg_one, depth_clamp, has_gs);
        const u64 h = PieceHash::Stable64(&pk, sizeof(pk));
        {
            std::scoped_lock l(aot_lock);
            if (auto it = temp.prerast.find(h); it != temp.prerast.end()) return it->second;
        }
        const VkPipeline created = CreateGplPreRaster(vs_mod, has_gs ? gs_mod : VK_NULL_HANDLE, neg_one, depth_clamp);
        if (!created) return VK_NULL_HANDLE;
        std::scoped_lock l(aot_lock);
        auto [it, inserted] = temp.prerast.try_emplace(h, created);
        if (!inserted) vkDestroyPipeline(dev, created, nullptr);
        return it->second;
    };

    auto aot_gpl_frag = [&](u64 ps_content, VkShaderModule ps_mod, const FixedPipelineState& st) -> VkPipeline {
        if (!(st.flags & FixedPipelineState::kHasPs) || !ps_mod) return VK_NULL_HANDLE;
        const u32 samples = caps.rasterization_samples ? 1u : std::max<u32>(1, st.samples);
        const bool a2c = !caps.alpha_to_coverage_enable && (st.flags & FixedPipelineState::kAlphaToCoverage) != 0;
        const GplFragKey fk{ps_content, samples, a2c ? 1u : 0u};
        const u64 h = PieceHash::Stable64(&fk, sizeof(fk));
        {
            std::scoped_lock l(aot_lock);
            if (auto it = temp.frag.find(h); it != temp.frag.end()) return it->second;
        }
        const VkPipeline created = CreateGplFragShader(ps_mod, samples, a2c);
        if (!created) return VK_NULL_HANDLE;
        std::scoped_lock l(aot_lock);
        auto [it, inserted] = temp.frag.try_emplace(h, created);
        if (!inserted) vkDestroyPipeline(dev, created, nullptr);
        return it->second;
    };

    auto aot_gpl_foi = [&](const FixedPipelineState& st, bool square_pass) -> VkPipeline {
        const GplFoiKey fk = MakeGplFoiKey(caps, st, square_pass);
        const u64 h = PieceHash::Stable64(&fk, sizeof(fk));
        {
            std::scoped_lock l(aot_lock);
            if (auto it = temp.foi.find(h); it != temp.foi.end()) return it->second;
        }
        const VkPipeline created = CreateGplFragOutput(st, square_pass);
        if (!created) return VK_NULL_HANDLE;
        std::scoped_lock l(aot_lock);
        auto [it, inserted] = temp.foi.try_emplace(h, created);
        if (!inserted) vkDestroyPipeline(dev, created, nullptr);
        return it->second;
    };

    const auto check = [&](const PlJob& job) {
        const GraphicsPipelineKey& gk = job.gkey;
        u64 vs_content = 0, ps_content = 0;
        const VkShaderModule vs_mod = resolve_mod(gk.vs_key, vs_content);
        if (!vs_mod) {
            ++pl_failed;
            cache.PipelineCompleted();
            return;
        }
        const bool has_ps = (gk.state.flags & FixedPipelineState::kHasPs) != 0;
        const VkShaderModule ps_mod = has_ps ? resolve_mod(gk.ps_key, ps_content) : VK_NULL_HANDLE;
        if (has_ps && !ps_mod) {
            ++pl_failed;
            cache.PipelineCompleted();
            return;
        }
        const bool has_gs = (gk.state.flags & FixedPipelineState::kHasGs) != 0;
        const ShaderRef gs_ref = has_gs ? RectGs(gk.gs_mask) : ShaderRef{};
        if (has_gs && !gs_ref.mod) {
            ++pl_failed;
            cache.PipelineCompleted();
            return;
        }
        if (caps.path == ShaderPath::Gpl && has_ps) {
            const VkPipeline vi = gpl_vi[std::min<u8>(gk.state.topology_class, 2)];
            const VkPipeline prerast = aot_gpl_prerast(vs_content, vs_mod, gs_ref.mod, gk.gs_mask, gk.state);
            const VkPipeline fs = aot_gpl_frag(ps_content, ps_mod, gk.state);
            const VkPipeline foi = aot_gpl_foi(gk.state, false);
            const bool need_sq = gk.state.NeedsSquarePipeline(caps);
            const VkPipeline foi_sq = need_sq ? aot_gpl_foi(gk.state, true) : VK_NULL_HANDLE;
            if (!vi || !prerast || !fs || !foi || (need_sq && !foi_sq)) {
                ++pl_failed;
                cache.PipelineCompleted();
                return;
            }
            const VkPipeline libs[4]{vi, prerast, fs, foi};
            if (const CompiledPipeline hit = LinkGplPair(libs, foi_sq, true, true); hit.main) {
                vkDestroyPipeline(dev, hit.main, nullptr);
                if (hit.square) vkDestroyPipeline(dev, hit.square, nullptr);
                ManifestAdd(manifest_gfx, gk.Hash());
                ++pl_cached;
                cache.PipelineCompleted();
                return;
            }
            if (job.rank && wad_compiled.fetch_add(1, std::memory_order_relaxed) >= wad_pl_budget) {
                ++pl_skipped;
                cache.PipelineCompleted();
                return;
            }
            if (const CompiledPipeline built = LinkGplPair(libs, foi_sq, true, false); built.main) {
                vkDestroyPipeline(dev, built.main, nullptr);
                if (built.square) vkDestroyPipeline(dev, built.square, nullptr);
                ManifestAdd(manifest_gfx, gk.Hash());
                ++pl_compiled;
            } else {
                ++pl_failed;
            }
            cache.PipelineCompleted();
            return;
        }
        const ShaderRef vs_ref{gk.vs_key, VK_NULL_HANDLE, vs_mod, VK_NULL_HANDLE};
        const ShaderRef ps_ref{gk.ps_key, VK_NULL_HANDLE, ps_mod, VK_NULL_HANDLE};
        if (const CompiledPipeline hit = CreateMonolithicPipeline(vs_ref, ps_ref, gs_ref, gk.state, true); hit.main) {
            vkDestroyPipeline(dev, hit.main, nullptr);
            if (hit.square) vkDestroyPipeline(dev, hit.square, nullptr);
            ManifestAdd(manifest_gfx, gk.Hash());
            ++pl_cached;
            cache.PipelineCompleted();
            return;
        }
        if (job.rank && wad_compiled.fetch_add(1, std::memory_order_relaxed) >= wad_pl_budget) {
            ++pl_skipped;
            cache.PipelineCompleted();
            return;
        }
        if (const CompiledPipeline built = CreateMonolithicPipeline(vs_ref, ps_ref, gs_ref, gk.state, false); built.main) {
            vkDestroyPipeline(dev, built.main, nullptr);
            if (built.square) vkDestroyPipeline(dev, built.square, nullptr);
            ManifestAdd(manifest_gfx, gk.Hash());
            ++pl_compiled;
        } else {
            ++pl_failed;
        }
        cache.PipelineCompleted();
    };
    // In slices, each slice's VS/PS libraries and modules destroyed before the next one makes its own: NVIDIA 582.78 keeps
    // the code heap its libraries grew (+127 MB with 15.9k alive at once, none of it back once destroyed) but reuses it. A
    // slice holds at most two libraries per job (~8 KB each): ~16 MB at the peak instead of the whole check's, for a few
    // PS libraries made again. The VS-sorted slices keep that to the PS shared across VS groups. The last slice and the
    // output libraries (a few hundred, shared by all) go with `owner` below.
    constexpr size_t kCheckBatch = 1024;
    std::vector<VkPipeline> dead_libraries;
    std::vector<VkShaderModule> dead_modules;
    const auto check_start = Clock::now();
    Clock::duration release{};
    for (size_t first = 0; first < pl_jobs.size(); first += kCheckBatch) {
        const size_t count = std::min(kCheckBatch, pl_jobs.size() - first);
        RunParallel(count, [&](size_t i) { check(pl_jobs[first + i]); });
        if (first + count == pl_jobs.size()) break;
        const auto release_start = Clock::now();
        dead_libraries.clear(), dead_modules.clear();
        for (const auto& [k, p] : temp.prerast) dead_libraries.push_back(p);
        for (const auto& [k, p] : temp.frag) dead_libraries.push_back(p);
        for (const auto& [k, m] : temp.mods) dead_modules.push_back(m);
        temp.prerast.clear(), temp.frag.clear(), temp.mods.clear();
        // vkDestroy* synchronizes per object only: the threads share the slice.
        RunParallel(dead_libraries.size() + dead_modules.size(), [&](size_t i) {
            if (i < dead_libraries.size()) vkDestroyPipeline(dev, dead_libraries[i], nullptr);
            else vkDestroyShaderModule(dev, dead_modules[i - dead_libraries.size()], nullptr);
        });
        release += Clock::now() - release_start;
    }
    const auto check_time = Clock::now() - check_start;
    Say("AOT: pipelines: %zu graphics (%u cached, %u compiled, %u skipped, %u failed), %zu compute (%u cached, %u compiled, %u failed) (%.1f s; "
        "graphics check %.0f ms, slice release %.0f ms)\n",
        pl_jobs.size(), pl_cached.load(), pl_compiled.load(), pl_skipped.load(), pl_failed.load(),
        compute_keys.size(), cs_cached.load(), cs_compiled.load(), cs_failed.load(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pl_start).count(),
        std::chrono::duration<double, std::milli>(check_time).count(), std::chrono::duration<double, std::milli>(release).count());
    // Both RunParallel() groups have joined: the last slice and the output libraries go with `owner` at the end of this scope.
}
} // namespace Gpu
