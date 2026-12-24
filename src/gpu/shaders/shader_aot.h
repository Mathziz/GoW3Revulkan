// SPDX-License-Identifier: GPL-2.0-or-later
// AOT strategy: before the game runs, translates into aot.cache the variants the player's earlier runs recorded as recipes
// (shader_recipes.h), then every program of the game's data (shader_catalog.h, shader_contract.cpp) in the order of the parse,
// once each, with the driver's binary of every shader for the GPU in use. A draw then finds its shader ready; what is not
// there is translated by the JIT and becomes a recipe for the next run's build. Renderer::Impl::AotBuild is the build.
#pragma once
#include <atomic>
#include <filesystem>
#include <string_view>
#include "gpu/shaders/shader_cache.h"

namespace Gpu::Aot {
inline std::filesystem::path game_directory;  // set at startup: where the WADs are
inline bool lazy = false;                   // fixed quarter of all WAD variants per eligible launch; EBOOT and recipes in full
inline unsigned sample_log2 = 1;
// Cache: the renderer loads the pipeline cache before the build starts (the startup screen measures its compressed bytes).
enum class Phase { Waiting, Cache, Index, Recipes, Catalog, Variants, Pipelines, Finalizing, Finished };
inline std::atomic<Phase> phase{Phase::Waiting};
inline std::atomic<bool> has_pipelines_phase{false};
inline std::atomic<std::uint64_t> cache_bytes_done{0}, cache_bytes_total{0};
// Lock-free handoff to the splash (splash.cpp): SetPhase fills a phase's slot before the release store of `phase`, and each
// phase is entered at most once, so a reader that acquires `phase` == p reads a slot no thread writes again. The reader
// retries when `phase` moved during the read, which keeps the slot and the live counters of one phase together.
inline ShaderCache::Progress phase_start[static_cast<unsigned>(Phase::Finished)]{};
inline void SetPhase(Phase next) {
    if (next != Phase::Finished) phase_start[static_cast<unsigned>(next)] = ShaderCache::Instance().Snapshot();
    phase.store(next, std::memory_order_release);
}
// The refusals of the translator the AOT keeps beside the contract, as the file stores them. Bump the version when the emitter comes to
// translate one of them or words it differently: the kept ones are dropped, the shader cache is not.
inline constexpr std::uint32_t kEmitterVersion = 1;
enum class NegativeReason : std::uint8_t { Mimg40CompareMs = 1 };
enum class NegativeDim : std::uint8_t { D2Ms = 1, D2MsArray = 2 };
// What a writer that died between its write and its rename left of `name` in `dir` (<name>.<pid>.tmp); shader_runtime.cpp.
void RemoveStaleTemporaries(const std::filesystem::path& dir, std::basic_string_view<std::filesystem::path::value_type> name);
} // namespace Gpu::Aot
