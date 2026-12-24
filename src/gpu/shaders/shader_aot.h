// SPDX-License-Identifier: GPL-2.0-or-later
// AOT strategy: before the game runs, translates into aot.cache the variants the player's earlier runs recorded as recipes
// (shader_recipes.h), then every program of the game's data (shader_catalog.h, shader_contract.cpp) in the order of the parse,
// once each, with the driver's binary of every shader for the GPU in use. A draw then finds its shader ready; what is not
// there is translated by the JIT and becomes a recipe for the next run's build. Renderer::Impl::AotBuild is the build.
#pragma once
#include <array>
#include <atomic>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#include "debug/debug.h"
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
// `under_lock`: the caller holds the writer lock that covers `name`.
void RemoveStaleTemporaries(const std::filesystem::path& dir, std::basic_string_view<std::filesystem::path::value_type> name, bool under_lock);
// Configurations the last Contracts() could not derive, and how many of them are compute programs'.
inline std::uint32_t unconverted = 0, unconverted_compute = 0;

// Debug runs (GOW3_AOT_SETS=0 turns it off): which keys of the pipeline manifest (M) does nothing known ask for? E is what the contract
// derives, the recipes hold and the draws demanded, over the three sample classes, one launch each. A diagnosis: it writes its own
// inventories and the log, never the manifest.
namespace Sets {
inline const bool on = Gow3::DebugAuto("GOW3_AOT_SETS");
enum Domain : std::size_t { kGraphics, kCompute, kDomains };
struct Manifest {  // as this launch loaded it, before anything is added
    bool loaded = false;  // false: `origin` says why, which is not an empty manifest
    std::string origin = "no whole .g3p of this GPU, driver and shader path";
    std::uint64_t rules = 0;  // what this build's keys follow
    std::array<std::vector<std::uint64_t>, kDomains> keys;  // ascending
};
inline Manifest manifest;
void Demand(Domain domain, std::uint64_t key);  // a draw or dispatch asked for it (compute: the translation key); any thread
void Report();                                  // again, when there were demands since the last one
} // namespace Sets
} // namespace Gpu::Aot
