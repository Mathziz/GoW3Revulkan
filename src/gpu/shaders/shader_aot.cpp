// SPDX-License-Identifier: GPL-2.0-or-later
#include "gpu/shaders/aot_internal.h"
#include <deque>
#include <map>
#include <memory>

namespace Gpu {
using namespace AotDetail;
namespace {

struct Job {
    Recipe recipe;
    u64 key;
    bool spirv;                   // the key was in aot.cache when the job was made (only its binary was missing)
    const Parser::Program* prog;  // where its code is (null: not in the WADs)
    std::vector<u32> files;       // the parser's files that hold the program, with the same fetch shader
    std::span<const u8> code, fetch;  // contract: the program in the catalog's mappings (else found through `prog`)
};

} // namespace

// Gets every variant the game can ask for into the cache, in this order: the recipes (what the player's runs and the JIT
// misses of the gameplay met), then the programs of the game's data in the order of the parse (the files sorted by name,
// the executable first). Lazy AOT builds all embedded variants and up to a quarter of the full WAD total per eligible launch.
// Each becomes SPIR-V in aot.cache (translated from the code in the game's files, once) and a binary for this GPU and driver (made again after a
// driver update, from the SPIR-V). All CPU threads work on it. A launch in the cooldown after a build compiles nothing, but its
// WADs still make ready the shaders the player's runs used there.
void Renderer::Impl::AotBuild() {
    Aot::has_pipelines_phase.store(caps.path != ShaderPath::Objects, std::memory_order_release);
    struct FinishProgress { ~FinishProgress() { Aot::SetPhase(Aot::Phase::Finished); } } finish_progress;
    const bool build = Gow3::AotBuildAllowed();
    struct FinishBuild { ~FinishBuild() { Gow3::EndAotBuild(); } } finish_build;
    Aot::SetPhase(Aot::Phase::Index);
    static constexpr VkShaderStageFlagBits vk_stage[]{VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT};
    ShaderCache& cache = ShaderCache::Instance();
    const auto t0 = std::chrono::steady_clock::now();
    const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const bool no_srnf = !caps.storage_image_read_without_format;
    // The recipes as this GPU's runtime keys them, whichever GPU met them (the release's come from another one).
    std::vector<Recipe> recipes = Recipes::Instance().All();
    // What the recipes met orders the lazy AOT's work: their variants' keys (with the contract's PS variants of the programs
    // they met, added below) and their PS programs' code.
    std::unordered_set<u64> met_keys, met_ps;
    std::erase_if(recipes, [&](Recipe& r) { return r.Adapt(no_srnf), !met_keys.insert(r.Key()).second; });
    const std::unordered_set<u64> recipe_keys = met_keys;  // before note_met adds predictions: what the game really asked for
    for (const Recipe& r : recipes) if (r.h.stage == u8(Gcn::Stage::Pixel)) met_ps.insert(r.h.code_hash);
    const auto note_met = [&](const Recipe& r, u64 key) {
        if (r.h.stage == u8(Gcn::Stage::Pixel) && met_ps.contains(r.h.code_hash)) met_keys.insert(key);
    };
    const auto pending_of = [&](u64 key) {
        return !cache.Contains(key) || (caps.path == ShaderPath::Objects && !cache.ContainsBinary(BinaryKey(cache.ContentOf(key))));
    };
    // The built-in clear VS handles SDK clears; other RectLists use the ordinary VS and an on-demand RectGs.
    const auto rect_variant = [&](const Recipe& r) { return HasClearRectVs() && r.h.stage == u32(Gcn::Stage::Vertex) && r.h.rect; };

    Parser::Index index;
    const auto index_path = cache.Directory() / (PieceHash::UsesAes() ? "wad-hash2-aes.index" : "wad-hash2-xxh.index");
    try {
        index = Parser::Load(Aot::game_directory, index_path, [&](u32 n) { for (u32 k = 0; k < n; ++k) cache.Queued(); },
                             [&] { cache.Completed(); });
    } catch (const std::exception& e) {
        Say("AOT: %s\n", e.what());
        return;
    }
    Say("AOT: %zu programs in %zu files of the game (%.1f s)\n", index.programs.size(), index.files.size(), seconds());
    std::unordered_map<u64, std::vector<u32>> by_code;  // programs of the index by code hash
    for (u32 k = 0; k < index.programs.size(); ++k) by_code[index.programs[k].code_hash].push_back(k);

    std::vector<std::unique_ptr<Parser::Mapping>> maps(index.files.size());
    std::mutex lock;  // maps, wad_keys, reasons
    const auto source = [&](u32 file) -> const Parser::Mapping* {
        if (file >= maps.size()) return nullptr;
        std::scoped_lock l(lock);
        if (!maps[file]) {
            maps[file] = std::make_unique<Parser::Mapping>();
            if (!maps[file]->Open(Aot::game_directory / index.files[file])) maps[file].reset();
        }
        return maps[file].get();
    };
    // A recipe's code: the parser's programs with its hashes, and the files that hold them.
    const auto files_of = [&](const Recipe& r, std::vector<u32>& files) {
        const Parser::Program* p = nullptr;
        if (const auto it = by_code.find(r.h.code_hash); it != by_code.end())
            for (u32 pi : it->second)
                // A recipe that carries its own fetch shader (the engine generated it) needs only the program's code.
                if (!r.fetch.empty() || index.programs[pi].fetch_hash == r.h.fetch_hash)
                    p = p ? p : &index.programs[pi], files.push_back(index.programs[pi].file);
        return p;
    };
    // What the player's runs used (with a binary), per file of its program, in the order they met it: made ready when the game
    // opens the file (or now, for a file already open).
    const auto give_hot = [&] {
        std::vector<std::vector<ShaderCache::Hot>> hot(index.files.size());
        std::vector<u32> files;
        for (const Recipe& r : recipes) {
            if (rect_variant(r)) continue;
            const u64 key = r.Key();
            files.clear();
            if (caps.path == ShaderPath::Objects) {
                const u64 binary = BinaryKey(cache.ContentOf(key));
                if (cache.ContainsBinary(binary) && files_of(r, files))
                    for (u32 f : files) hot[f].push_back({key, binary, r.h.stage});
            } else if (cache.Contains(key) && files_of(r, files)) {
                for (u32 f : files) hot[f].push_back({key, 0, r.h.stage});
            }
        }
        for (u32 f = 0; f < index.files.size(); ++f)
            if (const std::string name = f ? WadName(index.files[f].c_str()) : "EBOOT"; !name.empty() && !hot[f].empty()) cache.SetWadHot(name, std::move(hot[f]));
    };
    give_hot();
    if (!build) {
        Say("AOT: recent build; skipping all startup compilation for this launch (used shaders listed for their WADs, %.1f s)\n", seconds());
        return;
    }
    const auto place = [&](Job& job) { job.prog = files_of(job.recipe, job.files); };
    // The program's code and fetch shader as translator input (copied: the translator wants aligned words).
    const auto load = [&](const Job& job, std::vector<u32>& code, std::vector<u32>& fetch) {
        if (!job.code.empty()) {
            code.resize(job.code.size() / 4), fetch.resize(job.fetch.size() / 4);
            std::memcpy(code.data(), job.code.data(), code.size() * 4);
            if (!fetch.empty()) std::memcpy(fetch.data(), job.fetch.data(), fetch.size() * 4);
            if (!job.recipe.fetch.empty()) fetch = job.recipe.fetch;
            return true;
        }
        const Parser::Mapping* map = job.prog ? source(job.prog->file) : nullptr;
        // The spans come from a file (the index, a kept contract): checked against the mapping in hand before any copy.
        if (!map || !job.prog->size || !Inside(job.prog->start, job.prog->size, map->size) || !Inside(job.prog->fetch_start, job.prog->fetch_size, map->size)) return false;
        code.resize(job.prog->size / 4);
        std::memcpy(code.data(), map->data + job.prog->start, code.size() * 4);
        if (!job.recipe.fetch.empty()) {
            fetch = job.recipe.fetch;
        } else {
            fetch.resize(job.prog->fetch_size / 4);
            if (!fetch.empty()) std::memcpy(fetch.data(), map->data + job.prog->fetch_start, fetch.size() * 4);
        }
        return true;
    };

    std::vector<std::vector<u64>> wad_keys(index.files.size()), wad_binaries(index.files.size());
    // emitted: SPIR-V made by the translator; stored: of those, the SPIR-V the cache did not hold; binaries: the driver's compiles
    // (a content is compiled once). The times are a job's split.
    std::atomic<u32> emitted = 0, stored = 0, binaries = 0, missing = 0, failed = 0;
    std::atomic<u64> spirv_bytes = 0, binary_bytes = 0, emit_ns = 0, driver_ns = 0;
    std::unordered_set<u64> building;  // binary keys being compiled by a job (under `lock`)
    std::map<std::string, u32> reasons;  // why variants failed, under `lock`
    const auto fail = [&](const std::string& why) {
        std::scoped_lock l(lock);
        ++reasons[why.substr(0, 100)];
    };
    // What a job costs, for the remaining-time estimate: the driver's compile is ~98% of the time and follows the program's size.
    const auto weight = [](const Job& job) { return 64u + u32((job.code.size() ? job.code.size() : job.prog ? job.prog->size : 0) / 4); };
    // What came of a job, one element each (the workers write their own). None: no code, an exception or a failure of the cache or the
    // driver, which says nothing about the variant.
    enum class Outcome : u8 { None, Settled, Refused };
    struct Result {
        Outcome outcome = Outcome::None;
        Negative negative{};  // Refused
    };
    // Builds the jobs. Prints what came of them (the first runs of a generator are read from this).
    const auto run = [&](const char* what, std::vector<Job>& jobs) {
        std::vector<Result> results(jobs.size());
        // A job without code (its program is not in the game's files) never compiles: alone it must not re-arm the cooldown.
        // Armed before the work, so a crash in the translator or the driver trips the breaker for the next launch.
        if (std::ranges::any_of(jobs, [](const Job& j) { return j.spirv || j.prog || !j.code.empty(); })) Gow3::BeginAotBuild();
        emitted = stored = binaries = missing = failed = 0, spirv_bytes = binary_bytes = emit_ns = driver_ns = 0, reasons.clear();
        const auto start = std::chrono::steady_clock::now();
        const auto since = [](std::chrono::steady_clock::time_point t) { return u64((std::chrono::steady_clock::now() - t).count()); };
        for (const Job& job : jobs) cache.Queued(weight(job));
        // The cheapest way to a job's result first: the key is indexed (nothing to translate); else the translator emits the SPIR-V,
        // stored only if no variant made it already. The driver compiles a content once: a binary depends on the SPIR-V and its
        // stage only (Create's other inputs are fixed).
        RunParallel(jobs.size(), [&](size_t k) {
            Job& job = jobs[k];
            const Recipe& r = job.recipe;
            const auto stage = Gcn::Stage(r.h.stage);
            const u32 w = weight(job);
            u64 content = cache.ContentOf(job.key);
            if (!content) {
                std::vector<u32> code, fetch;
                if (!load(job, code, fetch)) return ++missing, cache.Completed(w);
                const auto t = std::chrono::steady_clock::now();
                Gcn::Input in = r.Input();
                in.code = code, in.fetch = fetch;
                const Gcn::Analysis analysis = Gcn::Analyze(in);
                const std::vector<Gcn::SlotSpec> specs = r.Specs();
                std::string err;
                std::vector<u32> spirv;
                u64 out_mask = 0;
                const bool ok = Gcn::EmitSpirv(analysis, in, specs, spirv, out_mask, err, true);
                emit_ns += since(t), ++emitted;
                if (!ok) {
                    ++failed, fail(std::format("stage {}: {}", (int)stage, err));
                    const std::optional<Negative> negative = Classify(job.key, stage, analysis, specs, err);
                    results[k] = negative ? Result{Outcome::Refused, *negative} : Result{Outcome::Settled};
                    return cache.Completed(w);
                }
                stored += !cache.ContainsContent(ShaderCache::ContentHash(spirv, out_mask)), spirv_bytes += spirv.size() * 4;
                if (!(content = cache.Store(job.key, r.h.stage, out_mask, spirv))) return ++failed, fail("cache write failed"), cache.Completed(w);
            }
            bool has_binary = false;
            u64 binary_key = 0;
            if (caps.path == ShaderPath::Objects) {
                binary_key = BinaryKey(content);
                has_binary = cache.ContainsBinary(binary_key);
                if (!has_binary) {
                    {
                        std::scoped_lock l(lock);
                        has_binary = !building.insert(binary_key).second;  // another job is making it: listed for the WAD as if done
                    }
                    if (!has_binary) {  // the driver's code for this GPU, so the game loads it without compiling
                        auto hit = cache.Find(job.key);
                        // Same content from another job: it is linked as soon as reserved, its writer may still be compressing it.
                        for (int wait = 0; !hit && wait < 2000; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1)), hit = cache.Find(job.key);
                        const VkShaderStageFlags next_stage = stage == Gcn::Stage::Vertex ? VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_GEOMETRY_BIT : 0;
                        const auto t = std::chrono::steady_clock::now();
                        if (!hit) {
                            ++failed, fail("cached SPIR-V unreadable");
                        } else if (const VkShaderEXT s = Create(hit->spirv, vk_stage[r.h.stage], next_stage)) {
                            const auto data = Binary(s);
                            has_binary = !data.empty() && cache.StoreBinary(binary_key, hit->out_mask, data);
                            DestroyShader(dev, s, nullptr);
                            binaries += has_binary, binary_bytes += data.size();
                        } else {
                            fail(std::format("stage {}: the driver rejected the SPIR-V", (int)stage));
                        }
                        driver_ns += since(t);
                    }
                }
            }
            std::scoped_lock l(lock);
            for (u32 f : job.files) {
                wad_keys[f].push_back(job.key);
                if (has_binary) wad_binaries[f].push_back(binary_key);
            }
            if (has_binary || caps.path != ShaderPath::Objects) results[k].outcome = Outcome::Settled;
            cache.Completed(w);
        });
        const auto each = [](std::atomic<u64>& ns, u32 n) { return n ? ns.load() / 1e6 / n : 0.0; };
        Say(
                     "AOT: %s: %zu jobs: %u emitted as SPIR-V (%.3f ms each, %.1f KB), %u new SPIR-V stored, %u binaries (%.1f KB, %.2f ms each), "
                     "%u without code, %u failed (%.1f s)\n",
                     what, jobs.size(), emitted.load(), each(emit_ns, emitted), spirv_bytes.load() / 1024.0, stored.load(),
                     binaries.load(), binary_bytes.load() / 1024.0, each(driver_ns, binaries), missing.load(), failed.load(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        for (const auto& [why, count] : reasons) Say("AOT:   %u x %s\n", count, why.c_str());
        return results;
    };

    // The recipes first, all of them: what the player's runs met and what the JIT had to translate during play.
    std::vector<Job> jobs;
    std::vector<u64> compute_keys;
    for (const Recipe& r : recipes) {
        const u64 key = r.Key();
        if (r.h.stage == u8(Gcn::Stage::Compute)) compute_keys.push_back(key);
        if (!rect_variant(r) && (!(r.h.reserved & 0xFFFFu) || blend_interlock) && pending_of(key)) jobs.push_back({r, key, cache.Contains(key), nullptr, {}});
    }
    const size_t recipe_compute = compute_keys.size();
    for (Job& job : jobs) place(job);
    // Grouped by WAD (each by its first file, in the order the runs met them): the file keeps what a WAD's runs used together.
    std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return (a.files.empty() ? ~0u : a.files[0]) < (b.files.empty() ? ~0u : b.files[0]); });
    {   // why recipes have no code (stage: found by code hash only / not found at all)
        std::map<std::string, u32> lost;
        for (const Job& job : jobs)
            if (!job.prog) ++lost[std::format("stage {} fetch {} code {}", job.recipe.h.stage, job.recipe.h.fetch_hash ? "yes" : "none", by_code.contains(job.recipe.h.code_hash) ? "known" : "unknown")];
        for (const auto& [why, count] : lost) Say("AOT:   no code: %u %s\n", count, why.c_str());
    }
    Aot::SetPhase(Aot::Phase::Recipes);
    run("recipes", jobs);

    // Then everything the game's own data implies: every program of the catalog with the configurations the engine can
    // request, in the order of the parse. Cached WAD variants still count toward the fixed lazy budget; recipes and
    // embedded variants do not consume it. The catalog's mappings stay open while the jobs read their code from them.
    std::unordered_map<std::string, u32> file_of;  // WAD name -> index of the parser's files
    for (u32 f = 1; f < index.files.size(); ++f) file_of.emplace(WadName(index.files[f].c_str()), f);
    std::unique_ptr<Catalog::Data> catalog;
    jobs.clear();
    Aot::SetPhase(Aot::Phase::Catalog);
    const bool need_pl = caps.path != ShaderPath::Objects;
    ContractScope scope{cache.Directory(), Aot::sample_log2, index.stamp, no_srnf, need_pl, {}};
    for (const std::string& file : index.files) {
        std::error_code ec;
        const std::uintmax_t size = std::filesystem::file_size(Aot::game_directory / file, ec);
        scope.file_sizes.push_back(ec ? 0 : size);
    }
    Contract contract;
    u64 pair = 0;  // checksum of the pair on the disk that holds `contract` (0: none)
    std::deque<Parser::Program> kept_code;  // where the code of the variants read from the file lies, for their jobs
    size_t wad_total = 0, embedded_pending = 0;
    Negatives negatives;
    size_t refused_before = 0;
    bool whole = false, kept = false;  // `contract` is a complete reading; it came from the disk
    // A pending prediction an earlier launch saw the translator refuse. It still counts as a WAD variant, but takes no job, no place
    // in the lazy budget and no part in arming the cooldown. A variant a recipe asks for, or with SPIR-V, is never one.
    const auto refused = [&](const Recipe& r, u64 key) { return !recipe_keys.contains(key) && !cache.Contains(key) && negatives.Contains(key, r.h.stage); };
    if (LoadContract(scope, contract, pair)) {
        Say("AOT: contract of %zu variants read from the cache (%.1f s)\n", contract.variants.size(), seconds());
        negatives = ReadNegatives(scope, pair, contract.variants);
        whole = kept = true;
        for (Kept& v : contract.variants) {
            note_met(v.recipe, v.key);
            if (v.recipe.h.stage == u8(Gcn::Stage::Compute)) compute_keys.push_back(v.key);
            if (rect_variant(v.recipe)) continue;
            wad_total += v.file != 0;
            if (!pending_of(v.key)) continue;
            if (refused(v.recipe, v.key)) { ++refused_before; continue; }
            embedded_pending += v.file == 0;
            Parser::Program& at = kept_code.emplace_back();
            at.file = v.file, at.start = v.code_start, at.size = v.code_size, at.fetch_start = v.fetch_start, at.fetch_size = v.fetch_size;
            jobs.push_back({std::move(v.recipe), v.key, cache.Contains(v.key), &at, {v.file}});
        }
    } else try {
        catalog = std::make_unique<Catalog::Data>(Catalog::Read(Aot::game_directory, Gow3::Cpu::plan.shader_threads, scope.sample_class));
        Say("AOT: catalog of %zu WADs and %zu embedded programs (%.1f s)\n", catalog->files.size(), catalog->embedded.size(), seconds());
        for (const auto& file : catalog->files)
            if (!file.fatal.empty()) Say("AOT:   unreadable: %s\n", file.fatal.c_str());
        std::vector<Contracted> contracts;
        Contracts(*catalog, contracts, need_pl ? &contract.pipelines : nullptr);
        {   // how many of the player's recipes the contract predicted (all / with the engine's own fetch shader), and per path
            std::unordered_map<u64, u32> have;  // key -> paths
            u32 made[kContractPaths]{}, hits[kContractPaths]{}, alone[kContractPaths]{};
            for (const Contracted& c : contracts) {
                have.emplace(c.key, c.paths);
                for (u32 p = 0; p < kContractPaths; ++p) made[p] += c.paths >> p & 1;
            }
            {   // how the variants spread over programs, per stage
                std::unordered_set<u64> programs[3];
                u32 variants[3]{};
                for (const Contracted& c : contracts) programs[c.recipe.h.stage].insert(c.recipe.h.code_hash), ++variants[c.recipe.h.stage];
                static constexpr const char* names[]{"vs", "ps", "cs"};
                for (u32 s = 0; s < 3; ++s) Say("AOT:   %s: %u variants over %zu programs\n", names[s], variants[s], programs[s].size());
            }
            u32 all = 0, hit = 0, with_fetch = 0, hit_fetch = 0;
            for (const Recipe& r : recipes) {
                const auto found = have.find(r.Key());
                const bool in = found != have.end(), vs = !r.fetch.empty();
                ++all, hit += in, with_fetch += vs, hit_fetch += vs && in;
                if (in)
                    for (u32 p = 0; p < kContractPaths; ++p) hits[p] += found->second >> p & 1, alone[p] += found->second == 1u << p;
            }
            Say("AOT: contract predicted %u of %u recipes (%u of %u with a generated fetch shader)\n", hit, all, hit_fetch, with_fetch);
            for (u32 p = 0; p < kContractPaths; ++p)
                Say("AOT:   path %-22s %7u variants, %5u recipes predicted (%u only by it)\n", kContractPathNames[p], made[p], hits[p], alone[p]);
        }
        // Kept for the next launches: a reading that got every file, each variant's code placed in the parser's files.
        bool complete = std::ranges::all_of(catalog->files, [](const auto& file) { return file.fatal.empty(); });
        std::vector<u32> parser_file(catalog->files.size(), ~0u);  // Catalog::Data::files -> the parser's files
        for (size_t f = 0; f < parser_file.size(); ++f)
            if (const auto it = file_of.find(WadName(catalog->files[f].map->path.string().c_str())); it != file_of.end()) parser_file[f] = it->second;
        const auto file_index = [&](const Contracted& c) { return c.file == ~0u ? 0 : parser_file[c.file]; };
        contract.variants.reserve(contracts.size());
        for (const Contracted& c : contracts) {
            const u32 file = file_index(c);
            const Catalog::Mapping& map = c.file == ~0u ? *catalog->eboot : *catalog->files[c.file].map;
            const auto inside = [&](std::span<const u8> s) { return s.empty() || (s.data() >= map.data && s.data() + s.size() <= map.data + map.size); };
            if (file == ~0u || !inside(c.code) || !inside(c.fetch)) complete = false;
            if (!complete) break;
            contract.variants.push_back({c.recipe, c.key, u64(c.code.data() - map.data), c.fetch.empty() ? 0 : u64(c.fetch.data() - map.data), file, c.paths, u32(c.code.size()), u32(c.fetch.size())});
        }
        contract.has_pipelines = need_pl;
        if (complete) pair = PublishPair(scope, contract);
        whole = complete;
        negatives = ReadNegatives(scope, pair, contract.variants);
        for (Contracted& c : contracts) {
            const u32 file = file_index(c);
            note_met(c.recipe, c.key);
            if (c.recipe.h.stage == u8(Gcn::Stage::Compute)) compute_keys.push_back(c.key);
            if (rect_variant(c.recipe)) continue;
            wad_total += c.file != ~0u;
            if (!pending_of(c.key)) continue;
            if (refused(c.recipe, c.key)) { ++refused_before; continue; }
            embedded_pending += c.file == ~0u;
            Job job{std::move(c.recipe), c.key, cache.Contains(c.key), nullptr, {}, c.code, c.fetch};
            if (file != ~0u) job.files = {file};
            jobs.push_back(std::move(job));
        }
        if (pair) Say("AOT: contract of %zu variants kept for the next launches (%.1f s)\n", contract.variants.size(), seconds());
    } catch (const std::exception& e) {
        Say("AOT: catalog: %s\n", e.what());
    }
    if (need_pl && Aot::Sets::on) {  // before the lazy cut; the gates and the programs not built yet leave no key out either
        Inventory last;
        ReadInventory(scope.sample_class, last);
        Inventory now;
        now.head.gaps = whole ? 0 : u32(kPartialCatalog);
        now.head.pair = pair;
        if (!kept) now.head.unconverted = Aot::unconverted, now.head.unconverted_compute = Aot::unconverted_compute, now.head.gaps |= Aot::unconverted ? kUnconverted : 0;
        else if (last.head.pair == pair && !(last.head.gaps & kNotRead))
            now.head.unconverted = last.head.unconverted, now.head.unconverted_compute = last.head.unconverted_compute, now.head.gaps |= last.head.gaps & (kUnconverted | kUnknownConversion);
        else now.head.gaps |= kUnknownConversion;
        // The parser keeps only the index of a complete reading, its stamp after four words.
        struct { u32 head[4]; u64 stamp; } on_disk{};
        OpenFile index_file(index_path, OpenFile::How::Read);
        if (!index_file || !index_file.ReadFromStart({reinterpret_cast<u8*>(&on_disk), sizeof(on_disk)}) || on_disk.stamp != index.stamp) now.head.gaps |= kPartialIndex;
        std::vector<u8> recipe_file;
        ReadWhole(cache.Directory() / std::format("recipes-hash2-{}.bin", HashFamilyName()), kPairBytesMax, recipe_file);
        const u64 corpus[]{index.stamp, PieceHash::Stable64(recipe_file.data(), recipe_file.size())};
        now.head.corpus = PieceHash::Stable64(corpus, sizeof(corpus));
        auto& [graphics, compute] = now.keys;
        compute[kFromRecipes].assign(compute_keys.begin(), compute_keys.begin() + std::ptrdiff_t(recipe_compute));
        compute[kFromContract].assign(compute_keys.begin() + std::ptrdiff_t(recipe_compute), compute_keys.end());
        for (const GraphicsPipelineKey& r : Recipes::Instance().Pipelines(no_srnf, blend_interlock)) graphics[kFromRecipes].push_back(RenderedKey(caps, r).Hash());
        for (const ContractedPipeline& cp : contract.pipelines) {
            graphics[kFromContract].push_back(RenderedKey(caps, SceneKey(cp)).Hash());
            now.head.gated += cp.gate && !met_ps.contains(cp.gate);
            now.head.unbuilt += (cp.vs_key != kClearRectVsKey && !cache.Contains(cp.vs_key)) || (cp.ps_key && !cache.Contains(cp.ps_key));
        }
        for (auto& domain : now.keys)
            for (std::vector<u64>& keys : domain) SortUnique(keys);
        launch_inventory = std::move(now);
        ReportSets();
    }
    const size_t pending = jobs.size();
    const size_t wad_budget = (wad_total + 3) / 4;
    // Lazy AOT builds a quarter of the WAD variants per launch, the likeliest first: the EBOOT's, the PS variants of programs the
    // recipes met, the other PS, then the VS (the recipes' own are built already); parse order within each.
    const auto rank = [&](const Job& j) {
        if (!j.files.empty() && j.files[0] == 0) return 0;
        const auto stage = Gcn::Stage(j.recipe.h.stage);
        return stage == Gcn::Stage::Vertex ? 3 : stage == Gcn::Stage::Pixel && met_ps.contains(j.recipe.h.code_hash) ? 1 : 2;
    };
    std::ranges::stable_sort(jobs, {}, rank);
    if (Aot::lazy) jobs.resize(std::min(pending, embedded_pending + wad_budget));
    Say("AOT: contract: %zu WAD variants total, %zu pending (%zu embedded), %zu started now%s\n",
        wad_total, pending, embedded_pending, jobs.size(), Aot::lazy ? " (lazy: 25% of WAD total)" : "");
    if (refused_before) Say("AOT: contract: %zu predictions the translator refused in an earlier launch, not tried again\n", refused_before);
    Aot::SetPhase(Aot::Phase::Variants);
    const std::vector<Result> results = run("contract", jobs);
    if (pair && HasNegatives(scope) && negatives.readable) {
        std::vector<Negative> fresh;
        for (const Result& r : results)
            if (r.outcome == Outcome::Refused && !recipe_keys.contains(r.negative.key)) fresh.push_back(r.negative);
        const auto unsettled = std::ranges::count(results, Outcome::None, &Result::outcome);
        if (!fresh.empty() && unsettled) Say("AOT: contract: %zu refusals not kept: %zu jobs have no result\n", fresh.size(), size_t(unsettled));
        else if (!fresh.empty()) PublishNegatives(scope, pair, std::move(fresh));
    }

    if (caps.path != ShaderPath::Objects) AotPipelines(contract.pipelines, std::move(compute_keys), met_keys, met_ps);

    Aot::SetPhase(Aot::Phase::Finalizing);
    for (u32 f = 0; f < index.files.size(); ++f)
        if (const std::string name = f ? WadName(index.files[f].c_str()) : "EBOOT"; !name.empty() && !wad_keys[f].empty())
            cache.SetWadKeys(name, wad_keys[f], wad_binaries[f]);
    give_hot();  // again, with the binaries this build made
    if (caps.path != ShaderPath::Objects) SavePipelineCache();
    cache.Finish();
    // The game waited for the build, so the WADs it opened meanwhile warmed their shaders but not their pipelines (the WAD
    // thread warms those only from here on): made now, before the first frames draw with them.
    if (caps.path != ShaderPath::Objects) {
        const auto warm_start = std::chrono::steady_clock::now();
        const auto made = [&] { std::shared_lock lock(prog_lock); return pipelines.size(); };
        const size_t before = made();
        WarmPipelines();
        Say("AOT: %zu pipelines made for the first frames (%.1f s)\n", made() - before,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_start).count());
    }
    Say("AOT: done (%.1f s)\n", seconds());
}
} // namespace Gpu
