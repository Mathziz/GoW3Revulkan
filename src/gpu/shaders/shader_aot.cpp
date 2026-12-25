// SPDX-License-Identifier: GPL-2.0-or-later
#include "gpu/shaders/aot_internal.h"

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
    const auto parallel = [&](size_t count, auto&& body) {
        std::atomic<size_t> next = 0;
        std::vector<std::jthread> workers;
        for (unsigned t = 0; t < Gow3::Cpu::plan.shader_threads; ++t)
            workers.emplace_back([&] {
                for (size_t k; (k = next++) < count;) try {
                    body(k);
                } catch (const std::exception& e) {
                    Say("AOT: %s\n", e.what());
                }
            });
    };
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
        parallel(jobs.size(), [&](size_t k) {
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

    using Clock = std::chrono::steady_clock;
    if (caps.path != ShaderPath::Objects) {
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
        for (const ContractedPipeline& cp : contract.pipelines)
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
            for (const ContractedPipeline& cp : contract.pipelines)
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
        parallel(compute_keys.size(), [&](size_t i) {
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
            parallel(count, [&](size_t i) { check(pl_jobs[first + i]); });
            if (first + count == pl_jobs.size()) break;
            const auto release_start = Clock::now();
            dead_libraries.clear(), dead_modules.clear();
            for (const auto& [k, p] : temp.prerast) dead_libraries.push_back(p);
            for (const auto& [k, p] : temp.frag) dead_libraries.push_back(p);
            for (const auto& [k, m] : temp.mods) dead_modules.push_back(m);
            temp.prerast.clear(), temp.frag.clear(), temp.mods.clear();
            // vkDestroy* synchronizes per object only: the threads share the slice.
            parallel(dead_libraries.size() + dead_modules.size(), [&](size_t i) {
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
        // Both parallel() groups have joined: the last slice and the output libraries go with `owner` at the end of this scope.
    }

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
