// SPDX-License-Identifier: GPL-2.0-or-later
// Which keys the runs demanded against what the AOT knows, per sample class (GOW3_AOT_SETS).
#include "gpu/shaders/aot_internal.h"

namespace Gpu {
namespace AotDetail {

namespace {

// What one sample class knows of the manifest's keys, for the set difference of debug runs: aot-sets-hash2-<aes|xxh>-s<class>.cache.
// Its contract and recipes as its last eligible launch read them, before the lazy cut, and every demand of its launches.
constexpr u32 kSetsMagic = 0x53533347;  // "G3SS"

constexpr u16 kSetsVersion = 1;

}  // namespace

namespace {

static_assert(sizeof(InventoryHead) == 88 && offsetof(InventoryHead, rules) == 32 && offsetof(InventoryHead, counts) == 56 && offsetof(InventoryHead, checksum) == 80);

}  // namespace

namespace {

constexpr u64 kInventoryBytesMax = sizeof(InventoryHead) + u64(kSectionItemsMax) * kSources * Aot::Sets::kDomains * sizeof(u64);

}  // namespace

void SortUnique(std::vector<u64>& keys) {
    std::ranges::sort(keys);
    const auto repeated = std::ranges::unique(keys);
    keys.erase(repeated.begin(), repeated.end());
}

namespace {

u64 InventoryRules() {
    const u64 parts[]{Aot::Sets::manifest.rules, kKeptFormat, kAotPipelineVersion, HashFamily()};
    return PieceHash::Stable64(parts, sizeof(parts));
}

std::vector<u8> EncodeInventory(unsigned sample_class, u64 rules, const Inventory& inventory) {
    InventoryHead head = inventory.head;
    head.magic = kSetsMagic, head.version = kSetsVersion, head.head_size = sizeof(head);
    head.sample_class = u8(sample_class), head.family = HashFamily(), head.rules = rules, head.checksum = 0;
    std::vector<u8> bytes(sizeof(head));
    for (size_t d = 0; d < Aot::Sets::kDomains; ++d)
        for (size_t s = 0; s < kSources; ++s) {
            const std::vector<u64>& keys = inventory.keys[d][s];
            head.counts[d][s] = u32(keys.size());
            const auto* data = reinterpret_cast<const u8*>(keys.data());
            bytes.insert(bytes.end(), data, data + keys.size() * sizeof(u64));
        }
    std::memcpy(bytes.data(), &head, sizeof(head));
    head.checksum = Checksum(bytes, offsetof(InventoryHead, checksum));
    std::memcpy(bytes.data(), &head, sizeof(head));
    return bytes;
}

FileState DecodeInventory(unsigned sample_class, u64 rules, std::span<u8> bytes, Inventory& out) {
    Inventory in;
    if (bytes.size() < sizeof(in.head)) return FileState::Damaged;
    std::memcpy(&in.head, bytes.data(), sizeof(in.head));
    u64 size = sizeof(in.head);
    for (const auto& domain : in.head.counts)
        for (const u32 count : domain) size += u64(count) * sizeof(u64);
    if (in.head.magic != kSetsMagic || in.head.version != kSetsVersion || in.head.head_size != sizeof(in.head) || in.head.sample_class != sample_class ||
        in.head.family != HashFamily() || in.head.reserved || in.head.unconverted_compute > in.head.unconverted || size != bytes.size() ||
        in.head.checksum != Checksum(bytes, offsetof(InventoryHead, checksum)))
        return FileState::Damaged;
    if (in.head.rules != rules) return FileState::Stale;
    size_t at = sizeof(in.head);
    for (size_t d = 0; d < Aot::Sets::kDomains; ++d)
        for (size_t s = 0; s < kSources; ++s) {
            std::vector<u64>& keys = in.keys[d][s];
            keys.resize(in.head.counts[d][s]);
            if (!keys.empty()) std::memcpy(keys.data(), bytes.data() + at, keys.size() * sizeof(u64));
            at += keys.size() * sizeof(u64);
            if (std::ranges::adjacent_find(keys, std::ranges::greater_equal{}) != keys.end()) return FileState::Damaged;
        }
    out = std::move(in);
    return FileState::Valid;
}

std::filesystem::path InventoryPath(unsigned sample_class) {
    return ShaderCache::Instance().Directory() / std::format("aot-sets-hash2-{}-s{}.cache", HashFamilyName(), sample_class);
}

}  // namespace

FileState ReadInventory(unsigned sample_class, Inventory& out) {
    std::vector<u8> bytes;
    const FileState state = ReadWhole(InventoryPath(sample_class), kInventoryBytesMax, bytes);
    return state == FileState::Valid ? DecodeInventory(sample_class, InventoryRules(), bytes, out) : state;
}

namespace {

// `now` takes over what `last` read when this launch read nothing itself; the demands add up.
void MergeInventory(Inventory& now, const Inventory& last) {
    if (now.head.gaps & kNotRead) {
        now.head = last.head;
        for (size_t d = 0; d < Aot::Sets::kDomains; ++d)
            for (const size_t s : {kFromContract, kFromRecipes}) now.keys[d][s] = last.keys[d][s];
    }
    for (size_t d = 0; d < Aot::Sets::kDomains; ++d) {
        std::vector<u64>& demands = now.keys[d][kFromDemands];
        demands.insert(demands.end(), last.keys[d][kFromDemands].begin(), last.keys[d][kFromDemands].end());
        SortUnique(demands);
    }
}

// M against E, both ascending: |M| = kept + candidates, |E| = kept + absent.
struct Difference {
    size_t kept = 0, absent = 0;
    std::vector<u64> candidates;  // of M, asked for by nothing in E
};

Difference Compare(std::span<const u64> m, std::span<const u64> e) {
    Difference d;
    for (size_t i = 0, j = 0; i < m.size() || j < e.size();) {
        if (j == e.size() || (i < m.size() && m[i] < e[j])) d.candidates.push_back(m[i++]);
        else if (i == m.size() || e[j] < m[i]) ++d.absent, ++j;
        else ++d.kept, ++i, ++j;
    }
    return d;
}

// E of a domain, by the manifest's keys. A compute key is there under its shader's content; one without a content yet is `pending`.
struct Known {
    std::vector<u64> keys;               // ascending
    std::array<size_t, kSources> from{};  // a key can have several sources
    size_t pending = 0;
};

Known KnownKeys(std::span<const Inventory> classes, Aot::Sets::Domain domain) {
    const auto content_of = [](u64 key) -> u64 {
        ShaderCache& cache = ShaderCache::Instance();
        if (const u64 content = cache.ContentOf(key)) return content;
        const auto unwritten = cache.Find(key);  // stored by this run, not in the file yet
        return unwritten ? ShaderCache::ContentHash(unwritten->spirv, unwritten->out_mask) : 0;
    };
    Known known;
    std::vector<u64> pending;
    for (size_t s = 0; s < kSources; ++s) {
        std::vector<u64> keys;
        for (const Inventory& c : classes)
            for (const u64 key : c.keys[domain][s]) {
                const u64 k = domain == Aot::Sets::kCompute ? content_of(key) : key;
                (k ? keys : pending).push_back(k ? k : key);
            }
        SortUnique(keys);
        known.from[s] = keys.size();
        known.keys.insert(known.keys.end(), keys.begin(), keys.end());
    }
    SortUnique(known.keys), SortUnique(pending);
    known.pending = pending.size();
    return known;
}

}  // namespace

Inventory launch_inventory;  // of the active class: what this launch read, until then only kNotRead

namespace {

std::mutex demands_lock;

std::array<std::unordered_set<u64>, Aot::Sets::kDomains> demands;

size_t reported_demands = SIZE_MAX;  // of `demands`, in the last report

}  // namespace

void ReportSets() {
    const unsigned active = Aot::sample_log2;
    if (active >= kSampleClasses) return;
    std::array<Inventory, kSampleClasses> classes;
    std::array<FileState, kSampleClasses> states;
    {
        const WriterLock lock({ShaderCache::Instance().Directory(), active, 0, false, false, {}});
        for (unsigned c = 0; c < kSampleClasses; ++c) states[c] = ReadInventory(c, classes[c]);
        Inventory now = launch_inventory;
        {
            std::scoped_lock l(demands_lock);
            reported_demands = 0;
            for (size_t d = 0; d < Aot::Sets::kDomains; ++d) {
                now.keys[d][kFromDemands].assign(demands[d].begin(), demands[d].end());
                reported_demands += demands[d].size();
            }
        }
        size_t unsaved = 0;  // demands of this launch the file does not hold yet
        for (size_t d = 0; d < Aot::Sets::kDomains; ++d)
            unsaved += std::ranges::count_if(now.keys[d][kFromDemands], [&](u64 key) { return !std::ranges::binary_search(classes[active].keys[d][kFromDemands], key); });
        MergeInventory(now, classes[active]);
        const std::vector<u8> bytes = EncodeInventory(active, InventoryRules(), now);
        const bool changed = states[active] != FileState::Valid || bytes != EncodeInventory(active, InventoryRules(), classes[active]);
        const auto path = InventoryPath(active);
        bool saved = !changed;
        if (lock && changed && states[active] != FileState::Unreadable && bytes.size() <= kInventoryBytesMax) {
            Aot::RemoveStaleTemporaries(path.parent_path(), path.filename().native(), true);
            saved = Publish(path, bytes);
        }
        if (!saved) {
            std::scoped_lock l(demands_lock);
            reported_demands = SIZE_MAX;  // the next Report() tries again
            Say("AOT sets: s%u: not written, %zu demands of this session are not in the file\n", active, unsaved);
        }
        classes[active] = std::move(now);
    }
    std::array<std::string, Aot::Sets::kDomains> partial;  // why a domain's candidates are only a bound
    const auto lacks_in = [&](size_t domain, const std::string& what) { partial[domain] += (partial[domain].empty() ? "" : ", ") + what; };
    const auto lacks = [&](const std::string& what) { lacks_in(Aot::Sets::kGraphics, what), lacks_in(Aot::Sets::kCompute, what); };
    if (launch_inventory.head.gaps & kNotRead) lacks("this launch read no contract (cooldown or JIT)");
    for (unsigned c = 0; c < kSampleClasses; ++c) {
        const InventoryHead& h = classes[c].head;
        if (h.gaps & kNotRead) {
            lacks(std::format("s{} not read", c));
            continue;
        }
        if (h.gaps & kPartialIndex) lacks(std::format("s{} files unread by the parser", c));
        if (h.gaps & kPartialCatalog) lacks(std::format("s{} catalog incomplete", c));
        if (h.gaps & kUnconverted) {
            if (const u32 n = h.unconverted - h.unconverted_compute) lacks_in(Aot::Sets::kGraphics, std::format("s{} {} configurations not derived", c, n));
            if (const u32 n = h.unconverted_compute) lacks_in(Aot::Sets::kCompute, std::format("s{} {} configurations not derived", c, n));
        }
        if (h.gaps & kUnknownConversion) lacks(std::format("s{} contract of unknown conversion", c));
        if (!(classes[active].head.gaps & kNotRead) && h.corpus != classes[active].head.corpus) lacks(std::format("s{} of other files or recipes", c));
        const auto& [graphics, compute] = classes[c].keys;
        Say("AOT sets: s%u: contract %zu graphics %zu compute, recipes %zu/%zu, demanded %zu/%zu; %u pipelines wait for their PS in the recipes, %u for their programs\n",
            c, graphics[kFromContract].size(), compute[kFromContract].size(), graphics[kFromRecipes].size(), compute[kFromRecipes].size(),
            graphics[kFromDemands].size(), compute[kFromDemands].size(), h.gated, h.unbuilt);
    }
    const Aot::Sets::Manifest& m = Aot::Sets::manifest;
    Say("AOT sets: M: %s\n", m.origin.c_str());
    if (!m.loaded) return Say("AOT sets: no manifest to compare with\n");
    for (const Aot::Sets::Domain domain : {Aot::Sets::kGraphics, Aot::Sets::kCompute}) {
        const char* name = domain == Aot::Sets::kGraphics ? "graphics" : "compute";
        const Known e = KnownKeys(classes, domain);
        const Difference d = Compare(m.keys[domain], e.keys);
        std::string open = partial[domain];
        if (e.pending) open += std::format("{}{} keys without a shader yet", open.empty() ? "" : ", ", e.pending);
        Say("AOT sets: %s: M %zu = %zu kept + %zu candidates; E %zu = %zu kept + %zu absent (contract %zu, recipes %zu, demanded %zu); %s%s\n", name,
            m.keys[domain].size(), d.kept, d.candidates.size(), e.keys.size(), d.kept, d.absent, e.from[kFromContract], e.from[kFromRecipes],
            e.from[kFromDemands], open.empty() ? "conclusive" : "inconclusive, the candidates are an upper bound: ", open.c_str());
        constexpr size_t kListed = 64, kPerLine = 8;
        for (size_t k = 0; k < std::min(d.candidates.size(), kListed); k += kPerLine) {
            std::string line;
            for (size_t i = k; i < std::min({k + kPerLine, d.candidates.size(), kListed}); ++i) line += std::format(" {:016x}", d.candidates[i]);
            Say("AOT sets:   %s candidates%s\n", name, line.c_str());
        }
    }
}

GraphicsPipelineKey RenderedKey(const DynamicCaps& caps, GraphicsPipelineKey k) {
    if (!(k.state.flags & FixedPipelineState::kHasPs)) k.ps_key = 0;
    if (!(k.state.flags & FixedPipelineState::kHasGs)) k.gs_mask = 0;
    k.state.Canonicalize(caps);
    return k;
}

GraphicsPipelineKey SceneKey(const ContractedPipeline& cp) {
    GraphicsPipelineKey k{cp.vs_key, cp.ps_key, cp.gs_mask, cp.state};
    if (!k.state.samples) k.state.samples = u8(1u << Aot::sample_log2);
    return k;
}

} // namespace AotDetail

using namespace AotDetail;

void Aot::Sets::Demand(Domain domain, u64 key) {
    std::scoped_lock l(demands_lock);
    demands[domain].insert(key);
}

void Aot::Sets::Report() {
    {
        std::scoped_lock l(demands_lock);
        if (demands[kGraphics].size() + demands[kCompute].size() == reported_demands) return;
    }
    ReportSets();
}
} // namespace Gpu
