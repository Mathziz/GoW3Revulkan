// SPDX-License-Identifier: GPL-2.0-or-later
// The kept contract of the game's data and the refused predictions, on disk.
#include "gpu/shaders/aot_internal.h"
#include <bit>
#include <cstdarg>
#include <limits>

namespace Gpu::AotDetail {

void Say(const char* format, ...) {
    char text[2048];
    va_list args;
    va_start(args, format);
    const int n = std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    std::fputs(text, stderr);
    std::string_view line(text, size_t(std::clamp(n, 0, int(sizeof text) - 1)));
    while (!line.empty() && line.back() == '\n') line.remove_suffix(1);
    if (!line.empty()) Gow3::Log(line);
}

namespace {

constexpr u32 kKeptPlMagic = 0x50433347, kKeptPlFormat = 2;  // "G3CP"; 2: ContractedPipeline with its gate

struct KeptHead { u32 magic, format; u64 stamp; u32 count, reserved; };

struct KeptFixed { RecipeHead h; u64 key, code_start, fetch_start; u32 file, paths, code_size, fetch_size, fetch_words, reserved; };

// A sample class's contract, both sections in one file: contract-pair-hash2-<aes|xxh>-s<class>-<a|b>.cache. A write goes to the bank
// the launch does not use, so the last whole generation outlives any failure.
constexpr u32 kPairMagic = 0x504B3347;  // "G3KP"

constexpr u16 kPairVersion = 1, kPairHasPipelines = 1u << 0;

}  // namespace

namespace {

constexpr unsigned kBanks = 2;

struct PairHead {
    u32 magic;
    u16 version, head_size;
    u8 sample_class, family;
    u16 flags;
    u32 reserved;
    u64 stamp_v, stamp_p;    // KeptStamp of the variants and of the pipelines (0: no pipelines)
    u64 bytes_v, bytes_p;    // each section with its KeptHead, in this order
    u64 generation;
    u64 checksum;            // Checksum of the whole file
};

static_assert(std::endian::native == std::endian::little);

static_assert(sizeof(RecipeHead) == 200 && sizeof(KeptHead) == 24 && sizeof(KeptFixed) == 248);

static_assert(sizeof(PairHead) == 64 && offsetof(PairHead, flags) == 10 && offsetof(PairHead, stamp_v) == 16 && offsetof(PairHead, bytes_v) == 32 &&
              offsetof(PairHead, generation) == 48 && offsetof(PairHead, checksum) == 56);

}  // namespace

namespace {

// `version`: of the rules the kept list comes from (kKeptFormat, kAotPipelineVersion); its keys follow kAotCacheVersion.
u64 KeptStamp(const ContractScope& scope, unsigned sample_class, u32 version) {
    const u64 parts[]{scope.files_stamp, sample_class, kAotCacheVersion, version};
    const u64 h = PieceHash::Stable64(parts, sizeof(parts));
    return scope.no_srnf ? (h ^ 0x53544F524E4F5244ull) : h;
}

}  // namespace

u64 Checksum(std::span<u8> bytes, size_t at) {
    u64 stored;
    std::memcpy(&stored, bytes.data() + at, sizeof(stored));
    std::memset(bytes.data() + at, 0, sizeof(stored));
    const u64 h = PieceHash::Stable64(bytes.data(), bytes.size());
    std::memcpy(bytes.data() + at, &stored, sizeof(stored));
    return h;
}

FileState ReadWhole(const std::filesystem::path& path, u64 most, std::vector<u8>& out) {
    OpenFile file(path, OpenFile::How::Read);
    if (!file && OpenFile::WasMissing()) return FileState::Absent;
    const std::int64_t size = file ? file.Size() : -1;
    if (size >= 0 && u64(size) > most) return FileState::Damaged;
    if (size >= 0) {
        out.resize(size_t(size));
        if (file.ReadFromStart(out)) return FileState::Valid;
    }
    Say("AOT: %s: %s\n", path.filename().string().c_str(), Gow3::HostError("Read").c_str());
    return FileState::Unreadable;
}

bool Publish(const std::filesystem::path& path, std::span<const u8> bytes) {
    auto temporary = path;
    temporary += std::format(".{}.tmp", Gow3::ProcessId());
    const std::string name = path.filename().string();
    const auto failed = [&](const char* step) { return Say("AOT: %s not written: %s\n", name.c_str(), Gow3::HostError(step).c_str()), false; };
    OpenFile file(temporary, OpenFile::How::CreateNew);
    if (!file) return failed("Create");
    std::vector<u8> back(bytes.size());
    const char* step = !file.Write(bytes)                                              ? "Write"
                       : !file.Flush()                                                 ? "Flush"
                       : !file.ReadFromStart(back) || !std::ranges::equal(back, bytes) ? "Read back"
                       : !file.Close()                                                 ? "Close"
                       : !Gow3::ReplaceFile(temporary, path)                           ? "Replace"
                                                                                       : nullptr;
    if (step) {
        failed(step);
        file.Close();
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        return false;
    }
#ifndef _WIN32
    const int directory = open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    const bool synced = directory >= 0 && fsync(directory) == 0;
    if (!synced) failed("Sync the directory");
    if (directory >= 0) close(directory);
    return synced;
#else
    return true;
#endif
}

namespace {

bool ValidVariant(const ContractScope& scope, const KeptFixed& f, const Recipe& r) {
    const RecipeHead& h = r.h;
    constexpr u32 kInterlockBits = 0x1FF, kNoSrnfBit = 1u << 16;  // RecipeHead::reserved: Input::blend_interlock and Recipe::Adapt's bit
    if (h.stage > u8(Gcn::Stage::Compute) || h.rect > 1 || (h.reserved & ~(kInterlockBits | kNoSrnfBit)) || ((h.reserved & kNoSrnfBit) != 0) != scope.no_srnf ||
        std::ranges::any_of(h.mrt_class, [](u8 c) { return c > u8(Gcn::Class::Sint); }))
        return false;
    if (f.reserved || f.paths >> kContractPaths || f.file >= scope.file_sizes.size()) return false;
    const u64 file_size = scope.file_sizes[f.file];
    if (!f.code_size || !Inside(f.code_start, f.code_size, file_size)) return false;
    // A fetch shader is the engine's (its words are in the recipe) or the file's own, and only a vertex program has one.
    if (f.fetch_size ? !r.fetch.empty() || !Inside(f.fetch_start, f.fetch_size, file_size) : f.fetch_start != 0) return false;
    const bool fetch = f.fetch_size || !r.fetch.empty();
    if (fetch != (h.fetch_hash != 0) || (fetch && h.stage != u8(Gcn::Stage::Vertex))) return false;
    return std::ranges::all_of(r.spec, [](u64 w) {
        const Gcn::SlotSpec s = Gcn::Unpack(w);
        return s.dim <= Gcn::Dim::D2MsArray && s.cls <= Gcn::Class::Sint && Gcn::Pack(s) == w;
    }) && r.Key() == f.key;
}

// The section's items, all of them valid, or false. Counts and lengths are checked against the bytes there are before any of them is used.
bool DecodeVariants(const ContractScope& scope, std::span<const u8> bytes, std::vector<Kept>& out) {
    KeptHead head;
    if (bytes.size() < sizeof(head)) return false;
    std::memcpy(&head, bytes.data(), sizeof(head));
    bytes = bytes.subspan(sizeof(head));
    if (head.magic != kKeptMagic || head.format != kKeptFormat || head.stamp != KeptStamp(scope, scope.sample_class, kKeptFormat) || head.reserved ||
        head.count > kSectionItemsMax || bytes.size() < u64(head.count) * sizeof(KeptFixed))
        return false;
    std::vector<Kept> list;
    list.reserve(head.count);
    std::unordered_set<u64> keys;
    keys.reserve(head.count);
    for (u32 k = 0; k < head.count; ++k) {
        KeptFixed fixed;
        if (bytes.size() < sizeof(fixed)) return false;
        std::memcpy(&fixed, bytes.data(), sizeof(fixed));
        bytes = bytes.subspan(sizeof(fixed));
        const u64 spec_bytes = fixed.h.nspec * 8ull, fetch_bytes = fixed.fetch_words * 4ull;
        if (bytes.size() < spec_bytes + fetch_bytes) return false;
        Kept& v = list.emplace_back();
        v.recipe.h = fixed.h;
        v.recipe.spec.resize(fixed.h.nspec), v.recipe.fetch.resize(fixed.fetch_words);
        if (spec_bytes) std::memcpy(v.recipe.spec.data(), bytes.data(), spec_bytes);
        if (fetch_bytes) std::memcpy(v.recipe.fetch.data(), bytes.data() + spec_bytes, fetch_bytes);
        bytes = bytes.subspan(spec_bytes + fetch_bytes);
        v.key = fixed.key, v.code_start = fixed.code_start, v.fetch_start = fixed.fetch_start;
        v.file = fixed.file, v.paths = fixed.paths, v.code_size = fixed.code_size, v.fetch_size = fixed.fetch_size;
        if (!ValidVariant(scope, fixed, v.recipe) || !keys.insert(v.key).second) return false;
    }
    if (!bytes.empty()) return false;
    out = std::move(list);
    return true;
}

bool ValidPipeline(const ContractedPipeline& p, const std::unordered_map<u64, u8>& stages, size_t files) {
    const FixedPipelineState& s = p.state;
    const auto is = [&](u64 key, Gcn::Stage stage) { const auto it = stages.find(key); return it != stages.end() && it->second == u8(stage); };
    constexpr u8 kFlags = FixedPipelineState::kNegOne | FixedPipelineState::kDepthClamp | FixedPipelineState::kAlphaToCoverage | FixedPipelineState::kHasPs |
                          FixedPipelineState::kHasGs;
    constexpr u32 kAttachments = u32(std::extent_v<decltype(FixedPipelineState::blend)>);
    if (p.vs_key != kClearRectVsKey && !is(p.vs_key, Gcn::Stage::Vertex)) return false;
    if (((s.flags & FixedPipelineState::kHasPs) != 0) != (p.ps_key != 0) || (p.ps_key && !is(p.ps_key, Gcn::Stage::Pixel))) return false;
    if (((s.flags & FixedPipelineState::kHasGs) != 0) != (p.gs_mask != 0) || (s.flags & ~kFlags)) return false;
    // The catalog's index, not the parser's: the parser also counts the EBOOT and the .bak files, so its count only bounds it.
    if (p.pad || (p.file != ~0u && u64(p.file) + 1 >= files)) return false;
    if (s.color_count > kAttachments || s.samples > 64 || (s.samples & (s.samples - 1)) || s.topology_class > 2 || s.pad[0] || s.pad[1] ||
        (s.square_color_mask | s.square_alpha_mask) >> s.color_count)
        return false;
    const auto known = [](VkFormat f) { return f >= VK_FORMAT_UNDEFINED && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK; };
    if (!known(s.depth_format) || !known(s.stencil_format)) return false;
    for (u32 k = 0; k < kAttachments; ++k) {
        const FixedAttachmentBlend& b = s.blend[k];
        if (k >= s.color_count) {
            if (s.color_formats[k] != VK_FORMAT_UNDEFINED || b != FixedAttachmentBlend{}) return false;
            continue;
        }
        if (!known(s.color_formats[k]) || b.blend_enable > 1 || b.write_mask > 0xF || b.color_op > VK_BLEND_OP_MAX || b.alpha_op > VK_BLEND_OP_MAX ||
            std::max({b.src_color, b.dst_color, b.src_alpha, b.dst_alpha}) > VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA)
            return false;
    }
    return true;
}

// The pipelines of `variants`: one over a program the other section does not have rejects them all.
bool DecodePipelines(const ContractScope& scope, std::span<const u8> bytes, const std::vector<Kept>& variants, std::vector<ContractedPipeline>& out) {
    KeptHead head;
    if (bytes.size() < sizeof(head)) return false;
    std::memcpy(&head, bytes.data(), sizeof(head));
    if (head.magic != kKeptPlMagic || head.format != kKeptPlFormat || head.stamp != KeptStamp(scope, scope.sample_class, kAotPipelineVersion) || head.reserved ||
        head.count > kSectionItemsMax || bytes.size() != sizeof(head) + u64(head.count) * sizeof(ContractedPipeline))
        return false;
    std::vector<ContractedPipeline> list(head.count);
    if (!list.empty()) std::memcpy(list.data(), bytes.data() + sizeof(head), list.size() * sizeof(ContractedPipeline));
    std::unordered_map<u64, u8> stages;
    stages.reserve(variants.size());
    for (const Kept& v : variants) stages.emplace(v.key, v.recipe.h.stage);
    if (!std::ranges::all_of(list, [&](const ContractedPipeline& p) { return ValidPipeline(p, stages, scope.file_sizes.size()); })) return false;
    out = std::move(list);
    return true;
}

// Empty when the contract is past a limit: it is used whole by this launch and not kept.
std::vector<u8> EncodePair(const ContractScope& scope, u64 generation, const Contract& contract) {
    PairHead head{kPairMagic, kPairVersion, sizeof(PairHead), u8(scope.sample_class), HashFamily(), 0, 0, KeptStamp(scope, scope.sample_class, kKeptFormat), 0, sizeof(KeptHead), 0,
                  generation, 0};
    for (const Kept& v : contract.variants) head.bytes_v += sizeof(KeptFixed) + v.recipe.spec.size() * sizeof(u64) + v.recipe.fetch.size() * sizeof(u32);
    if (contract.has_pipelines) {
        head.flags = kPairHasPipelines, head.stamp_p = KeptStamp(scope, scope.sample_class, kAotPipelineVersion);
        head.bytes_p = sizeof(KeptHead) + contract.pipelines.size() * sizeof(ContractedPipeline);
    }
    const u64 size = sizeof(head) + head.bytes_v + head.bytes_p;
    if (contract.variants.size() > kSectionItemsMax || contract.pipelines.size() > kSectionItemsMax || size > kPairBytesMax) return {};
    std::vector<u8> bytes;
    bytes.reserve(size_t(size));
    const auto append = [&](const void* data, size_t n) { bytes.insert(bytes.end(), static_cast<const u8*>(data), static_cast<const u8*>(data) + n); };
    append(&head, sizeof(head));
    const KeptHead variants{kKeptMagic, kKeptFormat, head.stamp_v, u32(contract.variants.size()), 0};
    append(&variants, sizeof(variants));
    for (const Kept& v : contract.variants) {
        KeptFixed fixed{};
        fixed.h = v.recipe.h, fixed.key = v.key, fixed.code_start = v.code_start, fixed.fetch_start = v.fetch_start;
        fixed.file = v.file, fixed.paths = v.paths, fixed.code_size = v.code_size, fixed.fetch_size = v.fetch_size, fixed.fetch_words = u32(v.recipe.fetch.size());
        append(&fixed, sizeof(fixed)), append(v.recipe.spec.data(), v.recipe.spec.size() * sizeof(u64)), append(v.recipe.fetch.data(), v.recipe.fetch.size() * sizeof(u32));
    }
    if (contract.has_pipelines) {
        const KeptHead pipelines{kKeptPlMagic, kKeptPlFormat, head.stamp_p, u32(contract.pipelines.size()), 0};
        append(&pipelines, sizeof(pipelines)), append(contract.pipelines.data(), contract.pipelines.size() * sizeof(ContractedPipeline));
    }
    const u64 checksum = Checksum(bytes, offsetof(PairHead, checksum));
    std::memcpy(bytes.data() + offsetof(PairHead, checksum), &checksum, sizeof(checksum));
    return bytes;
}

struct Bank {
    FileState state = FileState::Absent;
    u64 generation = 0, checksum = 0;  // set once the file is whole, whatever it was made from
    Contract contract;                 // Valid only
};

Bank DecodePair(const ContractScope& scope, std::span<u8> bytes) {
    Bank bank{FileState::Damaged};
    PairHead head;
    if (bytes.size() < sizeof(head)) return bank;
    std::memcpy(&head, bytes.data(), sizeof(head));
    const bool paired = head.flags & kPairHasPipelines;
    if (head.magic != kPairMagic || head.version != kPairVersion || head.head_size != sizeof(head) || head.sample_class != scope.sample_class ||
        head.family != HashFamily() || (head.flags & ~kPairHasPipelines) || head.reserved || !head.generation || head.bytes_v > kPairBytesMax ||
        head.bytes_p > kPairBytesMax || sizeof(head) + head.bytes_v + head.bytes_p != bytes.size() || (!paired && (head.bytes_p || head.stamp_p)) ||
        head.checksum != Checksum(bytes, offsetof(PairHead, checksum)))
        return bank;
    bank.generation = head.generation, bank.checksum = head.checksum;
    const std::span<const u8> variants = bytes.subspan(sizeof(head), size_t(head.bytes_v)), pipelines = bytes.subspan(sizeof(head) + size_t(head.bytes_v));
    const bool pipelines_current = paired && head.stamp_p == KeptStamp(scope, scope.sample_class, kAotPipelineVersion);
    if (head.stamp_v != KeptStamp(scope, scope.sample_class, kKeptFormat) || (scope.need_pipelines && !pipelines_current)) {
        bank.state = FileState::Stale;
        return bank;
    }
    Contract contract;
    if (!DecodeVariants(scope, variants, contract.variants)) return bank;
    contract.has_pipelines = pipelines_current && DecodePipelines(scope, pipelines, contract.variants, contract.pipelines);
    if (scope.need_pipelines && !contract.has_pipelines) return bank;
    bank.state = FileState::Valid, bank.contract = std::move(contract);
    return bank;
}

std::filesystem::path BankPath(const ContractScope& scope, unsigned bank) {
    return scope.directory / std::format("contract-pair-hash2-{}-s{}-{}.cache", HashFamilyName(), scope.sample_class, "ab"[bank]);
}

using Banks = std::array<Bank, kBanks>;

Banks ReadBanks(const ContractScope& scope) {
    Banks banks;
    for (unsigned k = 0; k < kBanks; ++k) {
        std::vector<u8> bytes;
        const FileState read = ReadWhole(BankPath(scope, k), kPairBytesMax, bytes);
        if (read == FileState::Valid) banks[k] = DecodePair(scope, bytes);
        else banks[k].state = read;
        if (banks[k].state == FileState::Damaged) Say("AOT: %s is damaged, not used\n", BankPath(scope, k).filename().string().c_str());
    }
    return banks;
}

// The bank in use: the valid one, of two the later generation. Two contents under one generation come from no writer that held the
// lock: neither is trusted.
std::optional<unsigned> CurrentBank(const Banks& banks) {
    const bool a = banks[0].state == FileState::Valid, b = banks[1].state == FileState::Valid;
    if (a && b && banks[0].generation == banks[1].generation && banks[0].checksum != banks[1].checksum) return {};
    if (a && b) return banks[1].generation > banks[0].generation ? 1 : 0;
    return a ? std::optional(0u) : b ? std::optional(1u) : std::nullopt;
}

}  // namespace

u64 PublishPair(const ContractScope& scope, const Contract& contract) {
    if (scope.sample_class >= kSampleClasses) return 0;
    const WriterLock lock(scope);
    if (!lock) return 0;
    const Banks banks = ReadBanks(scope);  // again: another process may have written since this launch looked
    if (const auto current = CurrentBank(banks)) {
        const std::vector<u8> same = EncodePair(scope, banks[*current].generation, contract);
        PairHead head{};
        if (!same.empty()) std::memcpy(&head, same.data(), sizeof(head));
        return head.checksum == banks[*current].checksum ? head.checksum : 0;
    }
    if (std::ranges::any_of(banks, [](const Bank& b) { return b.state == FileState::Unreadable; })) return 0;  // its generation is unknown
    const u64 last = std::max(banks[0].generation, banks[1].generation);
    if (last == std::numeric_limits<u64>::max()) return Say("AOT: contract s%u: no generation left, not kept\n", scope.sample_class), 0;
    // A bank without a whole file first, else the older generation: the last whole one stays.
    const auto worth = [&](unsigned k) { return std::pair(banks[k].state >= FileState::Stale, banks[k].generation); };
    const unsigned bank = worth(1) < worth(0) ? 1 : 0;
    std::vector<u8> bytes = EncodePair(scope, last + 1, contract);
    if (bytes.empty()) return Say("AOT: contract s%u: past the size a file may have, not kept\n", scope.sample_class), 0;
    const Bank check = DecodePair(scope, bytes);
    if (check.state != FileState::Valid) return Say("AOT: contract s%u: would not be read back, not kept\n", scope.sample_class), 0;
    for (unsigned k = 0; k < kBanks; ++k) Aot::RemoveStaleTemporaries(scope.directory, BankPath(scope, k).filename().native(), true);
    const auto path = BankPath(scope, bank);
    if (!Publish(path, bytes)) return 0;
    Say("AOT: contract s%u: generation %llu kept in %s (%.1f MB)\n", scope.sample_class, static_cast<unsigned long long>(check.generation),
        path.filename().string().c_str(), bytes.size() / 1048576.0);
    return check.checksum;
}

namespace {

// The two files of the builds before the pair, one per section and shared by the classes. Their stamps tell the class: both must be
// this launch's. Nothing writes or removes them, so the class they hold is still there when its turn comes.
bool ReadLegacy(const ContractScope& scope, Contract& out) {
    const auto read = [&](const char* name, u32 version, std::vector<u8>& bytes) -> std::optional<unsigned> {
        KeptHead head;
        if (ReadWhole(scope.directory / std::format("{}-{}.cache", name, HashFamilyName()), kPairBytesMax, bytes) != FileState::Valid || bytes.size() < sizeof(head)) return {};
        std::memcpy(&head, bytes.data(), sizeof(head));
        std::optional<unsigned> found;
        for (unsigned c = 0; c < kSampleClasses; ++c)
            if (head.stamp == KeptStamp(scope, c, version)) {
                if (found) return {};
                found = c;
            }
        return found;
    };
    std::vector<u8> variants, pipelines;
    const std::optional<unsigned> sample_class = read("contract-hash2", kKeptFormat, variants);
    if (!sample_class) return false;
    if (*sample_class != scope.sample_class) return Say("AOT: the older contract file is of s%u, left as it is\n", *sample_class), false;
    Contract contract;
    if (!DecodeVariants(scope, variants, contract.variants)) return false;
    contract.has_pipelines = read("pipeline-contract-hash2", kAotPipelineVersion, pipelines) == sample_class &&
                             DecodePipelines(scope, pipelines, contract.variants, contract.pipelines);
    if (scope.need_pipelines && !contract.has_pipelines) return false;
    out = std::move(contract);
    return true;
}

}  // namespace

bool LoadContract(const ContractScope& scope, Contract& out, u64& pair) {
    if (scope.sample_class >= kSampleClasses) return false;
    Banks banks = ReadBanks(scope);
    if (const auto current = CurrentBank(banks)) {
        out = std::move(banks[*current].contract), pair = banks[*current].checksum;
        return true;
    }
    if (!ReadLegacy(scope, out)) return false;
    pair = PublishPair(scope, out);
    return true;
}

namespace {

// The predictions of a multisampled class that the translator refuses for good, so a launch does not translate them again only to
// fail: contract-neg-hash2-<aes|xxh>-s<1|2>.cache. They belong to one pair (its checksum) and never stand for a shader: the
// recipes, the JIT and the pipelines see the variant as missing, as before. x1 keeps none.
constexpr u32 kNegativeMagic = 0x474E3347;  // "G3NG"

constexpr u16 kNegativeVersion = 1;

constexpr u32 kNegativesMax = 4096;

}  // namespace

namespace {

struct NegativeHead {
    u32 magic;
    u16 version, head_size;
    u32 count;
    u16 record_size;
    u8 sample_class, family;
    u32 emitter_version, reserved;
    u64 stamp_v, pair;  // KeptStamp of the variants; PairHead::checksum
    u64 checksum;       // Checksum of the whole file
};

static_assert(sizeof(Negative) == 16 && offsetof(Negative, pc) == 12);

static_assert(sizeof(NegativeHead) == 48 && offsetof(NegativeHead, record_size) == 12 && offsetof(NegativeHead, stamp_v) == 24 && offsetof(NegativeHead, checksum) == 40);

constexpr u64 kNegativeBytesMax = sizeof(NegativeHead) + u64(kNegativesMax) * sizeof(Negative);

}  // namespace

namespace {

std::filesystem::path NegativePath(const ContractScope& scope) {
    return scope.directory / std::format("contract-neg-hash2-{}-s{}.cache", HashFamilyName(), scope.sample_class);
}

std::vector<u8> EncodeNegatives(const ContractScope& scope, u64 pair, std::span<const Negative> list) {
    NegativeHead head{kNegativeMagic, kNegativeVersion, sizeof(NegativeHead), u32(list.size()), sizeof(Negative), u8(scope.sample_class), HashFamily(),
                      Aot::kEmitterVersion, 0, KeptStamp(scope, scope.sample_class, kKeptFormat), pair, 0};
    std::vector<u8> bytes(sizeof(head) + list.size_bytes());
    std::memcpy(bytes.data(), &head, sizeof(head));
    if (!list.empty()) std::memcpy(bytes.data() + sizeof(head), list.data(), list.size_bytes());
    head.checksum = Checksum(bytes, offsetof(NegativeHead, checksum));
    std::memcpy(bytes.data(), &head, sizeof(head));
    return bytes;
}

// The negatives of `pair`, whose contract is `variants`: every record names one of its multisampled variants, or none is used.
FileState DecodeNegatives(const ContractScope& scope, u64 pair, const std::vector<Kept>& variants, std::span<u8> bytes, std::vector<Negative>& out) {
    NegativeHead head;
    if (bytes.size() < sizeof(head)) return FileState::Damaged;
    std::memcpy(&head, bytes.data(), sizeof(head));
    if (head.magic != kNegativeMagic || head.version != kNegativeVersion || head.head_size != sizeof(head) || head.count > kNegativesMax ||
        head.record_size != sizeof(Negative) || head.sample_class != scope.sample_class || head.family != HashFamily() || head.reserved ||
        bytes.size() != sizeof(head) + u64(head.count) * sizeof(Negative) || head.checksum != Checksum(bytes, offsetof(NegativeHead, checksum)))
        return FileState::Damaged;
    if (head.emitter_version != Aot::kEmitterVersion || head.stamp_v != KeptStamp(scope, scope.sample_class, kKeptFormat) || head.pair != pair) return FileState::Stale;
    std::vector<Negative> list(head.count);
    if (!list.empty()) std::memcpy(list.data(), bytes.data() + sizeof(head), list.size() * sizeof(Negative));
    if (std::ranges::adjacent_find(list, std::ranges::greater_equal{}, &Negative::Id) != list.end()) return FileState::Damaged;
    std::unordered_map<u64, const Kept*> by_key;
    if (!list.empty())
        for (const Kept& v : variants) by_key.emplace(v.key, &v);
    for (const Negative& n : list) {
        if (n.reason != NegativeReason::Mimg40CompareMs || (n.dim != NegativeDim::D2Ms && n.dim != NegativeDim::D2MsArray) || n.reserved) return FileState::Damaged;
        const auto it = by_key.find(n.key);
        const Gcn::Dim dim = n.dim == NegativeDim::D2Ms ? Gcn::Dim::D2Ms : Gcn::Dim::D2MsArray;
        if (it == by_key.end() || it->second->recipe.h.stage != n.stage ||
            std::ranges::none_of(it->second->recipe.spec, [&](u64 w) { return Gcn::Unpack(w).dim == dim; }))
            return FileState::Damaged;
    }
    out = std::move(list);
    return FileState::Valid;
}

}  // namespace

Negatives ReadNegatives(const ContractScope& scope, u64 pair, const std::vector<Kept>& variants) {
    Negatives negatives;
    if (!pair || !HasNegatives(scope)) return negatives;
    std::vector<u8> bytes;
    FileState state = ReadWhole(NegativePath(scope), kNegativeBytesMax, bytes);
    if (state == FileState::Valid) state = DecodeNegatives(scope, pair, variants, bytes, negatives.list);
    if (state == FileState::Damaged || state == FileState::Stale)
        Say("AOT: %s is %s, not used\n", NegativePath(scope).filename().string().c_str(), state == FileState::Damaged ? "damaged" : "of another contract or translator");
    negatives.readable = state != FileState::Unreadable;
    return negatives;
}

void PublishNegatives(const ContractScope& scope, u64 pair, std::vector<Negative> fresh) {
    const WriterLock lock(scope);
    if (!lock) return;
    const Banks banks = ReadBanks(scope);
    const auto current = CurrentBank(banks);
    if (!current || banks[*current].checksum != pair) return Say("AOT: contract s%u changed meanwhile, its new negatives are dropped\n", scope.sample_class);
    const std::vector<Kept>& variants = banks[*current].contract.variants;
    const Negatives kept = ReadNegatives(scope, pair, variants);
    if (!kept.readable) return;
    fresh.insert(fresh.end(), kept.list.begin(), kept.list.end());
    std::ranges::stable_sort(fresh, {}, &Negative::Id);
    const auto repeated = std::ranges::unique(fresh, {}, &Negative::Id);
    fresh.erase(repeated.begin(), repeated.end());
    if (fresh == kept.list) return;
    if (fresh.size() > kNegativesMax) return Say("AOT: contract s%u: %zu negatives are past the limit of %u, the file stays as it is\n", scope.sample_class, fresh.size(), kNegativesMax);
    std::vector<u8> bytes = EncodeNegatives(scope, pair, fresh);
    std::vector<Negative> check;
    if (DecodeNegatives(scope, pair, variants, bytes, check) != FileState::Valid) return Say("AOT: contract s%u: its negatives would not be read back, not kept\n", scope.sample_class);
    const auto path = NegativePath(scope);
    Aot::RemoveStaleTemporaries(scope.directory, path.filename().native(), true);
    if (Publish(path, bytes)) Say("AOT: contract s%u: %zu negatives kept (%zu before)\n", scope.sample_class, fresh.size(), kept.list.size());
}

std::optional<Negative> Classify(u64 key, Gcn::Stage stage, const Gcn::Analysis& analysis, std::span<const Gcn::SlotSpec> specs, const std::string& error) {
    constexpr u16 kSampleC = 40;
    if (!analysis.error.empty() || !analysis.program) return {};
    const std::vector<Gcn::Inst>& insts = analysis.program->insts;
    const auto at = std::ranges::find_if(insts, [&](const Gcn::Inst& i) {
        return i.enc == Gcn::MIMG && i.op == kSampleC && error == std::format("mimg 40 at {:#x} compare on multisampled", i.pc);
    });
    if (at == insts.end() || std::ranges::count(insts, at->pc, &Gcn::Inst::pc) != 1) return {};
    const auto slot = [&](std::int16_t k, Gcn::SlotKind kind) { return k >= 0 && size_t(k) < analysis.slots.size() && size_t(k) < specs.size() && analysis.slots[k].kind == kind; };
    if (!slot(at->tex, Gcn::SlotKind::Texture) || !slot(at->smp, Gcn::SlotKind::Sampler)) return {};
    const Gcn::Dim dim = specs[at->tex].dim;
    if (dim != Gcn::Dim::D2Ms && dim != Gcn::Dim::D2MsArray) return {};
    return Negative{key, u8(stage), NegativeReason::Mimg40CompareMs, dim == Gcn::Dim::D2Ms ? NegativeDim::D2Ms : NegativeDim::D2MsArray, 0, at->pc};
}

} // namespace Gpu::AotDetail
