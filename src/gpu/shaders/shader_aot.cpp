// SPDX-License-Identifier: GPL-2.0-or-later
#include "gpu/shaders/shader_aot.h"
#include <array>
#include <bit>
#include <cstdarg>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <deque>
#include <map>
#include <utility>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#endif
#include "main/cpu.h"
#include "main/host.h"
#include "gpu/shaders/gcn_internal.h"
#include "gpu/shaders/shader_cache.h"
#include "gpu/shaders/shader_catalog.h"
#include "gpu/shaders/shader_contract.h"
#include "gpu/shaders/shader_parser.h"
#include "gpu/shaders/shader_recipes.h"
#include "gpu/renderer_impl.h"

namespace Gpu {
using Aot::NegativeDim;
using Aot::NegativeReason;
namespace {
// The AOT report: the console and gow3.log.
[[gnu::format(printf, 1, 2)]] void Say(const char* format, ...) {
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

struct Job {
    Recipe recipe;
    u64 key;
    bool spirv;                   // the key was in aot.cache when the job was made (only its binary was missing)
    const Parser::Program* prog;  // where its code is (null: not in the WADs)
    std::vector<u32> files;       // the parser's files that hold the program, with the same fetch shader
    std::span<const u8> code, fetch;  // contract: the program in the catalog's mappings (else found through `prog`)
};

// The contract of the game's data (what shader_contract.cpp derives from reading the EBOOT and every WAD), kept so the next
// launches do not read them again: each variant with where its code lies in the parser's files. Only a complete reading is
// kept, and only while the game's files, the sample class and the versions of what it derives are what it was made from.
struct Kept {
    Recipe recipe;
    u64 key, code_start, fetch_start;
    u32 file, paths, code_size, fetch_size;  // file: the parser's files
};
struct Contract {
    std::vector<Kept> variants;
    std::vector<ContractedPipeline> pipelines;
    bool has_pipelines = false;  // derived: the shader-object path has none
};

// "G3CC"; kKeptFormat: the layout below and the variant rules. The kept keys are ProgramKey's: 3, alpha-kill programs keyed
// apart (an older list would translate them under their old keys).
constexpr u32 kKeptMagic = 0x43433347, kKeptFormat = 3;
constexpr u32 kKeptPlMagic = 0x50433347, kKeptPlFormat = 2;  // "G3CP"; 2: ContractedPipeline with its gate
struct KeptHead { u32 magic, format; u64 stamp; u32 count, reserved; };
struct KeptFixed { RecipeHead h; u64 key, code_start, fetch_start; u32 file, paths, code_size, fetch_size, fetch_words, reserved; };

// A sample class's contract, both sections in one file: contract-pair-hash2-<aes|xxh>-s<class>-<a|b>.cache. A write goes to the bank
// the launch does not use, so the last whole generation outlives any failure.
constexpr u32 kPairMagic = 0x504B3347;  // "G3KP"
constexpr u16 kPairVersion = 1, kPairHasPipelines = 1u << 0;
constexpr u64 kPairBytesMax = 64ull << 20;
constexpr u32 kSectionItemsMax = 262144;
constexpr unsigned kSampleClasses = 3;  // log2 of the scene's sample count: x1, x2, x4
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

u8 HashFamily() { return PieceHash::UsesAes() ? 1 : 2; }
const char* HashFamilyName() { return PieceHash::UsesAes() ? "aes" : "xxh"; }

// What this launch checks a kept contract against.
struct ContractScope {
    std::filesystem::path directory;
    unsigned sample_class;  // x1 uses single-sampled views, x2/x4 multisampled ones; the pipelines leave the scene's count 0
    u64 files_stamp;        // Parser::Index::stamp
    bool no_srnf, need_pipelines;
    std::vector<u64> file_sizes;  // of the parser's files
};

// `version`: of the rules the kept list comes from (kKeptFormat, kAotPipelineVersion); its keys follow kAotCacheVersion.
u64 KeptStamp(const ContractScope& scope, unsigned sample_class, u32 version) {
    const u64 parts[]{scope.files_stamp, sample_class, kAotCacheVersion, version};
    const u64 h = PieceHash::Stable64(parts, sizeof(parts));
    return scope.no_srnf ? (h ^ 0x53544F524E4F5244ull) : h;
}

// Stable64 of `bytes` with the 8 of the checksum itself, at `at`, as zeros.
u64 Checksum(std::span<u8> bytes, size_t at) {
    u64 stored;
    std::memcpy(&stored, bytes.data() + at, sizeof(stored));
    std::memset(bytes.data() + at, 0, sizeof(stored));
    const u64 h = PieceHash::Stable64(bytes.data(), bytes.size());
    std::memcpy(bytes.data() + at, &stored, sizeof(stored));
    return h;
}

// A file this process holds open: a writer's lock and its exclusive temporary end with the handle.
class OpenFile {
public:
    // CreateNew fails when anything has the name, a link included; Lock has one holder at a time and never waits.
    enum class How : u8 { Read, CreateNew, Lock };
    OpenFile(const std::filesystem::path& path, How how) {
#ifdef _WIN32
        const DWORD access = how == How::Read ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE;
        const DWORD share = how == How::Read ? FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE : 0;
        const DWORD create = how == How::Read ? OPEN_EXISTING : how == How::CreateNew ? CREATE_NEW : OPEN_ALWAYS;
        file = CreateFileW(path.c_str(), access, share, nullptr, create, how == How::Read ? FILE_FLAG_SEQUENTIAL_SCAN : FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
#else
        const int flags = how == How::Read ? O_RDONLY : how == How::CreateNew ? O_RDWR | O_CREAT | O_EXCL : O_RDWR | O_CREAT | O_NOFOLLOW;
        file = open(path.c_str(), flags | O_CLOEXEC, 0644);
        if (how == How::Lock && file != kNone && flock(file, LOCK_EX | LOCK_NB) != 0) {
            const int error = errno;
            Close();
            errno = error;
        }
#endif
    }
    OpenFile(const OpenFile&) = delete;
    OpenFile& operator=(const OpenFile&) = delete;
    ~OpenFile() { Close(); }
    explicit operator bool() const { return file != kNone; }
    // After a failed open: there is no such file.
    static bool WasMissing() {
#ifdef _WIN32
        const DWORD error = GetLastError();
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
#else
        return errno == ENOENT;
#endif
    }
    std::int64_t Size() const {  // negative: unknown
#ifdef _WIN32
        LARGE_INTEGER size{};
        return GetFileSizeEx(file, &size) ? size.QuadPart : -1;
#else
        struct stat info{};
        return fstat(file, &info) == 0 && S_ISREG(info.st_mode) ? std::int64_t(info.st_size) : -1;
#endif
    }
    bool ReadFromStart(std::span<u8> out) {
#ifdef _WIN32
        if (!SetFilePointerEx(file, {}, nullptr, FILE_BEGIN)) return false;
        for (size_t done = 0; done < out.size();) {
            DWORD got = 0;
            if (!ReadFile(file, out.data() + done, DWORD(std::min<size_t>(out.size() - done, kPiece)), &got, nullptr) || !got) return false;
            done += got;
        }
#else
        if (lseek(file, 0, SEEK_SET) != 0) return false;
        for (size_t done = 0; done < out.size();) {
            const ssize_t got = read(file, out.data() + done, std::min<size_t>(out.size() - done, kPiece));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            done += size_t(got);
        }
#endif
        return true;
    }
    bool Write(std::span<const u8> bytes) {
        for (size_t done = 0; done < bytes.size();) {
#ifdef _WIN32
            const DWORD want = DWORD(std::min<size_t>(bytes.size() - done, kPiece));
            DWORD wrote = 0;
            if (!WriteFile(file, bytes.data() + done, want, &wrote, nullptr) || wrote != want) return false;
            done += wrote;
#else
            const ssize_t wrote = write(file, bytes.data() + done, std::min<size_t>(bytes.size() - done, kPiece));
            if (wrote < 0 && errno == EINTR) continue;
            if (wrote <= 0) return false;
            done += size_t(wrote);
#endif
        }
        return true;
    }
    bool Flush() {
#ifdef _WIN32
        return FlushFileBuffers(file);
#else
        return fsync(file) == 0;
#endif
    }
    bool Close() {
        if (file == kNone) return true;
#ifdef _WIN32
        return CloseHandle(std::exchange(file, kNone));
#else
        return close(std::exchange(file, kNone)) == 0;
#endif
    }

private:
    static constexpr size_t kPiece = size_t(1) << 30;
#ifdef _WIN32
    static inline const HANDLE kNone = INVALID_HANDLE_VALUE;
    HANDLE file = kNone;
#else
    static constexpr int kNone = -1;
    int file = kNone;
#endif
};

// Stale: whole, but made from other game files, versions or GPU features, or without the pipelines this path needs.
enum class FileState : u8 { Absent, Unreadable, Damaged, Stale, Valid };

// The whole file, when it is at most `most` bytes (a longer one is no file of this build: nothing is allocated for it).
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

// Puts `bytes` at `path`, whole and on the disk: written to an exclusive temporary beside it, read back, then moved over it once.
// False: what was there is still there (only a directory that would not sync leaves the new file in place, its durability unknown).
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

// One writer at a time per hash family and sample class: the mutex between threads, the file (which stays) between processes.
// Nobody waits: who finds it taken leaves the write to a later launch.
class WriterLock {
public:
    explicit WriterLock(const ContractScope& scope) {
        const auto path = scope.directory / std::format("contract-hash2-{}-s{}.lock", HashFamilyName(), scope.sample_class);
        if (thread) process.emplace(path, OpenFile::How::Lock);
        if (!*this) Say("AOT: contract s%u: not locked, left for a later launch: %s\n", scope.sample_class, thread ? Gow3::HostError("Lock").c_str() : "another thread writes");
    }
    explicit operator bool() const { return process && *process; }

private:
    static inline std::mutex threads;
    std::unique_lock<std::mutex> thread{threads, std::try_to_lock};
    std::optional<OpenFile> process;
};

bool Inside(u64 start, u64 size, u64 file_size) { return start <= file_size && size <= file_size - start && size % sizeof(u32) == 0; }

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

// Puts `contract` in the bank no launch would use; returns the checksum of the pair on the disk that holds it (0: none).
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

// This launch's contract as an earlier one kept it. `pair`: the checksum of the pair on the disk that holds it (0: none).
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

// The predictions of a multisampled class that the translator refuses for good, so a launch does not translate them again only to
// fail: contract-neg-hash2-<aes|xxh>-s<1|2>.cache. They belong to one pair (its checksum) and never stand for a shader: the
// recipes, the JIT and the pipelines see the variant as missing, as before. x1 keeps none.
constexpr u32 kNegativeMagic = 0x474E3347;  // "G3NG"
constexpr u16 kNegativeVersion = 1;
constexpr u32 kNegativesMax = 4096;
struct Negative {
    u64 key;  // Recipe::Key
    u8 stage;
    NegativeReason reason;
    NegativeDim dim;
    u8 reserved;
    u32 pc;  // of the refused instruction
    bool operator==(const Negative&) const = default;
    std::pair<u64, u8> Id() const { return {key, stage}; }
};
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

struct Negatives {
    std::vector<Negative> list;  // by Id
    bool readable = true;        // false: a file is there and what it holds is not known, so it is not replaced
    bool Contains(u64 key, u8 stage) const { return std::ranges::binary_search(list, std::pair(key, stage), {}, &Negative::Id); }
};

bool HasNegatives(const ContractScope& scope) { return scope.sample_class == 1 || scope.sample_class == 2; }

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

// Adds `fresh` to the negatives of `pair`, while that is still the pair in use.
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

// The refusal the negatives keep: image_sample_c (MIMG 40) on a multisampled image. `error` must be the emitter's whole text for that
// one instruction, over the analysis and specs it was given; any other failure is tried again by every launch.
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

// What one sample class knows of the manifest's keys, for the set difference of debug runs: aot-sets-hash2-<aes|xxh>-s<class>.cache.
// Its contract and recipes as its last eligible launch read them, before the lazy cut, and every demand of its launches.
constexpr u32 kSetsMagic = 0x53533347;  // "G3SS"
constexpr u16 kSetsVersion = 1;
constexpr size_t kFromContract = 0, kFromRecipes = 1, kFromDemands = 2, kSources = 3;
enum Gap : u32 {  // why an inventory may lack keys
    kNotRead = 1u << 0,          // only demands: no eligible launch yet
    kPartialIndex = 1u << 1,     // the parser could not read every file
    kPartialCatalog = 1u << 2,   // nor the catalog
    kUnconverted = 1u << 3,      // configurations Contracts() could not derive
    kUnknownConversion = 1u << 4,  // a contract from the disk whose reading left no inventory
};
struct InventoryHead {
    u32 magic;
    u16 version, head_size;
    u8 sample_class, family;
    u16 reserved;
    u32 gaps, unconverted;
    u32 gated, unbuilt;  // the contract's pipelines whose PS program no recipe met; with a program not in the cache
    u32 unconverted_compute;  // of `unconverted`; the rest are graphics
    u64 rules, corpus;   // what the keys follow (InventoryRules); the game's files and the recipes they come from
    u64 pair;            // PairHead::checksum of the contract
    u32 counts[Aot::Sets::kDomains][kSources];
    u64 checksum;        // Checksum of the whole file
};
static_assert(sizeof(InventoryHead) == 88 && offsetof(InventoryHead, rules) == 32 && offsetof(InventoryHead, counts) == 56 && offsetof(InventoryHead, checksum) == 80);
struct Inventory {
    InventoryHead head{.gaps = kNotRead};
    std::array<std::array<std::vector<u64>, kSources>, Aot::Sets::kDomains> keys;  // ascending; compute: translation keys
};
constexpr u64 kInventoryBytesMax = sizeof(InventoryHead) + u64(kSectionItemsMax) * kSources * Aot::Sets::kDomains * sizeof(u64);

void SortUnique(std::vector<u64>& keys) {
    std::ranges::sort(keys);
    const auto repeated = std::ranges::unique(keys);
    keys.erase(repeated.begin(), repeated.end());
}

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

FileState ReadInventory(unsigned sample_class, Inventory& out) {
    std::vector<u8> bytes;
    const FileState state = ReadWhole(InventoryPath(sample_class), kInventoryBytesMax, bytes);
    return state == FileState::Valid ? DecodeInventory(sample_class, InventoryRules(), bytes, out) : state;
}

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

Inventory launch_inventory;  // of the active class: what this launch read, until then only kNotRead
std::mutex demands_lock;
std::array<std::unordered_set<u64>, Aot::Sets::kDomains> demands;
size_t reported_demands = SIZE_MAX;  // of `demands`, in the last report

// Adds this launch to its class's file, then compares the manifest it loaded with the three classes. A difference over anything less
// than three whole inventories of the same files and recipes only bounds the candidates.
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

// The key the renderer holds a pipeline under: no program where the state has none, this GPU's dynamic states zeroed.
GraphicsPipelineKey RenderedKey(const DynamicCaps& caps, GraphicsPipelineKey k) {
    if (!(k.state.flags & FixedPipelineState::kHasPs)) k.ps_key = 0;
    if (!(k.state.flags & FixedPipelineState::kHasGs)) k.gs_mask = 0;
    k.state.Canonicalize(caps);
    return k;
}

// A derived pipeline as this launch draws it: the scene's sample count, which the contract leaves 0, is this launch's.
GraphicsPipelineKey SceneKey(const ContractedPipeline& cp) {
    GraphicsPipelineKey k{cp.vs_key, cp.ps_key, cp.gs_mask, cp.state};
    if (!k.state.samples) k.state.samples = u8(1u << Aot::sample_log2);
    return k;
}

} // namespace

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
    // (a content is compiled once). The times are the TEMP split of a job.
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
    {   // TEMP: why recipes have no code (stage: found by code hash only / not found at all)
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
        {   // TEMP: how many of the player's recipes the contract predicted (all / with the engine's own fetch shader), and per path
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
            static const bool list_missed = DebugAuto("GOW3_TEMP_AOT_MISSED");  // thousands of lines: debug runs only
            for (const Recipe& r : recipes) {
                const auto found = have.find(r.Key());
                const bool in = found != have.end(), vs = !r.fetch.empty();
                ++all, hit += in, with_fetch += vs, hit_fetch += vs && in;
                if (in)
                    for (u32 p = 0; p < kContractPaths; ++p) hits[p] += found->second >> p & 1, alone[p] += found->second == 1u << p;
                if (in || !list_missed) continue;
                std::string line = std::format("AOT:   missed stage {} code {:016x} mrt0 {:02x} specs", r.h.stage, r.h.code_hash, r.h.mrt_map[0]);
                for (u64 s : r.spec) line += std::format(" {:x}", s);
                Say("%s\n", line.c_str());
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
            struct PreKey {
                u64 vs, gs;
                u32 flags, pad;
            } pk{vs_content, has_gs ? gs_mask : 0ull, u32(neg_one) | u32(depth_clamp) << 1 | u32(has_gs) << 2, 0};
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
            struct FragKey {
                u64 ps;
                u32 samples, a2c;
            } fk{ps_content, samples, a2c ? 1u : 0u};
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
            struct FoiKey {
                VkFormat color_formats[8];
                VkFormat depth_format;
                VkFormat stencil_format;
                u8 color_count;
                u8 samples;
                u8 a2c;
                u8 square_pass;
                u8 square_color_mask;
                u8 square_alpha_mask;
                u8 pad[2];
                FixedAttachmentBlend blend[8];
            } fk{};
            static_assert(sizeof(FoiKey) == 112);
            std::copy_n(st.color_formats, 8, fk.color_formats);
            fk.depth_format = st.depth_format;
            fk.stencil_format = st.stencil_format;
            fk.color_count = st.color_count;
            fk.samples = caps.rasterization_samples ? 1 : std::max<u8>(1, st.samples);
            fk.a2c = (!caps.alpha_to_coverage_enable && (st.flags & FixedPipelineState::kAlphaToCoverage)) ? 1 : 0;
            fk.square_pass = square_pass ? 1 : 0;
            fk.square_color_mask = square_pass ? st.square_color_mask : 0;
            fk.square_alpha_mask = square_pass ? st.square_alpha_mask : 0;
            std::copy_n(st.blend, 8, fk.blend);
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
