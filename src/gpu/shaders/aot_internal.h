#pragma once
// Shared by the parts of the AOT build: shader_aot.cpp, aot_store.cpp (the kept contract and the negatives) and
// aot_sets.cpp (the key inventories).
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

namespace Gpu::AotDetail {
using Aot::NegativeDim;
using Aot::NegativeReason;

// The AOT report: the console and gow3.log.
[[gnu::format(printf, 1, 2)]] void Say(const char* format, ...);

// body(k) for every k < count on the shader threads; returns when all are done.
void RunParallel(size_t count, auto&& body) {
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
}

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

constexpr u64 kPairBytesMax = 64ull << 20;

constexpr u32 kSectionItemsMax = 262144;

constexpr unsigned kSampleClasses = 3;  // log2 of the scene's sample count: x1, x2, x4

inline u8 HashFamily() { return PieceHash::UsesAes() ? 1 : 2; }

inline const char* HashFamilyName() { return PieceHash::UsesAes() ? "aes" : "xxh"; }

// What this launch checks a kept contract against.
struct ContractScope {
    std::filesystem::path directory;
    unsigned sample_class;  // x1 uses single-sampled views, x2/x4 multisampled ones; the pipelines leave the scene's count 0
    u64 files_stamp;        // Parser::Index::stamp
    bool no_srnf, need_pipelines;
    std::vector<u64> file_sizes;  // of the parser's files
};

// Stable64 of `bytes` with the 8 of the checksum itself, at `at`, as zeros.
u64 Checksum(std::span<u8> bytes, size_t at);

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
FileState ReadWhole(const std::filesystem::path& path, u64 most, std::vector<u8>& out);

// Puts `bytes` at `path`, whole and on the disk: written to an exclusive temporary beside it, read back, then moved over it once.
// False: what was there is still there (only a directory that would not sync leaves the new file in place, its durability unknown).
bool Publish(const std::filesystem::path& path, std::span<const u8> bytes);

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

inline bool Inside(u64 start, u64 size, u64 file_size) { return start <= file_size && size <= file_size - start && size % sizeof(u32) == 0; }

// Puts `contract` in the bank no launch would use; returns the checksum of the pair on the disk that holds it (0: none).
u64 PublishPair(const ContractScope& scope, const Contract& contract);

// This launch's contract as an earlier one kept it. `pair`: the checksum of the pair on the disk that holds it (0: none).
bool LoadContract(const ContractScope& scope, Contract& out, u64& pair);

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

struct Negatives {
    std::vector<Negative> list;  // by Id
    bool readable = true;        // false: a file is there and what it holds is not known, so it is not replaced
    bool Contains(u64 key, u8 stage) const { return std::ranges::binary_search(list, std::pair(key, stage), {}, &Negative::Id); }
};

inline bool HasNegatives(const ContractScope& scope) { return scope.sample_class == 1 || scope.sample_class == 2; }

Negatives ReadNegatives(const ContractScope& scope, u64 pair, const std::vector<Kept>& variants);

// Adds `fresh` to the negatives of `pair`, while that is still the pair in use.
void PublishNegatives(const ContractScope& scope, u64 pair, std::vector<Negative> fresh);

// The refusal the negatives keep: image_sample_c (MIMG 40) on a multisampled image. `error` must be the emitter's whole text for that
// one instruction, over the analysis and specs it was given; any other failure is tried again by every launch.
std::optional<Negative> Classify(u64 key, Gcn::Stage stage, const Gcn::Analysis& analysis, std::span<const Gcn::SlotSpec> specs, const std::string& error);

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

struct Inventory {
    InventoryHead head{.gaps = kNotRead};
    std::array<std::array<std::vector<u64>, kSources>, Aot::Sets::kDomains> keys;  // ascending; compute: translation keys
};

void SortUnique(std::vector<u64>& keys);

FileState ReadInventory(unsigned sample_class, Inventory& out);

extern Inventory launch_inventory;  // of the active class: what this launch read, until then only kNotRead

// Adds this launch to its class's file, then compares the manifest it loaded with the three classes. A difference over anything less
// than three whole inventories of the same files and recipes only bounds the candidates.
void ReportSets();

// The key the renderer holds a pipeline under: no program where the state has none, this GPU's dynamic states zeroed.
GraphicsPipelineKey RenderedKey(const DynamicCaps& caps, GraphicsPipelineKey k);

// A derived pipeline as this launch draws it: the scene's sample count, which the contract leaves 0, is this launch's.
GraphicsPipelineKey SceneKey(const ContractedPipeline& cp);

} // namespace Gpu::AotDetail
