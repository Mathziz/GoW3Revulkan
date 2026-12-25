// SPDX-License-Identifier: GPL-2.0-or-later
// The driver's pipeline cache and the manifest of what it holds (.g3p): loaded, checked and saved.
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
#include "gpu/shaders/shader_parser.h"
#include "gpu/renderer_impl.h"
#include "main/host.h"

namespace Gpu {

bool Renderer::Impl::ValidateNativePipelineCacheData(std::span<const u8> data) const {
    struct VulkanPipelineCacheHeader {
        u32 header_size, header_version, vendor_id, device_id;
        u8 uuid[VK_UUID_SIZE];
    };
    static_assert(sizeof(VulkanPipelineCacheHeader) == 32);
    if (data.size() < sizeof(VulkanPipelineCacheHeader)) return false;
    VulkanPipelineCacheHeader h{};
    std::memcpy(&h, data.data(), sizeof(h));
    if (h.header_size != sizeof(VulkanPipelineCacheHeader) || h.header_version != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) return false;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    return h.vendor_id == props.vendorID && h.device_id == props.deviceID && std::memcmp(h.uuid, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
}

bool Renderer::Impl::CreatePipelineCache(std::span<const u8> initial_data) {
    if (pipeline_cache) vkDestroyPipelineCache(dev, pipeline_cache, nullptr), pipeline_cache = VK_NULL_HANDLE;
    const bool valid = !initial_data.empty() && ValidateNativePipelineCacheData(initial_data);
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, valid ? initial_data.size() : 0,
                                 valid ? initial_data.data() : nullptr};
    VkResult e = vkCreatePipelineCache(dev, &ci, nullptr, &pipeline_cache);
    const bool taken = valid && e == VK_SUCCESS;
    if (e != VK_SUCCESS && valid) {
        ci.initialDataSize = 0, ci.pInitialData = nullptr;
        e = vkCreatePipelineCache(dev, &ci, nullptr, &pipeline_cache);
    }
    if (e != VK_SUCCESS) Report(std::format("vkCreatePipelineCache {}", (int)e)), pipeline_cache = VK_NULL_HANDLE;
    return taken;
}

namespace {
constexpr u64 kPipelineCacheMax = 1024ull << 20;  // the largest cache a load takes (a corrupt header's size is not allocated)

// pipelines-<aes|xxh>.g3p: the driver's VkPipelineCache data as it gave it (mapped and handed back without a copy or an
// unpack: zstd saved 7% for ~270 ms a launch) and the manifest of the pipelines it creates without compiling.
// [head][u64 gfx[gfx_manifest_count]][u64 cs[cs_manifest_count]][zeros up to blob_offset][blob]
constexpr u32 kPipelineFileMagic = 0x46503347, kPipelineFileFormat = 1;  // "G3PF"
constexpr u32 kPipelineBlobRaw = 1u << 0;  // flags: the blob is the driver's data as is
constexpr u64 kPipelineBlobAlign = 4096;   // the blob starts on a page of the mapping
// Bump when a manifest key comes to mean another create info: the pipeline layout or its push constants, the create flags of
// CreateGpl*/CreateMonolithicPipeline, the clear-rect VS or RectGs.
constexpr u64 kPipelineManifestVersion = 1;
constexpr size_t kManifestRoom = 1024;  // the session's new keys, reserved at the load
constexpr u32 kManifestMax = 1u << 20;  // keys a load takes per manifest (a corrupt count is not allocated)
struct alignas(8) PipelineFileHead {
    u32 magic, format;
    u32 vendor_id, device_id;
    u32 driver_version, path;     // path: ShaderPath
    u8 cache_uuid[VK_UUID_SIZE];  // VkPhysicalDeviceProperties::pipelineCacheUUID
    u64 build_stamp;              // what else makes a manifest key the same pipeline (PipelineHeadOf)
    u32 gfx_manifest_count, cs_manifest_count;
    u32 flags, reserved;
    u64 blob_offset;              // a multiple of kPipelineBlobAlign
    u64 blob_size;
    u64 blob_hash;                // Stable64 of the blob
    u64 manifest_hash;            // ManifestHashOf both manifests as stored, each sorted
};
static_assert(sizeof(PipelineFileHead) == 96 && alignof(PipelineFileHead) == 8);
static_assert(offsetof(PipelineFileHead, build_stamp) == 40 && offsetof(PipelineFileHead, blob_offset) == 64);

// The head this GPU, driver and build write. The stamp holds what Canonicalize and CreateGpl* read besides the key; the sample
// class and no_srnf are in the keys already, and Reduced Effects only cuts indices at the draw.
PipelineFileHead PipelineHeadOf(VkPhysicalDevice pd, const DynamicCaps& caps, bool blend_interlock) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    PipelineFileHead h{};
    h.magic = kPipelineFileMagic, h.format = kPipelineFileFormat, h.flags = kPipelineBlobRaw;
    h.vendor_id = props.vendorID, h.device_id = props.deviceID, h.driver_version = props.driverVersion, h.path = u32(caps.path);
    std::memcpy(h.cache_uuid, props.pipelineCacheUUID, VK_UUID_SIZE);
    const u64 capbits = u64(caps.depth_clip_negative_one_to_one) | u64(caps.depth_clamp_enable) << 1 | u64(caps.rasterization_samples) << 2 |
                        u64(caps.alpha_to_coverage_enable) << 3 | u64(caps.color_blend_enable) << 4 | u64(caps.color_blend_equation) << 5 |
                        u64(caps.color_write_mask) << 6 | u64(caps.unrestricted_topology) << 7;
    const u64 parts[]{kAotCacheVersion, kPipelineManifestVersion, u64(caps.path), u64(blend_interlock), capbits};
    h.build_stamp = PieceHash::Stable64(parts, sizeof(parts));
    return h;
}

// Seeded with both counts: the keys alone hash the same wherever the graphics manifest ends and the compute one starts.
u64 ManifestHashOf(std::span<const u64> keys, u32 gfx_count, u32 cs_count) {
    return PieceHash::Stable64Seeded(keys.data(), keys.size_bytes(), u64(gfx_count) << 32 | cs_count);
}

std::filesystem::path PipelineFilePath(const ShaderCache& sc) { return sc.Directory() / (PieceHash::UsesAes() ? "pipelines-aes.g3p" : "pipelines-xxh.g3p"); }
// The pair the .g3p replaces: read once to migrate, removed by the first .g3p written.
std::filesystem::path LegacyPipelineCachePath(const ShaderCache& sc) {
    return sc.Directory() / (PieceHash::UsesAes() ? "pipeline-cache-hash2-aes.bin" : "pipeline-cache-hash2-xxh.bin");
}
std::filesystem::path LegacyPipelineCheckPath(const ShaderCache& sc) {
    return sc.Directory() / (PieceHash::UsesAes() ? "pipeline-validated-hash2-aes.bin" : "pipeline-validated-hash2-xxh.bin");
}

using NativeView = std::basic_string_view<std::filesystem::path::value_type>;
#ifdef _WIN32
constexpr NativeView kTemporarySuffix = L".tmp";
#else
constexpr NativeView kTemporarySuffix = ".tmp";
#endif

// A process this one may not open still runs: only a pid that is gone frees its file.
bool ProcessRunning(u32 pid) {
#ifdef _WIN32
    const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!process) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD exit_code = 0;
    const bool running = !GetExitCodeProcess(process, &exit_code) || exit_code == STILL_ACTIVE;
    CloseHandle(process);
    return running;
#else
    if (pid > u32(std::numeric_limits<pid_t>::max())) return false;
    return kill(pid_t(pid), 0) == 0 || errno == EPERM;
#endif
}
} // namespace

// What a save that died between its write and its rename left of `name` (<name>.<pid>.tmp). A save takes seconds: a regular file
// this old, whose process is gone, belongs to no save still running. Under the writer lock of `name` nobody writes it with
// this process's pid either: such a file is what an earlier process with the same pid left (a container's fixed one), and it
// goes at once, as it would block the exclusive create. Names are compared as the native string, which a directory with a
// name outside the code page would make .string() throw on.
void Aot::RemoveStaleTemporaries(const std::filesystem::path& dir, NativeView name, bool under_lock) {
    try {
        constexpr auto kStale = std::chrono::minutes(10);
        constexpr size_t kPidDigitsMax = 10;  // a u32
        const auto now = std::filesystem::file_time_type::clock::now();
        std::error_code ec, entry_ec;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path file = it->path().filename();
            const NativeView f = file.native();
            if (f.size() <= name.size() + kTemporarySuffix.size() || !f.starts_with(name) || f[name.size()] != '.' || !f.ends_with(kTemporarySuffix)) continue;
            const NativeView digits = f.substr(name.size() + 1, f.size() - name.size() - 1 - kTemporarySuffix.size());
            if (digits.empty() || digits.size() > kPidDigitsMax) continue;
            char text[kPidDigitsMax];
            size_t length = 0;
            for (; length < digits.size() && digits[length] >= '0' && digits[length] <= '9'; ++length) text[length] = char(digits[length]);
            u32 pid = 0;
            if (length != digits.size() || std::from_chars(text, text + length, pid).ec != std::errc{}) continue;
            const bool regular = it->is_regular_file(entry_ec);
            if (entry_ec || !regular || it->is_symlink(entry_ec) || entry_ec) continue;
            const auto written = it->last_write_time(entry_ec);
            const bool left_by_this_pid = under_lock && pid == Gow3::ProcessId();
            if (!entry_ec && (left_by_this_pid || (now - written > kStale && !ProcessRunning(pid)))) std::filesystem::remove(it->path(), entry_ec);
        }
    } catch (...) {
    }
}

void Renderer::Impl::ManifestAdd(std::unordered_set<u64>& set, u64 key) {
    if (!key) return;
    std::scoped_lock l(manifest_lock);
    if (set.insert(key).second) pipeline_cache_dirty.fetch_add(1, std::memory_order_relaxed);  // the next save writes it
}

void Renderer::Impl::ManifestDrop(std::unordered_set<u64>& set, u64 key) {
    std::scoped_lock l(manifest_lock);
    if (set.erase(key)) pipeline_cache_dirty.fetch_add(1, std::memory_order_relaxed);
}

void Renderer::Impl::LoadPipelineCache() {
    if (caps.path == ShaderPath::Objects) return;
    const ShaderCache& sc = ShaderCache::Instance();
    if (sc.Enabled() && (LoadPipelineFile(PipelineFilePath(sc)) || LoadLegacyPipelineCache(LegacyPipelineCachePath(sc)))) return;
    CreatePipelineCache({});
}

// Checked in this order: the file's shape; this GPU, driver and shader path (else the blob and the manifest go); the blob's hash
// and the driver's own header (else both go); the build stamp, the manifest's hash and its order (else only the manifest goes:
// the blob is the driver's to judge, and the next check finds again what it holds).
bool Renderer::Impl::LoadPipelineFile(const std::filesystem::path& path) {
    const auto start = std::chrono::steady_clock::now();
    const std::string name = path.filename().string();
    const PipelineFileHead now = PipelineHeadOf(pd, caps, blend_interlock);
    if (Aot::Sets::on) {
        const u64 rules[]{now.build_stamp, u64(caps.storage_image_read_without_format)};
        Aot::Sets::manifest.rules = PieceHash::Stable64(rules, sizeof(rules));
    }
    PipelineFileHead head{};
    std::vector<u64> keys;
    bool manifest_ok = false;
    {
        // Mapped only here: the driver does not read pInitialData after vkCreatePipelineCache returns, and on Windows a save's
        // ReplaceFile fails while a view of the file is open.
        Parser::Mapping file;
        if (!file.Open(path, true) || file.size < sizeof(head)) return false;
        std::memcpy(&head, file.data, sizeof(head));
        const u64 size = file.size;
        const u64 manifest_end = sizeof(head) + (u64(head.gfx_manifest_count) + head.cs_manifest_count) * sizeof(u64);  // < 2^37
        if (head.magic != kPipelineFileMagic || head.format != kPipelineFileFormat || head.flags != kPipelineBlobRaw || head.reserved ||
            head.blob_offset % kPipelineBlobAlign || head.blob_offset < manifest_end || head.blob_offset > size ||
            head.blob_size != size - head.blob_offset || head.blob_size == 0 || head.blob_size > kPipelineCacheMax)
            return Gow3::Log(std::format("Pipeline cache: {} is malformed, not loaded", name)), false;
        if (head.vendor_id != now.vendor_id || head.device_id != now.device_id || head.driver_version != now.driver_version ||
            head.path != now.path || std::memcmp(head.cache_uuid, now.cache_uuid, VK_UUID_SIZE) != 0)
            return Gow3::Log(std::format("Pipeline cache: {} was made for another GPU, driver or shader path, not loaded", name)), false;
        const std::span<const u8> blob(file.data + head.blob_offset, size_t(head.blob_size));
        Aot::cache_bytes_done.store(0, std::memory_order_relaxed);
        Aot::cache_bytes_total.store(head.blob_size, std::memory_order_relaxed);
        if (PieceHash::Stable64(blob.data(), blob.size()) != head.blob_hash || !ValidateNativePipelineCacheData(blob))
            return Gow3::Log(std::format("Pipeline cache: {} is damaged, not loaded", name)), false;
        Aot::cache_bytes_done.store(head.blob_size, std::memory_order_relaxed);
        if (!CreatePipelineCache(blob)) return Gow3::Log(std::format("Pipeline cache: the driver refused {}", name)), false;
        // Copied only when this build would use it and its counts are under the cap: a stale stamp or a corrupt count allocates nothing.
        manifest_ok = head.build_stamp == now.build_stamp && head.gfx_manifest_count <= kManifestMax && head.cs_manifest_count <= kManifestMax;
        if (manifest_ok) {
            keys.resize(size_t(head.gfx_manifest_count) + head.cs_manifest_count);
            if (!keys.empty()) std::memcpy(keys.data(), file.data + sizeof(head), keys.size() * sizeof(u64));
        }
    }
    const size_t gfx_count = manifest_ok ? head.gfx_manifest_count : 0;
    const std::span<const u64> gfx = std::span<const u64>(keys).first(gfx_count), cs = std::span<const u64>(keys).subspan(gfx_count);
    const auto ascending = [](std::span<const u64> s) { return std::ranges::adjacent_find(s, std::ranges::greater_equal{}) == s.end(); };
    manifest_ok = manifest_ok && ManifestHashOf(keys, head.gfx_manifest_count, head.cs_manifest_count) == head.manifest_hash && ascending(gfx) && ascending(cs);
    {
        std::scoped_lock l(manifest_lock);
        manifest_gfx.clear(), manifest_cs.clear();
        manifest_gfx.reserve((manifest_ok ? gfx.size() : 0) + kManifestRoom), manifest_cs.reserve((manifest_ok ? cs.size() : 0) + kManifestRoom);
        if (manifest_ok) manifest_gfx.insert(gfx.begin(), gfx.end()), manifest_cs.insert(cs.begin(), cs.end());
    }
    if (Aot::Sets::on) {
        Aot::Sets::Manifest& m = Aot::Sets::manifest;
        std::string uuid;
        for (const u8 b : head.cache_uuid) uuid += std::format("{:02x}", b);
        m.origin = std::format("{} of GPU {:04x}:{:04x}, driver {:#x}, cache UUID {}, shader path {}, build {:016x}, blob {:016x}, manifest {:016x} of {} + {} keys{}",
                               name, head.vendor_id, head.device_id, head.driver_version, uuid, head.path, head.build_stamp, head.blob_hash, head.manifest_hash,
                               head.gfx_manifest_count, head.cs_manifest_count, manifest_ok ? "" : ", stale or damaged");
        m.loaded = manifest_ok;
        if (manifest_ok) m.keys[Aot::Sets::kGraphics].assign(gfx.begin(), gfx.end()), m.keys[Aot::Sets::kCompute].assign(cs.begin(), cs.end());
    }
    pipeline_cache_bytes = size_t(head.blob_size);
    Gow3::Log(std::format("Pipeline cache: loaded {:.1f} MB from {}, manifest {} ({:.0f} ms)", head.blob_size / 1048576.0, name,
                          manifest_ok ? std::format("of {} graphics and {} compute pipelines", gfx.size(), cs.size()) : std::string("stale, checked again"),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()));
    return true;
}

// The "G3PC" file of the builds before the .g3p: zstd over the driver's data, no manifest (the first check fills it).
bool Renderer::Impl::LoadLegacyPipelineCache(const std::filesystem::path& path) {
    struct Header {
        u32 magic, format;
        u64 binary_seed, raw_size, packed_size, raw_hash;
    };
    static_assert(sizeof(Header) == 40);
    constexpr u32 kMagic = 0x43503347, kFormat = 1;  // "G3PC"
    const auto start = std::chrono::steady_clock::now();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto total = in.tellg();
    if (total < std::streamoff(sizeof(Header))) return false;
    in.seekg(0);
    Header hdr{};
    if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (hdr.magic != kMagic || hdr.format != kFormat || hdr.binary_seed != binary_seed || hdr.raw_size == 0 ||
        hdr.raw_size > kPipelineCacheMax || hdr.packed_size == 0 || u64(total) != sizeof(Header) + hdr.packed_size)
        return false;
    // Read and unpacked a piece at a time: the startup screen follows the read, and the packed file is never held whole.
    constexpr size_t kPiece = 1u << 20;
    const std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), ZSTD_freeDCtx);
    if (!dctx) return false;
    std::vector<u8> piece(kPiece), raw(size_t(hdr.raw_size));
    ZSTD_outBuffer out{raw.data(), raw.size(), 0};
    Aot::cache_bytes_done.store(0, std::memory_order_relaxed);
    Aot::cache_bytes_total.store(hdr.packed_size, std::memory_order_relaxed);
    size_t frame_left = 1;  // ZSTD_decompressStream's 0: the frame is whole
    for (u64 left = hdr.packed_size; left;) {
        const size_t n = size_t(std::min<u64>(left, kPiece));
        if (!in.read(reinterpret_cast<char*>(piece.data()), std::streamsize(n))) return false;
        left -= n;
        ZSTD_inBuffer input{piece.data(), n, 0};
        while (input.pos < input.size) {
            const size_t in_before = input.pos, out_before = out.pos;
            frame_left = ZSTD_decompressStream(dctx.get(), &out, &input);
            // An error, data past the frame's end, or no progress (more unpacked bytes than the header says).
            if (ZSTD_isError(frame_left) || (frame_left == 0 && input.pos < input.size) || (input.pos == in_before && out.pos == out_before))
                return false;
        }
        Aot::cache_bytes_done.fetch_add(n, std::memory_order_relaxed);
    }
    if (frame_left != 0 || out.pos != raw.size()) return false;
    if (PieceHash::Stable64(raw.data(), raw.size()) != hdr.raw_hash || !ValidateNativePipelineCacheData(raw)) return false;
    if (!CreatePipelineCache(raw)) return false;
    pipeline_cache_bytes = raw.size();
    Gow3::Log(std::format("Pipeline cache: loaded {:.1f} MB ({:.1f} MB compressed) from {}, to be rewritten as {} ({:.0f} ms)", raw.size() / 1048576.0,
                          hdr.packed_size / 1048576.0, path.filename().string(), PipelineFilePath(ShaderCache::Instance()).filename().string(),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()));
    return true;
}

// A save serializes and hashes the whole cache while the driver holds it (its compiles wait): only at the exit and at the end
// of the startup AOT, never in play. A crash loses the session's pipelines, which the pipeline recipes rebuild.
void Renderer::Impl::SavePipelineCache() {
    ShaderCache& sc = ShaderCache::Instance();
    if (caps.path == ShaderPath::Objects || !pipeline_cache || !sc.Enabled()) return;
    std::scoped_lock l(pipeline_cache_save_lock);
    if (Aot::Sets::on) Aot::Sets::Report();
    const u32 before = pipeline_cache_dirty.load(std::memory_order_acquire);
    if (before == 0) return;
    // The manifest before the driver's data: whatever it lists was in the cache when the data was taken.
    std::vector<u64> keys;
    size_t gfx_count = 0;
    {
        std::scoped_lock m(manifest_lock);
        keys.reserve(manifest_gfx.size() + manifest_cs.size());
        keys.assign(manifest_gfx.begin(), manifest_gfx.end());
        gfx_count = keys.size();
        keys.insert(keys.end(), manifest_cs.begin(), manifest_cs.end());
    }
    // A load drops a manifest past kManifestMax: write the empty one it would end up with instead of megabytes it discards.
    if (gfx_count > kManifestMax || keys.size() - gfx_count > kManifestMax) keys.clear(), gfx_count = 0;
    std::sort(keys.begin(), keys.begin() + std::ptrdiff_t(gfx_count));
    std::sort(keys.begin() + std::ptrdiff_t(gfx_count), keys.end());
    // One serialization when the last size is known (a guess with room), two otherwise or once it outgrew the guess.
    size_t size = pipeline_cache_bytes ? pipeline_cache_bytes + pipeline_cache_bytes / 8 + (1u << 20) : 0;
    std::unique_ptr<u8[]> raw;
    VkResult r = VK_INCOMPLETE;
    if (size) raw = std::make_unique_for_overwrite<u8[]>(size), r = vkGetPipelineCacheData(dev, pipeline_cache, &size, raw.get());
    if (r == VK_INCOMPLETE) {
        if (vkGetPipelineCacheData(dev, pipeline_cache, &size, nullptr) != VK_SUCCESS || !size) return;
        raw = std::make_unique_for_overwrite<u8[]>(size);
        r = vkGetPipelineCacheData(dev, pipeline_cache, &size, raw.get());
    }
    if (r != VK_SUCCESS || !size) return;
    if (size > kPipelineCacheMax)  // larger than a load takes: the file that loads stays
        return Gow3::Log(std::format("Pipeline cache: {:.1f} MB is past the {} MB limit, not saved", size / 1048576.0, kPipelineCacheMax >> 20));
    PipelineFileHead head = PipelineHeadOf(pd, caps, blend_interlock);
    head.gfx_manifest_count = u32(gfx_count), head.cs_manifest_count = u32(keys.size() - gfx_count);
    const u64 manifest_end = sizeof(head) + keys.size() * sizeof(u64);
    head.blob_offset = (manifest_end + kPipelineBlobAlign - 1) / kPipelineBlobAlign * kPipelineBlobAlign;
    head.blob_size = size, head.blob_hash = PieceHash::Stable64(raw.get(), size);
    head.manifest_hash = ManifestHashOf(keys, head.gfx_manifest_count, head.cs_manifest_count);
    static constexpr u8 kZeros[kPipelineBlobAlign]{};
    const std::span<const std::byte> parts[]{std::as_bytes(std::span{&head, 1}), std::as_bytes(std::span{keys}),
                                             std::as_bytes(std::span{kZeros, size_t(head.blob_offset - manifest_end)}),
                                             std::as_bytes(std::span{raw.get(), size})};
    const auto path = PipelineFilePath(sc);
    const std::string name = path.filename().string();
    // Named for this process: another instance's save never truncates, renames or removes it, so a ReplaceFile that succeeds put
    // this file in place, whole.
    const auto tmp = sc.Directory() / std::format("{}.{}.tmp", name, Gow3::ProcessId());
    std::error_code ec;
    if (!Gow3::WriteFileFlushed(tmp, parts) || !Gow3::ReplaceFile(tmp, path)) {
        std::filesystem::remove(tmp, ec);
        return Gow3::Log(std::format("Pipeline cache: cannot write {}", name));
    }
    // The old pair goes only once the file that holds all of it is in place: any earlier failure leaves it for the next launch.
    std::filesystem::remove(LegacyPipelineCachePath(sc), ec);
    std::filesystem::remove(LegacyPipelineCheckPath(sc), ec);
    pipeline_cache_bytes = size;
    pipeline_cache_dirty.fetch_sub(before, std::memory_order_acq_rel);
    Aot::RemoveStaleTemporaries(sc.Directory(), path.filename().native(), false);  // another process may share our pid
    Gow3::Log(std::format("Pipeline cache: saved {:.1f} MB to {}, manifest of {} graphics and {} compute pipelines", size / 1048576.0,
                          path.filename().string(), head.gfx_manifest_count, head.cs_manifest_count));
}

} // namespace Gpu
