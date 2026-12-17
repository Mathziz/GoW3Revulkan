// SPDX-License-Identifier: GPL-2.0-or-later
// Guest memory and buffers: the renderer's sparse mirror of guest memory (page binding, staging chunks, uploads to VRAM) and
// the tracker that keeps it current.
#include "gpu/buffers.h"
#include "gpu/renderer_impl.h"
#include "main/host.h"
#include <bit>
#ifndef GOW3_OFFLINE
#include "gpu/gpu_thread.h"
#endif

namespace Gpu {

// ---- Buffers and sparse guest mirror ----

namespace {
// What a heap has left of its budget, and the margin kept free of it for the driver and the presenter (an eighth of the heap).
// Device memory is admitted into a heap while H >= R and the new bytes D <= H - R. Only memory asked of the driver counts:
// reusing a free slot or block asks for none, nor does the mirror's 32 GB of sparse address space.
struct HeapRoom {
    VkDeviceSize headroom, margin;  // H, R
    bool Admits(VkDeviceSize size) const { return headroom >= margin && size <= headroom - margin; }
};
HeapRoom RoomOf(const VkPhysicalDeviceMemoryProperties& mem, const VkPhysicalDeviceMemoryBudgetPropertiesEXT& budget, u32 heap) {
    const VkDeviceSize limit = budget.heapBudget[heap], used = budget.heapUsage[heap];
    return {limit > used ? limit - used : 0, mem.memoryHeaps[heap].size / 8};
}
}  // namespace

// Device-local, unless the GPU is integrated and that heap's budget is spent: then the largest heap with room, the same RAM
// (no PCIe in between). Write-combined over host-cached, which the GPU snoops.
// `texture` on a discrete GPU with 4 GB of VRAM or less (vram_spill): a guest texture goes to system memory once VRAM is
// within an eighth of its budget. Over the budget, the GTX 750 Ti's driver left a frame unfinished for good (Poseidon at
// 1440p with MSAA 2x: 1710 of 1650 MB); a texture read over PCIe is slower, and render targets and the mirror keep VRAM.
u32 Renderer::Impl::DeviceType(u32 bits, VkDeviceSize size, bool texture) {
    const u32 local = Type(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const bool spill = texture && vram_spill;
    if ((!uma_budget && !spill) || local == ~0u) return local;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
    vkGetPhysicalDeviceMemoryProperties2(pd, &query);
    const auto room = [&](u32 h) { return RoomOf(mem, budget, h).Admits(size); };
    const u32 heap = mem.memoryTypes[local].heapIndex;
    if (room(heap)) return local;
    constexpr VkMemoryPropertyFlags kAvoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT |
                                             VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    // A discrete GPU's other device-local heap (the BAR window) is VRAM too.
    const VkMemoryPropertyFlags avoid = kAvoid | (uma_budget ? 0 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    u32 best = ~0u;
    for (u32 i = 0; i < mem.memoryTypeCount; ++i) {
        const auto& t = mem.memoryTypes[i];
        if (bits >> i & 1 && t.heapIndex != heap && !(t.propertyFlags & avoid) && room(t.heapIndex) &&
            (best == ~0u || mem.memoryHeaps[t.heapIndex].size > mem.memoryHeaps[mem.memoryTypes[best].heapIndex].size))
            best = i;
    }
    if (best == ~0u) return local;  // no heap has room: the driver decides
    if (!spilled.exchange(true))
        Gow3::Log(std::format("Renderer: device-local heap {} ({} MB) is near its budget ({} of {} MB); {} now also comes from heap {} ({} MB, type {})",
                              heap, mem.memoryHeaps[heap].size >> 20, budget.heapUsage[heap] >> 20, budget.heapBudget[heap] >> 20,
                              uma_budget ? "device memory" : "texture memory", mem.memoryTypes[best].heapIndex,
                              mem.memoryHeaps[mem.memoryTypes[best].heapIndex].size >> 20, best));
    return best;
}

// The watched heaps' budgets (budget_heaps), every 4 frames and at the frame after a new mirror chunk or a refused
// allocation: a scene change brings its area in within a second (the mirror went from 704 to 896 MB loading HDS350 and the
// GPU stopped at 1816 of 1658 MB), faster than every 16 frames. Texture eviction, block compaction and the mirror reclaim
// share the level. Pressure starts after 2 samples with less than an eighth of a heap free and ends after 4 with more than a
// quarter, so a usage that hovers at the margin does not switch it every few frames; a heap past its budget or a refused
// allocation starts it at once.
void Renderer::Impl::SampleBudget() {
    const bool stale = budget_stale.exchange(false, std::memory_order_relaxed);
    const bool refused = alloc_refused.exchange(false, std::memory_order_relaxed);
    if (!budget_heaps || (frame % 4 != 0 && !stale && !refused)) return;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
    vkGetPhysicalDeviceMemoryProperties2(pd, &query);
    bool low = true, ample = false, over = false;  // every watched heap under the margin; one over twice it; one past its budget
    for (u32 h = 0; h < mem.memoryHeapCount; ++h) {
        if (!(budget_heaps >> h & 1)) continue;
        const HeapRoom heap = RoomOf(mem, budget, h);
        if (heap.Admits(0)) low = false;  // DeviceType's margin
        if (heap.headroom > 2 * heap.margin) ample = true;
        if (budget.heapUsage[h] > budget.heapBudget[h]) over = true;
    }
    low_samples = low ? low_samples + 1 : 0;
    ample_samples = ample && !refused ? ample_samples + 1 : 0;
    const MemLevel was = Level();
    MemLevel level = was;
    if (low && over) level = MemLevel::Over;
    else if (was == MemLevel::Room) level = refused || low_samples >= 2 ? MemLevel::Near : MemLevel::Room;
    else level = ample_samples >= 4 ? MemLevel::Room : MemLevel::Near;
    mem_level.store(level, std::memory_order_relaxed);
    // On entering pressure, the empty blocks FreeImage kept as reserve go back too.
    if (was == MemLevel::Room && level != MemLevel::Room) ReclaimEmptyImageBlocks();
}

// Frames a texture may go unused before an early eviction (0: no memory pressure): 4 after an allocation failed or over the
// heap budget, 16 near it (every 4th frame).
u32 Renderer::Impl::PressureAge() {
    u32 age = alloc_pressure.exchange(false, std::memory_order_relaxed) ? 4 : 0;
    const MemLevel level = Level();
    if (!age && level != MemLevel::Room && frame % 4 == 0) age = level == MemLevel::Over ? 4 : 16;
    static bool logged = false;  // the Submit thread's alone
    if (age && !logged)
        logged = true, Gow3::Log(std::format("Renderer: memory pressure ({}): textures unused for {} frames are evicted early",
                                             level == MemLevel::Over ? "over the heap budget" : age == 4 ? "an allocation failed" : "heap budget", age));
    return age;
}

VkDeviceMemory Renderer::Impl::Alloc(VkMemoryRequirements r, VkMemoryPropertyFlags want, bool address, bool texture, u32* type) {
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    const u32 primary = want == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? DeviceType(r.memoryTypeBits, r.size, texture) : Type(r.memoryTypeBits, want);
    auto try_alloc = [&](u32 t, VkResult& err) -> VkDeviceMemory {
        if (t == ~0u) return err = VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_NULL_HANDLE;
        const VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, address ? &flags : nullptr, r.size, t};
        VkDeviceMemory m = VK_NULL_HANDLE;
        err = vkAllocateMemory(dev, &ai, nullptr, &m);
        if (err == VK_SUCCESS && type) *type = t;
        return err == VK_SUCCESS ? m : VK_NULL_HANDLE;
    };
    VkResult e = VK_SUCCESS;
    if (VkDeviceMemory m = try_alloc(primary, e)) return m;
    if (ReclaimEmptyImageBlocks()) {
        if (VkDeviceMemory m = try_alloc(primary, e)) return m;
    }
    constexpr VkMemoryPropertyFlags kAvoid = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT |
                                             VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    const bool host = (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const u32 primary_heap = primary != ~0u ? mem.memoryTypes[primary].heapIndex : ~0u;
    for (u32 i = 0; i < mem.memoryTypeCount; ++i) {
        if (i == primary || !(r.memoryTypeBits >> i & 1)) continue;
        const auto& t = mem.memoryTypes[i];
        if (t.propertyFlags & kAvoid) continue;
        if (host) {
            constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((t.propertyFlags & kHost) != kHost) continue;
        } else if (t.heapIndex == primary_heap) {
            continue;
        }
        VkResult fb_err = VK_SUCCESS;
        if (VkDeviceMemory m = try_alloc(i, fb_err)) return m;
    }
    AllocationRefused();
    const std::string msg = std::format("vkAllocateMemory {}: {} bytes, type {} of {:x}, want {:x} ({})", (int)e, r.size, (int)primary,
                                        r.memoryTypeBits, (u32)want, HeldText());
    Report(msg);
    if (!alloc_failed.exchange(true, std::memory_order_relaxed)) Gow3::Log(msg);
    return VK_NULL_HANDLE;
}

// `shared`: used on the copy engine too (no ownership transfers).
Renderer::Impl::Buffer Renderer::Impl::MakeBuffer(u64 size, VkBufferUsageFlags usage, bool host, const char* temp_tag, bool shared) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    const u32 both[]{family, copy_family};
    if (shared && copy_family != ~0u) ci.sharingMode = VK_SHARING_MODE_CONCURRENT, ci.queueFamilyIndexCount = 2, ci.pQueueFamilyIndices = both;
    if (const VkResult e = vkCreateBuffer(dev, &ci, nullptr, &b.buf); e != VK_SUCCESS)
        return Report(std::format("vkCreateBuffer {}: {} bytes, usage {:x}, {}", (int)e, size, (u32)ci.usage, temp_tag)), Buffer{};
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(dev, b.buf, &r);
    VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    // Host buffers that are not upload sources are read by the CPU: uncached (write-combined or BAR) reads crawl.
    if (host && !(usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) && Type(r.memoryTypeBits, want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != ~0u)
        want |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    b.mem = Alloc(r, want, true);
    if (!b.mem) {
        vkDestroyBuffer(dev, b.buf, nullptr);
        return {};
    }
    if (const VkResult e = vkBindBufferMemory(dev, b.buf, b.mem, 0); e != VK_SUCCESS) {
        Report(std::format("vkBindBufferMemory {}: {} bytes, usage {:x}, {}", (int)e, size, (u32)ci.usage, temp_tag));
        vkDestroyBuffer(dev, b.buf, nullptr);
        vkFreeMemory(dev, b.mem, nullptr);
        return {};
    }
    if (host) {
        if (const VkResult e = vkMapMemory(dev, b.mem, 0, size, 0, (void**)&b.ptr); e != VK_SUCCESS || !b.ptr) {
            Report(std::format("vkMapMemory {}: {} bytes, usage {:x}, {}", (int)e, size, (u32)ci.usage, temp_tag));
            vkDestroyBuffer(dev, b.buf, nullptr);
            vkFreeMemory(dev, b.mem, nullptr);
            return {};
        }
        host_buffers += size;
    } else {
        device_buffers += size;
    }
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b.buf};
    b.addr = vkGetBufferDeviceAddress(dev, &ai);
    if (temp_get_fault) {  // fault diagnostics
        std::scoped_lock temp_l(temp_alloc_lock);
        temp_allocs.push_back({(u64)b.buf, temp_tag, size, frame, ~0u, slot, false});
    }
    return b;
}

void Renderer::Impl::FreeBuffer(Buffer& b) {
    if (b.buf && temp_get_fault) {
        std::scoped_lock temp_l(temp_alloc_lock);
        for (auto it = temp_allocs.rbegin(); it != temp_allocs.rend(); ++it)
            if (it->handle == (u64)b.buf && it->freed == ~0u) {
                it->freed = frame, it->busy = flight.busy;
                break;
            }
    }
    if (b.buf) {
        vkDestroyBuffer(dev, b.buf, nullptr), vkFreeMemory(dev, b.mem, nullptr);
        (b.ptr ? host_buffers : device_buffers) -= b.size;
    }
    b = {};
}

// Mirror: sparse, resident only where guest memory was written. 32 GB first; a driver that cannot reserve that much address
// space at once gets 16 GB (RADV on GFX8 with 16 GB of RAM: the kernel's 64 GB VM, half of it kept for sparse buffers,
// issue #35). Guest memory above the mirror is not uploaded, bound or drawn from.
bool Renderer::Impl::SetupMirror(std::string& error) {
    // RESIDENCY and ALIASED only where the device enabled them (VkBufferCreateInfo flags VUIDs). Without
    // residency every page stays bound (the backstop block below); without aliasing that shared block is only read as zero.
    const bool residency = ::Gpu::Features().sparse_residency_buffer, aliased = ::Gpu::Features().sparse_residency_aliased;
    const VkBufferCreateFlags sparse = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | (residency ? VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT : 0) |
                                       (aliased && !residency ? VK_BUFFER_CREATE_SPARSE_ALIASED_BIT : 0);
    VkBufferCreateInfo mci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, sparse, kMirrorMax,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    const u32 both[]{family, copy_family};  // the copy engine uploads it
    if (copy_family != ~0u) mci.sharingMode = VK_SHARING_MODE_CONCURRENT, mci.queueFamilyIndexCount = 2, mci.pQueueFamilyIndices = both;
    VkResult made = vkCreateBuffer(dev, &mci, nullptr, &mirror);
    if (made != VK_SUCCESS) {
        const VkResult full = made;
        mirror = VK_NULL_HANDLE, mci.size = kMirrorMin;
        made = vkCreateBuffer(dev, &mci, nullptr, &mirror);
        Gow3::Log(made == VK_SUCCESS ? std::format("Renderer: sparse mirror of {} GB failed ({}); using {} GB", kMirrorMax >> 30, (int)full, kMirrorMin >> 30)
                                     : std::format("Renderer: sparse mirror of {} GB failed ({}), of {} GB too ({})", kMirrorMax >> 30, (int)full,
                                                   kMirrorMin >> 30, (int)made));
    }
    if (made != VK_SUCCESS) return mirror = VK_NULL_HANDLE, error = std::format("sparse mirror buffer failed ({})", (int)made), false;
    mirror_size = mci.size;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, mirror, &mr);
    page = mr.alignment, mirror_bits = mr.memoryTypeBits;
    bound.assign(mirror_size / page / 64 + 1, 0);
    VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, mirror};
    mirror_addr = vkGetBufferDeviceAddress(dev, &bai);
    if (!residency) {
        const char* env = std::getenv("GOW3_MIRROR_BACKSTOP");
        if (env && env[0] == '0') {
            Gow3::Log("Renderer: no sparseResidencyBuffer and GOW3_MIRROR_BACKSTOP=0: mirror pages without memory stay unbound (reads may lose the device)");
        } else if (!BindBackstop()) {
            return error = "the GPU has no sparse buffer residency and the mirror could not be bound to its backstop block", false;
        }
    }
    // Reclaim (page_used): GPUs with 4 GB of VRAM or less that report a budget, mirror pages of 16 KB or more (each table then
    // takes 2 MB for a 32 GB mirror of 64 KB pages). GOW3_MIRROR_RECLAIM=0 turns it off, =1 on wherever a budget is reported.
    const char* reclaim_env = std::getenv("GOW3_MIRROR_RECLAIM");
    const bool reclaim = reclaim_env ? reclaim_env[0] == '1' : compact_memory;
    if (reclaim && budget_heaps && page >= (16u << 10) && kChunk / page <= 0x10000 && (backstop || residency)) {
        const u64 pages = mirror_size / page;
        page_used.reset(new std::atomic<u32>[pages]{});
        page_slot.assign(pages, 0), pinned.assign(bound.size(), 0);
        dropped.reset(new std::atomic<u64>[bound.size()]{}), tex_pages.reset(new std::atomic<u64>[bound.size()]{});
        Gow3::Log("Renderer: guest mirror pages unused for a while give their memory back when video memory nears its budget; "
                  "texture sources have chunks of their own and go after their upload");
    }
    return true;
}

// Without sparseResidencyBuffer a sparse buffer has to be bound wherever the GPU may read it. Every mirror page gets the
// backstop block (one zeroed block shared by all of them, binds of backstop_size); BindPages then gives each page the
// game uses its own memory. A read of a page the game never wrote returns zero, as on GPUs with residency; a stray
// write to such a page lands in the shared block (those pages read it back instead of zero).
bool Renderer::Impl::BindBackstop() {
    // The binds below tile the whole mirror: backstop_size is a multiple of the page that divides mirror_size.
    backstop_size = std::max<u64>(page, 4ull << 20) / page * page;
    if (mirror_size % backstop_size) backstop_size = page;
    if (mirror_size % backstop_size) return Gow3::Log("Renderer: the mirror is not a whole number of sparse pages"), false;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, backstop_size, DeviceType(mirror_bits, backstop_size)};
    if (ai.memoryTypeIndex == ~0u) ai.memoryTypeIndex = (u32)std::countr_zero(mirror_bits);
    if (const VkResult e = vkAllocateMemory(dev, &ai, nullptr, &backstop); e != VK_SUCCESS) {
        Gow3::Log(std::format("Renderer: backstop block of {} KB failed ({})", backstop_size >> 10, (int)e));
        return backstop = VK_NULL_HANDLE, false;
    }
    // Every failure below frees the block: the mirror is then never bound to memory that was not zeroed.
    const auto fail = [&](std::string why) {
        Gow3::Log("Renderer: backstop block: " + why);
        vkFreeMemory(dev, backstop, nullptr), backstop = VK_NULL_HANDLE;
        return false;
    };
    std::scoped_lock lock(*queue_lock);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence done = VK_NULL_HANDLE;
    if (vkCreateFence(dev, &fci, nullptr, &done) != VK_SUCCESS) return fail("fence creation failed");
    // Zeroed once (Windows hands out zeroed video memory already; this does not rely on it).
    VkBufferCreateInfo zci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, backstop_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer zero = VK_NULL_HANDLE;
    VkCommandPool zpool = VK_NULL_HANDLE;
    VkCommandBuffer zcmd = VK_NULL_HANDLE;
    bool zeroed = false;
    if (vkCreateBuffer(dev, &zci, nullptr, &zero) == VK_SUCCESS) {
        VkMemoryRequirements zr;
        vkGetBufferMemoryRequirements(dev, zero, &zr);
        const VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, family};
        if (zr.memoryTypeBits >> ai.memoryTypeIndex & 1 && zr.size <= backstop_size && vkBindBufferMemory(dev, zero, backstop, 0) == VK_SUCCESS &&
            vkCreateCommandPool(dev, &pci, nullptr, &zpool) == VK_SUCCESS) {
            const VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, zpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            const VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            if (vkAllocateCommandBuffers(dev, &cai, &zcmd) == VK_SUCCESS && vkBeginCommandBuffer(zcmd, &cbi) == VK_SUCCESS) {
                vkCmdFillBuffer(zcmd, zero, 0, VK_WHOLE_SIZE, 0);
                const VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                vkCmdPipelineBarrier(zcmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                const VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &zcmd};
                zeroed = vkEndCommandBuffer(zcmd) == VK_SUCCESS && vkQueueSubmit(queue, 1, &si, done) == VK_SUCCESS &&
                         vkWaitForFences(dev, 1, &done, VK_TRUE, ~0ull) == VK_SUCCESS;
                vkResetFences(dev, 1, &done);
            }
        }
    }
    if (zpool) vkDestroyCommandPool(dev, zpool, nullptr);
    if (!zeroed) {
        if (zero) vkDestroyBuffer(dev, zero, nullptr);
        vkDestroyFence(dev, done, nullptr);
        return fail("it could not be zeroed (the GPU would read garbage from every page without memory)");
    }
    // Bound in batches; each waits, so the first frame finds the whole mirror bound.
    std::vector<VkSparseMemoryBind> binds;
    binds.reserve(4096);
    VkResult result = VK_SUCCESS;
    const auto t0 = std::chrono::steady_clock::now();
    for (u64 at = 0; at < mirror_size && result == VK_SUCCESS;) {
        binds.clear();
        for (; at < mirror_size && binds.size() < 4096; at += backstop_size) binds.push_back({at, backstop_size, backstop, 0, 0});
        const VkSparseBufferMemoryBindInfo bi{mirror, (u32)binds.size(), binds.data()};
        VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        bsi.bufferBindCount = 1, bsi.pBufferBinds = &bi;
        result = vkQueueBindSparse(queue, 1, &bsi, done);
        if (result == VK_SUCCESS) result = vkWaitForFences(dev, 1, &done, VK_TRUE, ~0ull);
        vkResetFences(dev, 1, &done);
    }
    vkDestroyFence(dev, done, nullptr);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (result != VK_SUCCESS) {
        // Part of the mirror may be bound to the block already: it stays allocated (DestroyMirror frees it after the buffer).
        Gow3::Log(std::format("Renderer: binding the mirror to its backstop block failed ({})", (int)result));
        vkDestroyBuffer(dev, zero, nullptr);
        return false;
    }
    // Kept to zero the block again should a GPU write ever reach a page without memory (Submit, after a refused chunk).
    backstop_buf = zero;
    Gow3::Log(std::format("Renderer: no sparseResidencyBuffer (fallback in use): the {} GB mirror is bound to a {} KB zeroed backstop block{} "
                          "({} binds, {:.0f} ms); the pages the game uses get their own memory",
                          mirror_size >> 30, backstop_size >> 10, ::Gpu::Features().sparse_residency_aliased ? " (aliased)" : "",
                          mirror_size / backstop_size, ms));
    return true;
}

void Renderer::Impl::DestroyMirror() {
    vkDestroyBuffer(dev, mirror, nullptr);
    if (backstop_buf) vkDestroyBuffer(dev, backstop_buf, nullptr);
    for (auto m : chunks) vkFreeMemory(dev, m, nullptr);
    for (const DyingChunk& d : dying_chunks) vkFreeMemory(dev, d.memory, nullptr);
    if (backstop) vkFreeMemory(dev, backstop, nullptr);
    vkDestroyDescriptorPool(dev, table_pool, nullptr), vkDestroyDescriptorSetLayout(dev, table_layout, nullptr);
}

// Per-frame draw tables: the host staging buffer, its VRAM twin, and the dynamic uniform buffer sets over them.
bool Renderer::Impl::SetupTables() {
    if (!direct_tables) {
        tables_host = MakeBuffer(table_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, "?", true);
        flight.tables_host = MakeBuffer(table_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, "?", true);
    }
    if (boom_on) boom_buf = MakeBuffer(2ull * kBoomDraws * kBoomRec, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    // TRANSFER_SRC on direct_tables keeps MakeBuffer on write-combined memory (avoids GPU snooping of host cache).
    const VkBufferUsageFlags table_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
        (direct_tables ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    for (Buffer* t : {&tables, &flight.tables})  // a table window starting at the last offset stays inside
        *t = MakeBuffer(table_bytes + kTableRange, table_usage, direct_tables, "?", true);
    if ((!direct_tables && (!tables_host.buf || !flight.tables_host.buf)) || !tables.buf || !flight.tables.buf || (boom_on && !boom_buf.buf))
        return false;
    if (boom_on) std::memset(boom_buf.ptr, 0, boom_buf.size);
    // Draw tables (set 1): the VS's or CS's and the PS's, dynamic uniform buffers over the frame slot's `tables`, so the
    // programs read them from the constant bank; each draw binds its offsets.
    const VkDescriptorSetLayoutBinding tbl[]{{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL},
                                             {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL}};
    const VkDescriptorSetLayoutCreateInfo tlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, tbl};
    vkCreateDescriptorSetLayout(dev, &tlci, nullptr, &table_layout);
    const VkDescriptorPoolSize tps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 4};
    const VkDescriptorPoolCreateInfo tpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &tps};
    vkCreateDescriptorPool(dev, &tpci, nullptr, &table_pool);
    const VkDescriptorSetLayout two[2]{table_layout, table_layout};
    const VkDescriptorSetAllocateInfo tsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, table_pool, 2, two};
    vkAllocateDescriptorSets(dev, &tsai, table_sets);
    for (u32 k = 0; k < 2; ++k) {  // slot 0 starts with `tables`, slot 1 with the flight's (they swap together)
        const VkDescriptorBufferInfo bi{(k ? flight.tables : tables).buf, 0, kTableRange};
        VkWriteDescriptorSet w[2]{};
        for (u32 b = 0; b < 2; ++b)
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, table_sets[k], b, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi};
        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
    }
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(pd, &pp);
    table_align = std::max<u64>(16, pp.limits.minUniformBufferOffsetAlignment);
    temp_align = std::max<u64>(256, pp.limits.minStorageBufferOffsetAlignment);
    return true;
}

// Memory for the mirror's next chunk: DeviceType's pick first, then the other memory types the mirror takes (largest heap
// first), then a quarter of the size, down to 1 MB (VRAM nearly full is fragmented: a GTX 750 Ti's 2 GB refused 64 and 16 MB
// with smaller pieces free). Before giving up, the empty texture blocks go back to the driver and the sizes are tried once
// more. `size` returns what was allocated (VK_NULL_HANDLE: nothing could be). A frame asks the driver once: each refusal
// costs the driver's attempt to make room, and every BindPages of that frame would ask again.
VkDeviceMemory Renderer::Impl::AllocateChunk(u64& size) {
    if (chunk_fail_frame == frame) return VK_NULL_HANDLE;
    constexpr VkMemoryPropertyFlags kAvoid = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT |
                                             VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    const u64 smallest = std::max<u64>(page, 1ull << 20);
    VkResult last = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (int round = 0; round < 2; ++round) {
        if (round == 1 && !ReclaimEmptyImageBlocks()) break;
        for (u64 want = size; want >= smallest; want /= 4) {
            const u32 first = DeviceType(mirror_bits, want);
            std::vector<u32> order;
            if (first != ~0u) order.push_back(first);
            std::vector<u32> rest;
            for (u32 i = 0; i < mem.memoryTypeCount; ++i)
                if (mirror_bits >> i & 1 && i != first && !(mem.memoryTypes[i].propertyFlags & kAvoid)) rest.push_back(i);
            std::stable_sort(rest.begin(), rest.end(), [&](u32 a, u32 b) {
                return mem.memoryHeaps[mem.memoryTypes[a].heapIndex].size > mem.memoryHeaps[mem.memoryTypes[b].heapIndex].size;
            });
            order.insert(order.end(), rest.begin(), rest.end());
            for (const u32 type : order) {
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, want, type};
                VkDeviceMemory m = VK_NULL_HANDLE;
                if ((last = vkAllocateMemory(dev, &ai, nullptr, &m)) == VK_SUCCESS) {
                    if ((type != first || want != size) && !chunk_spilled)
                        chunk_spilled = true, Gow3::Log(std::format("Renderer: guest mirror chunk from memory type {} (heap {}), {} MB, after {} failed",
                                                                    type, mem.memoryTypes[type].heapIndex, want >> 20, (int)first));
                    lost_delay = 1, lost_retry = 0;  // memory again: what is still lost is offered again at the next frame
                    return size = want, m;
                }
            }
        }
    }
    if (!chunk_failed)
        chunk_failed = true, Gow3::Log(std::format("Renderer: vkAllocateMemory {} for the guest mirror ({} MB wanted, {} MB held); the bytes "
                                                   "for pages without memory are uploaded again once some is free",
                                                   (int)last, size >> 20, mirror_chunks.load() >> 20));
    chunk_fail_frame = frame;
    return VK_NULL_HANDLE;
}

// Gives memory to every mirror page in [lo, hi) that has none. False when some page could get none: without residency it
// keeps the backstop block, which every such page shares, so nothing may be written there (the callers skip those writes).
// A WritePin `access` pins the pages (see BindAccess). `missing`, when given, gets the refused pages, page-aligned and merged,
// and the scan goes on past a refusal; without it the first refusal ends the scan (the caller skips the whole range).
bool Renderer::Impl::BindPages(u64 lo, u64 hi, BindAccess access, std::vector<Span>* missing) {
    // Dropped pages bound here: their bytes are staged again (after the lock). Recording threads bind too: one per thread.
    static thread_local std::vector<u64> restage;
    restage.clear();
    bool all = true;
    {
        std::scoped_lock bind(bind_lock);
        const bool pressed = page_used && Level() != MemLevel::Room;
        for (u64 p = lo / page * page, end = std::min(hi, mirror_size); p < end; p += page) {
            const u64 i = p / page;
            u64& word = bound[i / 64];
            const u64 bit = 1ull << (i % 64);
            if (page_used) {
                page_used[i].store(frame, std::memory_order_relaxed);
                if (access != BindAccess::ReadOnly && !(pinned[i / 64] & bit)) {  // kept from Reclaim for good
                    pinned[i / 64] |= bit, ++pinned_by[u8(access)];
                    if (word & bit) ++chunk_pinned[page_slot[i] >> 16];
                }
            }
            if (word & bit) continue;
            // Texture sources and the rest fill chunks of their own: a freed slot of the page's class, its chunk being filled, a
            // new one, and only when the driver refuses that, a slot the other class freed.
            const u32 cls = tex_pages && (tex_pages[i / 64].load(std::memory_order_relaxed) & bit) ? 1 : 0;
            if (pressed) ++slot_demand[cls];
            u32 chunk = ~0u;
            u64 offset = 0;
            if (free_count[cls] && TakeSlot(cls, chunk, offset)) {
            } else if (page_used && Level() != MemLevel::Room && free_count[cls ^ 1] && TakeSlot(cls ^ 1, chunk, offset)) {  // near the budget: before a new chunk
            } else if (fill[cls] == ~0u || fill_used[cls] + page > fill_cap[cls]) {
                u64 size = chunk_size;
                // After a refusal the pages left in this range would need the same chunk: none is asked for again.
                if (VkDeviceMemory m = all ? AllocateChunk(size) : VK_NULL_HANDLE) {
                    fill[cls] = u32(chunks.size()), fill_used[cls] = 0, fill_cap[cls] = size;
                    chunks.push_back(m), chunk_live.push_back(0), chunk_pinned.push_back(0), chunk_bytes.push_back(size), chunk_class.push_back(u8(cls)),
                        mirror_chunks += size;
                    chunk_free.emplace_back();
                    budget_stale.store(true, std::memory_order_relaxed);  // the next frame looks at the budget at once
                } else if (free_count[cls ^ 1] && TakeSlot(cls ^ 1, chunk, offset)) {
                } else {
                    all = false;
                    AllocationRefused();
                    if (!missing) break;
                    if (!missing->empty() && missing->back().second == p) missing->back().second = p + page;
                    else missing->push_back({p, p + page});
                    continue;
                }
            }
            if (chunk == ~0u) chunk = fill[cls], offset = fill_used[cls], fill_used[cls] += page;
            std::atomic_ref(word).fetch_or(bit, std::memory_order_relaxed);  // Track reads it without bind_lock
            ++chunk_live[chunk];
            if (page_used) {
                page_slot[i] = chunk << 16 | u32(offset / page);
                if (pinned[i / 64] & bit) ++chunk_pinned[chunk];  // pinned by a WritePin call whose bind was refused
            }
            if (TakeDropped(i)) restage.push_back(i);
            const VkDeviceMemory m = chunks[chunk];
            if (const auto u = unbinds.find(p); u != unbinds.end()) {  // unbound by Reclaim this frame: that bind takes the slot instead
                pending_binds[u->second].memory = m, pending_binds[u->second].memoryOffset = offset;
                unbinds.erase(u);
            } else if (!pending_binds.empty() && pending_binds.back().resourceOffset + pending_binds.back().size == p &&
                       pending_binds.back().memory == m && pending_binds.back().memoryOffset + pending_binds.back().size == offset) {
                pending_binds.back().size += page;
            } else {
                pending_binds.push_back({p, page, m, offset, 0});
            }
        }
    }
    for (const u64 i : restage) RestagePage(i);
    return all;
}

// A dropped page's bytes, again from guest memory: each readable 4 KB page, with its hash (so an unchanged offer later is
// skipped). Staged now, they reach the mirror at the start of the frame, before any draw, upload or GPU write there.
void Renderer::Impl::RestagePage(u64 i) {
    const u64 lo = i * page, hi = std::min(lo + page, std::min(mirror_size, kPieces << 12));
    for (u64 a = lo; a < hi; a += 0x1000)
        if (!readable || readable(a, 0x1000)) Stage(a, reinterpret_cast<const u8*>(a), 0x1000, &written[a >> 12], false);  // Reclaim invalidated them
    restaged_pages.fetch_add(1, std::memory_order_relaxed);
}

// Mirror pages a draw reads that have no memory (dropped by Reclaim, or left on the backstop when Flush's bind was refused)
// get it while the frame records: their binds go with this frame's vkQueueBindSparse, which the frame waits for, and their
// bytes, staged again, with its Flush, both ahead of the draw. Left to Flush, a refused page shared the backstop block with
// every other one (without sparseResidencyAliased the spec gives its contents no consistency) while its draws still ran.
// False when some page got none: Track has Draw skip the draw. Unreadable pages that were not dropped are left to Flush.
bool Renderer::Impl::BindForDraw(u64 p0, u64 p1) {
    bool all = true;
    for (u64 p = p0; p < p1; ++p) {
        const u64 bit = 1ull << (p & 63);
        if (std::atomic_ref(bound[p >> 6]).load(std::memory_order_relaxed) & bit) continue;
        const bool was_dropped = dropped[p >> 6].load(std::memory_order_relaxed) & bit;  // BindPages stages those again
        if (!was_dropped && readable && !readable(p * page, page)) continue;
        if (!BindPages(p * page, (p + 1) * page, BindAccess::ReadOnly)) all = false;
        else if (!was_dropped) RestagePage(p);  // its slot holds another page's bytes
    }
    return all;
}

// Mirror pages unused for a while give their memory back while video memory is near (within an eighth of a heap) or over its
// budget (see page_used and SampleBudget). A chunk goes back to the driver only once empty, so the pass drains whole chunks:
// outside the fills, without a pinned page (GPU writes, whose bytes only the mirror holds, stay for good), every live page idle
// and droppable; a quarter full or less first, then the emptiest. Dropping the idle pages of chunks that pins keep alive gave
// nothing back and staged nearly all of them again (232c8f6 at 06:40: 38131 dropped, 37540 staged again). Single pages go only
// as holes for the slots the last frame's binds found neither free nor in the fill (slot_demand), from the fullest chunks of
// the class, as TakeSlot fills them. Idle: near the budget 240 frames (texture sources 16), over it 8 (4); pages of a chunk a
// quarter full or less, and pages draws read in a texture chunk, 4. A page offered every frame or waiting for its copy is looked
// at again later. A dropped page keeps its tracking (see `dropped`), and an emptied chunk is freed 4 frames later.
void Renderer::Impl::Reclaim() {
    if (!page_used) return;
    std::scoped_lock bind(bind_lock);
    const u64 demand[2]{std::exchange(slot_demand[0], 0), std::exchange(slot_demand[1], 0)};  // the last frame's, used once
    // Binds the last frame could not submit go again with this one (Submit): until they do, no slot is freed or chunk returned.
    if (binds_failed) return;
    // Debug runs: the pages each GPU write caller pinned, whenever their sum grew by 16 MB (pins never go away, so what an
    // area pins stays in the mirror for the rest of the session).
    constexpr u64 kPinLogStep = 16ull << 20;
    if (::Gow3::DebugEnabled()) {
        u64 pins = 0;
        for (const u64 n : pinned_by) pins += n;
        if ((pins - pinned_logged) * page >= kPinLogStep) {
            pinned_logged = pins;
            const auto mb = [&](BindAccess a) { return pinned_by[u8(a)] * page >> 20; };
            Gow3::Log(std::format("Renderer: guest mirror pages pinned for GPU writes so far: {} MB ({} MB linear target write-backs, {} MB "
                                  "storage images, {} MB linear copies, {} MB dispatch stores)",
                                  pins * page >> 20, mb(BindAccess::WritePinTarget), mb(BindAccess::WritePinStorage), mb(BindAccess::WritePinCopy),
                                  mb(BindAccess::WritePinDispatch)));
            const auto why = [&](CopyPinWhy w) {
                return std::format("{} ({} MB)", copy_pin_calls[u8(w)].load(std::memory_order_relaxed), copy_pin_bytes[u8(w)].load(std::memory_order_relaxed) >> 20);
            };
            Gow3::Log(std::format("Renderer: linear copies pinned, calls (MB copied) by the first fast-path condition they failed: recorder thread {}, "
                                  "rows not contiguous {}, outside the texture heap {}, no guest backing {}, unsynced GPU writes or pending readback {}, "
                                  "trace {}",
                                  why(CopyPinWhy::Worker), why(CopyPinWhy::Rows), why(CopyPinWhy::OutsideHeap), why(CopyPinWhy::NoBacking),
                                  why(CopyPinWhy::Unsynced), why(CopyPinWhy::Other)));
        }
    }
    for (size_t k = 0; k < dying_chunks.size();)  // every frame that could reach an emptied chunk has retired
        if (const DyingChunk& d = dying_chunks[k]; frame - d.frame >= 4)
            vkFreeMemory(dev, d.memory, nullptr), returned_bytes += d.bytes, dying_chunks[k] = dying_chunks.back(), dying_chunks.pop_back();
        else
            ++k;
    const MemLevel level = Level();
    if (level == MemLevel::Room || chunks.empty()) return;
    const bool over = level == MemLevel::Over;
    const u32 idle[2]{over ? 8u : 240u, over ? 4u : 16u};
    u64 budget = over ? 4096 : 1024;  // pages this pass may drop
    const u32 n = u32(chunks.size());
    sparse.assign(n, 0);
    for (u32 c = 0; c < n; ++c) sparse[c] = chunks[c] && c != fill[0] && c != fill[1] && u64(chunk_live[c]) * 4 * page <= chunk_bytes[c];
    // The idle unpinned pages, grouped by chunk: chunk c's are reclaim_order[reclaim_first[c] .. reclaim_first[c + 1]).
    const u64 words = bound.size();
    const auto each_idle = [&](auto&& f) {
        for (u64 w = 0; w < words; ++w)
            for (u64 bits = bound[w] & ~pinned[w]; bits; bits &= bits - 1) {
                const u64 i = w * 64 + std::countr_zero(bits);
                const u32 c = page_slot[i] >> 16, cls = chunk_class[c];
                const bool stray = cls == 1 && !(tex_pages[w].load(std::memory_order_relaxed) >> i % 64 & 1);
                if (frame - page_used[i].load(std::memory_order_relaxed) >= (sparse[c] || stray ? 4u : idle[cls])) f(i, c);
            }
    };
    reclaim_first.assign(n + 1, 0);
    each_idle([&](u64, u32 c) { ++reclaim_first[c + 1]; });
    for (u32 c = 0; c < n; ++c) reclaim_first[c + 1] += reclaim_first[c];
    reclaim_order.resize(reclaim_first[n]);
    reclaim_mark.assign(reclaim_first.begin(), reclaim_first.begin() + n);  // placement cursors, then chunks this pass looked at
    each_idle([&](u64 i, u32 c) { reclaim_order[reclaim_mark[c]++] = u32(i); });
    reclaim_mark.assign(n, 0);
    const auto idle_count = [&](u32 c) { return reclaim_first[c + 1] - reclaim_first[c]; };
    const auto refused = [&](u32 i) {  // offered every frame or waiting for its copy: looked at again later
        if (!droppable || droppable(u64(i) * page, u64(i + 1) * page)) return false;
        page_used[i].store(frame, std::memory_order_relaxed);
        return true;
    };
    std::vector<u64>& freed = reclaim_freed;  // mirror page indices released this pass
    freed.clear();
    const auto drop = [&](u64 i) {
        const u64 p = i * page, bit = 1ull << i % 64;
        const u32 slot = page_slot[i], c = slot >> 16, cls = chunk_class[c];
        for (u64 a = p; a < p + page && a >> 12 < kPieces; a += 0x1000) written[a >> 12] = 0;  // staged again in full
        unbinds[p] = pending_binds.size();
        pending_binds.push_back({p, page, backstop, backstop ? p % backstop_size : 0, 0});  // the backstop, or none (residency)
        freed.push_back(i), reclaimed_texture_pages += cls, --budget;
        if (pinned[i / 64] & bit) --chunk_pinned[c];
        if (--chunk_live[c] == 0 && c != fill[0] && c != fill[1]) {  // emptied (not a chunk still being filled): back to the driver
            dying_chunks.push_back({frame, chunks[c], chunk_bytes[c]}), chunks[c] = VK_NULL_HANDLE;
            mirror_chunks -= chunk_bytes[c];
            free_count[cls] -= chunk_free[c].size(), std::vector<u16>().swap(chunk_free[c]);
        } else {
            chunk_free[c].push_back(u16(slot & 0xFFFF)), ++free_count[cls];
        }
        InvalidateBlocks(p, page);
        bound[i / 64] &= ~bit;
        dropped[i / 64].fetch_or(bit, std::memory_order_release);
    };
    // Whole chunks, best first. One page droppable refuses keeps its chunk for a later pass.
    for (;;) {
        u32 best = ~0u;
        for (u32 c = 0; c < n; ++c)
            if (!reclaim_mark[c] && chunks[c] && c != fill[0] && c != fill[1] && chunk_live[c] && !chunk_pinned[c] && idle_count(c) == chunk_live[c] &&
                chunk_live[c] <= budget && (best == ~0u || std::pair(!sparse[c], chunk_live[c]) < std::pair(!sparse[best], chunk_live[best])))
                best = c;
        if (best == ~0u) break;
        reclaim_mark[best] = 1;
        // The chunk's idle pages come in ascending order: droppable answers for a whole run of consecutive pages at once, and a
        // refused run is asked again page by page so only the pages that refuse wait.
        bool all = true;
        for (u32 k = reclaim_first[best], end = reclaim_first[best + 1]; k < end;) {
            u32 run = k + 1;
            while (run < end && reclaim_order[run] == reclaim_order[run - 1] + 1) ++run;
            if (droppable && !droppable(u64(reclaim_order[k]) * page, u64(reclaim_order[run - 1] + 1) * page))
                for (u32 j = k; j < run; ++j) all &= !refused(reclaim_order[j]);
            k = run;
        }
        if (all)
            for (u32 k = reclaim_first[best]; k < reclaim_first[best + 1]; ++k) drop(reclaim_order[k]);
    }
    // Holes: the last frame's demand beyond the free slots and the fill's room, from the fullest chunks of the class.
    for (u32 cls = 0; cls < 2; ++cls) {
        const u64 room = fill[cls] == ~0u ? 0 : (fill_cap[cls] - fill_used[cls]) / page, have = free_count[cls] + room;
        for (u64 need = std::min(demand[cls] > have ? demand[cls] - have : 0, budget); need;) {
            u32 best = ~0u;
            for (u32 c = 0; c < n; ++c)
                if (!reclaim_mark[c] && chunks[c] && chunk_class[c] == cls && c != fill[0] && c != fill[1] && idle_count(c) &&
                    (best == ~0u || chunk_live[c] > chunk_live[best]))
                    best = c;
            if (best == ~0u) break;
            reclaim_mark[best] = 1;
            for (u32 k = reclaim_first[best]; need && k < reclaim_first[best + 1]; ++k)
                if (!refused(reclaim_order[k])) drop(reclaim_order[k]), --need;
        }
    }
    if (!freed.empty()) {
        reclaimed_pages += freed.size();
        if (!written_partial.empty()) {
            std::sort(freed.begin(), freed.end());
            std::erase_if(written_partial, [&](const auto& e) { return std::binary_search(freed.begin(), freed.end(), e.first / page); });
        }
    }
    if (frame - reclaim_logged < 600 && reclaim_logged) return;
    reclaim_logged = frame | 1;
    u64 texture_bytes = 0, live[2]{}, held = 0, quarter = 0, unpinned = 0, pins = 0;
    for (u32 c = 0; c < n; ++c)
        if (chunks[c]) {
            if (chunk_class[c]) texture_bytes += chunk_bytes[c];
            live[chunk_class[c]] += chunk_live[c], ++held, quarter += sparse[c], unpinned += !chunk_pinned[c];
        }
    for (u64 k = 0; k < words; ++k) pins += std::popcount(pinned[k] & bound[k]);
    // Debug runs: the held chunks cut into 8 MB slot groups, and those without a pinned page: what 8 MB chunks would leave drainable at most.
    std::string groups;
    if (::Gow3::DebugEnabled()) {
        constexpr u64 kGroup = 8ull << 20;
        pin_group_first.assign(n + 1, 0);
        for (u32 c = 0; c < n; ++c) pin_group_first[c + 1] = pin_group_first[c] + (chunks[c] ? u32(std::max<u64>(chunk_bytes[c] / kGroup, 1)) : 0);
        pin_group_state.assign(pin_group_first[n], 0);
        for (u64 w = 0; w < words; ++w)
            for (u64 bits = bound[w]; bits; bits &= bits - 1) {
                const u64 i = w * 64 + std::countr_zero(bits);
                const u32 slot = page_slot[i], c = slot >> 16, last = pin_group_first[c + 1] - pin_group_first[c] - 1;
                pin_group_state[pin_group_first[c] + std::min(u32(u64(slot & 0xFFFF) * page / kGroup), last)] |= u8(pinned[w] >> (i % 64) & 1 ? 3 : 1);
            }
        u32 free_groups = 0, holding = 0;
        for (const u8 s : pin_group_state) free_groups += !(s & 2), holding += s == 1;
        groups = std::format("; 8 MB slot groups: {} of {} without pins, {} of those holding pages", free_groups, pin_group_state.size(), holding);
    }
    Gow3::Log(std::format("Renderer: video memory {} its budget: {} guest mirror pages dropped so far ({} texture sources), {} staged again, {} MB "
                          "given back to the driver; mirror {} MB, {} MB of it texture sources; {} MB and {} MB in use ({} MB written by the GPU), {} of {} "
                          "chunks a quarter full or less, {} without pins{}",
                          over ? "over" : "near", reclaimed_pages, reclaimed_texture_pages, restaged_pages.load(std::memory_order_relaxed),
                          returned_bytes >> 20, mirror_chunks.load() >> 20, texture_bytes >> 20, live[0] * page >> 20, live[1] * page >> 20,
                          pins * page >> 20, quarter, held, unpinned, groups));
}

// The fullest chunk of the class with a freed slot gives it (bind_lock held): new pages go where most pages are, so the emptiest
// chunks drain under Reclaim and go back to the driver. Taking the slot freed last spread the pages over every chunk: at Poseidon
// the mirror stayed at 880 MB with thousands of pages dropped, and 32 MB went back.
bool Renderer::Impl::TakeSlot(u32 cls, u32& chunk, u64& offset) {
    u32 best = ~0u;
    for (u32 c = 0; c < chunk_free.size(); ++c)
        if (!chunk_free[c].empty() && chunk_class[c] == cls && (best == ~0u || chunk_live[c] > chunk_live[best])) best = c;
    if (best == ~0u) return false;
    chunk = best, offset = u64(chunk_free[best].back()) * page;
    chunk_free[best].pop_back(), --free_count[cls];
    return true;
}

void Renderer::ReclaimMirror() { d->SampleBudget(), d->Reclaim(); }
void Renderer::SetDroppable(std::function<bool(std::uint64_t lo, std::uint64_t hi)> droppable) { d->droppable = std::move(droppable); }
void Renderer::SetReadable(std::function<bool(std::uint64_t lo, std::uint64_t hi)> readable) { d->readable = std::move(readable); }

// Staged bytes that could not reach the mirror (their pages got no memory): their hashes are forgotten, so the next offer
// stages them again, and they wait in `lost` for RestageLost.
void Renderer::Impl::Unstage(u64 lo, u64 hi) {
    if (hi <= lo) return;
    for (u64 a = lo & ~0xFFFull; a < hi && a >> 12 < kPieces; a += 0x1000) written[a >> 12] = 0;
    if (!written_partial.empty())
        std::erase_if(written_partial, [&](const auto& e) { return e.first < hi && e.first + 0x1000 > lo; });
    InvalidateBlocks(lo, hi - lo);
    if (!lost.empty() && lost.back().second >= lo && lost.back().first <= hi)
        lost.back() = {std::min(lost.back().first, lo), std::max(lost.back().second, hi)};
    else
        lost.push_back({lo, hi});
}

// Before the frame's offer: what the mirror lost is offered again (GuestMemory::Restage reopens its pages), once a frame
// after the loss, then with a delay that doubles while memory stays short (up to 32 frames): staging it again every frame
// would copy and hash it for nothing.
void Renderer::RestageLost() {
    Impl& r = *d;
    if (r.lost.empty() || r.frame < r.lost_retry) return;
    std::vector<Impl::Span>& spans = r.lost_spare;  // empty: `lost` keeps its capacity in the swap
    spans.swap(r.lost);
    std::sort(spans.begin(), spans.end());
    size_t n = 0;
    for (const auto& s : spans)
        if (n && s.first <= spans[n - 1].second) spans[n - 1].second = std::max(spans[n - 1].second, s.second);
        else spans[n++] = s;
    spans.resize(n);
    for (auto [lo, hi] : spans)
        if (r.restage) r.restage(lo, hi);
    r.Note("guest memory the mirror had no video memory for offered again");
    spans.clear();
    r.lost_retry = r.frame + r.lost_delay;
    r.lost_delay = std::min<u32>(r.lost_delay * 2, 32);
}

void Renderer::SetRestage(std::function<void(std::uint64_t lo, std::uint64_t hi)> restage) { d->restage = std::move(restage); }

// ---- Staging chunks and guest-to-mirror uploads ----

Renderer::Impl::Pending Renderer::Impl::AllocateStage(u64 n) {
    while (stage_at < stage.size() && stage_used + n > stage[stage_at].size) ++stage_at, stage_used = 0;
    if (stage_at == stage.size()) {
        auto make_pair = [&](u64 sz) -> bool {
            Buffer host = MakeBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, "stage", true);
            if (!host.buf) return false;
            if (!use_stage_dev) {
                stage.push_back(host);
                return true;
            }
            // Its VRAM twin is a speed-up only: with the VRAM full the chunk goes without one (copied from the host) rather than
            // the bytes not being staged at all (a page protected after its offer would then never reach the mirror). With 2 GB
            // of VRAM only the first chunk of a frame slot has one: a level load stages hundreds of MB at once, and twins for all
            // of it took that much VRAM just when the mirror grows for the new level.
            Buffer dev_buf;
            if (stage_dev.size() < stage_twins)
                dev_buf = MakeBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, "stage dev", true);
            stage.push_back(host), stage_dev.push_back(dev_buf);
            return true;
        };
        const u64 want = std::max(stage_chunk_size, n);
        if (!make_pair(want) && (want <= n || !make_pair(n))) return {0, 0, 0, ~0u};
    }
    const Pending p{0, n, stage_used, stage_at};
    stage_used += n;
    return p;
}

void Renderer::Impl::QueueStage(Pending p) {
    if (Pending* b = pending.size() > sent ? &pending.back() : nullptr;
        b && b->chunk == p.chunk && b->addr + b->size == p.addr && b->src + b->size == p.src)
        b->size += p.size;
    else
        pending.push_back(p);
}

const u8* Renderer::Impl::Stage(u64 addr, const u8* src, u64 n, u64* hash, bool invalidate) {
    std::scoped_lock lock(stage_lock);
    auto p = AllocateStage(n);
    if (p.chunk == ~0u) {
        Note("staging buffer allocation failed");
        return nullptr;
    }
    if (invalidate) InvalidateBlocks(addr, n);
    u8* const copy = stage[p.chunk].ptr + p.src;
    if (hash) *hash = Gpu::PieceHash::Copy(copy, src, n);
    else std::memcpy(copy, src, n);
    p.addr = addr, QueueStage(p);
    return copy;
}

// The bytes staged before the frame records (BeginFrame's) go to VRAM on the copy engine now, under the frame in flight's
// render, so only a VRAM copy stays in front of this frame's draws. The later `copied` signal on that queue covers it.
void Renderer::Impl::RecordSend(VkCommandBuffer c) {
    if (!use_stage_dev) return;
    std::vector<VkBufferCopy>& copies = send_copies;
    auto send_span = [&](std::span<const Pending> src) {
        for (size_t i = 0, j; i < src.size(); i = j) {
            for (j = i; j < src.size() && src[j].chunk == src[i].chunk;) ++j;
            if (!HasTwin(src[i].chunk)) continue;  // copied from the host by Flush
            copies.clear();
            for (size_t k = i; k < j; ++k) {
                const auto& p = src[k];
                if (!copies.empty() && copies.back().srcOffset + copies.back().size == p.src) copies.back().size += p.size;
                else copies.push_back({p.src, p.src, p.size});
            }
            vkCmdCopyBuffer(c, stage[src[i].chunk].buf, stage_dev[src[i].chunk].buf, (u32)copies.size(), copies.data());
        }
    };
    send_span(std::span(pending).subspan(sent));
    sent = pending.size();
    send_span(stage_sends);
    stage_sends.clear();
}

void Renderer::Impl::Send() {
    if (!use_stage_dev || sent == pending.size()) return;
    const VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkResetCommandBuffer(send_cmd, 0), vkBeginCommandBuffer(send_cmd, &bi);
    TempLabel(send_cmd, "mirror send");  // TEMP perf
    RecordSend(send_cmd);
    TempLabelEnd(send_cmd);  // TEMP perf
    vkEndCommandBuffer(send_cmd);
    const VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &send_cmd};
    std::scoped_lock lock(*xfer_lock);
    TempLost("send submit", vkQueueSubmit(xfer, 1, &si, VK_NULL_HANDLE));  // TEMP fault
}

// Staged guest writes -> mirror, recorded at the start of the frame's command buffer: the sent ones from VRAM. Bytes whose
// pages got no memory are not copied (they would land in the backstop block every such page reads): Unstage keeps them for
// RestageLost, and until then those pages read zero.
void Renderer::Impl::Flush(VkCommandBuffer c) {
    std::vector<VkBufferCopy>& copies = flush_copies;
    std::vector<Span>& missing = flush_missing;
    if (boom_on) boom_up[slot].clear();
    for (size_t i = 0; i < pending.size();) {
        const u32 chunk = pending[i].chunk;
        const bool dev = i < sent && HasTwin(chunk);  // a chunk without its VRAM twin (no memory for it) copies from the host
        copies.clear();
        for (; i < pending.size() && pending[i].chunk == chunk && (i < sent && HasTwin(chunk)) == dev; ++i) {
            const Pending p = pending[i];  // a copy: binding a dropped page stages it again, which grows `pending`
            if (boom_on) boom_up[slot].push_back(p);
            missing.clear();
            if (BindPages(p.addr, p.addr + p.size, BindAccess::ReadOnly, &missing)) {
                copies.push_back({p.src, p.addr, p.size});
                stats.uploaded += p.size;
                continue;
            }
            u64 at = p.addr;
            const u64 end = p.addr + p.size;
            for (auto [lo, hi] : missing) {
                const u64 a = std::max(lo, p.addr), b = std::min(hi, end);
                if (b <= a) continue;
                if (a > at) copies.push_back({p.src + (at - p.addr), at, a - at}), stats.uploaded += a - at;
                Unstage(a, b);
                at = b;
            }
            if (end > at) copies.push_back({p.src + (at - p.addr), at, end - at}), stats.uploaded += end - at;
        }
        if (!copies.empty()) vkCmdCopyBuffer(c, (dev ? stage_dev : stage)[chunk].buf, mirror, (u32)copies.size(), copies.data());
    }
    pending.clear(), sent = 0;
}

void Renderer::Impl::NoteTear(u64 addr, const u8* staged, const u8* live, u64 n) {
    u32 first = ~0u, last = 0, bytes = 0;
    for (u32 i = 0; i < n; ++i)
        if (staged[i] != live[i]) first = std::min(first, i), last = i, ++bytes;
    std::scoped_lock lock(tear_lock);
    if (tears.size() < 4096) tears.push_back({addr, 0, 0, 0, u32(n), first, last, bytes, 0});
}

bool Renderer::Write(u64 addr, const void* data, u64 size) {
    WriteRange w{addr, data, size};
    Write({&w, 1});
    return w.changed;
}

void Renderer::Write(std::span<WriteRange> ranges) {
    // Unchanged 4 KB pieces are skipped (the same guest memory is offered every frame). So are the bytes the frame in
    // flight writes: the mirror gets them first, and guest memory only once that frame retires.
    struct Piece {
        u64 a, n, h;
        const u8* p;
        WriteRange* w;
        u64 capture;
        bool copied = false;
        Impl::BlockHashes* blocks = nullptr;
        u64 previous = 0, hashes[0x1000 / Gpu::PieceHash::kMemoryBlock]{};
        u32 mask = 0, want = 0xFF;  // blocks: changed, offered
        u64 witness = 0;            // blocks: the witness the worker compared against
    };
    static thread_local std::vector<Piece> own;
    std::vector<Piece>& pieces = own;  // the caller's, on every thread
    pieces.clear();
    u64 capture_size = 0;
    static std::atomic<bool> above_fallback{false};  // logged once, outside debug runs too
    for (WriteRange& w : ranges) {
        const u64 top = d->mirror_size;  // the mirror holds guest addresses below it (32 GB, or 16 GB)
        if (w.addr + w.size > top) d->NoteF("TEMP write beyond the mirror {:#x}+{:#x}", w.addr, w.size);  // TEMP fault
        if (w.addr + w.size > top && top < kMirrorMax && !above_fallback.exchange(true, std::memory_order_relaxed))
            Gow3::Log(std::format("Renderer: guest memory {:#x}+{:#x} reaches past the {} GB mirror; draws that read it will be wrong", w.addr,
                                  w.size, top >> 30));
        const u64 end = w.addr < top ? std::min(w.addr + w.size, top) : w.addr;
        for (u64 a = w.addr, n; a < end; a += n) {
            n = std::min<u64>(0x1000 - (a & 0xFFF), end - a);
            const u32 want = w.blocks && n == 0x1000 ? u32(w.blocks[(a - w.addr) >> 15] >> ((a - w.addr) >> 9 & 63) & 0xFF) : 0xFF;
            if (!want) continue;  // no block of the page asked for
            pieces.push_back({a, n, w.capture ? d->WrittenSlot(a, n) : 0, (const u8*)w.data + (a - w.addr), &w, w.capture ? capture_size : ~0ull});
            if (w.capture && n == 0x1000) {
                auto& b = d->written_blocks[a >> 20];
                if (!b) b = std::make_unique<Impl::BlockHashes[]>(256);
                pieces.back().blocks = &b[(a >> 12) & 255], pieces.back().want = want;
            }
            if (w.capture) capture_size = (capture_size + n + 63) & ~63ull;
        }
    }
    Impl::Pending capture{};
    u8* captured = nullptr;
    if (capture_size) {
        std::scoped_lock lock(d->stage_lock);
        capture = d->AllocateStage(capture_size);
        if (capture.chunk != ~0u) {
            captured = d->stage[capture.chunk].ptr + capture.src;
        } else {
            d->Note("staging capture allocation failed");
            capture_size = 0;
            for (Piece& q : pieces) q.capture = ~0ull, q.blocks = nullptr;
        }
    }
    // The hashes (0: the frame in flight writes there) on every recording thread, unless this one is recording.
    const auto& inflight = d->flight.back;
    const auto changed_blocks = [](u32 mask, auto fn) {
        while (mask) {
            const u32 b = std::countr_zero(mask), n = std::countr_one(mask >> b);
            fn(b * Gpu::PieceHash::kMemoryBlock, n * Gpu::PieceHash::kMemoryBlock);
            mask &= ~(((1u << n) - 1) << b);
        }
    };
    std::atomic<size_t> next{0};
    const std::function<void(u32)> hash = [&](u32) {
        RenderProbe::Scope hash_time(RenderProbe::Hash, true);
        alignas(64) u8 snapshot[0x1000];  // reused in this worker's L1; the guest bytes are read only once
        for (size_t k; (k = next.fetch_add(32, std::memory_order_relaxed)) < pieces.size();)
            for (Piece& q : std::span(pieces).subspan(k, std::min<size_t>(32, pieces.size() - k))) {
                if (std::any_of(inflight.begin(), inflight.end(), [&](const VkBufferCopy& c) { return q.a < c.srcOffset + c.size && c.srcOffset < q.a + q.n; })) q.h = 0;
                else if (q.capture == ~0ull) q.h = Impl::PieceHash(q.p, q.n);
                else {
                    q.previous = q.h;
                    if (q.blocks) {
                        // The stored block hashes are the mirror's while their witness is its page hash; the blocks not
                        // asked for keep theirs (unknown, 0, when they are not the mirror's).
                        q.witness = q.blocks->witness;
                        const bool valid = q.previous && q.witness == q.previous;
                        if (valid && q.want != 0xFF) std::copy_n(q.blocks->hashes, std::size(q.hashes), q.hashes);
                        q.h = Gpu::PieceHash::CopyBlocks(snapshot, q.p, q.n, q.hashes, q.want);
                        if (!valid) q.mask = q.want;
#if defined(__AVX2__)
                        else for (u32 b = 0; b < std::size(q.hashes); b += 4) {
                            const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.blocks->hashes + b));
                            const auto now = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.hashes + b));
                            q.mask |= (u32(~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(old, now)))) & 15) << b;
                        }
#else
                        else for (u32 b = 0; b < std::size(q.hashes); b += 2) {
                            const auto old = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.blocks->hashes + b));
                            const auto now = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.hashes + b));
                            q.mask |= (u32(~_mm_movemask_pd(_mm_castsi128_pd(_mm_cmpeq_epi64(old, now)))) & 3) << b;
                        }
#endif
                        changed_blocks(q.mask, [&](u64 o, u64 n) { std::memcpy(captured + q.capture + o, snapshot + o, n); });
                        if (!q.mask) q.h = q.previous;
                        else if (q.h == q.previous) q.h ^= 2;
                        q.copied = q.mask != 0;
                    } else {
                        q.h = Gpu::PieceHash::Copy(snapshot, q.p, q.n);
                        if (q.h != q.previous) std::memcpy(captured + q.capture, snapshot, q.n), q.copied = true;
                    }
                }
            }
        if (capture_size) _mm_sfence();  // publish WC stores before the worker signals completion
    };
    if (pieces.size() > 64 && !Impl::in_worker) d->Parallel(hash);
    else hash(0);
    RenderProbe::Scope apply_time(RenderProbe::Apply, true);
    for (const Piece& q : pieces) {
        u64* w = q.h ? &d->WrittenSlot(q.a, q.n) : nullptr;
        const bool changed = w && *w != q.h;
        // Earlier overlapping writes may have invalidated the block comparisons made by the workers.
        const bool fused = changed && q.copied && (!q.blocks || q.mask == (1u << std::size(q.hashes)) - 1 ||
                                                  (*w == q.previous && q.blocks->witness == q.witness));
        const u64 staged = q.copied ? (q.blocks ? std::popcount(q.mask) * Gpu::PieceHash::kMemoryBlock : q.n) : 0;
        RenderProbe::Piece(q.a, q.blocks ? std::popcount(q.want) * Gpu::PieceHash::kMemoryBlock : q.n,
                           !w ? RenderProbe::InFlight : !changed ? RenderProbe::Same : *w ? RenderProbe::Changed : RenderProbe::New, false, fused, staged);
        if (changed) {
            q.w->changed = true;
            const u8* copy;
            if (fused) {
                std::scoped_lock lock(d->stage_lock);
                if (q.blocks) {
                    changed_blocks(q.mask, [&](u64 o, u64 n) { d->QueueStage({q.a + o, n, capture.src + q.capture + o, capture.chunk}); });
                    q.blocks->witness = q.h;
                    std::copy(std::begin(q.hashes), std::end(q.hashes), q.blocks->hashes);
                } else d->QueueStage({q.a, q.n, capture.src + q.capture, capture.chunk});
                *w = q.h, copy = captured + q.capture;
            } else copy = d->Stage(q.a, q.p, q.n, w);
            if (!copy) continue;
            if (!q.blocks && *w != q.h) RenderProbe::Piece(q.a, q.n, RenderProbe::Changed, true);
            if (Impl::boom_on) {
                const u64 step = q.blocks && copy == captured + q.capture ? Gpu::PieceHash::kMemoryBlock : q.n;
                for (u64 o = 0; o < q.n; o += step)
                    if ((step == q.n || (q.mask & (1u << (o / step)))) && std::memcmp(copy + o, q.p + o, step))
                        d->NoteTear(q.a + o, copy + o, q.p + o, step);
            }
            // Part of a page changed: so did the page for Version (its whole piece is staged again at its next offer).
            if (q.n != 0x1000) {
                if (u64& page = d->written[q.a >> 12]) page ^= 2;
                d->InvalidateBlocks(q.a);
            }
        } else if (!q.h && Impl::boom_on) {  // skipped: the frame in flight writes there
            std::scoped_lock lock(d->tear_lock);
            if (auto& s = d->skips; !s.empty() && s.back().second == q.a) s.back().second += q.n;
            else s.push_back({q.a, q.a + q.n});
        }
    }
}

// ---- Mirror-to-host readback ----

// Live linear readback: the frame's GPU writes, mirror -> host, handed to the caller when the frame retires. With the
// copy engine's second queue: mirror -> rb_dev here (VRAM), rb_dev -> host there once the frame is done. Returns the bytes.
u64 Renderer::Impl::RecordReadback(const VkCommandBufferBeginInfo& bi) {
    back.clear();
    u64 rb_total = 0;
    if (readback)
        for (auto& w : gpu_writes)  // a write left in its image has not reached the mirror (tiled: the CPU does not read it)
            if (!w.lazy && !w.guest_synced) {
#ifndef GOW3_OFFLINE
                // The game's 4K Video image is rendered and sampled on the GPU.
                const bool video_output = Gow3::GpuThread::IsVideoOutput(w.lo, w.hi - w.lo);
                Gow3::GpuThread::TraceVideoReadback(w.lo, w.hi - w.lo, frame, video_output);
                if (video_output) continue;
#endif
                back.push_back({w.lo, rb_total, w.hi - w.lo}), rb_total += w.hi - w.lo;
            }
    rb_used = rb_total;
    if (!back.empty()) {
        const u64 size = std::max<u64>(rb_total, kRbReserve);
        if (rb.size < rb_total) {
            FreeBuffer(rb);
            rb = MakeBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, "rb", true);
            if (!rb.buf && size > rb_total) rb = MakeBuffer(rb_total, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, "rb", true);
        }
        if (rbq && rb_dev.size < rb_total) {
            FreeBuffer(rb_dev);
            rb_dev = MakeBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, "rb dev", true);
            if (!rb_dev.buf && size > rb_total) rb_dev = MakeBuffer(rb_total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, "rb dev", true);
        }
        if (!rb.buf || (rbq && !rb_dev.buf)) {
            Note("readback buffer allocation failed");
            back.clear();
            return 0;
        }
        TempLabel(primary, "readback");  // TEMP perf
        vkCmdCopyBuffer(primary, mirror, (rbq ? rb_dev : rb).buf, (u32)back.size(), back.data());
        TempLabelEnd(primary);  // TEMP perf
    }
    if (rbq && rb_total) {
        vkResetCommandBuffer(rb_cmd, 0);
        vkBeginCommandBuffer(rb_cmd, &bi);
        TempLabel(rb_cmd, "readback to host");  // TEMP perf
        const VkBufferCopy c{0, 0, rb_total};
        vkCmdCopyBuffer(rb_cmd, rb_dev.buf, rb.buf, 1, &c);
        TempLabelEnd(rb_cmd);  // TEMP perf
        vkEndCommandBuffer(rb_cmd);
    }
    return rb_total;
}

// Suballocates a slice from the frame slot's transient device chunks (`res_lock` held, or serial prologue).
Renderer::Impl::TempSlice Renderer::Impl::Temp(u64 size) {
    if (!size) return {};
    const u64 n = (size + temp_align - 1) & ~(temp_align - 1);
    u32 at = temp_at;
    u64 used = temp_used;
    while (at < frame_temp.size() && used + n > frame_temp[at].size) ++at, used = 0;
    if (at == frame_temp.size()) {
        const u64 want = std::max(temp_chunk_size, n);
        constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        Buffer b = MakeBuffer(want, usage, false, "temp");
        if (!b.buf && want > n) b = MakeBuffer(n, usage, false, "temp");
        if (!b.buf) return {};
        frame_temp.push_back(b);
    }
    temp_at = at, temp_used = used + n;
    return {frame_temp[at].buf, used};
}

void Renderer::Impl::NoteFrameBuffers() {
    auto note = [](bool over, bool needed, u32& quiet) { quiet = over ? (needed ? 0u : quiet + 1) : 0u; };
    note(frame_temp.size() > 1 || (frame_temp.size() == 1 && frame_temp[0].size > temp_chunk_size), temp_at > 0 || temp_used > temp_chunk_size, temp_quiet);
    // Under pressure the scratch follows its use: it goes once frames use under half of it (Upload makes it anew, smaller).
    const u64 keep = Pressed() ? 0 : scratch_reserve;
    note(scratch.size > keep, scratch_used > (keep ? keep : scratch.size / 2), scratch_quiet);
    note(stage.size() > 1 || (stage.size() == 1 && stage[0].size > stage_chunk_size), stage_at > 0 || stage_used > stage_chunk_size, stage_quiet);
    note(rb.size > kRbReserve || rb_dev.size > kRbReserve, rb_used > kRbReserve, rb_quiet);
}

void Renderer::Impl::TrimFrameBuffers() {
    const u32 limit = alloc_pressure.load(std::memory_order_relaxed) ? 0u : Level() != MemLevel::Room ? 4u : 32u;
    if ((frame_temp.size() > 1 || (frame_temp.size() == 1 && frame_temp[0].size > temp_chunk_size)) && temp_quiet >= limit) {
        const size_t keep = !frame_temp.empty() && frame_temp[0].size <= temp_chunk_size ? 1 : 0;
        while (frame_temp.size() > keep) FreeBuffer(frame_temp.back()), frame_temp.pop_back();
        temp_quiet = 0;
    }
    if (scratch.size > (Pressed() ? 0 : scratch_reserve) && scratch_quiet >= std::max(limit, 1u)) FreeBuffer(scratch), scratch_quiet = 0;
    if ((stage.size() > 1 || (stage.size() == 1 && stage[0].size > stage_chunk_size)) && stage_quiet >= limit) {
        const size_t keep = !stage.empty() && stage[0].size <= stage_chunk_size ? 1 : 0;
        while (stage.size() > keep) {
            FreeBuffer(stage.back()), stage.pop_back();
            if (use_stage_dev) FreeBuffer(stage_dev.back()), stage_dev.pop_back();
        }
        stage_quiet = 0;
    }
    if ((rb.size > kRbReserve || rb_dev.size > kRbReserve) && rb_quiet >= limit) FreeBuffer(rb), FreeBuffer(rb_dev), rb_quiet = 0;
}
std::string Renderer::MemoryBudget() const { return d->BudgetText(); }

std::string Renderer::Impl::HeldText() {
    u64 img_bytes = 0, img_free_bytes = 0;
    {
        std::scoped_lock lock(image_lock);
        img_bytes = u64(image_blocks.size()) * image_block_size;
        img_free_bytes = image_free[0] + image_free[1];
    }
    return std::format("held MB: mirror {}, img_blocks {} free {}, ded_img {}, dev_buf {}, host_buf {}", mirror_chunks.load(std::memory_order_relaxed) >> 20,
                       img_bytes >> 20, img_free_bytes >> 20, dedicated_images.load(std::memory_order_relaxed) >> 20,
                       device_buffers.load(std::memory_order_relaxed) >> 20, host_buffers.load(std::memory_order_relaxed) >> 20);
}

std::string Renderer::Impl::BudgetText() const {
    const Impl& r = *this;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, r.budget_heaps ? &budget : nullptr};
    vkGetPhysicalDeviceMemoryProperties2(r.pd, &query);
    std::string out;
    for (u32 h = 0; h < r.mem.memoryHeapCount; ++h) {
        if (!(r.mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        out += out.empty() ? "" : ", ";
        out += r.budget_heaps >> h & 1 ? std::format("heap {} {} of {} MB", h, budget.heapUsage[h] >> 20, budget.heapBudget[h] >> 20)
                                       : std::format("heap {} ({} MB)", h, r.mem.memoryHeaps[h].size >> 20);
    }
    return out;
}

} // namespace Gpu

#ifndef GOW3_OFFLINE  // the tracker needs the emulator's runtime (framecap builds without it)
// ---- Guest memory write tracking ----
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include "orbis/core/signals.h"
#endif
#include "orbis/core/memory.h"
#include "gpu/vk_gpu.h"
#include "main/memory_observer.h"
#include "gpu/shaders/shader_cache.h"

namespace Gow3::GuestMemory {
namespace {
constexpr u64 kPage = 0x1000, kPages = 1ull << 23;  // guest addresses below 32 GB, as the renderer's mirror
// Page state: low 3 bits the kind, bit 3 set when the page was PAGE_EXECUTE_READWRITE.
enum Kind : u8 { Unknown, Clean, Dirty, Dynamic, Fixed, Region };
constexpr u8 kExec = 8;
const std::unique_ptr<std::atomic<u8>[]> state(new std::atomic<u8>[kPages]{});
// Host readability per page (one bit each) as VirtualQuery reported it, dropped on every guest mapping change:
// VirtualQuery walks the page tables to the end of the region, tens of microseconds to milliseconds on the large views.
const std::unique_ptr<std::atomic<u64>[]> known(new std::atomic<u64>[kPages / 64]{}), readable(new std::atomic<u64>[kPages / 64]{});
// Pages Release opened (one bit each, never cleared): a write that faulted just before is run again (OnFault).
const std::unique_ptr<std::atomic<u64>[]> released(new std::atomic<u64>[kPages / 64]{});
#ifdef _WIN32
std::mutex dirty_lock;
std::vector<u64> dirty; // pages reopened by CPU writes since the last frame
#else
// Two levels let the signal handler publish without locks and keep collection proportional to dirty pages.
const std::unique_ptr<std::atomic<u64>[]> dirty_words(new std::atomic<u64>[kPages / 64]{});
const std::unique_ptr<std::atomic<u64>[]> dirty_groups(new std::atomic<u64>[kPages / 4096]{});
#endif
std::vector<u64> closed;                      // pages the last frame protected again from `dirty`, sorted (GPU thread)
struct Live { u64 page; u32 quiet; };         // quiet: frames since its bytes last changed
std::vector<Live> dynamic;                    // pages offered every frame (GPU thread)
std::atomic<u32> generation{1};               // bumped on every mapping change: a query racing it may report the old one

Kind KindOf(u64 page) { return Kind(state[page].load(std::memory_order_acquire) & 7); }
#ifdef _WIN32
using PageProtection = DWORD;
constexpr PageProtection ReadOnly = PAGE_READONLY, ExecuteRead = PAGE_EXECUTE_READ;
constexpr PageProtection ReadWrite = PAGE_READWRITE, ExecuteReadWrite = PAGE_EXECUTE_READWRITE;
bool Writable(DWORD p) { return p & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY); }
bool ProtectPages(u64 address, u64 size, PageProtection prot) {
    DWORD old;
    return VirtualProtect(reinterpret_cast<void*>(address), size, prot, &old) != 0;
}
#else
using PageProtection = int;
constexpr PageProtection ReadOnly = PROT_READ, ExecuteRead = PROT_READ | PROT_EXEC;
constexpr PageProtection ReadWrite = PROT_READ | PROT_WRITE, ExecuteReadWrite = PROT_READ | PROT_WRITE | PROT_EXEC;
struct PageRange { u64 begin, end; bool read, write, exec; };

bool QueryPage(u64 address, PageRange& r) {
    VAddr begin, end;
    int prot;
    if (!Core::Memory::Instance()->QueryHostRegion(address, begin, end, prot)) return false;
    r = {begin, end, bool(prot & (PROT_READ | PROT_WRITE)), bool(prot & PROT_WRITE), bool(prot & PROT_EXEC)};
    return true;
}

bool ProtectPages(u64 address, u64 size, PageProtection prot) {
    return mprotect(reinterpret_cast<void*>(address), size, prot) == 0;
}
#endif

// f(word, mask) over the bitmap words of pages [p0, p1), while it returns true.
bool Words(u64 p0, u64 p1, auto&& f) {
    for (u64 p = p0, end = std::min(p1, kPages); p < end;) {
        const u64 n = std::min(64 - p % 64, end - p);
        if (!f(p / 64, (n == 64 ? ~0ull : (1ull << n) - 1) << p % 64)) return false;
        p += n;
    }
    return true;
}
void Mark(std::atomic<u64>* bits, u64 p0, u64 p1, bool on) {
    Words(p0, p1, [&](u64 w, u64 m) { return (on ? bits[w].fetch_or(m) : bits[w].fetch_and(~m)), true; });
}
bool All(const std::atomic<u64>* bits, u64 p0, u64 p1) {
    return Words(p0, p1, [&](u64 w, u64 m) { return (bits[w].load(std::memory_order_acquire) & m) == m; });
}

// Protects [p0, p1) with one call per allocation piece, splitting at 16 KB guest boundaries when a span crosses allocations.
void ProtectRange(u64 p0, u64 p1, PageProtection prot) {
    if (p1 <= p0 || ProtectPages(p0 * kPage, (p1 - p0) * kPage, prot)) return;
#ifdef _WIN32
    if (p1 - p0 == 1) return;
#else
    if (p1 - p0 == 1) {
        // If the page could not be closed, stage it again on the next draw instead of expecting a write fault.
        if (!(prot & PROT_WRITE)) {
            u8 expected = Clean | (prot & PROT_EXEC ? kExec : 0);
            state[p0].compare_exchange_strong(expected, Unknown);
        }
        return;
    }
#endif
    u64 mid = ((p0 + p1) / 2) & ~3ull;
    if (mid <= p0) mid = (p0 + p1) / 2;
    ProtectRange(p0, mid, prot), ProtectRange(mid, p1, prot);
}

void QueueDirty(u64 page, u64 end) {
#ifdef _WIN32
    std::scoped_lock lock(dirty_lock);
    for (u64 p = page; p < end; ++p) dirty.push_back(p);
#else
    Words(page, end, [](u64 word, u64 mask) {
        dirty_words[word].fetch_or(mask, std::memory_order_release);
        dirty_groups[word / 64].fetch_or(u64{1} << (word % 64), std::memory_order_release);
        return true;
    });
#endif
}

// Reopens a protected page and queues it: the number of pages reopened, 0 when another thread already did. The protected pages
// right after it, up to the end of its `span`-page group (a power of two), go with it: guest writes run forward (memcpy, streams),
// and one VirtualProtect for the run replaces a fault and a call per page. The extra ones are copied at the next frame like the
// written one and protected again after it.
u64 Reopen(u64 page, u64 span = 16) {
    u8 v = state[page].load(std::memory_order_acquire);
    while ((v & 7) == Clean)
        if (state[page].compare_exchange_weak(v, u8((v & ~7) | Dirty))) {
            u64 end = page + 1;
            for (const u64 group_end = std::min((page | (span - 1)) + 1, kPages); end < group_end; ++end) {
                u8 n = state[end].load(std::memory_order_relaxed);
                if ((n & (7 | kExec)) != ((v & kExec) | Clean) || !state[end].compare_exchange_strong(n, u8((n & ~7) | Dirty))) break;
            }
            ProtectRange(page, end, v & kExec ? ExecuteReadWrite : ReadWrite);
            QueueDirty(page, end);
            return end - page;
        }
    return 0;
}

// Aliasless readbacks share the mapping with guest writers. Keep it dirty until BeginFrame samples it.
bool OpenForReadback(u64 page, bool writable) {
    u8 v = state[page].load(std::memory_order_acquire);
    if ((v & 7) == Clean) {
        u8 dirty_state = (v & kExec) | Dirty;
        if (state[page].compare_exchange_strong(v, dirty_state)) {
            if (!ProtectPages(page * kPage, kPage, v & kExec ? ExecuteReadWrite : ReadWrite)) {
                state[page].compare_exchange_strong(dirty_state, v);
                return false;
            }
            QueueDirty(page, page + 1);
            return true;
        }
        // A concurrent reopen publishes Dirty before changing the host protection.
        writable = false;
    }
    return writable || ((v & 7) == Dirty && ProtectPages(page * kPage, kPage, v & kExec ? ExecuteReadWrite : ReadWrite));
}

#ifdef _WIN32
LONG CALLBACK OnFault(EXCEPTION_POINTERS* e) {
    const auto* r = e->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->ExceptionInformation[0] != 1) return EXCEPTION_CONTINUE_SEARCH;
    const u64 page = r->ExceptionInformation[1] / kPage;
    constexpr LONG resume = EXCEPTION_CONTINUE_EXECUTION, next_handler = EXCEPTION_CONTINUE_SEARCH;
#else
bool OnFault(void* context, void* address) {
    if (!Common::IsWriteError(context)) return false;
    const u64 page = reinterpret_cast<u64>(address) / kPage;
    constexpr bool resume = true, next_handler = false;
#endif
    if (page >= kPages) return next_handler;
    const Gow3::FaultTimer timer;
    static thread_local u64 lost_page = ~0ull;  // the page this thread last lost the reopen of, and how many times in a row
    static thread_local u32 lost = 0;
    // A fault where the last reopened run ended is a copy going forward (memcpy of megabytes): the runs double, up to 1 MB.
    static thread_local u64 next_page = ~0ull, span = 16;
    span = page == next_page ? std::min<u64>(span * 2, 256) : 16;
    if (const u64 n = Reopen(page, span)) return lost = 0, next_page = page + n, resume;
    // Another thread won the reopen and may not have changed the protection yet: run the access again, which faults again only
    // while it is still protected. VirtualQuery here walks the page tables of a view of gigabytes: milliseconds per fault.
    const Kind k = KindOf(page);
    // Released by the renderer while this write faulted: opened, then forgotten (Unknown).
    const bool opened = k == Unknown && (released[page / 64].load(std::memory_order_acquire) >> (page % 64) & 1);
    if ((k == Dirty || k == Dynamic || k == Clean || opened) && (lost = page == lost_page ? lost + 1 : 1, lost_page = page, lost <= 16)) {
        if (lost > 2) {
#ifdef _WIN32
            SwitchToThread();
#else
            sched_yield();
#endif
        }
        return resume;
    }
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION m;
    if ((k == Dirty || k == Dynamic || k == Clean || opened) && VirtualQuery(reinterpret_cast<void*>(page * kPage), &m, sizeof(m)) &&
        (Writable(m.Protect) || (!opened && (m.Protect == PAGE_READONLY || m.Protect == PAGE_EXECUTE_READ))))
        return resume;
#else
    if ((k == Dirty || k == Dynamic || k == Clean || opened) && lost <= 1024) {
        const timespec ts{0, 10'000};
        nanosleep(&ts, nullptr);
        return resume;
    }
#endif
    return next_handler;
}

// Reopen may have made a page writable just before our protection change landed.
void CloseCleanPages(u64 first, u64 end, bool exec) {
    ProtectRange(first, end, exec ? ExecuteRead : ReadOnly);
    for (u64 p = first; p < end; ++p)
        if (KindOf(p) == Dirty) ProtectRange(p, p + 1, exec ? ExecuteReadWrite : ReadWrite);
}

// Encoded as page << 1 | executable, sorted.
void Protect(const std::vector<u64>& pages) {
    for (size_t i = 0, j; i < pages.size(); i = j) {
        for (j = i + 1; j < pages.size() && pages[j] == pages[j - 1] + 2; ++j) {}
        const u64 first = pages[i] >> 1;
        CloseCleanPages(first, first + (j - i), pages[i] & 1);
    }
}

// A guest mapping or protection change: the pages are tracked and queried again.
void Forget(u64 addr, u64 size) {
    const u64 p0 = addr / kPage, p1 = std::min((addr + size + kPage - 1) / kPage, kPages);
    for (u64 p = p0; p < p1; ++p)
        if (KindOf(p) != Region) state[p].store(Unknown, std::memory_order_release);
    Mark(known.get(), p0, p1, false);
    generation.fetch_add(1, std::memory_order_release);
}

// Guest mappings and host writes into guest memory (file reads), from the memory manager.
struct Observer final : MemoryObserver {
    void RegisterMemory(VAddr address, u64 size) override { Forget(address, size); }
    void MapMemory(VAddr address, u64 size) override { Forget(address, size), Gpu::ShaderCache::Instance().Streamed(size); }
    void UnmapMemory(VAddr address, u64 size) override { Forget(address, size); }
    void InvalidateMemory(VAddr address, u64 size, bool written) override {
        if (!written) return Forget(address, size);  // guest protection change: tracked again, with its protection
        Gpu::ShaderCache::Instance().Streamed(size);  // file reads into guest memory: what a loading screen is made of
        for (u64 p = address / kPage, end = std::min((address + size + kPage - 1) / kPage, kPages); p < end; ++p) Reopen(p);
    }
} observer;
} // namespace

std::atomic<u64> temp_queries{0};  // debug: VirtualQuery calls of Readable and Track

// ---- Public tracking API ----

void Install() {
#ifdef _WIN32
    AddVectoredExceptionHandler(1, OnFault);
#else
    Core::Signals::Instance()->RegisterAccessViolationHandler(OnFault, 1);
#endif
    Core::Memory::Instance()->SetMemoryObserver(&observer);
}

void SetRegions(const std::vector<Range>& regions) {
    for (auto [lo, hi] : regions)
        for (u64 p = lo / kPage, end = std::min((hi + kPage - 1) / kPage, kPages); p < end; ++p) {
            u8 v = state[p].load();
            if ((v & 7) == Clean) {  // tracked before the regions were known: reopen without queueing
#ifdef _WIN32
                DWORD old;
                VirtualProtect(reinterpret_cast<void*>(p * kPage), kPage, v & kExec ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE, &old);
#else
                ProtectPages(p * kPage, kPage, v & kExec ? ExecuteReadWrite : ReadWrite);
#endif
            }
            state[p].store(Region);
        }
}

u32 BeginFrame(Gpu::Renderer& renderer, const std::vector<Range>& offer) {
    static std::vector<u64> pages;  // GPU thread; swapped with `dirty`, so both keep their capacity
    pages.clear();
#ifdef _WIN32
    {
        std::scoped_lock lock(dirty_lock);
        pages.swap(dirty);
    }
    std::sort(pages.begin(), pages.end());
#else
    for (u64 i = 0; i < kPages / 4096; ++i) {
        for (u64 group = dirty_groups[i].exchange(0, std::memory_order_acquire); group; group &= group - 1) {
            const u64 word = i * 64 + std::countr_zero(group);
            for (u64 bits = dirty_words[word].exchange(0, std::memory_order_acquire); bits; bits &= bits - 1)
                pages.push_back(word * 64 + std::countr_zero(bits));
        }
    }
#endif
    // Everything this frame offers goes to the renderer in one batch (hashed in parallel), each page after its protection.
    static std::vector<Gpu::Renderer::WriteRange> writes;
    static std::vector<u64> now, protect;  // pages protected again: from `dirty` (the next `closed`); all of them, for Protect
    writes.clear(), now.clear(), protect.clear();
    auto write = [&](u64 a, const void* p, u64 n) { writes.push_back({a, p, n}); };
    for (u64 page : pages) {
        u8 v = state[page].load();
        if ((v & 7) != Dirty) continue;
        if (std::binary_search(closed.begin(), closed.end(), page)) {  // written in two consecutive frames: offered every frame from now on
            state[page].store(u8((v & ~7) | Dynamic));
            dynamic.push_back({page, 0});
        } else {
            // Protected before the copy: a write after it faults again and is seen next frame.
            state[page].store(u8((v & ~7) | Clean));
            now.push_back(page), protect.push_back(page << 1 | (v & kExec ? 1 : 0));
        }
        write(page * kPage, reinterpret_cast<const void*>(page * kPage), kPage);
    }
    closed.swap(now);
    // A dynamic page unchanged for 64 frames is protected again (before its copy, as above) and tracked by its faults.
    size_t kept = 0;
    for (Live d : dynamic) {
        u8 v = state[d.page].load();
        if ((v & 7) != Dynamic) continue;
        const u64 a = d.page * kPage;
        if (d.quiet >= 64 && state[d.page].compare_exchange_strong(v, u8((v & ~7) | Clean))) {
            protect.push_back(d.page << 1 | (v & kExec ? 1 : 0));
            write(a, reinterpret_cast<const void*>(a), kPage);
            continue;
        }
        dynamic[kept++] = d;
    }
    dynamic.resize(kept);
    std::sort(protect.begin(), protect.end());
    Protect(protect);
    const size_t live = writes.size();  // the dynamic pages kept, in order
    for (Live d : dynamic) write(d.page * kPage, reinterpret_cast<const void*>(d.page * kPage), kPage);
    for (auto [lo, hi] : offer)
        if (hi > lo && Readable(lo, hi - lo)) writes.push_back({lo, reinterpret_cast<const void*>(lo), hi - lo, false, true});
    renderer.Write(writes);
    for (size_t i = 0; i < dynamic.size(); ++i) dynamic[i].quiet = writes[live + i].changed ? 0 : dynamic[i].quiet + 1;
    return u32(pages.size());
}

bool Track(Gpu::Renderer& renderer, u64 lo, u64 hi) {
    lo &= ~(kPage - 1), hi = std::min((hi + kPage - 1) & ~(kPage - 1), kPages * kPage);
    // Recording threads call this per draw: ranges without untracked pages return without the lock.
    while (lo < hi && KindOf(lo / kPage) != Unknown) lo += kPage;
    if (lo >= hi) return false;
    static std::mutex track_lock;
    std::scoped_lock lock(track_lock);
    bool staged = false;
    for (u64 a = lo; a < hi;) {
        if (KindOf(a / kPage) != Unknown) {
            a += kPage;
            continue;
        }
#ifdef _WIN32
        MEMORY_BASIC_INFORMATION m;
#else
        PageRange range;
#endif
        GOW3_DIAG temp_queries.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        if (!VirtualQuery(reinterpret_cast<void*>(a), &m, sizeof(m))) break;
        const u64 region_end = std::min(hi, u64(m.BaseAddress) + m.RegionSize);
        if (m.State != MEM_COMMIT || (m.Protect & (PAGE_NOACCESS | PAGE_GUARD)) || !m.Protect) {
#else
        if (!QueryPage(a, range)) break;
        const u64 region_end = std::min(hi, range.end);
        if (!range.read) {
#endif
            a = region_end;
            continue;
        }
        u64 end = a;
        while (end < region_end && KindOf(end / kPage) == Unknown) end += kPage;
#ifdef _WIN32
        const DWORD prot = m.Protect & 0xFF;
        const bool writable = Writable(prot), exec = prot == PAGE_EXECUTE_READWRITE || prot == PAGE_EXECUTE_WRITECOPY;
#else
        const bool writable = range.write, exec = range.exec;
#endif
        for (u64 p = a / kPage; p < end / kPage; ++p) state[p].store(u8((writable ? Clean : Fixed) | (exec ? kExec : 0)));
        if (writable) CloseCleanPages(a / kPage, end / kPage, exec);
        renderer.Write(a, reinterpret_cast<const void*>(a), end - a);
        staged = true;
        a = end;
    }
    return staged;
}

// The renderer's mirror gives the memory behind [lo, hi) back (Renderer::Impl::Reclaim): false, nothing changed, when a page
// in it is offered every frame or waits for its copy (dirty, dynamic, region). Otherwise every page is forgotten: a
// protected one is opened first (a write no longer faults, and none is missed: the page is read in full again), and each is
// tracked again, its bytes staged, at the next draw that reads it.
bool Release(u64 lo, u64 hi) {
    const u64 first = lo / kPage, end = std::min((hi + kPage - 1) / kPage, kPages);
    for (u64 p = first; p < end; ++p)
        if (const Kind k = KindOf(p); k == Dirty || k == Dynamic || k == Region) return false;
    for (u64 p = first; p < end;) {
        u8 v = state[p].load(std::memory_order_acquire);
        if ((v & 7) != Clean) {
            if ((v & 7) == Fixed) state[p].compare_exchange_strong(v, Unknown);
            ++p;
            continue;
        }
        u64 q = p + 1;  // the run of protected pages alike: one protection change
        while (q < end && (state[q].load(std::memory_order_acquire) & (7 | kExec)) == (v & (7 | kExec))) ++q;
        Mark(released.get(), p, q, true);
        ProtectRange(p, q, v & kExec ? ExecuteReadWrite : ReadWrite);
        for (u64 i = p; i < q; ++i)  // a fault in between reopened it (Dirty): it stays queued
            if (u8 c = state[i].load(std::memory_order_acquire); (c & 7) == Clean) state[i].compare_exchange_strong(c, Unknown);
        p = q;
    }
    std::erase_if(closed, [&](u64 page) { return page >= first && page < end; });
    return true;
}

// The renderer's mirror may drop the memory behind [lo, hi) (Renderer::Impl::Reclaim) while the tracking stays: no page in
// it is offered every frame or waits for its copy (dirty, dynamic, region).
bool Droppable(u64 lo, u64 hi) {
    for (u64 p = lo / kPage, end = std::min((hi + kPage - 1) / kPage, kPages); p < end; ++p)
        if (const Kind k = KindOf(p); k == Dirty || k == Dynamic || k == Region) return false;
    return true;
}

// The mirror lost these bytes (no video memory for their pages): they are offered again as if the CPU had written them. A
// protected page is reopened and queued (offered at the next frame); a read-only one is tracked again at its next draw.
// Dirty, dynamic and region pages are offered anyway, and an unknown one is staged at its first draw.
void Restage(u64 lo, u64 hi) {
    const u64 first = lo / kPage, end = std::min((hi + kPage - 1) / kPage, kPages);
    for (u64 p = first; p < end; ++p) {
        u8 v = state[p].load(std::memory_order_acquire);
        if ((v & 7) == Clean) Reopen(p, 1);
        else if ((v & 7) == Fixed) state[p].compare_exchange_strong(v, Unknown);
    }
    // Not CPU writes: a page protected last frame and reopened here is not one written in two frames in a row (BeginFrame would
    // offer it every frame from then on).
    std::erase_if(closed, [&](u64 page) { return page >= first && page < end; });
}

u64 Store(u64 addr, const void* data, u64 size) {
    // Through the host's alias of the physical memory (16 KB pages), as the console's GPU writes: no query, no protection
    // change. Memory without one (file mappings) is written through the guest mapping when writable or ours.
    constexpr u64 kBacking = 0x4000;
    const auto& backing = Core::Memory::Instance()->GetAddressSpace().BackingPages();
    const u8* src = static_cast<const u8*>(data);
    const bool single = size <= kPage - (addr & (kPage - 1));
    u64 hash = 0;
    for (u64 o = 0; o < size;) {
        const u64 a = addr + o, page = a / kPage, n = std::min(kPage - (a & (kPage - 1)), size - o);
        auto write_piece = [&](void* dst) {
            if (single) hash = Gpu::PieceHash::Copy(dst, src + o, n);
            else std::memcpy(dst, src + o, n);
        };
#ifdef _WIN32
        MEMORY_BASIC_INFORMATION m;
#else
        PageRange range;
#endif
        if (const auto* e = a >> 40 ? nullptr : backing.find(a / kBacking); e && *e) {
            write_piece(*e + (a & (kBacking - 1)));
#ifdef _WIN32
        } else if (page < kPages && VirtualQuery(reinterpret_cast<void*>(a), &m, sizeof(m)) && m.State == MEM_COMMIT &&
                   OpenForReadback(page, Writable(m.Protect))) {
#else
        } else if (page < kPages && QueryPage(a, range) && range.write && OpenForReadback(page, true)) {
#endif
            write_piece(reinterpret_cast<void*>(a));
        }
        o += n;
    }
    return hash ? hash : Gpu::PieceHash::Hash(data, size);
}

char PageKind(u64 addr) { return addr / kPage < kPages ? "UCDYFR"[KindOf(addr / kPage)] : '?'; }

bool AllUnknown(u64 lo, u64 hi) {
    if (hi <= lo) return true;
    const u64 p0 = lo / kPage, p1 = (hi + kPage - 1) / kPage;
    if (p1 > kPages) return false;
    for (u64 p = p0; p < p1; ++p)
        if (KindOf(p) != Unknown) return false;
    return true;
}

bool HasBacking(u64 lo, u64 hi) {
    if (hi <= lo || ((hi - 1) >> 40)) return false;
    constexpr u64 kBacking = 0x4000;
    const auto& backing = Core::Memory::Instance()->GetAddressSpace().BackingPages();
    for (u64 p = lo / kBacking, end = (hi - 1) / kBacking; p <= end; ++p) {
        const auto* e = backing.find(p);
        if (!e || !*e) return false;
    }
    return true;
}

u64 CopyBacking(u64 dst, const void* src, u64 size, bool hash) {
    if (!size) return 0;
    constexpr u64 kBacking = 0x4000;
    const auto& backing = Core::Memory::Instance()->GetAddressSpace().BackingPages();
    const u8* s = static_cast<const u8*>(src);
    u64 out_hash = 0;
    for (u64 o = 0; o < size;) {
        const u64 a = dst + o, n = std::min(kBacking - (a & (kBacking - 1)), size - o);
        u8* p = *backing.find(a / kBacking) + (a & (kBacking - 1));
        if (hash && size == n) out_hash = Gpu::PieceHash::Copy(p, s + o, n);
        else std::memcpy(p, s + o, n);
        o += n;
    }
    return out_hash ? out_hash : (hash ? Gpu::PieceHash::Hash(src, size) : 0);
}

bool Readable(u64 addr, u64 size) {
    if (!size) return true;
    const u64 p0 = addr / kPage, p1 = (addr + size + kPage - 1) / kPage;
    if (p1 <= kPages && All(known.get(), p0, p1)) return All(readable.get(), p0, p1);
    // Each region queried is learned whole.
    const u32 gen = generation.load(std::memory_order_acquire);
    u64 lo = 0, a = addr;
    bool ok = true;
    while (ok && a < addr + size) {
#ifdef _WIN32
        MEMORY_BASIC_INFORMATION m;
#else
        PageRange range;
#endif
        GOW3_DIAG temp_queries.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        if (!VirtualQuery(reinterpret_cast<void*>(a), &m, sizeof(m))) return false;
        const u64 base = u64(m.BaseAddress), end = base + m.RegionSize;
        ok = m.State == MEM_COMMIT && m.Protect && !(m.Protect & (PAGE_NOACCESS | PAGE_GUARD));
#else
        if (!QueryPage(a, range)) return false;
        const u64 base = range.begin, end = range.end;
        ok = range.read;
#endif
        Mark(readable.get(), base / kPage, end / kPage, ok), Mark(known.get(), base / kPage, end / kPage, true);
        lo = a == addr ? base : lo, a = end;
    }
    if (generation.load(std::memory_order_acquire) != gen) Mark(known.get(), lo / kPage, a / kPage, false);  // may be gone
    return ok;
}
} // namespace Gow3::GuestMemory
#endif
