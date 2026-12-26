// SPDX-License-Identifier: GPL-2.0-or-later
#include "present/presenter.h"
#include "present/fps_overlay.h"
#include "present/presentation_timing.h"
#include "present/splash.h"
#include <SDL3/SDL.h>
#include <backends/imgui_impl_vulkan.h>
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <format>
#include <string_view>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>
#include "orbis/common/thread.h"
#include "debug/debug.h"
#include "ui/imgui_core.h"
#include "gpu/gpu_thread.h"
#include "gpu/vk_gpu.h"
#include "main/config.h"
#include "main/host.h"
#include "gpu/device.h"
#include "gpu/shaders/gcn_translator.h"
#ifdef _WIN32
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

namespace Gow3::Presenter {
namespace {
using Vulkan::Check;
struct Scaled { VkImage image{}; VkDeviceMemory memory{}; VkImageView view{}; VkExtent2D size{}; VkFormat format{}; bool in_general{}; };
struct Buffer { VkBuffer buffer{}; VkDeviceMemory memory{}; VkDeviceSize size{}; };
struct CmaaState { Scaled edges, heads, output; std::array<Buffer, 5> buffers; };
struct Frame { VkCommandBuffer cmd; VkFence fence; VkSemaphore acquired; VkImageView game{}, linear{}; VkImage game_image{}; VkFormat game_format{}; std::vector<Scaled> scaled; CmaaState cmaa; Scaled retired_fxaa, retired_rcas; bool probed{}, stamped{}; };
SDL_Window* window;  // main thread only, as SDL asks: the presentation thread reads window_state
struct WindowState {
    SDL_WindowFlags flags;
    int width, height;  // pixels
#ifdef _WIN32
    HMONITOR monitor;
#endif
    bool switching;  // between WindowChanging and WindowChanged: no frames
    u64 revision;    // a decision taken on an older one is dropped
};
std::mutex window_mutex;
WindowState window_state;
SDL_WindowID watched_window{};  // main thread only; 0 once the window is destroyed
VkDevice device;
VkQueue queue;
VkSurfaceFormatKHR format;
VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
VkSwapchainKHR swapchain{};
VkFence fifo_available{};
VkExtent2D extent{};
std::vector<VkImage> images;
std::vector<VkImageView> views;
std::vector<VkSemaphore> rendered; // per swapchain image: reused only after that image is acquired again
VkCommandPool pool;
std::array<Frame, 2> frames;
Scaled fxaa, rcas;  // shared by the slots: Draw's first barrier orders one frame's reads and writes before the next one's
u32 frame_index;
u32 presentation_slots = 2;  // Only the presenter's command buffers, independent of the renderer and WSI images.

VkPresentModeKHR ChoosePresentMode(VSync sync, std::span<const VkPresentModeKHR> modes) {
    const auto has = [&](VkPresentModeKHR mode) { return std::ranges::find(modes, mode) != modes.end(); };
    if (sync == VSync::Off && has(VK_PRESENT_MODE_IMMEDIATE_KHR)) return VK_PRESENT_MODE_IMMEDIATE_KHR;
    if ((sync == VSync::Off || sync == VSync::Mailbox) && has(VK_PRESENT_MODE_MAILBOX_KHR)) return VK_PRESENT_MODE_MAILBOX_KHR;
    return VK_PRESENT_MODE_FIFO_KHR;
}
std::mutex flip_mutex;
std::condition_variable_any flip_cv;
bool flipped;
s64 flip_time{};
std::atomic<PresentationTiming*> timing{};
u64 present_id{};
bool reflex_requested{};
#ifdef _WIN32
// Borderless and Exclusive display modes (VK_EXT_full_screen_exclusive): full screen, the swapchain is application controlled.
// Exclusive access is held while the window has the input focus and released when it loses it, so Alt+Tab and overlay windows
// get the composed desktop back (composed, the NVIDIA DXGI layer copies every frame). A controlled swapchain presents only
// while it has the access, so no frames are drawn without the focus. In a window (F11, or the Windowed mode) the swapchain is
// composed and disallows it (the NVIDIA native present method otherwise makes a full-screen window exclusive by itself).
bool exclusive_mode{};       // the settings allow it: neither Windowed nor Mailbox
bool exclusive_held{};       // the swapchain has the access
bool swapchain_exclusive{};  // the swapchain is application controlled
bool rebuild{};              // the swapchain is remade before the next frame
bool refused{};              // by the driver: composed for the rest of the run (retrying it left the screen black)
bool retry_lost{};           // the access was lost and nothing was presented since
bool fallback{};             // lost twice in a row, not supported on the monitor, or refused at the creation: composed until the window leaves full screen
u64 swapchain_generation{};  // names the swapchain in the log
PFN_vkAcquireFullScreenExclusiveModeEXT acquire_exclusive;
PFN_vkReleaseFullScreenExclusiveModeEXT release_exclusive;
PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR surface_capabilities;
#endif
u64 flipped_frame{};
std::atomic<u64> rendered_frame{};
std::atomic<float> output_gamma{1.f};  // sceVideoOutAdjustColor: the game's brightness option
thread_local u64 render_frame{};
u64 display; // guest address of the flipped display buffer
bool display_bgra; // its memory order (VideoOut A8R8G8B8), held as is by the renderer's RGBA image
std::jthread thread;
// The scaling pass: the display buffer's image is sampled through a view and drawn as a full-screen triangle into the
// letterboxed area of the swapchain image (no blit, no copies, one barrier).
VkSampler sampler;
VkDescriptorSetLayout set_layout;
VkPipelineLayout pipeline_layout;
VkPipeline pipeline;
VkPipeline probe_pipeline;
VkQueryPool probe_queries;
// Debug runs: GPU timestamps around the presenter's passes (the renderer's GPU_PROF and TEMP GPU render times end before
// them), per frame slot: start, after the anti-aliasing, after the upscale, after RCAS, after the presentation pass.
enum PresentStamp : u32 { kStampStart, kStampAa, kStampScale, kStampRcas, kStampDraw, kPresentStamps };
VkQueryPool present_queries;
double present_tick_ms;
struct PassConstants { float exponent, stops; };  // pass.frag; stops below 0: no RCAS
static_assert(sizeof(PassConstants) == 8);
struct PresentTimes { double aa, scale, rcas, draw; u32 frames; std::chrono::steady_clock::time_point since; } present_times;
VkDescriptorSetLayout easu_set;
VkPipelineLayout easu_layout;
VkPipeline easu_pipeline;
VkPipeline rcas_pipeline;  // shares EASU's layout: a sampled input and a storage output
std::atomic<u32> rcas_sharpness{};  // percent; 0: off
VkDescriptorSetLayout cmaa_set;
VkPipelineLayout cmaa_layout;
std::array<VkPipeline, 4> cmaa_pipelines;
VkDescriptorSetLayout fxaa_set;
VkPipelineLayout fxaa_layout;
VkPipeline fxaa_pipeline;
VkDescriptorSetLayout gow3_set;  // the GoW3 AA: FXAA's search where the frame's depth has a geometry edge
VkPipelineLayout gow3_layout;
VkPipeline gow3_pipeline;
VkSampler nearest;  // its depth, texel by texel
ScalingFilter scaling;
AntiAliasing anti_aliasing;
PFN_vkCmdPushDescriptorSetKHR push_descriptor;
constexpr u32 easu_spv[]{
#include "easu_spv.inc"
};
constexpr u32 rcas_spv[]{
#include "rcas_spv.inc"
};
constexpr u32 pass_spv[]{
#include "pass_spv.inc"
};
constexpr u32 cmaa0_spv[]{
#include "cmaa2_0_spv.inc"
};
constexpr u32 cmaa1_spv[]{
#include "cmaa2_1_spv.inc"
};
constexpr u32 cmaa2_spv[]{
#include "cmaa2_2_spv.inc"
};
constexpr u32 cmaa3_spv[]{
#include "cmaa2_3_spv.inc"
};
constexpr u32 fxaa_spv[]{
#include "fxaa_spv.inc"
};
constexpr u32 gow3aa_spv[]{
#include "gow3aa_spv.inc"
};
constexpr u32 gow3aa2_spv[]{
#include "gow3aa2_spv.inc"
};

u32 DeviceMemoryType(u32 bits) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(Vulkan::Get().physical, &props);
    for (u32 i = 0; i < props.memoryTypeCount; ++i)
        if ((bits >> i & 1) && (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
    throw std::runtime_error("No device-local memory type for presentation filter");
}

void FreeScaled(Scaled& s) {
    if (s.view) vkDestroyImageView(device, s.view, nullptr);
    if (s.image) vkDestroyImage(device, s.image, nullptr);
    if (s.memory) vkFreeMemory(device, s.memory, nullptr);
    s = {};
}

void ResizeScaled(Scaled& s, VkExtent2D size, VkFormat image_format = VK_FORMAT_R8G8B8A8_UNORM) {
    if (s.view && s.size.width == size.width && s.size.height == size.height && s.format == image_format) return;
    FreeScaled(s);
    const VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = image_format, .extent = {size.width, size.height, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    Check(vkCreateImage(device, &info, nullptr, &s.image), "Create FSR image");
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, s.image, &req);
    const VkMemoryAllocateInfo allocation{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = DeviceMemoryType(req.memoryTypeBits)};
    Check(vkAllocateMemory(device, &allocation, nullptr, &s.memory), "Allocate FSR image");
    Check(vkBindImageMemory(device, s.image, s.memory, 0), "Bind FSR image");
    const VkImageViewCreateInfo view{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = s.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = info.format,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    Check(vkCreateImageView(device, &view, nullptr, &s.view), "Create FSR image view");
    s.size = size, s.format = image_format;
}

// True when the buffer was (re)created.
bool ResizeBuffer(Buffer& b, VkDeviceSize size) {
    if (b.buffer && b.size == size) return false;
    if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(device, b.memory, nullptr);
    b = {};
    const VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT};
    Check(vkCreateBuffer(device, &info, nullptr, &b.buffer), "Create CMAA2 buffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    const VkMemoryAllocateInfo allocation{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
        .memoryTypeIndex = DeviceMemoryType(req.memoryTypeBits)};
    Check(vkAllocateMemory(device, &allocation, nullptr, &b.memory), "Allocate CMAA2 buffer");
    Check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "Bind CMAA2 buffer");
    b.size = size;
    return true;
}

void ComputeBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 dst) {
    const VkMemoryBarrier2 memory{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, .dstStageMask = dst,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                         ((dst & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : 0)};
    const VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &memory};
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// CMAA2 bindings: 0 the linear input, 1 the edges, 5 the list heads and 8 the output are images, the rest the working buffers.
constexpr VkDescriptorType CmaaType(u32 binding) {
    return binding == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : binding == 1 || binding == 5 || binding == 8 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                                                         : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

// CMAA2 in linear color without copies: the passes read the display buffer's sRGB view (decoded on fetch), EdgesColor2x2CS
// writes every pixel re-encoded into the output and DeferredColorApply2x2CS blends the edge pixels there in place.
VkImageView ApplyCmaa(Frame& frame, VkExtent2D size) {
    auto& c = frame.cmaa;
    ResizeScaled(c.output, size);
    ResizeScaled(c.edges, {(size.width + 1) / 2, size.height}, VK_FORMAT_R8_UINT);
    ResizeScaled(c.heads, {(size.width + 1) / 2, (size.height + 1) / 2}, VK_FORMAT_R32_UINT);
    const VkDeviceSize pixels = VkDeviceSize(size.width) * size.height;
    const VkDeviceSize sizes[]{std::max<VkDeviceSize>(4, pixels), std::max<VkDeviceSize>(4, (pixels + 3) / 6 * 4),
                               std::max<VkDeviceSize>(8, pixels / 2 * 8), 64, 16};
    bool fresh = false; // a new control buffer: zeroed once, ComputeDispatchArgsCS resets its counters after each use
    for (size_t i = 0; i < c.buffers.size(); ++i) fresh |= ResizeBuffer(c.buffers[i], sizes[i]) && i == 3;
    if (fresh) vkCmdFillBuffer(frame.cmd, c.buffers[3].buffer, 0, 64, 0);
    VkImageMemoryBarrier2 transitions[3]{};
    u32 transition_count = 0;
    Scaled* images[]{&c.output, &c.edges, &c.heads};
    for (Scaled* img : images) {
        if (img->in_general) continue;
        img->in_general = true;
        transitions[transition_count++] = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL, .image = img->image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    const VkMemoryBarrier2 filled{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    if (transition_count || fresh) {
        const VkDependencyInfo before{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = fresh, .pMemoryBarriers = &filled,
                                      .imageMemoryBarrierCount = transition_count, .pImageMemoryBarriers = transitions};
        vkCmdPipelineBarrier2(frame.cmd, &before);
    }
    // One layout for the four passes: the set is pushed once and stays bound across their pipelines.
    VkDescriptorImageInfo image_info[9]{};
    image_info[0] = {VK_NULL_HANDLE, frame.linear, VK_IMAGE_LAYOUT_GENERAL};
    image_info[1] = {VK_NULL_HANDLE, c.edges.view, VK_IMAGE_LAYOUT_GENERAL};
    image_info[5] = {VK_NULL_HANDLE, c.heads.view, VK_IMAGE_LAYOUT_GENERAL};
    image_info[8] = {VK_NULL_HANDLE, c.output.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo buffer_info[9]{};
    VkWriteDescriptorSet writes[9]{};
    for (u32 i = 0, index = 0; i < 9; ++i) {
        const VkDescriptorType type = CmaaType(i);
        const bool image = type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (!image) buffer_info[i] = {c.buffers[index++].buffer, 0, VK_WHOLE_SIZE};
        writes[i] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i, .descriptorCount = 1, .descriptorType = type,
                     .pImageInfo = image ? &image_info[i] : nullptr, .pBufferInfo = image ? nullptr : &buffer_info[i]};
    }
    push_descriptor(frame.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmaa_layout, 0, 9, writes);
    // x == 0: the indirect arguments ComputeDispatchArgsCS wrote.
    const auto dispatch = [&](u32 pass, u32 x, u32 y, VkPipelineStageFlags2 next = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) {
        vkCmdBindPipeline(frame.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmaa_pipelines[pass]);
        if (x) vkCmdDispatch(frame.cmd, x, y, 1);
        else vkCmdDispatchIndirect(frame.cmd, c.buffers[4].buffer, 0);
        ComputeBarrier(frame.cmd, next);
    };
    constexpr VkPipelineStageFlags2 args = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    dispatch(0, (size.width + 27) / 28, (size.height + 27) / 28);
    dispatch(1, 2, 1, args);
    dispatch(2, 0, 0);
    dispatch(1, 1, 2, args);
    dispatch(3, 0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    return c.output.view;
}

// A storage image's first use: into GENERAL before the compute pass that writes it.
void BeginStorageWrite(VkCommandBuffer cmd, Scaled& img) {
    if (img.in_general) return;
    img.in_general = true;
    const VkImageMemoryBarrier2 transition{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL, .image = img.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    const VkDependencyInfo before{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &transition};
    vkCmdPipelineBarrier2(cmd, &before);
}

// One compute pass over the whole of `out`, sampled by `readers` afterwards. Bindings: 0 the source, 1 `out`, 2 the depth, if any.
void Dispatch(VkCommandBuffer cmd, VkPipeline pass, VkPipelineLayout layout, VkImageView source, Scaled& out, u32 group, VkPipelineStageFlags2 readers,
              std::span<const float> constants = {}, VkImageView depth = VK_NULL_HANDLE) {
    BeginStorageWrite(cmd, out);
    const VkDescriptorImageInfo desc[3]{{sampler, source, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, out.view, VK_IMAGE_LAYOUT_GENERAL},
                                        {nearest, depth, VK_IMAGE_LAYOUT_GENERAL}};
    const VkWriteDescriptorSet writes[3]{
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &desc[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &desc[1]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &desc[2]}};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass);
    push_descriptor(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, depth ? 3 : 2, writes);
    if (!constants.empty()) vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, u32(constants.size_bytes()), constants.data());
    vkCmdDispatch(cmd, (out.size.width + group - 1) / group, (out.size.height + group - 1) / group, 1);
    const VkMemoryBarrier2 memory{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = readers, .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
    const VkDependencyInfo after{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &memory};
    vkCmdPipelineBarrier2(cmd, &after);
}

// The other slot's frame may still read the shared image: that slot frees it after its next fence wait. `retired` is empty, as
// the last Draw waited for that slot's fence.
void Retire(Scaled& shared, Scaled& retired) { retired = std::exchange(shared, Scaled{}); }

void ResizeShared(Scaled& shared, Scaled& retired, VkExtent2D size) {
    if (shared.size.width != size.width || shared.size.height != size.height) Retire(shared, retired);
    ResizeScaled(shared, size);
}

// FXAA in one pass, on the display buffer's encoded values (its UNORM view: luma as the eye sees it), into an image the
// scaling pass samples.
// FXAA, or with `depth` (the depth of the frame that drew the display buffer, Renderer::DepthCompanion) the GoW3 AA.
VkImageView ApplyFxaa(Frame& frame, Frame& next, VkExtent2D size, VkImageView depth = VK_NULL_HANDLE) {
    ResizeShared(fxaa, next.retired_fxaa, size);
    Dispatch(frame.cmd, depth ? gow3_pipeline : fxaa_pipeline, depth ? gow3_layout : fxaa_layout, frame.game, fxaa, 8,
             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, {}, depth);
    return fxaa.view;
}

VkImageView Upscale(Frame& frame, VkImageView source, VkExtent2D input, VkExtent2D output) {
    u32 stage = 0;
    for (; input.width < output.width || input.height < output.height; ++stage) {
        if (stage == frame.scaled.size()) frame.scaled.emplace_back();
        const VkExtent2D next{std::min(output.width, input.width * 2), std::min(output.height, input.height * 2)};
        auto& image = frame.scaled[stage];
        ResizeScaled(image, next);
        const float x = float(input.width), y = float(input.height), ox = float(next.width), oy = float(next.height);
        const float constants[16]{x / ox, y / oy, .5f * x / ox - .5f, .5f * y / oy - .5f,
                                  1.f / x, 1.f / y, 1.f / x, -1.f / y, -1.f / x, 2.f / y, 1.f / x, 2.f / y, 0.f, 4.f / y, 0.f, 0.f};
        const bool more = next.width < output.width || next.height < output.height; // the last one is also read by RCAS
        Dispatch(frame.cmd, easu_pipeline, easu_layout, source, image, 16,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (more ? 0 : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT), constants);
        source = image.view, input = next;
    }
    for (size_t i = stage; i < frame.scaled.size(); ++i) FreeScaled(frame.scaled[i]);
    frame.scaled.resize(stage);
    return source;
}

float RcasStops(u32 percent) {
    constexpr float kMaxStops = 2.f; // the weakest setting keeps a quarter of the full sharpening
    return kMaxStops * float(100 - percent) / 100.f;
}

// AMD FidelityFX RCAS over the image about to be scaled to the swapchain, when the pass cannot do it itself (Draw).
VkImageView ApplyRcas(Frame& frame, Frame& next, VkImageView source, VkExtent2D size, u32 percent) {
    ResizeShared(rcas, next.retired_rcas, size);
    const float stops = RcasStops(percent);
    Dispatch(frame.cmd, rcas_pipeline, easu_layout, source, rcas, 8, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, {&stops, 1});
    return rcas.view;
}

// The sRGB (srgb) or UNORM sibling of an 8-bit format, or UNDEFINED. sRGB display buffers are sampled through the UNORM view,
// so the scaling keeps the encoded bytes; CMAA2 reads the sRGB view, linear on fetch.
VkFormat Sibling(VkFormat f, bool srgb) {
    constexpr VkFormat pairs[][2]{{VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB}, {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB},
                                  {VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_FORMAT_A8B8G8R8_SRGB_PACK32}};
    for (const auto& p : pairs)
        if (f == p[!srgb]) return p[srgb];
    return VK_FORMAT_UNDEFINED;
}

void DestroySwapchainViews() {
    for (auto view : views) vkDestroyImageView(device, view, nullptr);
    for (auto semaphore : rendered) vkDestroySemaphore(device, semaphore, nullptr);
    views.clear(); rendered.clear();
}

void PublishWindow() {
    if (!watched_window) return;
    WindowState state{.flags = SDL_GetWindowFlags(window)};
    SDL_GetWindowSizeInPixels(window, &state.width, &state.height);
#ifdef _WIN32
    const HWND hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    if (hwnd) state.monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
#endif
    std::scoped_lock lock(window_mutex);
    if (!window_state.switching && window_state.flags == state.flags && window_state.width == state.width && window_state.height == state.height
#ifdef _WIN32
        && window_state.monitor == state.monitor
#endif
    ) return;
    state.revision = window_state.revision + 1;
    window_state = state;
}

// Runs on the main thread as SDL changes the window's state, also inside the system's modal loops (a message box, the window
// being dragged), which keep the event loop from running. Nothing is published during a full-screen switch: SDL sends its events
// before the window has its final style and size, and WindowChanged publishes them.
bool SDLCALL WatchWindow(void*, SDL_Event* event) {
    if (event->type < SDL_EVENT_WINDOW_FIRST || event->type > SDL_EVENT_WINDOW_LAST || !SDL_IsMainThread() ||
        !watched_window || event->window.windowID != watched_window) return true;
    if (event->type == SDL_EVENT_WINDOW_DESTROYED) {
        std::scoped_lock lock(window_mutex);
        watched_window = 0;
        window_state = {.flags = SDL_WINDOW_MINIMIZED, .revision = window_state.revision + 1};  // for good: no monitor, no frames
    } else if (!window_state.switching && event->type != SDL_EVENT_WINDOW_ENTER_FULLSCREEN) {
        PublishWindow();
    }
    return true;
}

WindowState ReadWindow() {
    std::scoped_lock lock(window_mutex);
    return window_state;
}

#ifdef _WIN32
std::string SwapchainName() {
    return std::format("swapchain {}, {}", swapchain_generation, swapchain_exclusive ? "controlled" : "composed");
}

// `flags` only names the reason in the log; without them the release comes from a swapchain recreation.
void ReleaseIfNeeded(bool release, SDL_WindowFlags flags = SDL_WINDOW_FULLSCREEN | SDL_WINDOW_INPUT_FOCUS) {
    if (!release || !exclusive_held || !swapchain) return;
    Check(release_exclusive(device, swapchain), "Release exclusive full screen");  // out of memory or surface lost: no retry
    exclusive_held = false;
    const char* reason = flags & SDL_WINDOW_MINIMIZED ? "minimized" : !(flags & SDL_WINDOW_INPUT_FOCUS) ? "focus"
                       : !(flags & SDL_WINDOW_FULLSCREEN) ? "left fullscreen" : "recreate";
    Log(std::format("Presentation: exclusive full screen released ({}): {}", SwapchainName(), reason));
}

bool ExclusiveSupported(HMONITOR handle) {
    const auto& vk = Vulkan::Get();
    VkSurfaceFullScreenExclusiveWin32InfoEXT monitor{.sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_WIN32_INFO_EXT, .hmonitor = handle};
    const VkSurfaceFullScreenExclusiveInfoEXT exclusive{.sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT,
        .pNext = &monitor, .fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_APPLICATION_CONTROLLED_EXT};
    const VkPhysicalDeviceSurfaceInfo2KHR surface{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, .pNext = &exclusive, .surface = vk.surface};
    VkSurfaceCapabilitiesFullScreenExclusiveEXT support{.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_FULL_SCREEN_EXCLUSIVE_EXT};
    VkSurfaceCapabilities2KHR caps{.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, .pNext = &support};
    Check(surface_capabilities(vk.physical, &surface, &caps), "Query exclusive full screen support");
    return support.fullScreenExclusiveSupported;
}
#endif

// False while the window has no area (minimized) or once `state` is out of date: the swapchain and its extent stay, and it is
// still to be remade. False too when the driver refuses a controlled one: there is none then, and the next is composed.
bool CreateSwapchain([[maybe_unused]] bool controlled, const WindowState& state) {
    const auto& vk = Vulkan::Get();
    VkSurfaceCapabilitiesKHR caps{};
    Check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk.physical, vk.surface, &caps), "Query surface");
    const VkExtent2D size = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent : VkExtent2D{
        std::clamp(u32(state.width), caps.minImageExtent.width, caps.maxImageExtent.width),
        std::clamp(u32(state.height), caps.minImageExtent.height, caps.maxImageExtent.height)};
    if (!size.width || !size.height) return false;
#ifdef _WIN32
    if (ReadWindow().revision != state.revision) return false;
    const HMONITOR handle = controlled ? state.monitor : nullptr;
    if (controlled && (!handle || !ExclusiveSupported(handle))) {
        if (ReadWindow().revision != state.revision) return false;
        Log(handle ? "Presentation: exclusive full screen not supported on this monitor; composed until the window leaves full screen"
                   : "Presentation: no monitor for exclusive full screen; composed until the window leaves full screen");
        controlled = false, fallback = true;
    }
#endif
    VkResult idle;
    {
        // No other thread may use any queue of the device meanwhile. Released before Detach takes handle_mutex: Present takes that first.
        std::scoped_lock lock(Vulkan::QueueMutex(), Vulkan::CopyQueueMutex());
        idle = vkDeviceWaitIdle(device);
    }
    Check(idle, "Wait for the device");
#ifdef _WIN32
    if (ReadWindow().revision != state.revision) return false;
#endif
    if (auto* t = timing.load(std::memory_order_acquire); swapchain && t) t->Detach();
#ifdef _WIN32
    ReleaseIfNeeded(true);  // before the creation, which could hand the access over to the new swapchain
    VkSurfaceFullScreenExclusiveWin32InfoEXT monitor{.sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_WIN32_INFO_EXT, .hmonitor = handle};
    const VkSurfaceFullScreenExclusiveInfoEXT exclusive{.sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT,
        .pNext = controlled ? &monitor : nullptr,
        .fullScreenExclusive = controlled ? VK_FULL_SCREEN_EXCLUSIVE_APPLICATION_CONTROLLED_EXT : VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT};
    const void* chain = vk.full_screen_exclusive ? &exclusive : nullptr;
#else
    const void* chain = nullptr;
#endif
    DestroySwapchainViews();
    const VkSwapchainLatencyCreateInfoNV latency{.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV, .pNext = chain, .latencyModeEnable = VK_TRUE};
    if (vk.reflex && reflex_requested) chain = &latency;
    const VkSwapchainCreateInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .pNext = chain, .surface = vk.surface,
        .minImageCount = std::min(std::max(caps.minImageCount, 3u), caps.maxImageCount ? caps.maxImageCount : UINT32_MAX),
        .imageFormat = format.format, .imageColorSpace = format.colorSpace, .imageExtent = size, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = caps.currentTransform, .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = present_mode, .clipped = VK_TRUE, .oldSwapchain = swapchain};
    VkSwapchainKHR created{};
    const VkResult result = vkCreateSwapchainKHR(device, &info, nullptr, &created);
    // The old one is retired even when the creation fails: no image can be acquired from it, nor can it be oldSwapchain again.
    if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
    swapchain = result == VK_SUCCESS ? created : VK_NULL_HANDLE;
#ifdef _WIN32
    if (controlled && result == VK_ERROR_INITIALIZATION_FAILED) {  // allowed when the window's size is not the monitor's
        swapchain_exclusive = false, fallback = true, rebuild = true;
        Log("Presentation: controlled swapchain refused (VK_ERROR_INITIALIZATION_FAILED); composed until the window leaves full screen");
        return false;
    }
#endif
    Check(result, "Create swapchain");
    // A swapchain keeps the image count it was created with, so the list needs no retry.
    u32 count{};
    try {
        Check(vkGetSwapchainImagesKHR(device, swapchain, &count, nullptr), "Count swapchain images");
        if (!count) throw std::runtime_error("The swapchain has no images");
        images.resize(count);
        Check(vkGetSwapchainImagesKHR(device, swapchain, &count, images.data()), "List swapchain images");
        images.resize(count);
        views.reserve(count);
        rendered.reserve(count);
        for (auto image : images) {
            const VkImageViewCreateInfo view_info{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format.format,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            VkImageView view{};  // a failed creation leaves its output undefined: only valid handles are kept
            Check(vkCreateImageView(device, &view_info, nullptr, &view), "Create swapchain view");
            views.push_back(view);
            const VkSemaphoreCreateInfo semaphore_info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VkSemaphore semaphore{};
            Check(vkCreateSemaphore(device, &semaphore_info, nullptr, &semaphore), "Create semaphore");
            rendered.push_back(semaphore);
        }
    } catch (...) {
        DestroySwapchainViews();
        images.clear();
        vkDestroySwapchainKHR(device, std::exchange(swapchain, VK_NULL_HANDLE), nullptr);
#ifdef _WIN32
        swapchain_exclusive = exclusive_held = false, rebuild = true;
#endif
        throw;
    }
    extent = size;
    present_id = 0;
#ifdef _WIN32
    swapchain_exclusive = controlled, exclusive_held = false, rebuild = false;
    ++swapchain_generation;
    Log(std::format("Presentation: {} at {}x{}", SwapchainName(), size.width, size.height));
#endif
    if (auto* t = timing.load(std::memory_order_acquire)) t->Attach(swapchain);
    return true;
}

// Ready: before a frame, the swapchain the window's state asks for, with the exclusive access if it is controlled. False: no
// frame now. Remake: whether a result of Acquire or Present ends the frame because of the swapchain, which Ready then mends.
#ifdef _WIN32
bool Ready(const WindowState& state) {
    if (state.switching) return false;
    const SDL_WindowFlags flags = state.flags;
    const bool full = flags & SDL_WINDOW_FULLSCREEN;
    const bool focus = flags & SDL_WINDOW_INPUT_FOCUS;
    const bool minimized = flags & SDL_WINDOW_MINIMIZED;
    if (!full) fallback = retry_lost = false;
    const bool controlled = exclusive_mode && full && !refused && !fallback;
    ReleaseIfNeeded(!controlled || !focus || minimized, flags);
    if (minimized || (controlled && !focus)) return false;
    if (!swapchain || rebuild || swapchain_exclusive != controlled) {
        rebuild = true;
        if (!CreateSwapchain(controlled, state)) return false;
    }
    if (ReadWindow().revision != state.revision) return false;
    if (!swapchain_exclusive || exclusive_held) return true;
    const VkResult result = acquire_exclusive(device, swapchain);
    if (result == VK_ERROR_INITIALIZATION_FAILED) {
        if (ReadWindow().revision != state.revision) {
            Log(std::format("Presentation: exclusive full screen refused as the window changed ({}); composed until the window leaves full screen", SwapchainName()));
            fallback = true;
            return false;
        }
        Log(std::format("Presentation: exclusive full screen refused ({}); composed from now on", SwapchainName()));
        refused = true;
        return false;
    }
    Check(result, "Acquire exclusive full screen");
    exclusive_held = true;
    Log(std::format("Presentation: exclusive full screen acquired ({})", SwapchainName()));
    return true;
}

bool Remake(VkResult result, bool after_present = false) {
    if (after_present && (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR)) retry_lost = false;
    const char* call = after_present ? "Present" : "Acquire";
    if (result == VK_ERROR_OUT_OF_DATE_KHR || (after_present && result == VK_SUBOPTIMAL_KHR)) {
        Log(std::format("Presentation: {} returned {} ({}); remaking it", call, int(result), SwapchainName()));
        rebuild = true;
        return true;
    }
    if (result != VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT || !swapchain_exclusive) return false;
    exclusive_held = false;
    if (std::exchange(retry_lost, true)) fallback = true;
    Log(std::format("Presentation: exclusive full screen lost at {} ({}){}", call, SwapchainName(),
                    fallback ? "; composed until the window leaves full screen" : ""));
    return true;
}
#else
bool Ready(const WindowState& state) { return !state.switching && (swapchain || CreateSwapchain(false, state)); }

bool Remake(VkResult result, bool after_present = false) {
    if (result != VK_ERROR_OUT_OF_DATE_KHR && !(after_present && result == VK_SUBOPTIMAL_KHR)) return false;
    CreateSwapchain(false, ReadWindow());
    return true;
}
#endif

// The flipped display buffer: a view of its image the pass can sample (UNORM sibling of an sRGB format; a BGRA buffer in an
// RGBA image is read as BGRA, byte for byte) and the area of the swapchain it fills, letterboxed with its aspect kept.
// False if the renderer has not drawn it.
bool Show(Frame& frame, VkRect2D& area, VkExtent2D& input, u64 address, bool bgra) {
    Gpu::Surface game{};
    if (!GpuThread::DisplaySurface(address, game)) return false;
    input = {game.w, game.h};
    const bool swap = bgra && (game.format == VK_FORMAT_R8G8B8A8_SRGB || game.format == VK_FORMAT_R8G8B8A8_UNORM);
    const VkFormat unorm = Sibling(game.format, false);
    const VkFormat view_format = swap ? VK_FORMAT_B8G8R8A8_UNORM : unorm ? unorm : game.format;
    if (!frame.game || frame.game_image != game.image || frame.game_format != view_format) {
        for (VkImageView* old : {&frame.game, &frame.linear})
            if (*old) vkDestroyImageView(device, std::exchange(*old, VkImageView{}), nullptr);
        VkImageViewCreateInfo view{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = game.image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = view_format, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        Check(vkCreateImageView(device, &view, nullptr, &frame.game), "Create display buffer view");
        // Sampled only: the target can be a storage image, which an sRGB format cannot be. No sibling (not 8-bit): no CMAA2.
        const VkImageViewUsageCreateInfo sampled{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
        view.pNext = &sampled, view.format = Sibling(view_format, true);
        if (anti_aliasing == AntiAliasing::Cmaa2 && view.format)
            Check(vkCreateImageView(device, &view, nullptr, &frame.linear), "Create display buffer sRGB view");
        frame.game_image = game.image;
        frame.game_format = view_format;
    }
    const float scale = std::min(float(extent.width) / float(game.w), float(extent.height) / float(game.h));
    const int w = std::max(1, int(float(game.w) * scale)), h = std::max(1, int(float(game.h) * scale));
    area = {{(int(extent.width) - w) / 2, (int(extent.height) - h) / 2}, {u32(w), u32(h)}};
    return true;
}

void Draw(s64 latch, u64 address, bool bgra, u64 guest_frame) {
    if (!Ready(ReadWindow())) return;
    const u32 slot = frame_index;
    auto& frame = frames[slot];
    frame_index = (slot + 1) % presentation_slots;
    auto& next = frames[frame_index];  // this slot again when it is the only one
    const auto t_start = std::chrono::steady_clock::now();  // frame recorder: the fence and acquire waits, then the present
    Check(vkWaitForFences(device, 1, &frame.fence, VK_TRUE, UINT64_MAX), "Wait for presentation slot");
    FreeScaled(frame.retired_fxaa), FreeScaled(frame.retired_rcas);
    if (frame.stamped) {
        std::array<u64, kPresentStamps> ts{};
        if (vkGetQueryPoolResults(device, present_queries, slot * kPresentStamps, kPresentStamps, sizeof(ts), ts.data(), sizeof(u64),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            auto& p = present_times;
            p.aa += double(ts[kStampAa] - ts[kStampStart]) * present_tick_ms;
            p.scale += double(ts[kStampScale] - ts[kStampAa]) * present_tick_ms;
            p.rcas += double(ts[kStampRcas] - ts[kStampScale]) * present_tick_ms;
            p.draw += double(ts[kStampDraw] - ts[kStampRcas]) * present_tick_ms;
            ++p.frames;
        }
        frame.stamped = false;
        if (const auto now = std::chrono::steady_clock::now(); now - present_times.since >= std::chrono::seconds(1)) {
            auto& p = present_times;
            if (p.frames) {
                const double n = p.frames;
                Log(std::format("TEMP present GPU ms/frame: aa {:.2f} scale {:.2f} rcas {:.2f} draw {:.2f} total {:.2f} ({} frames)", p.aa / n,
                                p.scale / n, p.rcas / n, p.draw / n, (p.aa + p.scale + p.rcas + p.draw) / n, p.frames));
            }
            p = {.since = now};
        }
    }
    if (frame.probed) {
        u64 samples{};
        if (vkGetQueryPoolResults(device, probe_queries, slot, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && samples)
            Splash::NonBlackFrame();
        frame.probed = false;
    }
    // A slot's flag clears only after its fence passed, so with none set no submitted frame still uses the probe: its
    // pipeline and queries go with the splash, and the startup screen leaves nothing on the GPU.
    if (probe_pipeline && Splash::Gone() && std::ranges::none_of(frames, &Frame::probed)) {
        vkDestroyPipeline(device, std::exchange(probe_pipeline, VK_NULL_HANDLE), nullptr);
        vkDestroyQueryPool(device, std::exchange(probe_queries, VK_NULL_HANDLE), nullptr);
        Log("Splash: frame probe released");
    }
    u32 index{};
    auto* t = timing.load(std::memory_order_acquire);
    const bool take_latest = latch && fifo_available && t->DisplaySlowerThanGuest();
    const auto acquired = t->Acquire(frame.acquired, take_latest ? fifo_available : VK_NULL_HANDLE, &index);
    if (Remake(acquired)) return;
    Check(acquired, "Acquire swapchain image");
    if (take_latest) {
        // Acquire can return before the image is usable. Wait here so the shared GPU queue stays free.
        Check(vkWaitForFences(device, 1, &fifo_available, VK_TRUE, UINT64_MAX), "Wait for FIFO image");
        Check(vkResetFences(device, 1, &fifo_available), "Reset FIFO image fence");
        std::scoped_lock lock(flip_mutex);
        if (std::exchange(flipped, false)) {
            latch = flip_time;
            address = display;
            bgra = display_bgra;
            guest_frame = flipped_frame;
        }
    }
    const auto t_acquired = std::chrono::steady_clock::now();
    Check(vkResetFences(device, 1, &frame.fence), "Reset presentation slot");
    Check(vkResetCommandBuffer(frame.cmd, 0), "Reset presentation command buffer");
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    Check(vkBeginCommandBuffer(frame.cmd, &begin), "Begin presentation command buffer");
    const auto stamp = [&](PresentStamp k) {
        if (present_queries) vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, present_queries, slot * kPresentStamps + k);
    };
    if (present_queries) vkCmdResetQueryPool(frame.cmd, present_queries, slot * kPresentStamps, kPresentStamps);
    stamp(kStampStart);
    VkRect2D area{};
    VkExtent2D input{};
    const bool shown = Show(frame, area, input, address, bgra);
    const bool probe = shown && probe_pipeline && Splash::NeedsFrameProbe();
    if (probe) vkCmdResetQueryPool(frame.cmd, probe_queries, slot, 1);
    // One barrier: the swapchain image (acquired at the color output stage) to a render target, the renderer's earlier
    // writes to the display buffer (same queue) visible to the pass's texture reads, and the previous uses of this frame's
    // CMAA2 state (storage) and of the shared FXAA and RCAS images ordered before this one.
    constexpr VkPipelineStageFlags2 written = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkMemoryBarrier2 memory{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = written,
        .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    const VkImageMemoryBarrier2 target{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .image = images[index],
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    const VkDependencyInfo before{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = shown, .pMemoryBarriers = &memory,
                                  .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &target};
    vkCmdPipelineBarrier2(frame.cmd, &before);
    VkImageView source = frame.game;
    if (shown && frame.linear) source = ApplyCmaa(frame, input);
    else if (shown && fxaa_pipeline) source = ApplyFxaa(frame, next, input);
    else if (shown && gow3_pipeline) {
        Gpu::Surface z{};  // no depth of that frame (menus, videos): shown as it is
        if (GpuThread::DisplayDepth(address, z) && z.view && z.w == input.width && z.h == input.height) source = ApplyFxaa(frame, next, input, z.view);
    }
    stamp(kStampAa);
    if (shown && scaling == ScalingFilter::Fsr1 && area.extent.width >= input.width && area.extent.height >= input.height &&
        (area.extent.width > input.width || area.extent.height > input.height)) {
        source = Upscale(frame, source, input, area.extent);
        input = area.extent;
    } else if (!frame.scaled.empty()) {
        for (auto& s : frame.scaled) FreeScaled(s);
        frame.scaled.clear();
    }
    stamp(kStampScale);
    // Pixel for pixel, the pass sharpens as it draws. The splash's probe tests the sharpened image, so it needs one.
    const u32 percent = rcas_sharpness.load(std::memory_order_relaxed);
    const bool fused = shown && percent && !probe && input.width == area.extent.width && input.height == area.extent.height;
    if (!percent || fused) Retire(rcas, next.retired_rcas);
    else if (shown) source = ApplyRcas(frame, next, source, input, percent);
    stamp(kStampRcas);
    // The bars are cleared; a buffer that fills the window overwrites every pixel.
    const bool covers = shown && area.extent.width == extent.width && area.extent.height == extent.height;
    const VkRenderingAttachmentInfo color{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = views[index],
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .loadOp = covers ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue = {.color = {{0, 0, 0, 1}}}};
    const VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, extent},
                                    .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color};
    vkCmdBeginRendering(frame.cmd, &rendering);
    if (shown) {
        const VkViewport viewport{float(area.offset.x), float(area.offset.y), float(area.extent.width), float(area.extent.height), 0.f, 1.f};
        const VkDescriptorImageInfo image{sampler, source, VK_IMAGE_LAYOUT_GENERAL};
        const VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
                                         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &image};
        vkCmdBindPipeline(frame.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        push_descriptor(frame.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &write);
        const PassConstants constants{output_gamma.load(std::memory_order_relaxed), fused ? RcasStops(percent) : -1.f};
        vkCmdPushConstants(frame.cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(constants), &constants);
        vkCmdSetViewport(frame.cmd, 0, 1, &viewport);
        vkCmdSetScissor(frame.cmd, 0, 1, &area);
        vkCmdDraw(frame.cmd, 3, 1, 0, 0);
        if (probe) {
            vkCmdBindPipeline(frame.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, probe_pipeline);
            vkCmdBeginQuery(frame.cmd, probe_queries, slot, 0);
            vkCmdDraw(frame.cmd, 3, 1, 0, 0);
            vkCmdEndQuery(frame.cmd, probe_queries, slot);
            frame.probed = true;
        }
    }
    {
        std::scoped_lock lock(Vulkan::QueueMutex());  // dialog font uploads use the queue
        ImGui::Core::Render(frame.cmd, queue);
    }
    vkCmdEndRendering(frame.cmd);
    stamp(kStampDraw);
    frame.stamped = present_queries != VK_NULL_HANDLE;
    const VkImageMemoryBarrier2 present_barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, .image = images[index],
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    const VkDependencyInfo after{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &present_barrier};
    vkCmdPipelineBarrier2(frame.cmd, &after);
    Check(vkEndCommandBuffer(frame.cmd), "End presentation command buffer");
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = 1,
        .pWaitSemaphores = &frame.acquired, .pWaitDstStageMask = &wait_stage, .commandBufferCount = 1,
        .pCommandBuffers = &frame.cmd, .signalSemaphoreCount = 1, .pSignalSemaphores = &rendered[index]};
    const u64 id = t->ReflexActive() ? (guest_frame > present_id ? guest_frame : 0) : present_id + 1;
    if (id) present_id = id;
    const VkPresentIdKHR identity{.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR, .swapchainCount = 1, .pPresentIds = &id};
    const VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .pNext = Vulkan::Get().present_wait ? &identity : nullptr, .waitSemaphoreCount = 1,
        .pWaitSemaphores = &rendered[index], .swapchainCount = 1, .pSwapchains = &swapchain, .pImageIndices = &index};
    const VkResult presented = t->SubmitAndPresent(queue, submit, frame.fence, present, id, latch, Vulkan::QueueMutex());
    GpuThread::RecordPresent(t_start, t_acquired);
    if (!Remake(presented, true)) Check(presented, "Present");
}

VkPipeline CreateCompute(std::span<const u32> code, VkPipelineLayout layout, const VkSpecializationInfo* constants = nullptr) {
    const VkShaderModuleCreateInfo module_info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code.size_bytes(), .pCode = code.data()};
    VkShaderModule module{};
    Check(vkCreateShaderModule(device, &module_info, nullptr, &module), "Create post-effect shader");
    const VkPipelineShaderStageCreateInfo stage{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main", .pSpecializationInfo = constants};
    const VkComputePipelineCreateInfo info{.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = stage, .layout = layout};
    VkPipeline result{};
    const VkResult status = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &result);
    vkDestroyShaderModule(device, module, nullptr);
    Check(status, "Create post-effect pipeline");
    return result;
}

// The pass: a full-screen triangle (no vertex buffers) and pass.frag.
void CreatePass(const Config& config) {
    static constexpr const char* vertex = R"(#version 450
layout(location = 0) out vec2 uv;
void main() {
    uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
})";
    Gcn::Compiler compiler;
    std::string error;
    const auto vertex_spirv = compiler.Spirv(vertex, shaderc_vertex_shader, error);
    if (vertex_spirv.empty()) throw std::runtime_error("Presentation shader: " + error);
    VkShaderModule modules[2]{};
    const std::span<const u32> code[2]{vertex_spirv, pass_spv};
    for (int k = 0; k < 2; ++k) {
        const VkShaderModuleCreateInfo info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = code[k].size_bytes(), .pCode = code[k].data()};
        Check(vkCreateShaderModule(device, &info, nullptr, &modules[k]), "Create presentation shader");
    }
    const VkFilter filter = VK_FILTER_LINEAR;
    const VkSamplerCreateInfo sampler_info{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = filter, .minFilter = filter,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    Check(vkCreateSampler(device, &sampler_info, nullptr, &sampler), "Create presentation sampler");
    const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    const VkDescriptorSetLayoutCreateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 1, .pBindings = &binding};
    Check(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout), "Create presentation descriptor layout");
    // VideoOut gamma on the encoded output values: out = in ^ gamma (the PS4 curve is not documented; 0.8 brightens, as the game expects).
    const VkPushConstantRange output_constants{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PassConstants)};
    const VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &output_constants};
    Check(vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout), "Create presentation pipeline layout");
    push_descriptor = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR"));
    if (!push_descriptor) throw std::runtime_error("vkCmdPushDescriptorSetKHR is missing");
    {
        const VkDescriptorSetLayoutBinding bindings[2]{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
        const VkDescriptorSetLayoutCreateInfo set{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 2, .pBindings = bindings};
        Check(vkCreateDescriptorSetLayout(device, &set, nullptr, &easu_set), "Create FSR descriptor layout");
        const VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &easu_set, .pushConstantRangeCount = 1, .pPushConstantRanges = &constants};
        Check(vkCreatePipelineLayout(device, &layout, nullptr, &easu_layout), "Create FSR pipeline layout");
        if (config.scaling_filter == ScalingFilter::Fsr1) easu_pipeline = CreateCompute(easu_spv, easu_layout);
        rcas_pipeline = CreateCompute(rcas_spv, easu_layout);
    }
    if (config.anti_aliasing == AntiAliasing::Fxaa) {
        const VkDescriptorSetLayoutBinding bindings[2]{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
        const VkDescriptorSetLayoutCreateInfo set{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 2, .pBindings = bindings};
        Check(vkCreateDescriptorSetLayout(device, &set, nullptr, &fxaa_set), "Create FXAA descriptor layout");
        const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &fxaa_set};
        Check(vkCreatePipelineLayout(device, &layout, nullptr, &fxaa_layout), "Create FXAA pipeline layout");
        fxaa_pipeline = CreateCompute(fxaa_spv, fxaa_layout);
    }
    if (IsGow3Aa(config.anti_aliasing)) {
        const VkDescriptorSetLayoutBinding bindings[3]{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
        const VkDescriptorSetLayoutCreateInfo set{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 3, .pBindings = bindings};
        Check(vkCreateDescriptorSetLayout(device, &set, nullptr, &gow3_set), "Create GoW3 AA descriptor layout");
        const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &gow3_set};
        Check(vkCreatePipelineLayout(device, &layout, nullptr, &gow3_layout), "Create GoW3 AA pipeline layout");
        const VkSamplerCreateInfo point{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        Check(vkCreateSampler(device, &point, nullptr, &nearest), "Create GoW3 AA depth sampler");
        // fxaa.comp's specialization constants: the silhouette blend's strength over the game's MSAA (which samples silhouettes
        // already: 0.35 of it over 2x, none over 4x), the run followed along a silhouette, and the share of FXAA's search
        // mixed in on silhouettes (x4: 15%, a little smoother on thin geometry). 16 pixels each way: on 21 F9 scenes'
        // silhouettes, 32 changed nothing (67.8% of no AA's edge error against 67.7%) and cost search steps.
        // x4 mixes half of it in on thin geometry (a jump on opposite sides of the pixel).
        struct { float silhouette; int run; float mix, thin; } values{config.msaa >= 4 ? 0.0f : config.msaa >= 2 ? 0.35f : 1.0f, 16, 0.0f, 0.0f};
        if (config.anti_aliasing == AntiAliasing::Gow3x4) values.mix = 0.15f, values.thin = 0.5f;
        const VkSpecializationMapEntry entries[4]{{0, offsetof(decltype(values), silhouette), sizeof(float)}, {1, offsetof(decltype(values), run), sizeof(int)},
                                                  {2, offsetof(decltype(values), mix), sizeof(float)}, {3, offsetof(decltype(values), thin), sizeof(float)}};
        const VkSpecializationInfo constants{4, entries, sizeof(values), &values};
        gow3_pipeline = CreateCompute(config.anti_aliasing == AntiAliasing::Gow3 ? std::span<const u32>(gow3aa_spv) : std::span<const u32>(gow3aa2_spv),
                                      gow3_layout, &constants);
    }
    if (config.anti_aliasing == AntiAliasing::Cmaa2) {
        std::array<VkDescriptorSetLayoutBinding, 9> bindings{};
        for (u32 i = 0; i < bindings.size(); ++i) bindings[i] = {i, CmaaType(i), 1, VK_SHADER_STAGE_COMPUTE_BIT};
        const VkDescriptorSetLayoutCreateInfo set{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = u32(bindings.size()), .pBindings = bindings.data()};
        Check(vkCreateDescriptorSetLayout(device, &set, nullptr, &cmaa_set), "Create CMAA2 descriptor layout");
        const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &cmaa_set};
        Check(vkCreatePipelineLayout(device, &layout, nullptr, &cmaa_layout), "Create CMAA2 pipeline layout");
        const std::span<const u32> code[]{cmaa0_spv, cmaa1_spv, cmaa2_spv, cmaa3_spv};
        for (size_t pass = 0; pass < cmaa_pipelines.size(); ++pass) cmaa_pipelines[pass] = CreateCompute(code[pass], cmaa_layout);
    }
    const VkBool32 lanczos = config.scaling_filter == ScalingFilter::Fsr1;
    const VkSpecializationMapEntry lanczos_entry{0, 0, sizeof(lanczos)};
    const VkSpecializationInfo pass_constants{1, &lanczos_entry, sizeof(lanczos), &lanczos};
    const VkPipelineShaderStageCreateInfo stages[2]{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modules[0], "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modules[1], "main", &pass_constants}};
    const VkPipelineVertexInputStateCreateInfo vertex_input{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo assembly{.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkPipelineViewportStateCreateInfo viewport{.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1};
    const VkPipelineRasterizationStateCreateInfo raster{.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                        .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.f};
    const VkPipelineMultisampleStateCreateInfo multisample{.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                           .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    const VkPipelineColorBlendAttachmentState attachment{.colorWriteMask = 0xF};
    const VkPipelineColorBlendStateCreateInfo blend{.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &attachment};
    const VkDynamicState dynamic_states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dynamic_states};
    const VkPipelineRenderingCreateInfo rendering{.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &format.format};
    const VkGraphicsPipelineCreateInfo info{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering, .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vertex_input, .pInputAssemblyState = &assembly, .pViewportState = &viewport, .pRasterizationState = &raster,
        .pMultisampleState = &multisample, .pColorBlendState = &blend, .pDynamicState = &dynamic, .layout = pipeline_layout};
    Check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline), "Create presentation pipeline");
    if (!config.skip_intro) {
        // The probe writes its attachment, blended to what is there (source x 0 + destination x 1): a fragment shader that
        // writes nothing, with no depth attachment, may not run at all (Intel's Windows driver), and none of its fragments
        // is discarded or counted.
        const std::string probe_fragment = R"(#version 450
layout(set = 0, binding = 0) uniform sampler2D game;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    if (all(equal(texture(game, uv).rgb, vec3(0.0)))) discard;
    color = vec4(0.0);
}
)";
        const auto spirv = compiler.Spirv(probe_fragment, shaderc_fragment_shader, error);
        if (spirv.empty()) throw std::runtime_error("Splash frame probe shader: " + error);
        const VkShaderModuleCreateInfo module_info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spirv.size() * 4, .pCode = spirv.data()};
        VkShaderModule fragment_module{};
        Check(vkCreateShaderModule(device, &module_info, nullptr, &fragment_module), "Create splash frame probe shader");
        VkPipelineShaderStageCreateInfo probe_stages[]{stages[0], stages[1]};
        probe_stages[1].module = fragment_module, probe_stages[1].pSpecializationInfo = nullptr;
        const VkPipelineColorBlendAttachmentState unchanged{.blendEnable = VK_TRUE, .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE, .colorBlendOp = VK_BLEND_OP_ADD, .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .alphaBlendOp = VK_BLEND_OP_ADD, .colorWriteMask = 0xF};
        VkPipelineColorBlendStateCreateInfo probe_blend = blend;
        probe_blend.pAttachments = &unchanged;
        VkGraphicsPipelineCreateInfo probe_info = info;
        probe_info.pStages = probe_stages;
        probe_info.pColorBlendState = &probe_blend;
        const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &probe_info, nullptr, &probe_pipeline);
        vkDestroyShaderModule(device, fragment_module, nullptr);
        Check(result, "Create splash frame probe pipeline");
        const VkQueryPoolCreateInfo query_info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = u32(frames.size())};
        Check(vkCreateQueryPool(device, &query_info, nullptr, &probe_queries), "Create splash frame queries");
    }
    for (auto module : modules) vkDestroyShaderModule(device, module, nullptr);
}

void Run(const std::stop_token& token) {
    Common::SetCurrentThreadName("GOW3 presentation");
    auto last_movie_present = std::chrono::steady_clock::time_point{};
    Splash::Priority priority;  // the splash's frames keep up with the shader build
    while (!token.stop_requested()) {
        priority.Update();
        try {
#ifdef _WIN32
            // Released also while no frames come (16 ms wakes); Ready does the rest. A switch with the access held leaves full screen.
            const WindowState state = ReadWindow();
            const SDL_WindowFlags flags = state.switching ? state.flags & ~SDL_WINDOW_FULLSCREEN : state.flags;
            ReleaseIfNeeded(!(flags & SDL_WINDOW_FULLSCREEN) || !(flags & SDL_WINDOW_INPUT_FOCUS) || (flags & SDL_WINDOW_MINIMIZED), flags);
#endif
            s64 latch{};
            u64 address{};
            bool bgra{};
            u64 guest_frame{};
            {
                std::unique_lock lock(flip_mutex);
                flip_cv.wait_for(lock, token, std::chrono::milliseconds(16), [] { return flipped; });
                if (std::exchange(flipped, false)) latch = flip_time, guest_frame = flipped_frame;
                else if (!ImGui::Core::HasInteractiveLayers()) continue;  // a passive layer is drawn with the game's frames
                address = display; bgra = display_bgra;
            }
            if (GpuThread::CinematicActive()) {
                const auto now = std::chrono::steady_clock::now();
                const auto deadline = last_movie_present + std::chrono::nanoseconds(FramePeriodNs(60));
                if (last_movie_present != std::chrono::steady_clock::time_point{} && deadline > now)
                    Common::AccurateSleep(std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now), nullptr, false);
                last_movie_present = std::chrono::steady_clock::now();
            } else last_movie_present = {};
            Draw(GpuThread::CinematicActive() ? 0 : latch, address, bgra, guest_frame);
        } catch (const Vulkan::Error& error) {
            // VK_ERROR_DEVICE_LOST: the driver reset the GPU and nothing recovers the device, so the session ends. On a GPU with
            // little video memory that is mostly the VRAM overcommitted (Windows moves memory to and from the GPU until a frame
            // takes seconds).
            Log(std::string("Presentation: ") + error.what() +
                (error.result == VK_ERROR_DEVICE_LOST ? "; the GPU stopped responding (device lost). With 2 GB of video memory, a lower resolution keeps the game in VRAM"
                                                      : ""));
            if (error.result == VK_ERROR_DEVICE_LOST) GpuThread::DeviceLost("present");
            return;
        } catch (const std::exception& error) {
            Log(std::string("Presentation: ") + error.what());
            return;
        }
    }
}
} // namespace

s64 TakeVblankCorrection() {
    auto* t = timing.load(std::memory_order_acquire);
    return t ? t->TakeCorrection() : 0;
}

void WindowChanging() {
    if (!watched_window) return;
    std::scoped_lock lock(window_mutex);
    window_state.switching = true;
    ++window_state.revision;
}
void WindowChanged() { PublishWindow(); }

void UpdateDisplay() {
    if (auto* t = timing.load(std::memory_order_acquire)) t->UpdateDisplay(window);
}

void Flipped(u64 address, bool bgra, u64 frame_id) {
    { std::scoped_lock lock(flip_mutex); flipped = true; display = address; display_bgra = bgra; flip_time = PresentationTiming::Now(); flipped_frame = frame_id; }
    flip_cv.notify_one();
    FpsOverlay::Flip();
}

void SetGamma(float value) { output_gamma.store(value, std::memory_order_relaxed); }
void SetSharpness(u32 percent) { rcas_sharpness.store(std::min(percent, 100u), std::memory_order_relaxed); }
u32 Sharpness() { return rcas_sharpness.load(std::memory_order_relaxed); }

void BeforeInput() { if (auto* t = timing.load(std::memory_order_acquire)) t->BeginInput(); }
u64 EndSimulation() { if (auto* t = timing.load(std::memory_order_acquire)) return t->EndSimulation(); return 0; }
void BeginRender(u64 id) {
    render_frame = id;
    if (auto* t = timing.load(std::memory_order_acquire)) t->Marker(id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
}
void EndRender(u64 id) {
    rendered_frame.store(id, std::memory_order_release);
    if (auto* t = timing.load(std::memory_order_acquire)) t->Marker(id, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
}
u64 FrameForFlip() { return render_frame ? render_frame : rendered_frame.load(std::memory_order_acquire); }

void Initialize(SDL_Window* sdl_window, const Config& config) {
    window = sdl_window;
    watched_window = SDL_GetWindowID(window);
    if (!watched_window) throw std::runtime_error(std::string("SDL_GetWindowID: ") + SDL_GetError());
    PublishWindow();
    if (!SDL_AddEventWatch(WatchWindow, nullptr)) throw std::runtime_error(std::string("SDL_AddEventWatch: ") + SDL_GetError());
    scaling = config.scaling_filter;
    SetSharpness(config.rcas_sharpness);
    anti_aliasing = config.anti_aliasing;
    const auto& vk = Vulkan::Get();
    device = vk.device;
    queue = vk.queue;
    reflex_requested = config.nvidia_reflex;
    if (reflex_requested && !vk.reflex) Log("NVIDIA Reflex unavailable; using normal presentation pacing");
    timing.store(new PresentationTiming(device, window, FramePeriodNs(config.fps), vk.present_wait, vk.reflex && reflex_requested), std::memory_order_release);
    std::vector<VkSurfaceFormatKHR> formats;
    VkResult listed{};
    do {
        u32 format_count{};
        Check(vkGetPhysicalDeviceSurfaceFormatsKHR(vk.physical, vk.surface, &format_count, nullptr), "Count surface formats");
        formats.resize(format_count);
        if (!format_count) break;
        listed = vkGetPhysicalDeviceSurfaceFormatsKHR(vk.physical, vk.surface, &format_count, formats.data());
        Check(listed, "List surface formats");
        formats.resize(format_count);
    } while (listed == VK_INCOMPLETE);
    if (formats.empty()) throw std::runtime_error("The window surface has no formats");
    const auto preferred = std::ranges::find_if(formats, [](const auto& f) { return f.format == VK_FORMAT_B8G8R8A8_UNORM; });
    format = preferred != formats.end() ? *preferred : formats[0];
    std::vector<VkPresentModeKHR> modes;
    VkResult result{};
    do {
        u32 count{};
        Check(vkGetPhysicalDeviceSurfacePresentModesKHR(vk.physical, vk.surface, &count, nullptr), "Count present modes");
        if (!count) throw std::runtime_error("The window surface has no present modes");
        modes.resize(count);
        result = vkGetPhysicalDeviceSurfacePresentModesKHR(vk.physical, vk.surface, &count, modes.data());
        Check(result, "List present modes");
        modes.resize(count);
    } while (result == VK_INCOMPLETE);
    present_mode = ChoosePresentMode(config.vsync, modes);
    const char* slots = std::getenv("GOW3_PRESENT_SLOTS");
    presentation_slots = slots && std::string_view(slots) == "1" ? 1u : 2u;
    frame_index = 0;
    Log(present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "Presentation: Immediate" :
        present_mode == VK_PRESENT_MODE_MAILBOX_KHR ? "Presentation: Mailbox" : "Presentation: FIFO");
    Log(presentation_slots == 1 ? "Presentation: one command slot" : "Presentation: two command slots");
#ifdef _WIN32
    // Mailbox presents composed: exclusive full screen with it was refused (-3), which left the screen black.
    const bool full_screen = vk.full_screen_exclusive && config.display_mode != DisplayMode::Windowed;
    exclusive_mode = full_screen && present_mode != VK_PRESENT_MODE_MAILBOX_KHR;
    if (exclusive_mode) {
        acquire_exclusive = reinterpret_cast<PFN_vkAcquireFullScreenExclusiveModeEXT>(vkGetDeviceProcAddr(device, "vkAcquireFullScreenExclusiveModeEXT"));
        release_exclusive = reinterpret_cast<PFN_vkReleaseFullScreenExclusiveModeEXT>(vkGetDeviceProcAddr(device, "vkReleaseFullScreenExclusiveModeEXT"));
        surface_capabilities = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(vkGetInstanceProcAddr(vk.instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
        exclusive_mode = acquire_exclusive && release_exclusive && surface_capabilities;
    }
    if (full_screen && present_mode == VK_PRESENT_MODE_MAILBOX_KHR) Log("Presentation: Mailbox presents composed, without exclusive full screen");
#endif
    if (present_mode == VK_PRESENT_MODE_FIFO_KHR) {
        const VkFenceCreateInfo fence{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        Check(vkCreateFence(device, &fence, nullptr, &fifo_available), "Create FIFO image fence");
    }

    const VkCommandPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = vk.family};
    Check(vkCreateCommandPool(device, &pool_info, nullptr, &pool), "Create command pool");
    for (auto& frame : frames) {
        const VkCommandBufferAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        Check(vkAllocateCommandBuffers(device, &allocate, &frame.cmd), "Allocate command buffer");
        const VkFenceCreateInfo fence{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        Check(vkCreateFence(device, &fence, nullptr, &frame.fence), "Create fence");
        const VkSemaphoreCreateInfo semaphore{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        Check(vkCreateSemaphore(device, &semaphore, nullptr, &frame.acquired), "Create semaphore");
    }
    GOW3_DIAG {
        u32 families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(vk.physical, &families, nullptr);
        std::vector<VkQueueFamilyProperties> family(families);
        vkGetPhysicalDeviceQueueFamilyProperties(vk.physical, &families, family.data());
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vk.physical, &props);
        if (vk.family < families && family[vk.family].timestampValidBits) {
            const VkQueryPoolCreateInfo stamps{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                               .queryCount = u32(frames.size()) * kPresentStamps};
            if (const VkResult made = vkCreateQueryPool(device, &stamps, nullptr, &present_queries); made != VK_SUCCESS)
                present_queries = VK_NULL_HANDLE, Log(std::format("Presentation: GPU timestamp query pool failed ({}); presenter timings off", int(made)));
            present_tick_ms = double(props.limits.timestampPeriod) * 1e-6;
            present_times.since = std::chrono::steady_clock::now();
        } else {
            Log("Presentation: the queue has no GPU timestamps; presenter timings off");
        }
    }

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = vk.instance; info.PhysicalDevice = vk.physical; info.Device = device;
    info.QueueFamily = vk.family; info.Queue = queue;
    info.DescriptorPoolSize = 512; // one set per texture: the save list alone shows a thumbnail for every save
    info.MinImageCount = 2; info.ImageCount = 3;
    info.UseDynamicRendering = true;
    auto& rendering = info.PipelineInfoMain.PipelineRenderingCreateInfo;
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1; rendering.pColorAttachmentFormats = &format.format;
    info.CheckVkResultFn = [](VkResult result) { Check(result, "Dialog Vulkan operation"); };
    if (!ImGui_ImplVulkan_Init(&info)) throw std::runtime_error("Initialize dialog renderer");
    CreatePass(config);
    thread = std::jthread(Run);
}
} // namespace Gow3::Presenter
