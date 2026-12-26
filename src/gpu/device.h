// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include "orbis/common/types.h"
struct SDL_Window;

namespace Gpu {
// Execution tier selected purely from queried VkPhysicalDevice extensions/features
// (or overridden via GOW3_SHADER_PATH=auto|objects|gpl|monolithic).
enum class ShaderPath : u8 { Objects, Gpl, Monolithic };
const char* ShaderPathName(ShaderPath path);

struct DynamicCaps {
    ShaderPath path = ShaderPath::Objects;
    bool forced = false;                 // true when GOW3_SHADER_PATH selected a specific tier
    bool maintenance5 = false;           // VK_KHR_maintenance5
    bool cache_control = false;          // Vulkan 1.3 pipelineCreationCacheControl
    bool gpl_fast_link = false;          // VK_EXT_graphics_pipeline_library graphicsPipelineLibraryFastLinking
    bool unrestricted_topology = false;  // VK_EXT_extended_dynamic_state3 dynamicPrimitiveTopologyUnrestricted
    // Individual dynamic state capabilities driven at draw time.
    // On ShaderPath::Objects, VK_EXT_shader_object provides all of these unconditionally.
    // On Gpl/Monolithic, each reflects its VK_EXT_extended_dynamic_state3 feature bit.
    bool depth_clip_negative_one_to_one = false;
    bool depth_clamp_enable = false;
    bool rasterization_samples = false;
    bool alpha_to_coverage_enable = false;
    bool color_blend_enable = false;
    bool color_blend_equation = false;
    bool color_write_mask = false;
    bool depth_bounds = false;                       // VkPhysicalDeviceFeatures::depthBounds
    bool storage_image_read_without_format = false;  // VkPhysicalDeviceFeatures::shaderStorageImageReadWithoutFormat
};

// Always-active runtime override from GOW3_SHADER_PATH (independent of GOW3_DEBUG).
// Returns std::nullopt for unset/empty/"auto" or unrecognized values (writes raw value to `invalid` if provided).
std::optional<ShaderPath> RequestedShaderPath(std::string* invalid = nullptr);
DynamicCaps QueryDynamicCaps(VkPhysicalDevice pd);

// Capability class of the GPU, from its type and video memory. It only picks the settings of a first boot: memory limits,
// sparse flags and fallbacks always follow the queried device.
enum class GpuTier : u8 { Low, Mid, High };
const char* GpuTierName(GpuTier tier);
struct GpuTierPolicy {
    GpuTier tier = GpuTier::Low;
    bool forced = false;           // GOW3_GPU_TIER named the tier
    VkDeviceSize vram = 0;         // the largest device-local heap
    VkDeviceSize vram_budget = 0;  // and its budget (0: no VK_EXT_memory_budget)
};
// Runtime override from GOW3_GPU_TIER=auto|low|mid|high, read like GOW3_SHADER_PATH.
std::optional<GpuTier> RequestedGpuTier(std::string* invalid = nullptr);
GpuTierPolicy QueryGpuTierPolicy(VkPhysicalDevice pd);

// ---- Physical device queries and Vulkan 1.3 device creation ----
// The renderer's queue family needs graphics, compute and sparse binding.
bool QueueFamilySuitable(VkQueueFlags flags);
std::vector<VkQueueFamilyProperties> QueueFamilies(VkPhysicalDevice pd);
// The copy engine: a family that only transfers (~0u: none).
std::uint32_t CopyFamily(std::span<const VkQueueFamilyProperties> fp);
bool SupportsBlendInterlock(VkPhysicalDevice pd);
// VK_KHR_maintenance5 is there: the mirror is bound as index buffer with a size (vkCmdBindIndexBuffer2KHR).
bool SupportsMaintenance5(VkPhysicalDevice pd);
// The extensions the renderer cannot run without that `pd` lacks, each after a space (empty: none).
std::string MissingExtensions(VkPhysicalDevice pd);
// Optional features that the device actually enabled. CreateDevice asks the GPU (vkGetPhysicalDeviceFeatures2) what it supports and
// switches off whatever it lacks instead of failing with VK_ERROR_FEATURE_NOT_PRESENT (-8); these are the ones with a fallback
// at the point of use. Every flag is true until CreateDevice has run.
struct DeviceFeatures {
    bool sampler_anisotropy = true;
    bool sampler_filter_minmax = true;      // S# MIN/MAX reduction filters; without it the sampler averages (weighted average)
    bool sampler_mirror_clamp = true;       // MIRROR_CLAMP_TO_EDGE addressing; without it MIRRORED_REPEAT is used
    bool occlusion_query_precise = true;    // exact sample counts; without it the query only tells whether anything passed
    bool pipeline_statistics_query = true;  // trace probes only
    // Partly bound sparse buffers (the guest mirror). Without it (first-generation Maxwell, a GeForce GTX 750 Ti) the mirror
    // keeps every page bound: the pages the game has not given memory yet share one zeroed block (SetupMirror).
    bool sparse_residency_buffer = true;
    // Sparse memory bound to several places at once with coherent access (SPARSE_ALIASED). Without it the mirror's shared
    // backstop block is still bound to every page without memory, which only relies on reading zero from it.
    bool sparse_residency_aliased = true;
};
const DeviceFeatures& Features();
// Vulkan 1.3 device with every feature and extension the renderer uses (minus the features `pd` lacks, which are logged), plus
// `extensions` (e.g. the swapchain); `requested` receives each extension asked for, " (MISSING)" after those the device does not list.
VkResult CreateDevice(VkPhysicalDevice pd, std::uint32_t family, std::span<const char* const> extensions, VkDevice* device,
                      bool* present_wait = nullptr, bool* reflex = nullptr, bool* unified_layouts = nullptr,
                      std::string* requested = nullptr, DynamicCaps* caps = nullptr);
// TEMP fault (debug runs): a VK_EXT_device_address_binding_report message, searched when the device is lost.
void TempAddressBinding(const VkDebugUtilsMessengerCallbackDataEXT* data);
} // namespace Gpu

// ---- Shared Vulkan instance, surface and device (live emulator) ----
// The one Vulkan instance and device of the process, shared by everything that draws.
namespace Gow3::Vulkan {
struct Device {
    VkInstance instance;
    VkSurfaceKHR surface; // the game window
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue; // graphics queue that also presents to the window
    u32 family;
    bool present_wait;
    bool reflex;
    bool full_screen_exclusive;  // VK_EXT_full_screen_exclusive: the presenter decides when the window is exclusive
    Gpu::GpuTierPolicy policy;
};
// Creates the instance, the window surface and the renderer's Vulkan 1.3 device (Gpu::CreateDevice) with the swapchain.
void Initialize(SDL_Window* window);
void ReportValidation();  // the validation messages counted but not logged, per message ID; any thread, with or without an instance
const Device& Get();
std::mutex& QueueMutex();  // every use of the shared queue (renderer and presentation threads)
std::mutex& CopyQueueMutex();  // every use of the renderer's copy queues; vkDeviceWaitIdle needs both
// What Check throws: the message names the call and its code, `result` keeps the code for a catch that tells device loss apart.
struct Error : std::runtime_error {
    VkResult result;
    Error(VkResult code, const std::string& what) : std::runtime_error(what), result(code) {}
};
void Check(VkResult result, const char* what);
} // namespace Gow3::Vulkan
