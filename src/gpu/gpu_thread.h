// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <chrono>
#include <functional>
#include <span>
#include <string>
#include "orbis/common/types.h"

namespace Gpu {
struct Surface;
}

// The GPU thread: each submit is drawn by the Vulkan renderer (gpu/vk_gpu.cpp) and waited for, then its PM4 is
// walked in order for what the guest observes in memory (fences, labels, interrupts, memory writes and copies), so labels
// follow the GPU's work. GOW3_NULL_GPU=1 skips the drawing.
namespace Gow3::GpuThread {
// ---- Lifecycle and submission ----
void Configure(unsigned anisotropy, bool shadows, bool depth_companion);
void Start();
// Command buffers as (address, dword count); processed asynchronously in submission order.
void Submit(std::span<const u32* const> buffers, std::span<const u32> dwords);
// The frame loop's start (frame_hooks.cpp), before 011F0F00 resets arenas (FlipArenas there): waits until the renderer has
// copied the memory of every submit the reset may reuse: all of them, or all but the last while spare arenas rotate. The game
// submits a frame during the next one and checks the GPU's progress only mid-frame (label F−2), after its first updates
// already rewrote that arena; the real GPU has read it by then.
void AwaitCopies();
// The arena descriptors FlipArenas holds aside this pass (the half, the 1 MB one), from the game's main thread: regions too.
void SetSpareArenas(u64 half, u64 small);
// The first VK_ERROR_DEVICE_LOST, from any thread (the presenter, the renderer's queue calls): nothing recovers the device, so the
// session ends as closing the window does, and no frame from then on reports its fences or labels to the game. A debug run logs
// the renderer's fault report first.
void DeviceLost(const char* where);
// The same end for a frame no queue would take (out of memory past the renderer's retries): `cause` goes to the log.
void SubmitFailed(const std::string& cause);
void ReportQueueErrors();  // Renderer::ReportQueueErrors, when there is a renderer; any thread

// ---- Display ----
// The image the renderer drew at a display buffer's guest address; callable from any thread.
bool DisplaySurface(u64 address, Gpu::Surface& out);
// The depth the frame that drew it had at its last draw (Renderer::DepthCompanion), for the GoW3 AA.
bool DisplayDepth(u64 address, Gpu::Surface& out);

// ---- Video frame state ----
void TraceDecodedVideo(u64 address, u32 width, u32 height, u64 tag);
u64 VideoFrameVersion(u64 address);
void ResetVideoFrameVersions();
bool IsVideoOutput(u64 address, u64 size);
bool InTextureHeap(u64 lo, u64 hi);
bool CinematicActive();

// ---- Frame timing recorder & video/audio trace (debug/frame_recorder.cpp, debug/video_trace.cpp) ----
// Frame recorder (debug runs only; no-ops otherwise): each flip (vblank thread) and present (presentation thread); the file,
// when the window closes. A flip: the vblank thread's wake-up after its deadline, of which `stale_us` was already overdue
// when it planned the sleep (it was busy before), and the microseconds the previous pass spent completing the flip and
// on the vblank events.
void RecordFlip(s64 late_ns, u32 pending, u32 stale_us, u32 flip_us, u32 event_us);
void RecordPresent(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point acquired);
void WriteFrames();
void TraceVideoTexture(u64 address, u64 frame, u32 flags);
void TraceVideoCopy(u64 address, u64 frame, bool end);
bool VideoTraceEnabled();
u64 VideoTraceClock();
void TraceAudioQueue(u64 stream, u64 start, u64 schedule, u32 queued, u32 threshold, u32 buffer_size, u32 rate, u32 channels);
void TraceAudioFlow(u32 kind, u64 port, s64 value = 0);
void TraceVideoReadback(u64 address, u64 size, u64 frame, bool skipped);
} // namespace Gow3::GpuThread
