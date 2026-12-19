// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
#include "debug/debug.h" // the GOW3_DEBUG gate, for everything that includes the host header

namespace Gow3 {
#ifdef _WIN32
inline constexpr auto ExecutableName = L"gow3.exe";
[[gnu::always_inline]] inline auto ThreadId() { return GetCurrentThreadId(); }
inline auto ProcessId() { return GetCurrentProcessId(); }
inline void LocalTime(std::tm& tm, std::time_t now) { localtime_s(&tm, &now); }
#else
inline constexpr auto ExecutableName = "gow3";
inline auto ThreadId() { return static_cast<std::uint32_t>(gettid()); }
inline auto ProcessId() { return static_cast<std::uint32_t>(getpid()); }
inline void LocalTime(std::tm& tm, std::time_t now) { localtime_r(&now, &tm); }
#endif
bool ReplaceFile(const std::filesystem::path& source, const std::filesystem::path& destination);
// Writes `parts` in order as the whole of `path`, then flushes them to the disk (FlushFileBuffers / fsync): a ReplaceFile after
// it never puts in place a file whose data a power loss can still drop.
bool WriteFileFlushed(const std::filesystem::path& path, std::span<const std::span<const std::byte>> parts);
// Creates `path` with `content`, only if nothing is there yet: false, leaving it alone, when it exists (another instance
// created it first). Throws on any other failure.
bool CreateFileExclusive(const std::filesystem::path& path, std::string_view content);
[[noreturn]] void ExitImmediately(int status);
// Port directory beside eboot.bin and its folders, each created by its first writer (Logs by PreparePortDirectory). The log and
// the debug recordings (gow3.log, debug dump archives, draw shadows) are files in Logs; what a debug run dumps goes under Dumps.
namespace PortDir {
inline constexpr const char *Root = "_revulkan_", *Legacy = "_rehooked_", *Settings = "settings", *ShaderCache = "cache", *LegacyShaderCache = "shader_cache", *Logs = "logs", *Saves = "saves",
                            *Screenshots = "screenshots", *Dumps = "dumps", *Home = "guest_home";
}
std::filesystem::path ExecutableDirectory();
// The port directory of `game`: Root, or Legacy while a migration could not rename it (folder in use). Writes nothing.
std::filesystem::path PortRoot(const std::filesystem::path& game);
// Renames Legacy to Root when Root is absent or holds nothing but shipped files (settings, saves and guest_home move with it). Before anything opens a file there.
void MigratePortDirectory(const std::filesystem::path& game);
// Port directory of the game, with its settings and logs folders.
std::filesystem::path PreparePortDirectory(const std::filesystem::path& game);
const std::filesystem::path& PortDirectory();
// Persistent session phase and last AOT activity. True: the previous run died before the menu; acknowledge with EndLaunch().
bool BeginLaunchSession(const std::filesystem::path& port);
void MarkLaunchReady();
void EndLaunch(); // orderly exit or acknowledged startup error, safe from any thread
// AOT circuit breaker: 10-minute cooldown between builds, measured from its end (or last activity if interrupted).
bool AotBuildAllowed(); // false: skip every startup compilation category, keeping the existing cache
void BeginAotBuild();
void EndAotBuild();
void ResetAotCooldown();
bool ScheduleAotBuild();
bool TakeScheduledAotBuild();
std::vector<unsigned char> ReadFile(const std::filesystem::path& path);
std::string HostError(std::string_view action);
// Cold: paths that log are laid out away from the hot code that branches to them.
[[gnu::cold]] void Log(std::string_view message);
// Log for the crash handler: gives up after ~50 ms instead of waiting on a lock the crashed thread may hold itself.
[[gnu::cold]] void TryLog(std::string_view message);
[[gnu::cold]] void FlushLog(const std::filesystem::path& path);
// Cold checkpoints only. Call outside renderer, allocator and log locks.
[[gnu::cold]] void FlushCriticalLog() noexcept;
}
