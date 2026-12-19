// SPDX-License-Identifier: GPL-2.0-or-later
#include "main/host.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#ifdef _WIN32
#include <shellapi.h>
#else
#include <fcntl.h>
#endif

namespace Gow3 {
namespace {
std::mutex log_mutex;
std::array<std::string, 4096> messages;
size_t message_begin{}, message_count{}, dropped_messages{};
std::deque<std::string> debug_messages;
#ifdef _WIN32
const auto invalid_file = INVALID_HANDLE_VALUE;
#else
constexpr int invalid_file = -1;
#endif
auto debug_file = invalid_file; // debug: opened by the first FlushLog(), then Log() writes through
std::string debug_line;
}

char DebugArgument() {
    char level = '\0';
#ifdef _WIN32
    int count{};
    const auto args = CommandLineToArgvW(GetCommandLineW(), &count);
    for (int i = 1; args && i < count; ++i) {
        const std::wstring_view arg(args[i]);
        level = std::max(level, arg == L"--debug=2" ? '2' : arg == L"--debug" ? '1' : '\0');
    }
    LocalFree(args);
#else
    std::ifstream file("/proc/self/cmdline", std::ios::binary);
    for (std::string arg; std::getline(file, arg, '\0');)
        level = std::max(level, arg == "--debug=2" ? '2' : arg == "--debug" ? '1' : '\0');
#endif
    return level;
}

std::filesystem::path ExecutableDirectory() {
#ifdef _WIN32
    std::wstring path(512, L'\0');
    for (;;) {
        auto size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (!size) throw std::runtime_error(HostError("GetModuleFileNameW"));
        if (size < path.size()) {
            path.resize(size);
            return std::filesystem::path(path).parent_path();
        }
        path.resize(path.size() * 2);
    }
#else
    return std::filesystem::read_symlink("/proc/self/exe").parent_path();
#endif
}

bool ReplaceFile(const std::filesystem::path& source, const std::filesystem::path& destination) {
#ifdef _WIN32
    return MoveFileExW(source.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
#else
    return std::rename(source.c_str(), destination.c_str()) == 0;
#endif
}

bool WriteFileFlushed(const std::filesystem::path& path, std::span<const std::span<const std::byte>> parts) {
#ifdef _WIN32
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    bool ok = true;
    for (const auto part : parts)
        for (size_t done = 0; ok && done < part.size();) {
            const DWORD want = static_cast<DWORD>(std::min<size_t>(part.size() - done, size_t(1) << 30));
            DWORD wrote = 0;
            ok = WriteFile(file, part.data() + done, want, &wrote, nullptr) && wrote == want;
            done += wrote;
        }
    ok = ok && FlushFileBuffers(file);
    return CloseHandle(file) && ok;
#else
    const int file = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (file < 0) return false;
    bool ok = true;
    for (const auto part : parts)
        for (size_t done = 0; ok && done < part.size();) {
            const ssize_t n = write(file, part.data() + done, part.size() - done);
            if (n < 0 && errno == EINTR) continue;
            ok = n > 0;
            if (ok) done += size_t(n);
        }
    ok = ok && fsync(file) == 0;
    return close(file) == 0 && ok;
#endif
}

bool CreateFileExclusive(const std::filesystem::path& path, std::string_view content) {
#ifdef _WIN32
    // Written whole beside it, then renamed without replacing: nobody reads a half-written file.
    auto temporary = path;
    temporary += L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file.write(content.data(), std::streamsize(content.size()));
    file.close();
    const bool written = !file.fail();
    if (written && MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_WRITE_THROUGH)) return true;
    const DWORD code = GetLastError();
    const std::string failure = written ? HostError("Create " + path.filename().string()) : "Cannot write " + path.filename().string();
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    if (written && (code == ERROR_ALREADY_EXISTS || code == ERROR_FILE_EXISTS)) return false;
    throw std::runtime_error(failure);
#else
    const int file = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (file < 0) {
        if (errno == EEXIST) return false;
        throw std::runtime_error(HostError("Create " + path.filename().string()));
    }
    size_t done = 0;
    while (done < content.size()) {
        const ssize_t n = write(file, content.data() + done, content.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += size_t(n);
    }
    if (close(file) == 0 && done == content.size()) return true;
    unlink(path.c_str());
    throw std::runtime_error("Cannot write " + path.filename().string());
#endif
}

[[noreturn]] void ExitImmediately(int status) {
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), status);
    ExitProcess(status);
#else
    std::_Exit(status);
#endif
}

namespace {
std::filesystem::path port_dir;
}

static bool HoldsPlayerData(const std::filesystem::path& port) {
    std::error_code error;
    return std::ranges::any_of(std::array{PortDir::Settings, PortDir::Saves, PortDir::Home, PortDir::Logs},
                               [&](const char* used) { return std::filesystem::exists(port / used, error); });
}

std::filesystem::path PortRoot(const std::filesystem::path& game) {
    std::error_code error;
    // A Root left with shipped files only (not removed yet) must not hide the saves in Legacy, nor start new ones beside them.
    if (std::filesystem::is_directory(game / PortDir::Legacy, error) && !HoldsPlayerData(game / PortDir::Root))
        return game / PortDir::Legacy;
    return game / PortDir::Root;
}

void MigratePortDirectory(const std::filesystem::path& game) {
    std::error_code error;
    if (!std::filesystem::is_directory(game / PortDir::Legacy, error)) return;
    if (std::filesystem::exists(game / PortDir::Root, error)) {
        // A release ZIP extracted over an old install brings a Root with the shipped recipes only: the old folder replaces it.
        if (HoldsPlayerData(game / PortDir::Root)) return;
        std::filesystem::remove_all(game / PortDir::Root, error);
        if (error) return;
    }
    std::filesystem::rename(game / PortDir::Legacy, game / PortDir::Root, error);  // one rename: nothing is half moved
}

// Earlier builds wrote a pipelines-<date>-<time>.bin per run into the port directory; there is one logs/pipelines.bin now.
static void RemoveLegacyPipelineLogs(const std::filesystem::path& folder) {
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
        const auto name = entry.path().filename().string();
        const auto digits = [&](size_t at, size_t n) { return std::all_of(name.begin() + at, name.begin() + at + n, [](unsigned char c) { return std::isdigit(c); }); };
        if (name.size() == 29 && name.starts_with("pipelines-") && digits(10, 8) && name[18] == '-' && digits(19, 6) && name.ends_with(".bin"))
            std::filesystem::remove(entry.path(), error);
    }
}

std::filesystem::path PreparePortDirectory(const std::filesystem::path& game) {
    const auto root = std::filesystem::absolute(game).lexically_normal();
    if (!std::filesystem::is_regular_file(root / "eboot.bin"))
        throw std::runtime_error("Cannot find eboot.bin in " + root.string());
    MigratePortDirectory(root);
    const auto port = PortRoot(root);
    std::error_code error;
    // The recipes and compiled shaders of a _rehooked_ install keep their place under the new name.
    if (std::filesystem::is_directory(port / PortDir::LegacyShaderCache, error) && !std::filesystem::exists(port / PortDir::ShaderCache, error))
        std::filesystem::rename(port / PortDir::LegacyShaderCache, port / PortDir::ShaderCache, error);
    std::filesystem::create_directories(port / PortDir::Settings);
    std::filesystem::create_directories(port / PortDir::Logs);
    RemoveLegacyPipelineLogs(port);
    RemoveLegacyPipelineLogs(port / PortDir::Logs);
    port_dir = port;
    return port;
}

const std::filesystem::path& PortDirectory() {
    static const std::filesystem::path fallback = PortDir::Root;
    return port_dir.empty() ? fallback : port_dir;
}

namespace {
enum class LaunchPhase : std::uint32_t { Closed, Starting, Ready };
constexpr std::uint32_t kSessionMagic = 0x534c3347, kSessionFormat = 1; // "G3LS"
constexpr std::uint32_t kForceAot = 1;
constexpr auto kAotCooldown = std::chrono::minutes(10);
struct LaunchSession {
    std::uint32_t magic = kSessionMagic, format = kSessionFormat;
    LaunchPhase phase = LaunchPhase::Closed;
    std::uint32_t flags = 0; // this field was zero in earlier records
    std::int64_t aot_time = 0; // UTC seconds; preserved across skipped launches
} session;
std::mutex session_mutex;
std::filesystem::path session_path;
bool aot_building = false;

std::int64_t SessionTime() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// Only lifecycle transitions write; replacement keeps the previous complete record if writing is interrupted.
bool SaveSession() {
    if (session_path.empty()) return false;
    auto temporary = session_path;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&session), sizeof(session));
        out.flush();
        if (!out) {
            Log("Cannot write launch session");
            return false;
        }
    }
    if (!ReplaceFile(temporary, session_path)) {
        Log("Cannot replace launch session");
        return false;
    }
    std::error_code error;
    std::filesystem::remove(session_path.parent_path() / "launch.flag", error); // retire the old crash marker
    return true;
}
}

bool BeginLaunchSession(const std::filesystem::path& port) {
    std::scoped_lock lock(session_mutex);
    session_path = port / "launch.session";
    LaunchSession previous;
    std::ifstream in(session_path, std::ios::binary);
    const bool valid = in.read(reinterpret_cast<char*>(&previous), sizeof(previous)) && in.peek() == std::char_traits<char>::eof() &&
        previous.magic == kSessionMagic && previous.format == kSessionFormat && previous.phase <= LaunchPhase::Ready && previous.aot_time >= 0;
    in.close();
    session = valid ? previous : LaunchSession{};
    std::error_code error;
    if (session.phase == LaunchPhase::Starting || (!valid && std::filesystem::exists(port / "launch.flag", error))) return true;
    session.phase = LaunchPhase::Starting;
    SaveSession();
    return false;
}

void MarkLaunchReady() {
    std::scoped_lock lock(session_mutex);
    if (session_path.empty() || session.phase != LaunchPhase::Starting) return;
    session.phase = LaunchPhase::Ready;
    SaveSession();
}

void EndLaunch() {
    std::scoped_lock lock(session_mutex);
    if (session_path.empty()) return;
    if (aot_building) session.aot_time = SessionTime(); // orderly cancellation of a long build
    session.phase = LaunchPhase::Closed;
    SaveSession();
}

bool AotBuildAllowed() {
    std::scoped_lock lock(session_mutex);
    const auto now = SessionTime();
    return !session.aot_time || now < session.aot_time ||
        now - session.aot_time >= std::chrono::duration_cast<std::chrono::seconds>(kAotCooldown).count();
}

void BeginAotBuild() {
    std::scoped_lock lock(session_mutex);
    if (aot_building) return;
    aot_building = true;
    session.aot_time = SessionTime(); // a crash during compilation also trips the breaker
    SaveSession();
}

void EndAotBuild() {
    std::scoped_lock lock(session_mutex);
    if (!aot_building) return; // indexing alone must not delay retries or newly recorded recipes
    aot_building = false;
    if (session.phase == LaunchPhase::Closed) return;
    session.aot_time = SessionTime(); // the full cooldown starts after even a long build
    SaveSession();
}

void ResetAotCooldown() {
    std::scoped_lock lock(session_mutex);
    if (!session.aot_time) return;
    session.aot_time = 0;
    SaveSession();
}

bool ScheduleAotBuild() {
    std::scoped_lock lock(session_mutex);
    const auto previous = session.flags;
    session.flags |= kForceAot;
    if (SaveSession()) return true;
    session.flags = previous;
    return false;
}

bool TakeScheduledAotBuild() {
    std::scoped_lock lock(session_mutex);
    if (!(session.flags & kForceAot)) return false;
    session.flags &= ~kForceAot;
    session.aot_time = 0;
    SaveSession();
    return true;
}

std::vector<unsigned char> ReadFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open " + path.string());
    const auto size = file.tellg();
    if (size < 0 || size > 1024LL * 1024 * 1024)
        throw std::runtime_error("Invalid file size: " + path.string());
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size))
        throw std::runtime_error("Cannot read " + path.string());
    return bytes;
}

std::string HostError(std::string_view action) {
#ifdef _WIN32
    return std::string(action) + " failed (Win32 " + std::to_string(GetLastError()) + ")";
#else
    return std::string(action) + ": " + std::generic_category().message(errno);
#endif
}

namespace {
void Append(std::string_view message) {  // under log_mutex
    if (DebugEnabled()) {
        if (debug_file == invalid_file) { debug_messages.emplace_back(message); return; }
        // Straight to the OS: the line survives a crash of the process.
        debug_line.assign(message).push_back('\n');
#ifdef _WIN32
        // Keep append semantics on the synchronous GENERIC_WRITE handle used by FlushFileBuffers.
        OVERLAPPED append{};
        append.Offset = append.OffsetHigh = 0xffffffffu;
        DWORD written{};
        if (!WriteFile(debug_file, debug_line.data(), DWORD(debug_line.size()), &written, &append) ||
            written != debug_line.size()) {
            OutputDebugStringA("Could not write gow3.log\n");
        }
#else
        std::string_view pending(debug_line);
        while (!pending.empty()) {
            const auto n = write(debug_file, pending.data(), pending.size());
            if (n > 0) pending.remove_prefix(n);
            else if (n == 0 || errno != EINTR) break;
        }
#endif
        return;
    }
    if (message_count == messages.size()) {
        message_begin = (message_begin + 1) % messages.size();
        --message_count;
        ++dropped_messages;
    }
    messages[(message_begin + message_count++) % messages.size()].assign(message);
}
} // namespace

void Log(std::string_view message) {
    std::scoped_lock lock(log_mutex);
    Append(message);
}

void TryLog(std::string_view message) {
    std::unique_lock lock(log_mutex, std::defer_lock);
    for (int i = 0; i < 50 && !lock.try_lock(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (lock) Append(message);
}

void FlushLog(const std::filesystem::path& path) {
    // The host CRT streams are separate from gow3.log. Flush before taking log_mutex.
    const int out_status = std::fflush(stdout), err_status = std::fflush(stderr);
    const bool host_flushed = out_status == 0 && err_status == 0;
    std::scoped_lock lock(log_mutex);
    static bool host_flush_reported = false;
    if (!host_flushed && !std::exchange(host_flush_reported, true)) Append("Flush of the host stdout/stderr failed");
    if (debug_file != invalid_file) {
        // Written through already, but only into the OS cache, which a hang of the whole system loses.
#ifdef _WIN32
        if (!FlushFileBuffers(debug_file)) Append(HostError("Flush log"));
#else
        if (fsync(debug_file) != 0) Append(HostError("Flush log"));
#endif
        return;
    }
    std::ofstream file(path, std::ios::app | std::ios::binary);
    if (!file) throw std::runtime_error("Cannot write " + path.string());
    if (dropped_messages) file << "Log ring discarded " << dropped_messages << " older messages\n";
    for (const auto& message : debug_messages) file << message << '\n';
    for (size_t i = 0; i < message_count; ++i)
        file << messages[(message_begin + i) % messages.size()] << '\n';
    file.flush();
    if (!file) throw std::runtime_error("Cannot flush " + path.string());
    message_begin = message_count = dropped_messages = 0;
    debug_messages.clear();
    file.close();
#ifdef _WIN32
    if (DebugEnabled() && (debug_file = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                                    nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr)) == INVALID_HANDLE_VALUE)
        throw std::runtime_error(HostError("CreateFileW " + path.string()));
#else
    if (DebugEnabled() && (debug_file = open(path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644)) == invalid_file)
        throw std::runtime_error(HostError("Open " + path.string()));
#endif
}

void FlushCriticalLog() noexcept {
#ifdef _WIN32
    const DWORD saved_error = GetLastError();
#endif
    const int saved_errno = errno;
    try {
        FlushLog(PortDirectory() / PortDir::Logs / "gow3.log");
    } catch (...) {
        // Diagnostics must not throw through the guest ABI or a decoder destructor.
        std::fputs("Could not flush gow3.log\n", stderr);
        std::fflush(stderr);
    }
    errno = saved_errno;
#ifdef _WIN32
    SetLastError(saved_error);
#endif
}
}
