// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <utility>

#include <SDL3/SDL.h>

#include "orbis/logging/log.h"
#include "orbis/core/emulator_settings.h"
#include "orbis/internals/kernel/time.h"
#include "orbis/internals/system/userservice.h"
#include "orbis/internals/save_data/user.h"
#include "input/controller.h"
#include "patches/extras.h"

#ifdef _WIN32
#include <bit>
#include <windows.h>
#include <xinput.h>
#endif

namespace Input {

using Libraries::Pad::OrbisPadButtonDataOffset;

namespace {

void CalculateOrientation(const Libraries::Pad::OrbisFVector3& angular_velocity, float delta_time,
                          const Libraries::Pad::OrbisFQuaternion& last_orientation,
                          Libraries::Pad::OrbisFQuaternion& orientation) {
    if (delta_time > 1.0f) {
        orientation = last_orientation;
        return;
    }
    Libraries::Pad::OrbisFQuaternion q = last_orientation;
    const Libraries::Pad::OrbisFQuaternion omega = {angular_velocity.x, angular_velocity.y,
                                                    angular_velocity.z, 0.0f};

    const Libraries::Pad::OrbisFQuaternion q_omega = {
        q.w * omega.x + q.x * omega.w + q.y * omega.z - q.z * omega.y,
        q.w * omega.y + q.y * omega.w + q.z * omega.x - q.x * omega.z,
        q.w * omega.z + q.z * omega.w + q.x * omega.y - q.y * omega.x,
        q.w * omega.w - q.x * omega.x - q.y * omega.y - q.z * omega.z};

    const Libraries::Pad::OrbisFQuaternion q_dot = {0.5f * q_omega.x, 0.5f * q_omega.y,
                                                    0.5f * q_omega.z, 0.5f * q_omega.w};

    q.x += q_dot.x * delta_time;
    q.y += q_dot.y * delta_time;
    q.z += q_dot.z * delta_time;
    q.w += q_dot.w * delta_time;

    const float norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    q.x /= norm;
    q.y /= norm;
    q.z /= norm;
    q.w /= norm;
    orientation = q;
}

#ifdef _WIN32
using GetStateFn = decltype(&XInputGetState);

GetStateFn LoadXInput() {
    for (const auto* name : {L"xinput1_4.dll", L"xinput9_1_0.dll"}) {
        if (auto dll = LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
            if (auto proc = GetProcAddress(dll, "XInputGetState")) {
                // The SDL timers live until process exit. Keep their function pointer valid.
                return std::bit_cast<GetStateFn>(proc);
            }
            FreeLibrary(dll);
        }
    }
    return nullptr;
}

void MapStick(State& out, Axis x_axis, Axis y_axis, int x, int y, int deadzone) {
    const float dx = static_cast<float>(x);
    const float dy = -static_cast<float>(y);
    const float radius = std::sqrt(dx * dx + dy * dy);
    const float inner = static_cast<float>(deadzone);
    if (radius <= inner) return;
    const float scale = std::min(1.0f, (radius - inner) / (32767.0f - inner)) / radius;
    const auto encode = [scale](float v) {
        return 128 + static_cast<int>(std::lround(v * scale * (v < 0 ? 128.0f : 127.0f)));
    };
    out.axes[std::to_underlying(x_axis)] = encode(dx);
    out.axes[std::to_underlying(y_axis)] = encode(dy);
}

State MapXInput(const XINPUT_GAMEPAD& pad) {
    using B = OrbisPadButtonDataOffset;
    State out{};
    const auto button = [&](WORD mask, B target) {
        if (pad.wButtons & mask) out.buttonsState |= target;
    };
    button(XINPUT_GAMEPAD_A, B::Cross);
    button(XINPUT_GAMEPAD_B, B::Circle);
    button(XINPUT_GAMEPAD_X, B::Square);
    button(XINPUT_GAMEPAD_Y, B::Triangle);
    button(XINPUT_GAMEPAD_LEFT_SHOULDER, B::L1);
    button(XINPUT_GAMEPAD_RIGHT_SHOULDER, B::R1);
    button(XINPUT_GAMEPAD_LEFT_THUMB, B::L3);
    button(XINPUT_GAMEPAD_RIGHT_THUMB, B::R3);
    button(XINPUT_GAMEPAD_START, B::Options);
    button(XINPUT_GAMEPAD_BACK, B::TouchPad);
    button(XINPUT_GAMEPAD_DPAD_UP, B::Up);
    button(XINPUT_GAMEPAD_DPAD_DOWN, B::Down);
    button(XINPUT_GAMEPAD_DPAD_LEFT, B::Left);
    button(XINPUT_GAMEPAD_DPAD_RIGHT, B::Right);
    MapStick(out, Axis::LeftX, Axis::LeftY, pad.sThumbLX, pad.sThumbLY, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE);
    MapStick(out, Axis::RightX, Axis::RightY, pad.sThumbRX, pad.sThumbRY, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE);
    const auto trigger = [&](int value, Axis axis, B bit) {
        constexpr int threshold = XINPUT_GAMEPAD_TRIGGER_THRESHOLD;
        if (value <= threshold) return;
        out.axes[std::to_underlying(axis)] = (value - threshold) * 255 / (255 - threshold);
        out.buttonsState |= bit;
    };
    trigger(pad.bLeftTrigger, Axis::TriggerLeft, B::L2);
    trigger(pad.bRightTrigger, Axis::TriggerRight, B::R2);
    return out;
}
#endif

} // namespace

GameController::GameController() : m_states_queue(64) {}

State GameController::ReadState() {
    std::lock_guard lock{m_state_mutex};
    return ReportLocked();
}

int GameController::ReadStates(State* states, int states_num) {
    std::lock_guard lock{m_state_mutex};
    if (states_num <= 0) {
        return 0;
    }

    if (!m_state.connected) {
        states[0] = ReportLocked();
        return 1;
    }

    if (states_num == 1) {
        // Retained history can make a later multi-sample read return up to 64 stale reports, so
        // mixed single- and multi-sample reads require dedicated tests.
        states[0] = ReportLocked();
        return 1;
    }

    int read_count = 0;
    while (read_count < states_num) {
        auto state = m_states_queue.Pop();
        if (!state) {
            break;
        }
        states[read_count++] = *state;
    }
    return read_count;
}

void GameController::Button(OrbisPadButtonDataOffset button, bool is_pressed) {
    std::lock_guard lock{m_state_mutex};
    m_state.OnButton(button, is_pressed);
    PushStateLocked();
}

void GameController::Axis(Input::Axis axis, int value, bool smooth) {
    std::lock_guard lock{m_state_mutex};
    const u64 timestamp = Libraries::Kernel::sceKernelGetProcessTime();
    m_state.OnAxis(axis, value, timestamp, smooth);
    PushStateLocked(timestamp);
}

void GameController::UpdateGyro(const float gyro[3]) {
    std::lock_guard lock{m_state_mutex};
    std::memcpy(gyro_buf, gyro, sizeof(gyro_buf));
}

void GameController::UpdateAcceleration(const float acceleration[3]) {
    std::lock_guard lock{m_state_mutex};
    std::memcpy(accel_buf, acceleration, sizeof(accel_buf));
}

#ifdef _WIN32
bool GameController::OwnsXInput(SDL_JoystickID id) {
    std::lock_guard lock{m_state_mutex};
    if (!id || id != m_route_id) return false;
    if (m_native) return true;
    // The first SDL event delivered to the guest pins the fallback until unplug.
    // A later probe must never swallow its matching release.
    m_route_id = 0;
    return false;
}

// Only player one owns the native route. Device calls never hold m_state_mutex.
void GameController::PollXInput(bool opening) {
    if (!m_probe_xinput) return;
    const auto now = SDL_GetTicks();
    if (m_slot < 0 && now < m_retry_at) return;
    if (m_slot < 0 && m_sdl_gamepad) {
        std::lock_guard lock{m_state_mutex};
        if (!m_route_id) {
            m_probe_xinput = false;
            return;
        }
    }
    static const auto get_state = LoadXInput();
    if (!get_state) {
        m_probe_xinput = false;
        return;
    }
    XINPUT_STATE sample{};
    const int previous = m_slot;
    if (previous >= 0) {
        if (get_state(static_cast<DWORD>(previous), &sample) != ERROR_SUCCESS) m_slot = -1;
    } else {
        // On device arrival prefer SDL's player index. Otherwise spread empty probes
        // across one second, at most one potentially slow call per timer tick.
        const int preferred = m_sdl_gamepad ? SDL_GetGamepadPlayerIndex(m_sdl_gamepad) : 0;
        if (opening && preferred >= 0 && preferred < XUSER_MAX_COUNT) m_candidate = preferred;
        for (int i = 0; i < (opening ? XUSER_MAX_COUNT : 1); ++i) {
            const int index = m_candidate;
            m_candidate = (index + 1) % XUSER_MAX_COUNT;
            if (get_state(static_cast<DWORD>(index), &sample) == ERROR_SUCCESS) {
                m_slot = index;
                break;
            }
        }
    }
    if (m_slot < 0) {
        m_retry_at = now + (opening || previous >= 0 ? 1000 : 1000 / XUSER_MAX_COUNT);
        if (previous < 0) return;
    }
    bool foreground = true;
    DWORD pid{};
    if (m_slot >= 0 && !m_allow_background) {
        GetWindowThreadProcessId(GetForegroundWindow(), &pid);
        foreground = pid == GetCurrentProcessId();
    }
    if (previous == m_slot && m_packet == sample.dwPacketNumber && foreground == m_foreground) return;
    m_packet = sample.dwPacketNumber;
    m_foreground = foreground;
    if (!foreground) sample.Gamepad = {};
    std::lock_guard lock{m_state_mutex};
    if (m_sdl_gamepad && !m_route_id) {
        m_slot = -1;
        m_probe_xinput = false;
        return;
    }
    if (previous != m_slot) m_states_queue.Clear();
    if (m_slot < 0) {
        m_native.reset();
        return;
    }
    const bool back = (sample.Gamepad.wButtons & XINPUT_GAMEPAD_BACK) != 0;
    if (back && (!m_native || !m_native->touchpad[0].state)) {
        m_back_since = Libraries::Kernel::sceKernelGetProcessTime();
        m_back_id = m_next_touch_id;
        m_next_touch_id = m_next_touch_id == 127 ? 1 : m_next_touch_id + 1;
    }
    m_native = MapXInput(sample.Gamepad);
    if (back) {
        m_native->OnTouchpad(0, true, 0.75f, 0.5f);
        m_native->touchpad[0].ID = m_back_id;
    }
}
#endif

State GameController::ReportLocked() const {
#ifdef _WIN32
    if (m_native) {
        State out = m_state;
        out.buttonsState |= m_native->buttonsState;
        for (size_t i = 0; i < 4; i += 2) {
            if (m_native->axes[i] != 128 || m_native->axes[i + 1] != 128) {
                out.axes[i] = m_native->axes[i];
                out.axes[i + 1] = m_native->axes[i + 1];
            }
        }
        for (size_t i = 4; i < out.axes.size(); ++i)
            out.axes[i] = std::max(out.axes[i], m_native->axes[i]);
        if (m_native->touchpad[0].state && !out.touchpad[0].state) {
            out.touchpad[0] = m_native->touchpad[0];
            out.touch_time_since_held_down = out.time > m_back_since ? out.time - m_back_since : 0;
        }
        return out;
    }
#endif
    return m_state;
}

void GameController::PollState() {
#ifdef _WIN32
    std::lock_guard device{m_device_mutex};
    PollXInput(false);
#endif
    // A steady rumble is resent well before SDL's longest duration (65 s) runs out.
    const u16 rumble = m_rumble.load(std::memory_order_relaxed);
    const u32 strength = Gow3::Extras::Vibration();
    const u16 low = static_cast<u16>(((rumble >> 8) * 257u * strength + 50u) / 100u);
    const u16 high = static_cast<u16>(((rumble & 0xffu) * 257u * strength + 50u) / 100u);
    const u32 scaled = static_cast<u32>(low) << 16 | high;
    const u64 now = Libraries::Kernel::sceKernelGetProcessTime();
    if (m_sdl_gamepad && (scaled != m_rumble_sent || (scaled && now - m_rumble_time > 30'000'000))) {
        SDL_RumbleGamepad(m_sdl_gamepad, low, high, -1);
        m_rumble_sent = scaled, m_rumble_time = now;
    }
    std::lock_guard lock{m_state_mutex};
    PushStateLocked(now);
}

void GameController::ResetOrientation() {
    std::lock_guard lock{m_state_mutex};
    m_state.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
    m_last_orientation_update = 0;
    PushStateLocked();
}

void GameController::SetTouchpadState(int touch_index, bool touch_down, float x, float y) {
    if (touch_index < 0 || touch_index >= 2) {
        return;
    }

    std::lock_guard lock{m_state_mutex};
    const u64 timestamp = Libraries::Kernel::sceKernelGetProcessTime();
    const bool was_pressed = m_state.touchpad[0].state || m_state.touchpad[1].state;
    auto& touch = m_state.touchpad[touch_index];
    if (touch_down && !touch.state) {
        touch.ID = m_next_touch_id;
        m_next_touch_id = m_next_touch_id == 127 ? 1 : m_next_touch_id + 1;
    }
    m_state.OnTouchpad(touch_index, touch_down, x, y);
    const bool is_pressed = m_state.touchpad[0].state || m_state.touchpad[1].state;
    if (!was_pressed && is_pressed) {
        m_touch_down_timestamp = timestamp;
    } else if (was_pressed && !is_pressed) {
        m_touch_down_timestamp = 0;
    }
    PushStateLocked(timestamp);
}

void GameController::ConnectController(SDL_Gamepad* pad) {
#ifdef _WIN32
    std::lock_guard device{m_device_mutex};
    const auto type = pad ? SDL_GetRealGamepadType(pad) : SDL_GAMEPAD_TYPE_UNKNOWN;
    m_allow_background = EmulatorSettings.IsBackgroundControllerInput();
    m_probe_xinput = !pad || type == SDL_GAMEPAD_TYPE_UNKNOWN || type == SDL_GAMEPAD_TYPE_STANDARD ||
                     type == SDL_GAMEPAD_TYPE_XBOX360 || type == SDL_GAMEPAD_TYPE_XBOXONE;
    const auto route = pad && m_probe_xinput ? SDL_GetGamepadID(pad) : 0u;
    m_retry_at = 0;
    m_slot = -1;
    {
        std::lock_guard lock{m_state_mutex};
        m_native.reset();
        m_route_id = route;
        m_sdl_gamepad = pad;
    }
    if (pad) PollXInput(true);
#endif
    std::lock_guard lock{m_state_mutex};
#ifndef _WIN32
    m_sdl_gamepad = pad;
#endif
    if (override_colour) {
        SetLightBarRGB({});
    }
    m_states_queue.Clear();
    if (!m_state.connected) {
        ++m_state.connected_count;
        if (m_state.connected_count == 0) {
            m_state.connected_count = 1;
        }
    }
    m_state.connected = true;
    m_last_orientation_update = 0;
    PushStateLocked();
}

void GameController::DisconnectController() {
#ifdef _WIN32
    std::lock_guard device{m_device_mutex};
#endif
    std::lock_guard lock{m_state_mutex};
    m_states_queue.Clear();
    m_sdl_gamepad = nullptr;
#ifdef _WIN32
    m_probe_xinput = false;
    m_slot = -1;
    m_retry_at = 0;
    m_rumble_sent = 0;
    if (m_route_id) {
        // No SDL gameplay input from this device reached m_state. Keep held keys.
        m_route_id = 0;
        m_native.reset();
        m_state.connected = false;
        PushStateLocked();
        return;
    }
#endif
    const u8 connected_count = m_state.connected_count;
    m_state = {};
    m_state.connected_count = connected_count;
    std::fill(gyro_buf, gyro_buf + 3, 0.0f);
    std::fill(accel_buf, accel_buf + 3, 0.0f);
    accel_buf[1] = 9.81f;
    m_next_touch_id = 1;
    m_touch_down_timestamp = 0;
    m_state.connected = false;
    m_last_orientation_update = 0;
    PushStateLocked();
}

void GameController::UpdateOrientationLocked(u64 timestamp) {
    if (m_last_orientation_update == 0 || timestamp <= m_last_orientation_update) {
        m_last_orientation_update = timestamp;
        return;
    }
    const float delta_time =
        static_cast<float>(timestamp - m_last_orientation_update) / 1'000'000.f;
    Libraries::Pad::OrbisFQuaternion orientation{};
    CalculateOrientation(m_state.angularVelocity, delta_time, m_state.orientation, orientation);
    m_state.orientation = orientation;
    m_last_orientation_update = timestamp;
}

void GameController::PushStateLocked(u64 timestamp) {
    if (timestamp == 0) {
        timestamp = Libraries::Kernel::sceKernelGetProcessTime();
    }
    m_state.UpdateAxisSmoothing(timestamp);
    m_state.OnGyro(gyro_buf);
    m_state.OnAccel(accel_buf);
    UpdateOrientationLocked(timestamp);
    m_state.time = timestamp;
    m_state.touch_time_since_held_down =
        m_touch_down_timestamp == 0 ? 0 : timestamp - m_touch_down_timestamp;
    m_states_queue.Push(ReportLocked());
}

void GameController::SetLightBarRGB(u8 const r, u8 const g, u8 const b) {
    if (override_colour.has_value()) {
        if (m_sdl_gamepad) {
            SDL_SetGamepadLED(m_sdl_gamepad, override_colour->r, override_colour->g,
                              override_colour->b);
        }
        return;
    }
    colour = {r, g, b};
    if (m_sdl_gamepad != nullptr) {
        SDL_SetGamepadLED(m_sdl_gamepad, r, g, b);
    }
}

void GameController::SetLightBarRGB(Colour const c) {
    SetLightBarRGB(c.r, c.g, c.b);
}

Colour GameController::GetLightBarRGB() {
    return colour;
}

void GameController::PollLightColour() {
    if (m_sdl_gamepad != nullptr) {
        SDL_SetGamepadLED(m_sdl_gamepad, colour.r, colour.g, colour.b);
    }
}

void GameControllers::ResetLightbarColors() {
    for (auto& c : controllers) {
        if (c->user_id != Libraries::SaveData::User::Id || !c->m_sdl_gamepad) {
            continue;
        }
        auto const& col = g_user_colours[Libraries::SaveData::User::Color - 1];
        c->override_colour = std::nullopt;
        c->SetLightBarRGB(col);
    }
}

// The game sets the vibration every frame; SDL_RumbleGamepad takes SDL's joystick lock, which the event thread holds
// while it reads HID reports, so the polling timer sends it (PollState) instead of the game thread.
bool GameController::SetVibration(u8 smallMotor, u8 largeMotor) {
    m_rumble.store(u16(smallMotor << 8 | largeMotor), std::memory_order_relaxed);
    return true;
}

#ifndef _WIN32
static bool is_first_check = true;
#endif

void GameControllers::TryOpenSDLControllers() {
    using namespace Libraries::UserService;
    int controller_count;
    SDL_JoystickID* new_joysticks = SDL_GetGamepads(&controller_count);
    LOG_INFO(Input, "{} controllers are currently connected", controller_count);

    std::unordered_set<SDL_JoystickID> assigned_ids;
    std::array<bool, 4> slot_taken{false, false, false, false};

    for (int i = 0; i < 4; i++) {
        SDL_Gamepad* pad = controllers[i]->m_sdl_gamepad;
        if (pad) {
            SDL_JoystickID id = SDL_GetGamepadID(pad);
            bool still_connected = false;
            for (int j = 0; j < controller_count; j++) {
                if (new_joysticks[j] == id) {
                    still_connected = true;
                    assigned_ids.insert(id);
                    slot_taken[i] = true;
                    break;
                }
            }
            if (!still_connected) {
                controllers[i]->DisconnectController();
                SDL_CloseGamepad(pad);
                controllers[i]->user_id = -1;
                slot_taken[i] = false;
            }
        }
    }

    for (int j = 0; j < controller_count; j++) {
        SDL_JoystickID id = new_joysticks[j];
        if (assigned_ids.contains(id))
            continue;

        SDL_Gamepad* pad = SDL_OpenGamepad(id);
        if (!pad) {
            continue;
        }

        // Single user: only port 1 gets a gamepad.
        for (int i = 0; i < 1; i++) {
            if (!slot_taken[i]) {
                auto* c = controllers[i];
                LOG_INFO(Input, "Gamepad registered for slot {}! Handle: {}", i,
                         SDL_GetGamepadID(pad));
                slot_taken[i] = true;
                c->user_id = Libraries::SaveData::User::Id;
                Libraries::SaveData::User::Login();
                c->ConnectController(pad);
                if (EmulatorSettings.IsMotionControlsEnabled()) {
                    if (SDL_SetGamepadSensorEnabled(c->m_sdl_gamepad, SDL_SENSOR_GYRO, true)) {
                        const float poll_rate =
                            SDL_GetGamepadSensorDataRate(c->m_sdl_gamepad, SDL_SENSOR_GYRO);
                        LOG_INFO(Input, "Gyro initialized, poll rate: {}", poll_rate);
                    } else {
                        LOG_ERROR(Input, "Failed to initialize gyro controls for gamepad {}",
                                  c->user_id);
                    }
                    if (SDL_SetGamepadSensorEnabled(c->m_sdl_gamepad, SDL_SENSOR_ACCEL, true)) {
                        const float poll_rate =
                            SDL_GetGamepadSensorDataRate(c->m_sdl_gamepad, SDL_SENSOR_ACCEL);
                        LOG_INFO(Input, "Accel initialized, poll rate: {}", poll_rate);
                    } else {
                        LOG_ERROR(Input, "Failed to initialize accel controls for gamepad {}",
                                  c->user_id);
                    }
                }
                break;
            }
        }
    }
#ifdef _WIN32
    if (!slot_taken[0] && !controllers[0]->ReadState().connected) {
        controllers[0]->user_id = Libraries::SaveData::User::Id;
        controllers[0]->ConnectController(nullptr);
        Libraries::SaveData::User::Login();
    }
#else
    if (is_first_check) [[unlikely]] {
        is_first_check = false;
        if (controller_count == 0) {
            controllers[0]->user_id = Libraries::SaveData::User::Id;
            controllers[0]->ConnectController(nullptr);
            Libraries::SaveData::User::Login();
        }
    }
#endif
    SDL_free(new_joysticks);
}
u8 GameControllers::GetGamepadIndexFromJoystickId(SDL_JoystickID id) {
    auto g = SDL_GetGamepadFromID(id);
    ASSERT(g != nullptr);
    for (int i = 0; i < 5; i++) {
        if (controllers[i]->m_sdl_gamepad == g) {
            return i;
        }
    }
    // LOG_TRACE(Input, "Gamepad index: {}", index);
    return -1;
}

std::optional<u8> GameControllers::GetControllerIndexFromUserID(s32 user_id) {
    if (user_id != Libraries::SaveData::User::Id) {
        return std::nullopt;
    }
    return 0;
}

std::optional<u8> GameControllers::GetControllerIndexFromControllerID(s32 controller_id) {
    if (controller_id < 1 || controller_id > 5) {
        return std::nullopt;
    }
    return controller_id - 1;
}

} // namespace Input
