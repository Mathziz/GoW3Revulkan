// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <filesystem>
#include <span>
#include <vector>
#include "orbis/core/module.h"

namespace Gow3 {
struct Config;

struct MemoryPatch {
    u64 rva{};
    std::vector<u8> expected;
    std::vector<u8> replacement;
};
class MemoryPatcher {
public:
    explicit MemoryPatcher(Core::Module& module) : module(module) {}
    void Apply(std::span<const MemoryPatch> patches);
private:
    Core::Module& module;
};
// Startup EBOOT patches for native save capacity and configured compatibility settings.
void ApplyGamePatches(Core::Module& eboot, const Config& config);
// The 4K cinematics option has something to play: EXEC/CINEMATICS/4K holds at least one .BSF video (logged once). Without one
// the option changes nothing, not even the decoder's limits.
bool Cinematics4KAvailable();
// The file holds version 1.02's code (European and American) where the patches go: checked before the window opens.
bool IsSupportedEboot(const std::filesystem::path& path);
}
