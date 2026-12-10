// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <string>

#include "main/config.h"
#include "orbis/common/types.h"

// The options the menus change, apart from how each menu draws them.
namespace Gow3::Settings {
// The page the pause options' PC Settings row opens, drawn with the game's own list (src/patches/hooks.cpp). Row 0 picks
// the category, the rows below are its options. Only the game's script thread calls these.
namespace Page {
inline constexpr u32 kRows = 8;
// The boot configuration; before the game runs.
void Configure(const Config& config);
// The options start from the boot configuration; the boot options change only when the options were opened from the title.
void Enter(bool from_title);
// From the title, a changed boot option restarts the game with it.
void Leave();
bool Selectable(u32 row);
// Empty past the category's options.
std::string Label(u32 row);
std::string Value(u32 row);
// `cycle`: Cross walks a percentage around instead of stopping at 100%. The options that apply at once are saved here.
void Step(u32 row, bool forward, bool cycle);
} // namespace Page
} // namespace Gow3::Settings
