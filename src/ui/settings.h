// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <string>

#include "orbis/common/types.h"

namespace Gow3 {
struct Config;
}

// The options the menus change, apart from how each menu draws them.
namespace Gow3::Settings {
// The pages the pause options' Display, Graphics and Extras rows open, drawn with the game's own list (src/patches/title_menu_hooks.cpp).
// Display and Graphics list their options; Extras has the category in row 0 and its options below. Only the game's script
// thread calls these.
namespace Page {
inline constexpr u32 kRows = 8;
inline constexpr u32 kCount = 3;
// The boot configuration; before the game runs.
void Configure(const Config& config);
// The options start from the boot configuration; the boot options change only when the options were opened from the title.
void Enter(bool from_title, u32 page);
// From the title, a changed boot option restarts the game with it.
void Leave();
bool Selectable(u32 row);
// The row has no value to change: Cross opens the game's own brightness and screen position menu from the script.
bool IsLink(u32 row);
std::string Title();
// Empty past the page's options.
std::string Label(u32 row);
std::string Value(u32 row);
// `cycle`: Cross walks a percentage around instead of stopping at 100%. The options that apply at once are saved here.
void Step(u32 row, bool forward, bool cycle);
} // namespace Page
} // namespace Gow3::Settings
