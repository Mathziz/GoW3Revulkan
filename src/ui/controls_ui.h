// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "main/config.h"

namespace Gow3::ControlsUi {
// The boot configuration the screen's options start from; before the game runs.
void Configure(const Config& config);
// Opens the options screen over the game (any thread); false when it is already up. The pad and the keyboard belong to it
// until it is closed.
bool Open();
}
