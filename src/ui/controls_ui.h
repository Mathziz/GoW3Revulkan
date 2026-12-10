// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

namespace Gow3::ControlsUi {
// Opens the controls and tools screen over the game (any thread); false when it is already up. The pad and the keyboard
// belong to it until it is closed.
bool Open();
}
