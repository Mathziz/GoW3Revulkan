; SPDX-License-Identifier: GPL-2.0-or-later
section .rodata align=8
global gow3_splash_size:data hidden
global gow3_splash_bytes:data hidden
gow3_splash_size: dq end_image - gow3_splash_bytes
gow3_splash_bytes: incbin "assets/splash_bg.jpg"
end_image:
section .note.GNU-stack noalloc noexec nowrite progbits
