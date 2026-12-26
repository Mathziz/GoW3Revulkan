// SPDX-License-Identifier: GPL-2.0-or-later
// Draws the image to present into its area of the swapchain, with the VideoOut gamma.
#version 450
#extension GL_GOOGLE_include_directive : require
layout(constant_id = 0) const bool lanczos = false;  // FSR 1: a smaller area is resampled with Lanczos
layout(push_constant) uniform Output {
    float gamma;
    float stops;  // RCAS attenuation, as in rcas.comp; below 0: no RCAS. Only for an area of the image's size.
};
layout(set = 0, binding = 0) uniform sampler2D game;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
#define A_GPU 1
#define A_GLSL 1
#include "fsr/ffx_a.h"
#define FSR_RCAS_F 1
AF4 FsrRcasLoadF(ASU2 p) { return texelFetch(game, clamp(p, ASU2(0), textureSize(game, 0) - 1), 0); }
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}
#include "fsr/ffx_fsr1.h"

float weight(float x) {
    x = abs(x);
    if (x < 0.00001) return 1.0;
    if (x >= 2.0) return 0.0;
    float p = 3.141592653589793 * x;
    return sin(p) * sin(p * 0.5) / (p * p * 0.5);
}

vec3 filtered() {
    ivec2 size = textureSize(game, 0);
    vec2 ratio = max(fwidth(uv) * vec2(size), vec2(1.0));
    if (!lanczos || max(ratio.x, ratio.y) <= 1.0001) return texture(game, uv).rgb;
    vec2 pos = uv * vec2(size) - 0.5;
    ivec2 center = ivec2(floor(pos));
    ivec2 radius = ivec2(ceil(2.0 * ratio));
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int y = -radius.y; y <= radius.y; ++y) {
        float wy = weight((float(center.y + y) - pos.y) / ratio.y);
        for (int x = -radius.x; x <= radius.x; ++x) {
            float w = wy * weight((float(center.x + x) - pos.x) / ratio.x);
            sum += texelFetch(game, clamp(center + ivec2(x, y), ivec2(0), size - 1), 0).rgb * w;
            total += w;
        }
    }
    return sum / total;
}

void main() {
    vec3 c;
    if (stops >= 0.0) {
        AU4 con;
        FsrRcasCon(con, stops);
        FsrRcasF(c.r, c.g, c.b, AU2(uv * vec2(textureSize(game, 0))), con);
        c = roundEven(clamp(c, 0.0, 1.0) * 255.0) / 255.0;  // as rcas.comp's RGBA8 image holds it
    } else {
        c = filtered();
    }
    color = vec4(pow(max(c, 0.0), vec3(gamma)), 1.0);
}
