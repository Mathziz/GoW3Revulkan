// SPDX-License-Identifier: GPL-2.0-or-later
// Draws the image to present into its area of the swapchain, with the VideoOut gamma.
#version 450
#extension GL_GOOGLE_include_directive : require
layout(constant_id = 0) const bool lanczos = false;  // FSR 1: Catmull-Rom up to a 1.10 reduction, Lanczos past it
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

// Catmull-Rom (a = -0.5) in five bilinear fetches: the two middle texels of each axis share one fetch, and the four corner
// fetches of the 4x4 support are dropped. The sum of the weights kept is 1 - (1 - w12.x)(1 - w12.y), in [0.984, 1].
// The kernel spans source texels: unlike the Lanczos below, it is not widened by the reduction.
vec3 catmull5(vec2 size) {
    vec2 pos = uv * size;
    vec2 base = floor(pos - 0.5) + 0.5;
    vec2 f = pos - base;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (1.5 * f - 2.5);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (0.5 * f - 0.5);
    vec2 w12 = w1 + w2;
    vec2 t0 = (base - 1.0) / size, t12 = (base + w2 / w12) / size, t3 = (base + 2.0) / size;
    vec3 sum = texture(game, t12).rgb * (w12.x * w12.y);
    sum += texture(game, vec2(t0.x, t12.y)).rgb * (w0.x * w12.y);
    sum += texture(game, vec2(t3.x, t12.y)).rgb * (w3.x * w12.y);
    sum += texture(game, vec2(t12.x, t0.y)).rgb * (w12.x * w0.y);
    sum += texture(game, vec2(t12.x, t3.y)).rgb * (w12.x * w3.y);
    return sum / (w12.x * w12.y + (w0.x + w3.x) * w12.y + w12.x * (w0.y + w3.y));
}

vec3 filtered() {
    ivec2 size = textureSize(game, 0);
    vec2 ratio = max(fwidth(uv) * vec2(size), vec2(1.0));
    if (!lanczos || max(ratio.x, ratio.y) <= 1.0001) return texture(game, uv).rgb;
    if (max(ratio.x, ratio.y) <= 1.10) return catmull5(vec2(size));
    vec2 pos = uv * vec2(size) - 0.5;
    // Only the texels closer than 2 * ratio to pos: weight() is 0 from |x| = 2 on.
    ivec2 first = ivec2(floor(pos - 2.0 * ratio)) + 1;
    ivec2 last = ivec2(ceil(pos + 2.0 * ratio)) - 1;
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int y = first.y; y <= last.y; ++y) {
        float wy = weight((float(y) - pos.y) / ratio.y);
        for (int x = first.x; x <= last.x; ++x) {
            float w = wy * weight((float(x) - pos.x) / ratio.x);
            sum += texelFetch(game, clamp(ivec2(x, y), ivec2(0), size - 1), 0).rgb * w;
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
