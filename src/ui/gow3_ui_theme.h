// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <imgui.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <initializer_list>
#include <vector>
#include "ui/imgui_core.h"
#include "ui/translation.h"

namespace Gow3::UI {

inline ImFont* g_font_cinzel = nullptr;
inline ImFont* g_font_cinzel_dec = nullptr;
inline ImFont* g_font_body = nullptr;
inline ImFont* g_font_pad = nullptr;

namespace Theme {
    // The one palette of the port's own screens (shader build, F1, save dialog, toasts): dark stone, aged gold and Spartan
    // crimson, as in the game's menus.
    constexpr ImU32 Basalt          = IM_COL32(14, 13, 12, 255);         // #0e0d0c screen background
    constexpr ImU32 WindowBg        = IM_COL32(20, 18, 16, 240);         // #141210 at 0.94: windows and modals
    constexpr ImU32 Surface         = IM_COL32(30, 27, 24, 255);         // #1e1b18 buttons and inputs at rest
    constexpr ImU32 SurfaceHover    = IM_COL32(42, 37, 32, 255);         // #2a2520
    constexpr ImU32 SurfaceActive   = IM_COL32(53, 46, 39, 255);         // #352e27

    constexpr ImU32 Border          = IM_COL32(140, 109, 70, 255);       // #8c6d46 main 1 px borders
    constexpr ImU32 Divider         = IM_COL32(89, 69, 44, 255);         // #59452c inner separators

    constexpr ImU32 Crimson         = IM_COL32(143, 29, 29, 255);        // #8f1d1d selection and progress base
    constexpr ImU32 CrimsonHover    = IM_COL32(181, 38, 38, 255);        // #b52626 hover and active fill
    constexpr ImU32 Highlight       = IM_COL32(200, 162, 106, 255);      // #c8a26a edge of a selection or a fill
    constexpr ImU32 HighlightVein   = IM_COL32(200, 162, 106, 14);       // 5.5% opacity marble vein

    constexpr ImU32 Text            = IM_COL32(234, 226, 211, 255);      // #eae2d3
    constexpr ImU32 TextSecondary   = IM_COL32(163, 152, 135, 255);      // #a39887
    constexpr ImU32 TextDisabled    = IM_COL32(110, 101, 89, 255);       // #6e6559

    constexpr ImU32 PS4Blue         = IM_COL32(93, 151, 245, 255);        // #5d97f5 Cross
    constexpr ImU32 PS4Red          = IM_COL32(242, 90, 90, 255);         // #f25a5a Circle
    constexpr ImU32 PS4Pink         = IM_COL32(226, 140, 190, 255);       // #e28cbe Square
    constexpr ImU32 PS4Green        = IM_COL32(94, 204, 160, 255);        // #5eCCa0 Triangle
    constexpr ImU32 PS4BtnBg        = IM_COL32(21, 21, 26, 255);          // #15151a
    constexpr ImU32 PS4BtnBorder    = IM_COL32(54, 54, 68, 255);          // #363644

    // ImGui's own widgets in the same palette, with square corners and 1 px borders like carved stone.
    inline void Apply(ImGuiStyle& style) {
        const auto color = [](ImU32 value) { return ImGui::ColorConvertU32ToFloat4(value); };
        ImVec4* c = style.Colors;
        c[ImGuiCol_Text] = color(Text);
        c[ImGuiCol_TextDisabled] = color(TextDisabled);
        c[ImGuiCol_WindowBg] = color(WindowBg);
        c[ImGuiCol_ChildBg] = color(0);
        c[ImGuiCol_PopupBg] = color(WindowBg);
        c[ImGuiCol_Border] = color(Border);
        c[ImGuiCol_BorderShadow] = color(0);
        c[ImGuiCol_FrameBg] = color(Surface);
        c[ImGuiCol_FrameBgHovered] = color(SurfaceHover);
        c[ImGuiCol_FrameBgActive] = color(SurfaceActive);
        c[ImGuiCol_TitleBg] = color(Surface);
        c[ImGuiCol_TitleBgActive] = color(SurfaceHover);
        c[ImGuiCol_TitleBgCollapsed] = color(Surface);
        c[ImGuiCol_MenuBarBg] = color(Surface);
        c[ImGuiCol_ScrollbarBg] = color(Basalt);
        c[ImGuiCol_ScrollbarGrab] = color(Border);
        c[ImGuiCol_ScrollbarGrabHovered] = color(Highlight);
        c[ImGuiCol_ScrollbarGrabActive] = color(Highlight);
        c[ImGuiCol_CheckMark] = color(Highlight);
        c[ImGuiCol_CheckboxSelectedBg] = color(Crimson);
        c[ImGuiCol_SliderGrab] = color(Crimson);
        c[ImGuiCol_SliderGrabActive] = color(CrimsonHover);
        c[ImGuiCol_Button] = color(Surface);
        c[ImGuiCol_ButtonHovered] = color(SurfaceHover);
        c[ImGuiCol_ButtonActive] = color(SurfaceActive);
        c[ImGuiCol_Header] = color(Crimson);
        c[ImGuiCol_HeaderHovered] = color(CrimsonHover);
        c[ImGuiCol_HeaderActive] = color(CrimsonHover);
        c[ImGuiCol_Separator] = color(Divider);
        c[ImGuiCol_SeparatorHovered] = color(Border);
        c[ImGuiCol_SeparatorActive] = color(Highlight);
        c[ImGuiCol_ResizeGrip] = color(Divider);
        c[ImGuiCol_ResizeGripHovered] = color(Border);
        c[ImGuiCol_ResizeGripActive] = color(Highlight);
        c[ImGuiCol_InputTextCursor] = color(Text);
        c[ImGuiCol_TabHovered] = color(CrimsonHover);
        c[ImGuiCol_Tab] = color(Surface);
        c[ImGuiCol_TabSelected] = color(Crimson);
        c[ImGuiCol_TabSelectedOverline] = color(Highlight);
        c[ImGuiCol_TabDimmed] = color(Surface);
        c[ImGuiCol_TabDimmedSelected] = color(SurfaceHover);
        c[ImGuiCol_TabDimmedSelectedOverline] = color(Border);
        c[ImGuiCol_DockingPreview] = color(Crimson);
        c[ImGuiCol_DockingEmptyBg] = color(Basalt);
        c[ImGuiCol_PlotLines] = color(Highlight);
        c[ImGuiCol_PlotLinesHovered] = color(CrimsonHover);
        c[ImGuiCol_PlotHistogram] = color(Crimson);
        c[ImGuiCol_PlotHistogramHovered] = color(CrimsonHover);
        c[ImGuiCol_TableHeaderBg] = color(Surface);
        c[ImGuiCol_TableBorderStrong] = color(Border);
        c[ImGuiCol_TableBorderLight] = color(Divider);
        c[ImGuiCol_TableRowBg] = color(0);
        c[ImGuiCol_TableRowBgAlt] = color(Surface);
        c[ImGuiCol_TextLink] = color(Highlight);
        c[ImGuiCol_TextSelectedBg] = color(Crimson);
        c[ImGuiCol_TreeLines] = color(Divider);
        c[ImGuiCol_DragDropTarget] = color(Highlight);
        c[ImGuiCol_DragDropTargetBg] = color(Surface);
        c[ImGuiCol_UnsavedMarker] = color(Highlight);
        c[ImGuiCol_NavCursor] = color(Highlight);
        c[ImGuiCol_NavWindowingHighlight] = color(Text);
        c[ImGuiCol_NavWindowingDimBg] = color(IM_COL32(14, 13, 12, 160));
        c[ImGuiCol_ModalWindowDimBg] = color(IM_COL32(14, 13, 12, 160));
        style.WindowRounding = style.ChildRounding = style.PopupRounding = style.FrameRounding = 0.0f;
        style.ScrollbarRounding = style.GrabRounding = style.TabRounding = 0.0f;
        style.WindowBorderSize = style.ChildBorderSize = style.PopupBorderSize = style.FrameBorderSize = 1.0f;
    }
}

// Draw true continuous Greek meander ribbon (uniform spacing, zero overlap, zero gaps)
inline void DrawGreekMeander(ImDrawList* list, ImVec2 pos, float width, float height, ImU32 color = Theme::Highlight, float thickness = 1.8f) {
    if (width <= 0.0f || height <= 0.0f) return;
    const float S = height / 4.0f;
    const float unit_w = 5.0f * S;
    const int count = std::max(1, static_cast<int>(width / unit_w));
    const float total_w = count * unit_w;
    const float x_start = pos.x + (width - total_w) * 0.5f;

    std::vector<ImVec2> pts;
    pts.reserve(count * 9 + 2);

    for (int i = 0; i < count; ++i) {
        const float x = x_start + i * unit_w;
        const float y_bot = pos.y + height;
        const float y_top = pos.y;
        const float y_mid_bot = pos.y + 3.0f * S;
        const float y_mid_top = pos.y + 1.5f * S;

        if (i == 0) {
            pts.push_back({x, y_bot});
        }
        pts.push_back({x + S, y_bot});
        pts.push_back({x + S, y_top});
        pts.push_back({x + 4.0f * S, y_top});
        pts.push_back({x + 4.0f * S, y_mid_bot});
        pts.push_back({x + 2.0f * S, y_mid_bot});
        pts.push_back({x + 2.0f * S, y_mid_top});
        pts.push_back({x + 3.0f * S, y_mid_top});
        pts.push_back({x + 3.0f * S, y_bot});
        pts.push_back({x + 5.0f * S, y_bot});
    }

    if (pts.size() > 1) {
        list->AddPolyline(pts.data(), static_cast<int>(pts.size()), color, 0, thickness);
    }
}

inline void DrawSoftGlow(ImDrawList* list, ImVec2 center, float radius, ImU32 rgb, float opacity) {
    constexpr int segments = 48, rings = 10;
    const ImVec2 uv = ImGui::GetIO().Fonts->TexUvWhitePixel;
    list->PrimReserve(segments * (rings * 6 - 3), 1 + segments * rings);
    const ImDrawIdx base = static_cast<ImDrawIdx>(list->_VtxCurrentIdx);
    list->PrimWriteVtx(center, uv, rgb | (static_cast<ImU32>(opacity) << IM_COL32_A_SHIFT));
    for (int ring = 1; ring <= rings; ++ring) {
        const float t = static_cast<float>(ring) / rings;
        const float falloff = (1.0f - t * t) * (1.0f - t * t);
        const ImU32 color = rgb | (static_cast<ImU32>(opacity * falloff) << IM_COL32_A_SHIFT);
        for (int i = 0; i < segments; ++i) {
            const float angle = 6.28318530718f * i / segments;
            list->PrimWriteVtx({center.x + radius * t * std::cos(angle),
                                center.y + radius * t * std::sin(angle)}, uv, color);
        }
    }
    for (int i = 0; i < segments; ++i) {
        list->PrimWriteIdx(base);
        list->PrimWriteIdx(base + 1 + i);
        list->PrimWriteIdx(base + 1 + (i + 1) % segments);
    }
    for (int ring = 1; ring < rings; ++ring) {
        const int inner = 1 + (ring - 1) * segments, outer = inner + segments;
        for (int i = 0; i < segments; ++i) {
            const int next = (i + 1) % segments;
            list->PrimWriteIdx(base + inner + i); list->PrimWriteIdx(base + outer + i); list->PrimWriteIdx(base + outer + next);
            list->PrimWriteIdx(base + inner + i); list->PrimWriteIdx(base + outer + next); list->PrimWriteIdx(base + inner + next);
        }
    }
}

inline void DrawOmegaSymbol(ImDrawList* list, ImVec2 center, float radius, ImU32 color = Theme::Highlight, float pulse = 0.5f, bool with_glow = true) {
    if (radius <= 0.0f) return;

    if (with_glow) {
        const float p = std::clamp(pulse, 0.0f, 1.0f);
        DrawSoftGlow(list, center, radius * 1.45f, IM_COL32(201, 130, 65, 0), 28.0f + 8.0f * p);
    }

    // Render the authentic Cinzel Decorative Omega glyph
    const float font_size = radius * 2.2f;
    ImFont* font = g_font_cinzel_dec ? g_font_cinzel_dec : (g_font_cinzel ? g_font_cinzel : ImGui::GetFont());

    const char* omega_str = "\xCE\xA9"; // UTF-8 Greek Omega (U+03A9)
    const ImVec2 text_size = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, omega_str);
    const ImVec2 text_pos{center.x - text_size.x * 0.5f, center.y - text_size.y * 0.5f};

    // Soft subtle shadow
    list->AddText(font, font_size, {text_pos.x + 1.0f, text_pos.y + 1.5f}, IM_COL32(0, 0, 0, 220), omega_str);
    // Golden Omega
    list->AddText(font, font_size, text_pos, color, omega_str);
}

enum class PS4Symbol { Cross, Circle, Square, Triangle };

inline void DrawPadFaceButton(ImDrawList* list, ImVec2 center, float radius, PS4Symbol symbol) {
    // Outer disc
    list->AddCircleFilled(center, radius, Theme::PS4BtnBg, 32);
    // Outer border
    list->AddCircle(center, radius, Theme::PS4BtnBorder, 32, 1.5f);
    // Subtle inner bevel
    list->AddCircle(center, radius - 1.2f, IM_COL32(255, 255, 255, 22), 32, 1.0f);

    const float d = radius * 0.44f;
    if (!ImGui::Core::PlayStationPrompts()) {
        const float scale = radius * 0.50f;
        const ImVec2 origin{std::round(center.x * 2) * 0.5f, std::round(center.y * 2) * 0.5f};
        const auto point = [&](float x, float y) { return origin + ImVec2{x * scale, y * scale}; };
        // Filled contours give the letters one continuous edge at their small in-game size.
        const auto fill = [&](ImU32 color, std::initializer_list<ImVec2> contour) {
            for (const auto p : contour) list->PathLineTo(point(p.x, p.y));
            list->PathFillConcave(color);
        };
        switch (symbol) {
        case PS4Symbol::Cross:
            fill(IM_COL32(123, 185, 100, 255), {{-0.21f, -1}, {0.21f, -1}, {0.98f, 1}, {0.57f, 1}, {0.40f, 0.54f},
                                               {-0.40f, 0.54f}, {-0.57f, 1}, {-0.98f, 1}});
            list->AddTriangleFilled(point(-0.27f, 0.18f), point(0, -0.53f), point(0.27f, 0.18f), Theme::PS4BtnBg);
            break;
        case PS4Symbol::Circle: {
            list->PathLineTo(point(-0.79f, -1));
            list->PathLineTo(point(0.06f, -1));
            list->PathBezierCubicCurveTo(point(0.50f, -1), point(0.74f, -0.81f), point(0.74f, -0.54f), 6);
            list->PathBezierCubicCurveTo(point(0.74f, -0.34f), point(0.63f, -0.17f), point(0.43f, -0.08f), 6);
            list->PathBezierCubicCurveTo(point(0.69f, -0.04f), point(0.85f, 0.15f), point(0.85f, 0.42f), 6);
            list->PathBezierCubicCurveTo(point(0.85f, 0.80f), point(0.57f, 1), point(0.09f, 1), 6);
            list->PathLineTo(point(-0.79f, 1));
            list->PathFillConcave(IM_COL32(221, 106, 109, 255));
            const auto counter = [&](float top, float bottom, float right) {
                list->PathLineTo(point(-0.39f, top));
                list->PathLineTo(point(0.03f, top));
                list->PathBezierCubicCurveTo(point(right, top), point(right, bottom), point(0.03f, bottom), 8);
                list->PathLineTo(point(-0.39f, bottom));
                list->PathFillConvex(Theme::PS4BtnBg);
            };
            counter(-0.68f, -0.20f, 0.50f);
            counter(0.12f, 0.68f, 0.63f);
            break;
        }
        case PS4Symbol::Square:
            fill(Theme::PS4Blue, {{-0.92f, -1}, {-0.45f, -1}, {0, -0.34f}, {0.45f, -1}, {0.92f, -1}, {0.24f, 0},
                                 {0.92f, 1}, {0.45f, 1}, {0, 0.34f}, {-0.45f, 1}, {-0.92f, 1}, {-0.24f, 0}});
            break;
        case PS4Symbol::Triangle:
            fill(IM_COL32(223, 186, 89, 255), {{-0.93f, -1}, {-0.47f, -1}, {0, -0.25f}, {0.47f, -1}, {0.93f, -1},
                                             {0.20f, 0.13f}, {0.20f, 1}, {-0.20f, 1}, {-0.20f, 0.13f}});
            break;
        }
    } else if (symbol == PS4Symbol::Cross) {
        list->AddLine({center.x - d, center.y - d}, {center.x + d, center.y + d}, Theme::PS4Blue, 2.6f);
        list->AddLine({center.x + d, center.y - d}, {center.x - d, center.y + d}, Theme::PS4Blue, 2.6f);
    } else if (symbol == PS4Symbol::Triangle) {
        list->AddTriangle({center.x, center.y - d * 1.15f}, {center.x + d * 1.1f, center.y + d * 0.85f}, {center.x - d * 1.1f, center.y + d * 0.85f}, Theme::PS4Green, 2.6f);
    } else if (symbol == PS4Symbol::Square) {
        list->AddRect({center.x - d, center.y - d}, {center.x + d, center.y + d}, Theme::PS4Pink, 0.0f, 0, 2.6f);
    } else {
        list->AddCircle(center, d, Theme::PS4Red, 24, 2.6f);
    }
}

// A keyboard key, drawn like the pad's buttons: a cap of height `h` over its darker side, as wide as its label needs (at
// least square, the label shrunk to fit `max_w`), or an arrow for an arrow key (`arrow` its direction).
inline float KeyCapWidth(const char* label, float h, ImFont* font) {
    return std::max(h, font->CalcTextSizeA(h * 0.46f, FLT_MAX, 0.0f, label).x + h * 0.62f);
}
inline void DrawKeyCap(ImDrawList* list, ImVec2 c, float h, const char* label, ImFont* font, float max_w = FLT_MAX, ImVec2 arrow = {}) {
    const bool arrowed = arrow.x != 0.0f || arrow.y != 0.0f;
    const float w = std::min(arrowed ? h : KeyCapWidth(label, h, font), max_w), side = h * 0.1f, round = h * 0.22f;
    const ImVec2 a{c.x - w * 0.5f, c.y - h * 0.5f}, b{c.x + w * 0.5f, c.y + h * 0.5f - side};
    list->AddRectFilled({a.x, a.y + side}, {b.x, b.y + side}, Theme::PS4BtnBorder, round);
    list->AddRectFilled(a, b, Theme::PS4BtnBg, round);
    list->AddRect(a, b, Theme::PS4BtnBorder, round, 0, 1.5f);
    list->AddRect(a + ImVec2{1.2f, 1.2f}, b - ImVec2{1.2f, 1.2f}, IM_COL32(255, 255, 255, 22), round, 0, 1.0f);
    const ImVec2 mid{c.x, (a.y + b.y) * 0.5f};
    if (arrowed) {
        const float half = h * 0.24f, head = h * 0.24f;
        const ImVec2 normal{-arrow.y, arrow.x}, tip = mid + arrow * half;
        list->AddLine(mid - arrow * half, tip - arrow * (head * 0.5f), Theme::Text, std::max(1.6f, h * 0.08f));
        list->AddTriangleFilled(tip, tip - arrow * head + normal * (head * 0.62f), tip - arrow * head - normal * (head * 0.62f), Theme::Text);
        return;
    }
    float size = h * 0.46f;
    ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, label);
    if (extent.x > w - h * 0.3f) size *= (w - h * 0.3f) / extent.x, extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, label);
    list->AddText(font, size, mid - extent * 0.5f, Theme::Text, label);
}

// A mouse of height `h` with `button` lit (ImGuiMouseButton: left, right, middle; 3 the side button nearer the wrist).
inline void DrawMouseGlyph(ImDrawList* list, ImVec2 c, float h, int button) {
    const float w = h * 0.66f, r = w * 0.5f, split = c.y - h * 0.08f, line = std::max(1.2f, h * 0.05f);
    const ImVec2 a{c.x - w * 0.5f, c.y - h * 0.5f}, b{c.x + w * 0.5f, c.y + h * 0.5f};
    if (button == 3) list->AddRectFilled({a.x - w * 0.12f, c.y - h * 0.02f}, {a.x + 1.0f, c.y + h * 0.2f}, Theme::Text, w * 0.05f);
    list->AddRectFilled(a, b, Theme::PS4BtnBg, r);
    if (button == 0) list->AddRectFilled(a, {c.x, split}, Theme::Text, r, ImDrawFlags_RoundCornersTopLeft);
    if (button == 1) list->AddRectFilled({c.x, a.y}, {b.x, split}, Theme::Text, r, ImDrawFlags_RoundCornersTopRight);
    list->AddRect(a, b, Theme::PS4BtnBorder, r, 0, 1.5f);
    list->AddLine({a.x, split}, {b.x, split}, Theme::PS4BtnBorder, line);
    list->AddLine({c.x, a.y}, {c.x, split}, Theme::PS4BtnBorder, line);
    const ImVec2 wa{c.x - w * 0.1f, a.y + h * 0.12f}, wb{c.x + w * 0.1f, a.y + h * 0.3f};  // the wheel
    list->AddRectFilled(wa, wb, button == 2 ? Theme::Text : Theme::PS4BtnBg, w * 0.1f);
    list->AddRect(wa, wb, button == 2 ? Theme::Text : Theme::Border, w * 0.1f, 0, line);
}

// A prompt: the gamepad button of radius `radius`, or with the keyboard and mouse the key that does the same in every
// screen (Enter, Escape, Delete, Insert), then its label. Laid out from its left edge, centered on `y`.
inline const char* KeyOf(PS4Symbol symbol) {
    return Tr(symbol == PS4Symbol::Cross ? "ENTER" : symbol == PS4Symbol::Circle ? "ESC" : symbol == PS4Symbol::Square ? "DEL" : "INS");
}
inline float HintGlyphWidth(PS4Symbol symbol, float radius, ImFont* font) {
    return ImGui::Core::GamepadPrompts() ? radius * 2.0f : KeyCapWidth(KeyOf(symbol), radius * 1.7f, font);
}
inline float HintWidth(PS4Symbol symbol, float radius, const char* label, ImFont* font, float size) {
    return HintGlyphWidth(symbol, radius, font) + (label && *label ? size * 0.55f + font->CalcTextSizeA(size, FLT_MAX, 0.0f, label).x : 0.0f);
}
inline void DrawHint(ImDrawList* list, float left, float y, float radius, PS4Symbol symbol, const char* label, ImFont* font, float size, ImU32 color = Theme::Text) {
    const bool gamepad = ImGui::Core::GamepadPrompts();
    const float w = gamepad ? radius * 2.0f : KeyCapWidth(KeyOf(symbol), radius * 1.7f, font);
    if (gamepad) DrawPadFaceButton(list, {left + radius, y}, radius, symbol);
    else DrawKeyCap(list, {left + w * 0.5f, y}, radius * 1.7f, KeyOf(symbol), font);
    if (label && *label) list->AddText(font, size, {left + w + size * 0.55f, y - size * 0.55f}, color, label);
}

inline ImU32 Fade(ImU32 color, float alpha) {
    return (color & ~IM_COL32_A_MASK) | (static_cast<ImU32>(static_cast<float>(color >> IM_COL32_A_SHIFT) * std::clamp(alpha, 0.0f, 1.0f)) << IM_COL32_A_SHIFT);
}

// The card of a list row: a resting basalt slab that becomes the crimson focused card as t goes from 0 to 1.
inline void DrawFocusCard(ImDrawList* draw, ImVec2 min, ImVec2 max, float t) {
    draw->AddRectFilled(min, max, Fade(Theme::Surface, 1.0f - t));
    draw->AddRect(min, max, Fade(Theme::Divider, 1.0f - t), 0.0f, 0, 1.0f);
    draw->AddLine({min.x + 1.0f, min.y + 1.5f}, {min.x + 1.0f, max.y - 1.5f}, Fade(Theme::Border, 1.0f - t), 2.5f);
    if (t <= 0.0f) return;
    draw->AddRectFilledMultiColor(min, max, Fade(Theme::CrimsonHover, t), Fade(Theme::Crimson, t), Fade(Theme::Crimson, t),
                                  Fade(Theme::CrimsonHover, t));
    draw->AddRect(min, max, Fade(Theme::Highlight, t), 0.0f, 0, 1.8f);
    draw->AddLine({min.x + 1.0f, min.y + 1.5f}, {min.x + 1.0f, max.y - 1.5f}, Fade(Theme::Text, t), 4.5f);
    draw->AddRect(min - ImVec2{2, 2}, max + ImVec2{2, 2}, Fade(Theme::CrimsonHover, 0.3f * t), 0.0f, 0, 2.0f);
}

// The other controller inputs, drawn like the face buttons. `h` is the height; the shoulder, options and touchpad buttons are
// wider than the round ones.
enum class PadGlyph { Cross, Circle, Square, Triangle, L1, R1, L2, R2, L3, R3, Options, Touchpad,
                      DpadUp, DpadDown, DpadLeft, DpadRight, StickUp, StickDown, StickLeft, StickRight };

inline float PadGlyphWidth(PadGlyph glyph, float h) {
    switch (glyph) {
    case PadGlyph::L1: case PadGlyph::R1: case PadGlyph::L2: case PadGlyph::R2: return h * 1.9f;
    case PadGlyph::Options: return h * 1.5f;
    case PadGlyph::Touchpad: return h * 2.1f;
    default: return h;
    }
}

inline void DrawPadGlyph(ImDrawList* list, ImVec2 c, float h, PadGlyph glyph) {
    const float r = h * 0.5f;
    const bool ps = ImGui::Core::PlayStationPrompts();
    const auto label = [&](const char* text, float size) {
        // These labels have two characters. Center their ink bounds instead of the font's line box.
        auto* baked = g_font_pad->GetFontBaked(size);
        const ImFontGlyph first = *baked->FindGlyph(text[0]);
        const auto* second = baked->FindGlyph(text[1]);
        const ImVec2 min{std::min(first.X0, first.AdvanceX + second->X0), std::min(first.Y0, second->Y0)};
        const ImVec2 max{std::max(first.X1, first.AdvanceX + second->X1), std::max(first.Y1, second->Y1)};
        const ImVec2 origin = c - (min + max) * (0.5f * size / baked->Size);
        list->AddText(g_font_pad, size, {std::round(origin.x), std::round(origin.y)}, Theme::Text, text);
    };
    const auto body = [&](float w, float height) { // the rounded button body
        const ImVec2 a{c.x - w * 0.5f, c.y - height * 0.5f}, b{c.x + w * 0.5f, c.y + height * 0.5f};
        list->AddRectFilled(a, b, Theme::PS4BtnBg, height * 0.4f);
        list->AddRect(a, b, Theme::PS4BtnBorder, height * 0.4f, 0, 1.5f);
        list->AddRect(a + ImVec2{1.2f, 1.2f}, b - ImVec2{1.2f, 1.2f}, IM_COL32(255, 255, 255, 22), height * 0.4f, 0, 1.0f);
        return a;
    };
    const auto triangle = [&](ImVec2 dir, float tip, float base, float half) { // points along dir
        const ImVec2 side{-dir.y, dir.x};
        list->AddTriangleFilled(c + dir * tip, c + dir * base + side * half, c + dir * base - side * half, Theme::Text);
    };
    const float line = std::max(1.5f, h * 0.07f);
    switch (glyph) {
    case PadGlyph::Cross: return DrawPadFaceButton(list, c, r, PS4Symbol::Cross);
    case PadGlyph::Circle: return DrawPadFaceButton(list, c, r, PS4Symbol::Circle);
    case PadGlyph::Square: return DrawPadFaceButton(list, c, r, PS4Symbol::Square);
    case PadGlyph::Triangle: return DrawPadFaceButton(list, c, r, PS4Symbol::Triangle);
    case PadGlyph::L1: case PadGlyph::R1: case PadGlyph::L2: case PadGlyph::R2: {
        constexpr const char* names[][4]{{"LB", "RB", "LT", "RT"}, {"L1", "R1", "L2", "R2"}};
        body(h * 1.9f, h * 0.72f);
        return label(names[ps][int(glyph) - int(PadGlyph::L1)], h * 0.5f);
    }
    case PadGlyph::L3: case PadGlyph::R3: {
        constexpr const char* names[][2]{{"LS", "RS"}, {"L3", "R3"}};
        list->AddCircleFilled(c, r, Theme::PS4BtnBg, 32);
        list->AddCircle(c, r, Theme::PS4BtnBorder, 32, 1.5f);
        return label(names[ps][glyph == PadGlyph::R3], h * 0.46f);
    }
    case PadGlyph::Options:
        body(h * 1.5f, h * 0.64f);
        for (int k = -1; k <= 1; ++k) list->AddLine({c.x - h * 0.22f, c.y + k * h * 0.13f}, {c.x + h * 0.22f, c.y + k * h * 0.13f}, Theme::Text, line);
        return;
    case PadGlyph::Touchpad: {
        const ImVec2 a = body(h * 2.1f, h * 0.82f);
        if (ps) {
            list->AddLine({c.x - h * 0.5f, a.y + h * 0.2f}, {c.x + h * 0.5f, a.y + h * 0.2f}, Theme::TextSecondary, line);
        } else {
            const ImVec2 half{h * 0.19f, h * 0.14f}, offset{h * 0.10f, h * 0.07f};
            list->AddRect(c - offset - half, c - offset + half, Theme::Text, 0.0f, 0, line);
            list->AddRectFilled(c + offset - half, c + offset + half, Theme::PS4BtnBg);
            list->AddRect(c + offset - half, c + offset + half, Theme::Text, 0.0f, 0, line);
        }
        return;
    }
    case PadGlyph::DpadUp: case PadGlyph::DpadDown: case PadGlyph::DpadLeft: case PadGlyph::DpadRight: {
        const float arm = h * 0.36f;
        for (const auto [grow, color] : {std::pair{1.4f, Theme::PS4BtnBorder}, std::pair{0.0f, Theme::PS4BtnBg}}) { // outline, then fill
            list->AddRectFilled({c.x - r - grow, c.y - arm * 0.5f - grow}, {c.x + r + grow, c.y + arm * 0.5f + grow}, color, 2.0f);
            list->AddRectFilled({c.x - arm * 0.5f - grow, c.y - r - grow}, {c.x + arm * 0.5f + grow, c.y + r + grow}, color, 2.0f);
        }
        const ImVec2 dir = glyph == PadGlyph::DpadUp ? ImVec2{0, -1} : glyph == PadGlyph::DpadDown ? ImVec2{0, 1} : glyph == PadGlyph::DpadLeft ? ImVec2{-1, 0} : ImVec2{1, 0};
        return triangle(dir, r * 0.82f, r * 0.42f, arm * 0.3f);
    }
    default: { // the stick pushed in a direction
        const ImVec2 dir = glyph == PadGlyph::StickUp ? ImVec2{0, -1} : glyph == PadGlyph::StickDown ? ImVec2{0, 1} : glyph == PadGlyph::StickLeft ? ImVec2{-1, 0} : ImVec2{1, 0};
        list->AddCircleFilled(c, r, Theme::PS4BtnBg, 32);
        list->AddCircle(c, r, Theme::PS4BtnBorder, 32, 1.5f);
        list->AddCircle(c - dir * (r * 0.12f), r * 0.42f, Theme::PS4BtnBorder, 24, 1.5f);
        return triangle(dir, r * 0.86f, r * 0.58f, r * 0.2f);
    }
    }
}

// Draw refined dark basalt background with warm crimson radial underglow and subtle golden marble veins
inline void DrawBasaltBackground(ImDrawList* list, ImVec2 pos, ImVec2 size) {
    // 1. Base Obsidian
    list->AddRectFilled(pos, pos + size, Theme::Basalt);

    // 2. Radial Crimson Underglow
    const ImVec2 center{pos.x + size.x * 0.35f, pos.y + size.y * 0.45f};
    DrawSoftGlow(list, center, std::max(size.x, size.y) * 0.48f, Theme::Crimson & ~IM_COL32_A_MASK, 30.0f);

    // 3. Subtle Golden Veins
    // Drawn every frame of the startup screen: the points stay on the stack.
    auto draw_vein = [&](std::initializer_list<ImVec2> pts) {
        if (pts.size() > 1) {
            list->AddPolyline(pts.begin(), static_cast<int>(pts.size()), Theme::HighlightVein, 0, 1.3f);
        }
    };

    const float W = size.x, H = size.y;
    draw_vein({
        {pos.x + 0.025f * W, pos.y + 0.88f * H},
        {pos.x + 0.180f * W, pos.y + 0.72f * H},
        {pos.x + 0.350f * W, pos.y + 0.66f * H},
        {pos.x + 0.630f * W, pos.y + 0.50f * H},
        {pos.x + 0.960f * W, pos.y + 0.30f * H}
    });

    draw_vein({
        {pos.x + 0.350f * W, pos.y + 0.66f * H},
        {pos.x + 0.430f * W, pos.y + 0.80f * H},
        {pos.x + 0.580f * W, pos.y + 0.91f * H}
    });

    draw_vein({
        {pos.x + 0.630f * W, pos.y + 0.50f * H},
        {pos.x + 0.710f * W, pos.y + 0.25f * H},
        {pos.x + 0.880f * W, pos.y + 0.12f * H}
    });

    draw_vein({
        {pos.x + 0.110f * W, pos.y + 0.33f * H},
        {pos.x + 0.300f * W, pos.y + 0.36f * H},
        {pos.x + 0.430f * W, pos.y + 0.19f * H}
    });
}

} // namespace Gow3::UI
