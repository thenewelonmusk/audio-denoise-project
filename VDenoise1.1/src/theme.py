"""
src/theme.py - Custom Gradio Digital Audio Workstation (DAW) Theme.

Implements an Anti-AI-Slop studio rackmount aesthetic:
- Deep zinc/slate dark surfaces (#09090b, #18181b, #27272a)
- Emerald/cyan audio meter accents (#10b981, #06b6d4)
- High-contrast technical borders (#27272a, #3f3f46)
- Monospaced typography for telemetry metrics (JetBrains Mono / Space Grotesk)
- Zero generic purple/indigo gradients or glassmorphism blur
"""

from __future__ import annotations

from typing import Tuple

import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes


class AudioWorkstationTheme(Base):
    """
    Studio Hardware Rackmount Theme for Audio Processing Application.
    Subclasses gr.themes.Base with specialized dark zinc/emerald tokens.
    """

    def __init__(
        self,
        *,
        primary_hue: colors.Color | str = colors.emerald,
        secondary_hue: colors.Color | str = colors.cyan,
        neutral_hue: colors.Color | str = colors.zinc,
        spacing_size: sizes.Size | str = sizes.spacing_sm,
        radius_size: sizes.Size | str = sizes.radius_sm,
        text_size: sizes.Size | str = sizes.text_md,
        font: tuple[fonts.Font | str, ...] = (
            fonts.GoogleFont("Space Grotesk", weights=(400, 500, 600, 700)),
            "ui-sans-serif",
            "system-ui",
            "sans-serif",
        ),
        font_mono: tuple[fonts.Font | str, ...] = (
            fonts.GoogleFont("JetBrains Mono", weights=(400, 500, 700)),
            "Consolas",
            "ui-monospace",
            "monospace",
        ),
    ):
        super().__init__(
            primary_hue=primary_hue,
            secondary_hue=secondary_hue,
            neutral_hue=neutral_hue,
            spacing_size=spacing_size,
            radius_size=radius_size,
            text_size=text_size,
            font=font,
            font_mono=font_mono,
        )
        self.name = "audio_workstation_theme"

        super().set(
            # Page body & container surfaces (Matte Zinc Dark)
            body_background_fill="*neutral_950",
            body_background_fill_dark="*neutral_950",
            body_text_color="*neutral_200",
            body_text_color_dark="*neutral_200",
            background_fill_primary="*neutral_900",
            background_fill_primary_dark="*neutral_900",
            background_fill_secondary="*neutral_800",
            background_fill_secondary_dark="*neutral_800",
            border_color_primary="*neutral_800",
            border_color_primary_dark="*neutral_800",
            border_color_accent="*primary_500",
            border_color_accent_dark="*primary_500",

            # Blocks & Panels (Hardware Module Look)
            panel_background_fill="*neutral_900",
            panel_background_fill_dark="*neutral_900",
            panel_border_color="*neutral_800",
            panel_border_color_dark="*neutral_800",
            block_background_fill="*neutral_900",
            block_background_fill_dark="*neutral_900",
            block_border_color="*neutral_800",
            block_border_color_dark="*neutral_800",
            block_border_width="1px",
            block_radius="*radius_sm",
            block_shadow="none",
            block_label_background_fill="*neutral_800",
            block_label_background_fill_dark="*neutral_800",
            block_label_border_color="*neutral_700",
            block_label_border_color_dark="*neutral_700",
            block_label_text_color="*neutral_300",
            block_label_text_color_dark="*neutral_300",
            block_title_text_color="*neutral_100",
            block_title_text_color_dark="*neutral_100",
            block_title_text_weight="600",

            # Primary Action Button (Studio Emerald Signal)
            button_primary_background_fill="*primary_600",
            button_primary_background_fill_dark="*primary_600",
            button_primary_background_fill_hover="*primary_500",
            button_primary_background_fill_hover_dark="*primary_500",
            button_primary_text_color="#ffffff",
            button_primary_text_color_dark="#ffffff",
            button_primary_border_color="*primary_500",
            button_primary_border_color_dark="*primary_500",

            # Secondary Action Button
            button_secondary_background_fill="*neutral_800",
            button_secondary_background_fill_dark="*neutral_800",
            button_secondary_background_fill_hover="*neutral_700",
            button_secondary_background_fill_hover_dark="*neutral_700",
            button_secondary_text_color="*neutral_200",
            button_secondary_text_color_dark="*neutral_200",
            button_secondary_border_color="*neutral_700",
            button_secondary_border_color_dark="*neutral_700",

            # Form Inputs & Audio Player Widgets
            input_background_fill="*neutral_900",
            input_background_fill_dark="*neutral_900",
            input_border_color="*neutral_700",
            input_border_color_dark="*neutral_700",
            input_border_color_focus="*primary_500",
            input_border_color_focus_dark="*primary_500",

            # Radio / Checkbox / Slider Hardware Controls
            slider_color="*primary_500",
            slider_color_dark="*primary_500",
            checkbox_label_background_fill="*neutral_900",
            checkbox_label_background_fill_dark="*neutral_900",
            checkbox_label_background_fill_hover="*neutral_800",
            checkbox_label_background_fill_hover_dark="*neutral_800",
            checkbox_label_background_fill_selected="*primary_950",
            checkbox_label_background_fill_selected_dark="*primary_950",
            checkbox_label_border_color="*neutral_700",
            checkbox_label_border_color_dark="*neutral_700",
            checkbox_label_border_color_selected="*primary_500",
            checkbox_label_border_color_selected_dark="*primary_500",
            checkbox_label_text_color="*neutral_300",
            checkbox_label_text_color_dark="*neutral_300",
            checkbox_label_text_color_selected="*primary_300",
            checkbox_label_text_color_selected_dark="*primary_300",
            checkbox_background_color_selected="*primary_500",
            checkbox_background_color_selected_dark="*primary_500",
            checkbox_border_color_selected="*primary_500",
            checkbox_border_color_selected_dark="*primary_500",

            # Tabs styling
            color_accent_soft="*neutral_800",
            color_accent_soft_dark="*neutral_800",
        )


DAW_CUSTOM_CSS = """
/* Anti-AI-Slop DAW Workstation Styling — Direction 1 Asymmetric Signal Console */
.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
    padding: 18px 24px !important;
    font-family: 'Space Grotesk', system-ui, -apple-system, sans-serif !important;
    background-color: #09090b !important;
    overflow-x: clip !important;
}

/* DAW Header Rack */
.daw-header {
    background: #121316;
    border: 1px solid #27272a;
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}
.daw-header h1, .daw-header-title h1 {
    font-size: 19px;
    font-weight: 700;
    color: #f4f4f5;
    margin: 0;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.daw-header p, .daw-header-title p {
    font-size: 13px;
    color: #a1a1aa;
    margin: 3px 0 0 0;
}
.daw-header-badges {
    display: flex !important;
    gap: 8px !important;
    align-items: center !important;
    justify-content: flex-end !important;
    flex-wrap: nowrap !important;
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
}
.daw-header-badges > * {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
}
.daw-badge {
    background: #064e3b;
    color: #34d399;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 4px;
    border: 1px solid #059669;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    white-space: nowrap !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
    height: 32px !important;
    box-sizing: border-box !important;
    line-height: 1 !important;
}
.daw-badge-active-engine {
    background: #141518 !important;
    color: #e4e4e7 !important;
    border-color: #3f3f46 !important;
}
.daw-badge-active-engine .daw-live-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: #10b981;
    margin-right: 7px;
    display: inline-block;
}
.daw-badge-mono {
    border-color: #06b6d4 !important;
    color: #22d3ee !important;
    background: #083344 !important;
}
.daw-badge-wrapper {
    display: inline-flex !important;
    align-items: center !important;
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    background: transparent !important;
}

/* Interactive Engine Ready Button */
button.daw-engine-btn {
    background: #064e3b !important;
    color: #34d399 !important;
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    padding: 5px 12px !important;
    border-radius: 4px !important;
    border: 1px solid #059669 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    cursor: pointer !important;
    min-height: unset !important;
    height: 32px !important;
    box-sizing: border-box !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.4) !important;
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease, transform 150ms ease !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}
button.daw-engine-btn:hover {
    background: #065f46 !important;
    border-color: #10b981 !important;
    color: #a7f3d0 !important;
    transform: translateY(-1px) !important;
}
button.daw-engine-btn:active {
    background: #047857 !important;
    transform: translateY(0) !important;
}
button.daw-engine-btn:focus {
    outline: 2px solid #10b981 !important;
    outline-offset: 1px !important;
}

/* Engine Hardware Inventory Drawer (Toggled by "ENGINE: READY") */
#daw-engine-rack,
.daw-engine-rack {
    background: #121316 !important;
    background-color: #121316 !important;
    border: 1px solid #059669 !important;
    border-radius: 6px !important;
    padding: 14px 16px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.5) !important;
}
.daw-engine-rack-header {
    background: transparent !important;
    display: flex !important;
    justify-content: space-between !important;
    align-items: center !important;
    margin-bottom: 10px !important;
    padding-bottom: 8px !important;
    border-bottom: 1px solid #27272a !important;
    flex-wrap: nowrap !important;
    gap: 12px !important;
}
.daw-engine-rack-title {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 12px;
    font-weight: 700;
    color: #34d399;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    flex: 1 1 auto;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}
button.daw-close-rack-btn {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 80px !important;
    height: 30px !important;
    padding: 4px 12px !important;
    background: #27272a !important;
    border: 1px solid #3f3f46 !important;
    color: #e4e4e7 !important;
    border-radius: 4px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease !important;
}
button.daw-close-rack-btn:hover {
    background: #3f3f46 !important;
    color: #ffffff !important;
    border-color: #52525b !important;
}
.daw-engine-rack .block,
.daw-engine-rack .form,
.daw-engine-rack fieldset {
    background: #18181b !important;
    border-color: #27272a !important;
}
.daw-engine-meta-card {
    background: #090a0c;
    border: 1px solid #27272a;
    border-radius: 4px;
    padding: 9px 11px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11px;
    color: #d4d4d8;
    line-height: 1.42;
    margin-top: 6px;
}
.daw-engine-meta-card strong {
    color: #22d3ee;
}
.daw-engine-meta-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5px;
    gap: 6px;
    flex-wrap: wrap;
}
.daw-engine-meta-name {
    font-weight: 700;
    color: #22d3ee;
    font-size: 12px;
}
.daw-engine-meta-row {
    margin-top: 3px;
}
.daw-engine-meta-summary {
    color: #a1a1aa;
    font-size: 10.5px;
    line-height: 1.35;
    word-break: break-word;
}
.daw-engine-details {
    margin-top: 6px;
    border-top: 1px solid #1f2126;
    padding-top: 5px;
}
.daw-engine-details summary {
    cursor: pointer;
    color: #a1a1aa;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.03em;
    user-select: none;
}
.daw-engine-details summary:hover {
    color: #34d399;
}
.daw-engine-desc {
    margin-top: 5px;
    color: #a1a1aa;
    font-size: 10.5px;
    line-height: 1.45;
}
.daw-engine-status-tag {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 3px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.daw-engine-status-tag.active {
    background: #064e3b;
    color: #34d399;
    border: 1px solid #059669;
}
.daw-engine-status-tag.standby {
    background: #1e293b;
    color: #38bdf8;
    border: 1px solid #0284c7;
}
.daw-engine-inventory-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 10px;
}
.daw-engine-inventory-item {
    background: #090a0c;
    border: 1px solid #27272a;
    border-radius: 4px;
    padding: 10px 12px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11.5px;
    color: #d4d4d8;
}

/* ==========================================================================
   DIRECTION 1: ASYMMETRIC 30/70 SIGNAL CONSOLE WORKSPACE
   ========================================================================== */
.daw-console-workspace {
    align-items: stretch !important;
    gap: 18px !important;
}
@media (min-width: 961px) {
    .daw-left-rail {
        align-self: flex-start !important;
        position: sticky !important;
        top: 14px !important;
    }
}
@media (max-width: 960px) {
    .daw-console-workspace {
        flex-direction: column !important;
    }
    .daw-left-rail,
    .daw-right-stage {
        width: 100% !important;
        min-width: 100% !important;
        position: static !important;
    }
}

.daw-left-rail {
    background: #121316 !important;
    border: 1px solid #27272a !important;
    border-radius: 6px !important;
    padding: 12px !important;
    min-width: 310px !important;
    display: flex !important;
    flex-direction: column !important;
}

.daw-right-stage {
    display: flex !important;
    flex-direction: column !important;
    gap: 14px !important;
    min-width: 0 !important;
    align-self: stretch !important;
}

.daw-stage-panel {
    background: #121316 !important;
    border: 1px solid #27272a !important;
    border-radius: 6px !important;
    padding: 14px 16px !important;
    flex: 1 1 auto !important;
}
.daw-stage-panel:not(.hidden):not([style*="display: none"]) {
    display: flex !important;
    flex-direction: column !important;
}

.daw-stage-header-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid #27272a;
    gap: 10px;
    flex-wrap: wrap;
}
.daw-stage-title {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #a1a1aa;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}
.daw-stage-title-accent {
    color: #34d399;
}

/* Mode Switcher Tabs inside Left Rail */
.daw-mode-tabs .tab-nav {
    background: #09090b !important;
    border: 1px solid #27272a !important;
    border-radius: 5px !important;
    padding: 3px !important;
    margin-bottom: 12px !important;
    gap: 4px !important;
    border-bottom: 1px solid #27272a !important;
}
.daw-mode-tabs .tab-nav button {
    flex: 1 1 0 !important;
    border-radius: 4px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    padding: 7px 10px !important;
    border: 1px solid transparent !important;
    color: #a1a1aa !important;
    background: transparent !important;
    transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease !important;
}
.daw-mode-tabs .tab-nav button[aria-selected="true"] {
    background: #064e3b !important;
    color: #34d399 !important;
    border: 1px solid #059669 !important;
    border-bottom: 1px solid #059669 !important;
    font-weight: 700 !important;
}

/* Quick Sample Preset Chips */
.daw-rail-section-label {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #71717a;
    margin: 8px 0 4px 0;
}
.daw-sample-row {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 5px !important;
    margin-bottom: 6px !important;
}
button.daw-sample-chip-btn {
    background: #18181b !important;
    color: #d4d4d8 !important;
    border: 1px solid #27272a !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-size: 10.5px !important;
    font-weight: 500 !important;
    padding: 4px 7px !important;
    min-height: 27px !important;
    height: auto !important;
    width: auto !important;
    flex: 1 1 auto !important;
    transition: border-color 150ms ease, color 150ms ease, background-color 150ms ease !important;
}
button.daw-sample-chip-btn:hover {
    border-color: #10b981 !important;
    color: #34d399 !important;
    background: #0b1914 !important;
}

/* Persistent Engine Card inside Left Rail */
.daw-rail-engine-card {
    background: #0d0e11 !important;
    border: 1px solid #27272a !important;
    border-radius: 6px !important;
    padding: 10px 12px !important;
    margin-top: 10px !important;
}
.daw-rail-engine-card .block,
.daw-rail-engine-card .form,
.daw-rail-engine-card fieldset {
    background: transparent !important;
    border-color: #27272a !important;
    padding: 0 !important;
}
.daw-rail-engine-card label span,
.daw-rail-engine-card [data-testid="block-info"] {
    color: #e4e4e7 !important;
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.05em !important;
}
.daw-rail-engine-card .wrap {
    background: #141518 !important;
    border: 1px solid #27272a !important;
    border-radius: 4px !important;
    position: relative !important;
}
.daw-rail-engine-card .wrap-inner {
    position: relative !important;
    display: flex !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
    padding: 2px 34px 2px 10px !important;
    min-height: 38px !important;
    box-sizing: border-box !important;
}
.daw-rail-engine-card .secondary-wrap {
    display: flex !important;
    align-items: center !important;
    flex: 1 1 auto !important;
    min-width: 0 !important;
    width: 100% !important;
    overflow: hidden !important;
}
.daw-rail-engine-card select,
.daw-rail-engine-card input,
.daw-rail-engine-card input[role="combobox"] {
    background: transparent !important;
    color: #f4f4f5 !important;
    border: none !important;
    width: 100% !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 6px 4px 6px 0 !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    line-height: 1.35 !important;
    text-overflow: ellipsis !important;
    overflow: hidden !important;
    white-space: nowrap !important;
    box-sizing: border-box !important;
}
.daw-rail-engine-card .icon-wrap {
    position: absolute !important;
    right: 10px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    width: 16px !important;
    height: 16px !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    pointer-events: none !important;
    color: #a1a1aa !important;
    z-index: 2 !important;
}

/* Telemetry Grid & Hardware Cards */
.telemetry-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 0 0 12px 0;
}
@media (max-width: 768px) {
    .telemetry-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
.telemetry-card {
    background: #090a0c;
    border: 1px solid #27272a;
    border-radius: 4px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
}
.telemetry-label {
    font-size: 10.5px;
    font-weight: 600;
    color: #71717a;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 5px;
}
.telemetry-value {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 17px;
    font-weight: 700;
    color: #f4f4f5;
    font-variant-numeric: tabular-nums;
}
.telemetry-unit {
    font-size: 11.5px;
    color: #a1a1aa;
    font-weight: 400;
    margin-left: 3px;
}
.status-good {
    color: #10b981 !important;
}
.status-warn {
    color: #f59e0b !important;
}
.status-alert {
    color: #ef4444 !important;
}

/* Studio Audio Meters & Fader Bars */
.audio-meter-bar {
    height: 5px;
    background: #27272a;
    border-radius: 3px;
    overflow: hidden;
    position: relative;
    margin-top: 6px;
}
.audio-meter-fill {
    height: 100%;
    background: linear-gradient(90deg, #10b981, #06b6d4);
    border-radius: 3px;
    width: 100%;
}

/* Spectrogram Stack */
.daw-spectrogram-stack {
    gap: 12px !important;
    margin-top: 4px !important;
    flex: 1 1 auto !important;
}
.daw-spec-stacked {
    flex-direction: column !important;
    flex-wrap: nowrap !important;
}
.daw-spec-stacked > * {
    width: 100% !important;
    max-width: 100% !important;
    flex: 1 1 auto !important;
}
.daw-spec-plot {
    border: 1px solid #27272a !important;
    border-radius: 4px !important;
    background: #090a0c !important;
    overflow: hidden !important;
}

/* ==========================================================================
   LIVE STREAMING BROADCAST & METERING CONSOLE
   ========================================================================== */
@keyframes daw-pulse {
    0%, 100% {
        opacity: 1;
        transform: scale(1);
    }
    50% {
        opacity: 0.4;
        transform: scale(0.85);
    }
}

/* Prevent Gradio pending-state opacity fade & flicker on high-frequency live monitors */
.daw-stream-stage .html-container,
.daw-stream-stage .html-container.pending {
    opacity: 1 !important;
    transition: none !important;
}
.daw-stream-stage .audio-meter-fill {
    transition: width 120ms linear;
}

.daw-stream-stage-header {
    display: flex !important;
    justify-content: space-between !important;
    align-items: center !important;
    padding-bottom: 10px !important;
    margin-bottom: 12px !important;
    border-bottom: 1px solid #27272a !important;
    gap: 10px !important;
    flex-wrap: nowrap !important;
}
.daw-stream-stage-header > :first-child {
    flex: 1 1 auto !important;
    min-width: 0 !important;
}
.daw-stream-stage-header > :last-child {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
}

.daw-stream-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 4px;
    border: 1px solid #3f3f46;
    background: #18181b;
    color: #d4d4d8;
    white-space: nowrap;
}
.daw-stream-status-pill.is-standby {
    background: #141518;
    border-color: #3f3f46;
    color: #a1a1aa;
}
.daw-stream-status-pill.is-live {
    background: #064e3b;
    border-color: #10b981;
    color: #6ee7b7;
}
.daw-stream-status-pill.is-bypass {
    background: #451a03;
    border-color: #d97706;
    color: #fcd34d;
}
.daw-live-pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: #71717a;
    display: inline-block;
    flex-shrink: 0;
}
.daw-stream-status-pill.is-live .daw-live-pulse-dot {
    background: #10b981;
    animation: daw-pulse 1.4s ease-in-out infinite;
}
.daw-stream-status-pill.is-bypass .daw-live-pulse-dot {
    background: #f59e0b;
    animation: daw-pulse 1.4s ease-in-out infinite;
}

/* Stream Telemetry Banner */
.daw-stream-banner {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11.5px;
    line-height: 1.45;
    padding: 8px 12px;
    background: #090a0c;
    border: 1px solid #059669;
    border-left: 3px solid #10b981;
    border-radius: 4px;
    color: #34d399;
    margin-bottom: 10px;
}
.daw-stream-banner.is-bypass {
    border-color: #b45309;
    border-left-color: #f59e0b;
    color: #fcd34d;
}
.daw-stream-banner.is-standby {
    border-color: #27272a;
    border-left-color: #10b981;
    color: #d4d4d8;
}

/* Left Rail Live DSP Channel Strip */
.daw-live-channel-strip {
    background: #0d0e11 !important;
    border: 1px solid #27272a !important;
    border-radius: 6px !important;
    padding: 10px 12px !important;
    margin-top: 8px !important;
    margin-bottom: 6px !important;
    overflow: visible !important;
}
.daw-live-channel-strip > *,
.daw-live-channel-strip .styler,
.daw-live-channel-strip .block,
.daw-live-channel-strip .form,
.daw-live-channel-strip fieldset,
.daw-live-channel-strip .html-container,
.daw-live-channel-strip .prose {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    overflow: visible !important;
    box-shadow: none !important;
}
.daw-live-channel-strip label span,
.daw-live-channel-strip [data-testid="block-info"] {
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-size: 10.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    color: #a1a1aa !important;
}
.daw-stream-mode-radio .wrap {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 6px !important;
    margin-top: 5px !important;
    margin-bottom: 10px !important;
}
.daw-stream-mode-radio label {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    padding: 7px 6px !important;
    border-radius: 4px !important;
    border: 1px solid #27272a !important;
    background: #141518 !important;
    color: #d4d4d8 !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    cursor: pointer !important;
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease !important;
}
.daw-stream-mode-radio label.selected {
    background: #064e3b !important;
    border-color: #10b981 !important;
    color: #a7f3d0 !important;
}
.daw-stream-mix-slider,
.daw-stream-mix-slider > *,
.daw-stream-mix-slider .wrap,
.daw-stream-mix-slider .range_input_container,
.daw-stream-mix-slider .head {
    overflow: visible !important;
    scrollbar-width: none !important;
}
.daw-stream-mix-slider {
    margin-top: 4px !important;
    padding-bottom: 2px !important;
}
.daw-stream-mix-slider input[type="range"] {
    accent-color: #10b981 !important;
    cursor: pointer !important;
    height: 6px !important;
}
.daw-stream-mix-slider input[type="range"]::-webkit-slider-thumb {
    appearance: none !important;
    width: 12px !important;
    height: 16px !important;
    border-radius: 2px !important;
    background: #10b981 !important;
    border: 1px solid #a7f3d0 !important;
    cursor: ew-resize !important;
}
.daw-stream-mix-slider input[type="range"]::-moz-range-thumb {
    appearance: none !important;
    width: 12px !important;
    height: 16px !important;
    border-radius: 2px !important;
    background: #10b981 !important;
    border: 1px solid #a7f3d0 !important;
    cursor: ew-resize !important;
}
.daw-stream-mix-slider input[type="number"] {
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-size: 11.5px !important;
    font-weight: 700 !important;
    color: #34d399 !important;
    background: #141518 !important;
    border: 1px solid #27272a !important;
    border-radius: 3px !important;
    padding: 2px 6px !important;
}

/* Compact Live Mic Input & Device Selector Wrapping Fix */
.daw-audio-panel.daw-audio-stream-panel {
    min-height: 132px !important;
}
.daw-audio-panel.daw-audio-stream-panel > .block,
.daw-audio-panel.daw-audio-stream-panel.block {
    min-height: 132px !important;
}
.daw-audio-panel.daw-audio-stream-panel .audio-container,
.daw-audio-panel.daw-audio-stream-panel .empty,
.daw-audio-panel.daw-audio-stream-panel .empty-wrap,
.daw-audio-panel.daw-audio-stream-panel .empty.small {
    min-height: 82px !important;
}
.daw-audio-panel.daw-audio-stream-panel .microphone,
.daw-audio-panel.daw-audio-stream-panel .controls {
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    gap: 8px !important;
    padding: 10px 12px !important;
}
.daw-audio-panel.daw-audio-stream-panel select {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    background: #141518 !important;
    color: #e4e4e7 !important;
    border: 1px solid #27272a !important;
    border-radius: 4px !important;
    padding: 6px 8px !important;
    font-size: 11.5px !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck {
    min-height: 104px !important;
}
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck > .block,
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck.block {
    min-height: 104px !important;
}
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck .empty,
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck .empty-wrap,
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck .empty.small,
.daw-audio-panel.daw-audio-stream-panel.daw-output-deck .audio-container {
    min-height: 66px !important;
}
.telemetry-sub {
    display: block;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10.5px;
    font-weight: 500;
    color: #a1a1aa;
    margin-top: 3px;
    letter-spacing: 0.03em;
}

/* Real-Time VU & Attenuation Meter Bridge */
.daw-vu-bridge-card {
    background: #090a0c;
    border: 1px solid #27272a;
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 12px;
    font-family: 'JetBrains Mono', Consolas, monospace;
}
.daw-vu-bridge-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #1f2126;
}
.daw-vu-bridge-badges {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.daw-vu-chip {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 2px 7px;
    border-radius: 3px;
    border: 1px solid #27272a;
    background: #141518;
    color: #a1a1aa;
}
.daw-vu-chip.is-wet {
    background: #064e3b;
    border-color: #059669;
    color: #6ee7b7;
}
.daw-vu-chip.is-dry {
    background: #451a03;
    border-color: #b45309;
    color: #fcd34d;
}
.daw-vu-clip-led {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 2px 7px;
    border-radius: 3px;
    border: 1px solid #27272a;
    background: #141518;
    color: #71717a;
}
.daw-vu-clip-led.is-lit {
    background: #450a0a;
    border-color: #ef4444;
    color: #fca5a5;
}
.daw-vu-scale-row {
    display: grid;
    grid-template-columns: 118px minmax(0, 1fr) 128px;
    gap: 10px;
    align-items: center;
    margin-bottom: 6px;
}
.daw-vu-scale-ticks {
    display: flex;
    justify-content: space-between;
    font-size: 9.5px;
    color: #71717a;
    font-variant-numeric: tabular-nums;
}
.daw-vu-meter-row {
    display: grid;
    grid-template-columns: 118px minmax(0, 1fr) 128px;
    gap: 10px;
    align-items: center;
    margin-bottom: 7px;
}
.daw-vu-meter-row:last-of-type {
    margin-bottom: 0;
}
@media (max-width: 680px) {
    .daw-vu-scale-row {
        display: none;
    }
    .daw-vu-meter-row {
        grid-template-columns: 1fr auto;
    }
    .daw-vu-meter-track {
        grid-column: 1 / -1;
        order: 3;
    }
}
.daw-vu-meter-label {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #d4d4d8;
    text-transform: uppercase;
    white-space: nowrap;
}
.daw-vu-meter-label span {
    color: #71717a;
    font-weight: 500;
}
.daw-vu-meter-track {
    position: relative;
    height: 12px;
    background: #141518;
    border: 1px solid #27272a;
    border-radius: 3px;
    overflow: hidden;
}
.daw-vu-meter-track::after {
    content: "";
    position: absolute;
    inset: 0;
    background-image: repeating-linear-gradient(
        90deg,
        transparent 0px,
        transparent 6px,
        #090a0c 6px,
        #090a0c 8px
    );
    pointer-events: none;
}
.daw-vu-meter-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 120ms linear;
}
.daw-vu-meter-fill.vu-in {
    background: linear-gradient(90deg, #0891b2 0%, #22d3ee 72%, #f59e0b 90%, #ef4444 100%);
}
.daw-vu-meter-fill.vu-out {
    background: linear-gradient(90deg, #059669 0%, #10b981 75%, #34d399 100%);
}
.daw-vu-meter-fill.vu-att {
    background: linear-gradient(90deg, #0e7490 0%, #06b6d4 65%, #34d399 100%);
}
.daw-vu-meter-fill.vu-muted {
    background: #3f3f46;
}
.daw-vu-meter-readout {
    font-size: 11px;
    font-weight: 700;
    color: #f4f4f5;
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.daw-vu-meter-readout small {
    color: #71717a;
    font-size: 9.5px;
    font-weight: 500;
    margin-left: 4px;
}

/* Live Output Header & Acoustic Feedback Hint */
.daw-live-monitor-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin: 2px 0 6px 0;
}
.daw-monitor-hint {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10.5px;
    color: #a1a1aa;
    background: #141518;
    border: 1px solid #27272a;
    border-radius: 4px;
    padding: 3px 8px;
}

/* Live Stream Signal Chain Diagram */
.daw-signal-chain-card {
    background: #090a0c;
    border: 1px solid #27272a;
    border-radius: 6px;
    padding: 12px 14px;
    margin-top: 12px;
}
.daw-signal-chain-flow {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 8px;
}
@media (max-width: 768px) {
    .daw-signal-chain-flow {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.daw-signal-node {
    background: #141518;
    border: 1px solid #27272a;
    border-top: 2px solid #27272a;
    border-radius: 4px;
    padding: 10px 11px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 150ms ease;
}
.daw-signal-node.is-active {
    border-top-color: #10b981;
    border-color: #1f3d33;
    border-top-width: 2px;
}
.daw-signal-node.is-bypass {
    border-top-color: #f59e0b;
    border-color: #452e12;
    border-top-width: 2px;
}
.daw-signal-node-step {
    font-size: 10px;
    color: #34d399;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.daw-signal-node.is-bypass .daw-signal-node-step {
    color: #fbbf24;
}
.daw-signal-node-title {
    font-size: 12px;
    color: #f4f4f5;
    font-weight: 700;
    margin-top: 3px;
}
.daw-signal-node-desc {
    font-size: 10.5px;
    color: #a1a1aa;
    margin-top: 3px;
    line-height: 1.4;
}
.daw-signal-node-meta {
    margin-top: 7px;
    padding-top: 6px;
    border-top: 1px solid #1f2126;
    font-size: 10px;
    font-weight: 600;
    color: #22d3ee;
    font-variant-numeric: tabular-nums;
}
.daw-signal-node.is-bypass .daw-signal-node-meta {
    color: #fcd34d;
}

/* Component Overrides & Audio Panel Symmetry */
.gr-audio {
    border-radius: 4px !important;
    border: 1px solid #27272a !important;
    background-color: #090a0c !important;
}
.tab-nav button[aria-selected="true"] {
    border-bottom: 2px solid #10b981 !important;
    color: #f4f4f5 !important;
    font-weight: 600 !important;
}
.daw-audio-comparison-row {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    align-items: stretch !important;
    gap: 12px !important;
    margin-bottom: 10px !important;
}
.daw-audio-comparison-row > * {
    width: 100% !important;
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
}
@media (max-width: 760px) {
    .daw-audio-comparison-row {
        grid-template-columns: 1fr !important;
    }
}
.daw-compare-before {
    border-top: 2px solid #52525b !important;
}
.daw-compare-after {
    border-top: 2px solid #10b981 !important;
}
.daw-audio-panel {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
    min-height: 240px !important;
}
.daw-audio-panel > .block,
.daw-audio-panel.block {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
    min-height: 240px !important;
}
.daw-audio-panel label[data-testid="block-label"],
.daw-audio-panel label.float {
    position: relative !important;
    top: auto !important;
    left: auto !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    margin: 0 !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-radius: 0 !important;
}
.daw-audio-panel .audio-container {
    min-height: 190px !important;
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}
.daw-audio-panel .empty,
.daw-audio-panel .empty-wrap,
.daw-audio-panel .empty.small {
    min-height: 155px !important;
    height: 100% !important;
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
}
.daw-audio-panel .upload-container,
.daw-audio-panel [data-testid="upload-text"],
.daw-audio-panel .wrap {
    min-height: 155px !important;
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 18px 12px !important;
    box-sizing: border-box !important;
}
.daw-audio-panel [data-testid="upload-icon"],
.daw-audio-panel .upload-container .icon-wrap {
    margin-top: 4px !important;
    margin-bottom: 10px !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
}
.daw-output-deck {
    min-height: 118px !important;
    margin-bottom: 0 !important;
}
.daw-output-deck > .block,
.daw-output-deck.block {
    min-height: 118px !important;
}
.daw-output-deck .empty,
.daw-output-deck .empty-wrap,
.daw-output-deck .empty.small,
.daw-output-deck .audio-container {
    min-height: 82px !important;
}
.daw-process-btn {
    margin-top: 8px !important;
    margin-bottom: 4px !important;
    width: 100% !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    font-size: 13.5px !important;
    padding: 10px 18px !important;
}

/* WebRTC Low-Latency Streaming Console & Oscilloscope Deck */
.daw-webrtc-card {
    background: #0d0e11;
    border: 1px solid #27272a;
    border-radius: 6px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.daw-webrtc-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.daw-webrtc-pill {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 2px 7px;
    border-radius: 3px;
    border: 1px solid #3f3f46;
    background: #141518;
    color: #a1a1aa;
    white-space: nowrap;
}
.daw-webrtc-pill.is-live {
    background: #064e3b;
    border-color: #10b981;
    color: #6ee7b7;
}
.daw-webrtc-pill.is-connecting {
    background: #451a03;
    border-color: #d97706;
    color: #fcd34d;
}
.daw-webrtc-pill.is-error {
    background: #450a0a;
    border-color: #dc2626;
    color: #fca5a5;
}
.daw-webrtc-field {
    display: flex;
    flex-direction: column;
    gap: 4px;
}
.daw-webrtc-label {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #a1a1aa;
}
.daw-webrtc-select {
    width: 100%;
    background: #141518;
    color: #e4e4e7;
    border: 1px solid #27272a;
    border-radius: 4px;
    padding: 6px 8px;
    font-size: 11.5px;
}
.daw-webrtc-toggles {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    padding: 2px 0;
}
.daw-webrtc-check {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10.5px;
    color: #d4d4d8;
    cursor: pointer;
}
.daw-webrtc-check input[type="checkbox"] {
    accent-color: #10b981;
    cursor: pointer;
}
.daw-webrtc-btn {
    width: 100%;
    padding: 10px 14px;
    border-radius: 5px;
    border: 1px solid #059669;
    background: #064e3b;
    color: #ecfdf5;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    cursor: pointer;
    transition: background-color 140ms ease, border-color 140ms ease;
}
.daw-webrtc-btn:hover:not(:disabled) {
    background: #047857;
    border-color: #10b981;
}
.daw-webrtc-btn.is-live {
    background: #7f1d1d;
    border-color: #ef4444;
    color: #fef2f2;
}
.daw-webrtc-btn.is-live:hover:not(:disabled) {
    background: #991b1b;
}
.daw-webrtc-btn:disabled {
    opacity: 0.7;
    cursor: wait;
}
.daw-webrtc-subnote {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10px;
    color: #71717a;
}
.daw-webrtc-monitor-card {
    background: #090a0c;
    border: 1px solid #27272a;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.daw-webrtc-monitor-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.daw-webrtc-monitor-title {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #a1a1aa;
}
.daw-webrtc-monitor-state {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    color: #71717a;
}
.daw-webrtc-monitor-state.is-live {
    color: #34d399;
}
.daw-webrtc-scope {
    width: 100%;
    height: 72px;
    display: block;
    border-radius: 4px;
    border: 1px solid #1f2126;
    background: #090a0c;
}
.daw-webrtc-audio {
    position: absolute;
    width: 0;
    height: 0;
    opacity: 0;
    pointer-events: none;
}
.daw-webrtc-monitor-controls {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 8px;
    background: #111317;
    border: 1px solid #1f2126;
    border-radius: 4px;
}
.daw-webrtc-mute-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 4px;
    border: 1px solid #27272a;
    background: #141518;
    color: #34d399;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
    cursor: pointer;
    white-space: nowrap;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}
.daw-webrtc-mute-btn:hover {
    background: #1b1e24;
    border-color: #3f3f46;
}
.daw-webrtc-mute-btn.is-muted {
    color: #f87171;
    border-color: rgba(239, 68, 68, 0.45);
    background: rgba(127, 29, 29, 0.22);
}
.daw-webrtc-mute-btn .daw-webrtc-mute-icon-off {
    display: none;
}
.daw-webrtc-mute-btn.is-muted .daw-webrtc-mute-icon-on {
    display: none;
}
.daw-webrtc-mute-btn.is-muted .daw-webrtc-mute-icon-off {
    display: inline-block;
}
.daw-webrtc-vol-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    flex: 1;
    min-width: 0;
}
.daw-webrtc-vol-label {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #71717a;
    white-space: nowrap;
}
.daw-webrtc-vol-slider {
    -webkit-appearance: none;
    appearance: none;
    flex: 1;
    min-width: 60px;
    height: 5px;
    border-radius: 999px;
    outline: none;
    cursor: pointer;
    background: linear-gradient(
        to right,
        #10b981 0%,
        #10b981 var(--vol-pct, 100%),
        #27272a var(--vol-pct, 100%),
        #27272a 100%
    );
}
.daw-webrtc-vol-slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 12px;
    height: 14px;
    border-radius: 2px;
    background: #10b981;
    border: 1px solid #a7f3d0;
    cursor: ew-resize;
}
.daw-webrtc-vol-slider::-moz-range-thumb {
    width: 12px;
    height: 14px;
    border-radius: 2px;
    background: #10b981;
    border: 1px solid #a7f3d0;
    cursor: ew-resize;
}
.daw-webrtc-vol-value {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    color: #34d399;
    min-width: 38px;
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.daw-webrtc-vol-value.is-muted {
    color: #f87171;
}
.daw-webrtc-resume-btn {
    padding: 4px 8px;
    border-radius: 4px;
    border: 1px solid rgba(245, 158, 11, 0.45);
    background: rgba(120, 53, 15, 0.35);
    color: #fbbf24;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    cursor: pointer;
    white-space: nowrap;
}
.daw-fallback-accordion {
    margin-top: 8px !important;
    background: #0d0e11 !important;
    border: 1px solid #27272a !important;
    border-radius: 6px !important;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
        transform: none !important;
    }
}
"""


def get_daw_theme() -> Tuple[gr.themes.Base, str]:
    """
    Return the initialized AudioWorkstationTheme instance and CSS overrides.

    Returns:
        Tuple containing:
            - AudioWorkstationTheme instance (subclassing gr.themes.Base)
            - Custom CSS string for studio rackmount styling
    """
    return AudioWorkstationTheme(), DAW_CUSTOM_CSS
