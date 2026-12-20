//! Dark palette and light palette colour definitions and shared terminal styles.

#![forbid(unsafe_code)]

use hermes_core::ThemeName;
use ratatui::style::{Color, Modifier, Style};

/// The complete semantic color palette used by the terminal interface.
///
/// Every color is available as a public token so renderers can compose styles
/// not covered by the built-in convenience methods without hard-coding colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    /// Lowest application background.
    pub canvas: Color,
    /// Background for recessed content such as code blocks.
    pub inset: Color,
    /// Standard panel background.
    pub surface: Color,
    /// Raised panel and modal background.
    pub elevated: Color,
    /// Primary foreground text.
    pub text_primary: Color,
    /// Secondary foreground text.
    pub text_secondary: Color,
    /// Muted foreground text.
    pub text_muted: Color,
    /// Faintest readable foreground text.
    pub text_faint: Color,
    /// Faintest structural border.
    pub border_faint: Color,
    /// Standard subtle border.
    pub border_subtle: Color,
    /// Border for interactive controls.
    pub border_control: Color,
    /// High-emphasis border.
    pub border_strong: Color,
    /// Primary violet accent.
    pub accent_primary: Color,
    /// Hover and focused accent.
    pub accent_hover: Color,
    /// Foreground placed on the primary accent.
    pub accent_fg: Color,
    /// Subtle accent background.
    pub accent_tint: Color,
    /// Strong accent background.
    pub accent_tint_strong: Color,
    /// Success foreground.
    pub ok: Color,
    /// Success background.
    pub ok_bg: Color,
    /// Warning foreground.
    pub warning: Color,
    /// Warning background.
    pub warning_bg: Color,
    /// Error or destructive foreground.
    pub danger: Color,
    /// Error or destructive background.
    pub danger_bg: Color,
    /// Informational foreground.
    pub info: Color,
    /// Informational background.
    pub info_bg: Color,
    /// Whether all colors were disabled for `NO_COLOR` operation.
    pub no_color: bool,
}

impl Palette {
    /// Constructs the palette for `theme`, or a reset-color palette when
    /// `no_color` is enabled.
    #[must_use]
    #[allow(clippy::unreadable_literal)]
    pub const fn for_theme(theme: ThemeName, no_color: bool) -> Self {
        if no_color {
            return Self::monochrome();
        }

        match theme {
            ThemeName::Dark => Self {
                canvas: rgb(0x0D0A12),
                inset: rgb(0x100C1A),
                surface: rgb(0x151224),
                elevated: rgb(0x1C1833),
                text_primary: rgb(0xF1F3F8),
                text_secondary: rgb(0xC6CDDA),
                text_muted: rgb(0x9AA3B4),
                text_faint: rgb(0x7E88A0),
                border_faint: rgb(0x212734),
                border_subtle: rgb(0x2C2341),
                border_control: rgb(0x7B869B),
                border_strong: rgb(0xB4BDD0),
                accent_primary: rgb(0x8B5CF6),
                accent_hover: rgb(0xA78BFA),
                accent_fg: rgb(0x0D0A12),
                accent_tint: rgb(0x2C2341),
                accent_tint_strong: rgb(0x342D62),
                ok: rgb(0x3ED68C),
                ok_bg: rgb(0x1B3F36),
                warning: rgb(0xFFC53D),
                warning_bg: rgb(0x453C25),
                danger: rgb(0xFF8071),
                danger_bg: rgb(0x452D30),
                info: rgb(0x6FB3FF),
                info_bg: rgb(0x263850),
                no_color: false,
            },
            ThemeName::Light => Self {
                canvas: rgb(0xFAFAFB),
                inset: rgb(0xF4F5F9),
                surface: rgb(0xFFFFFF),
                elevated: rgb(0xFFFFFF),
                text_primary: rgb(0x0D1220),
                text_secondary: rgb(0x333C4E),
                text_muted: rgb(0x515B6E),
                text_faint: rgb(0x5D6879),
                border_faint: rgb(0xE8EAEE),
                border_subtle: rgb(0xD5DAE2),
                border_control: rgb(0x6F7A8E),
                border_strong: rgb(0x3E495C),
                accent_primary: rgb(0x6D28D9),
                accent_hover: rgb(0x5B21B6),
                accent_fg: rgb(0xFFFFFF),
                accent_tint: rgb(0xF3F0FF),
                accent_tint_strong: rgb(0xE6E0FF),
                ok: rgb(0x0D7655),
                ok_bg: rgb(0xE7F2EE),
                warning: rgb(0x7A4D00),
                warning_bg: rgb(0xF2EDE6),
                danger: rgb(0xB42318),
                danger_bg: rgb(0xF8E9E8),
                info: rgb(0x175CD3),
                info_bg: rgb(0xE8EFFB),
                no_color: false,
            },
            ThemeName::HighContrastDark => Self {
                canvas: rgb(0x000000),
                inset: rgb(0x000000),
                surface: rgb(0x000000),
                elevated: rgb(0x000000),
                text_primary: rgb(0xFFFFFF),
                text_secondary: rgb(0xFFFFFF),
                text_muted: rgb(0xFFFFFF),
                text_faint: rgb(0xFFFFFF),
                border_faint: rgb(0xFFFFFF),
                border_subtle: rgb(0xFFFFFF),
                border_control: rgb(0xFFFFFF),
                border_strong: rgb(0xFFFFFF),
                accent_primary: rgb(0xC4B5FD),
                accent_hover: rgb(0xE9D5FF),
                accent_fg: rgb(0x000000),
                accent_tint: rgb(0x000000),
                accent_tint_strong: rgb(0x000000),
                ok: rgb(0x86EFAC),
                ok_bg: rgb(0x000000),
                warning: rgb(0xFDE047),
                warning_bg: rgb(0x000000),
                danger: rgb(0xFCA5A5),
                danger_bg: rgb(0x000000),
                info: rgb(0x93C5FD),
                info_bg: rgb(0x000000),
                no_color: false,
            },
            ThemeName::HighContrastLight => Self {
                canvas: rgb(0xFFFFFF),
                inset: rgb(0xFFFFFF),
                surface: rgb(0xFFFFFF),
                elevated: rgb(0xFFFFFF),
                text_primary: rgb(0x000000),
                text_secondary: rgb(0x000000),
                text_muted: rgb(0x000000),
                text_faint: rgb(0x000000),
                border_faint: rgb(0x000000),
                border_subtle: rgb(0x000000),
                border_control: rgb(0x000000),
                border_strong: rgb(0x000000),
                accent_primary: rgb(0x4C1D95),
                accent_hover: rgb(0x3B0764),
                accent_fg: rgb(0xFFFFFF),
                accent_tint: rgb(0xFFFFFF),
                accent_tint_strong: rgb(0xFFFFFF),
                ok: rgb(0x14532D),
                ok_bg: rgb(0xFFFFFF),
                warning: rgb(0x713F12),
                warning_bg: rgb(0xFFFFFF),
                danger: rgb(0x7F1D1D),
                danger_bg: rgb(0xFFFFFF),
                info: rgb(0x1E3A8A),
                info_bg: rgb(0xFFFFFF),
                no_color: false,
            },
        }
    }

    /// Returns the full-canvas foreground and background style.
    #[must_use]
    pub fn canvas(&self) -> Style {
        Style::default().fg(self.text_primary).bg(self.canvas)
    }

    /// Returns the standard panel style.
    #[must_use]
    pub fn surface(&self) -> Style {
        Style::default().fg(self.text_primary).bg(self.surface)
    }

    /// Returns the raised-panel style.
    #[must_use]
    pub fn elevated(&self) -> Style {
        Style::default().fg(self.text_primary).bg(self.elevated)
    }

    /// Returns the recessed-content style.
    #[must_use]
    pub fn inset(&self) -> Style {
        Style::default().fg(self.text_secondary).bg(self.inset)
    }

    /// Returns the application header style.
    #[must_use]
    pub fn header(&self) -> Style {
        let style = Style::default()
            .fg(self.text_primary)
            .bg(self.elevated)
            .add_modifier(Modifier::BOLD);
        if self.no_color {
            style.add_modifier(Modifier::REVERSED)
        } else {
            style
        }
    }

    /// Returns the standard border style.
    #[must_use]
    pub fn border(&self) -> Style {
        let style = Style::default().fg(self.border_subtle).bg(self.surface);
        if self.no_color {
            style.add_modifier(Modifier::DIM)
        } else {
            style
        }
    }

    /// Returns the focused-border style.
    #[must_use]
    pub fn border_focused(&self) -> Style {
        let style = Style::default().fg(self.accent_primary).bg(self.surface);
        if self.no_color {
            style.add_modifier(Modifier::BOLD)
        } else {
            style
        }
    }

    /// Returns a filled accent badge style.
    #[must_use]
    pub fn accent_badge(&self) -> Style {
        Style::default()
            .fg(self.accent_fg)
            .bg(self.accent_primary)
            .add_modifier(Modifier::BOLD)
            .add_modifier(if self.no_color {
                Modifier::REVERSED
            } else {
                Modifier::empty()
            })
    }

    /// Returns the success-status style.
    #[must_use]
    pub fn status_ok(&self) -> Style {
        self.status_style(self.ok, self.ok_bg)
    }

    /// Returns the warning-status style.
    #[must_use]
    pub fn status_warn(&self) -> Style {
        self.status_style(self.warning, self.warning_bg)
    }

    /// Returns the danger-status style.
    #[must_use]
    pub fn status_danger(&self) -> Style {
        let style = self.status_style(self.danger, self.danger_bg);
        if self.no_color {
            style.add_modifier(Modifier::REVERSED)
        } else {
            style
        }
    }

    /// Returns the informational-status style.
    #[must_use]
    pub fn status_info(&self) -> Style {
        self.status_style(self.info, self.info_bg)
    }

    /// Returns the muted-text style.
    #[must_use]
    pub fn muted(&self) -> Style {
        let style = Style::default().fg(self.text_muted);
        if self.no_color {
            style.add_modifier(Modifier::DIM)
        } else {
            style
        }
    }

    /// Returns the code-block foreground and background style.
    #[must_use]
    pub fn code_block(&self) -> Style {
        let style = Style::default().fg(self.text_secondary).bg(self.inset);
        if self.no_color {
            style.add_modifier(Modifier::REVERSED)
        } else {
            style
        }
    }

    fn status_style(&self, foreground: Color, background: Color) -> Style {
        let style = Style::default().fg(foreground).bg(background);
        if self.no_color {
            style.add_modifier(Modifier::BOLD)
        } else {
            style
        }
    }

    const fn monochrome() -> Self {
        Self {
            canvas: Color::Reset,
            inset: Color::Reset,
            surface: Color::Reset,
            elevated: Color::Reset,
            text_primary: Color::Reset,
            text_secondary: Color::Reset,
            text_muted: Color::Reset,
            text_faint: Color::Reset,
            border_faint: Color::Reset,
            border_subtle: Color::Reset,
            border_control: Color::Reset,
            border_strong: Color::Reset,
            accent_primary: Color::Reset,
            accent_hover: Color::Reset,
            accent_fg: Color::Reset,
            accent_tint: Color::Reset,
            accent_tint_strong: Color::Reset,
            ok: Color::Reset,
            ok_bg: Color::Reset,
            warning: Color::Reset,
            warning_bg: Color::Reset,
            danger: Color::Reset,
            danger_bg: Color::Reset,
            info: Color::Reset,
            info_bg: Color::Reset,
            no_color: true,
        }
    }
}

const fn rgb(value: u32) -> Color {
    Color::Rgb(
        ((value >> 16) & 0xFF) as u8,
        ((value >> 8) & 0xFF) as u8,
        (value & 0xFF) as u8,
    )
}
