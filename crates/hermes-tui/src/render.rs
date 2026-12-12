//! Top-level frame composition for the Hermes `mad-core-ux` terminal UI.
//!
//! [`render`] is the only entry point the event loop needs.  It is deliberately
//! side-effect free: all transient UI state lives in [`crate::state::AppState`]
//! and every widget is rendered into the supplied [`ratatui::Frame`].

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};

use crate::state::AppState;
use crate::theme::Palette;
use crate::widgets::{
    ModalView, SIDEBAR_MIN_WIDTH, SIDEBAR_WIDTH, UiView, approval_modal_lines,
    command_palette_lines, composer_line, header_line, help_modal_lines, hint_line, palette_for,
    session_picker_lines, sidebar_lines, slash_popup_lines, transcript_lines, welcome_lines,
};

/// Render one complete application frame.
///
/// The header is always exactly one line, the composer and keybinding hint are
/// pinned to the bottom, and the transcript owns the remaining vertical space.
/// A context sidebar appears only on wide terminals and only when the
/// application state requests it.
pub fn render(frame: &mut Frame<'_>, state: &AppState) {
    let view = UiView::from_state(state);
    render_view(frame, &view);
}

/// Render a projected view.  Kept crate-visible so snapshot tests can exercise
/// every visual state without reaching into the sibling-owned state module.
pub(crate) fn render_view(frame: &mut Frame<'_>, view: &UiView) {
    let palette = palette_for(view);
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    frame.render_widget(
        Block::default().style(Style::default().bg(palette.canvas)),
        area,
    );

    let rows = Layout::vertical([
        Constraint::Length(1),
        Constraint::Fill(1),
        Constraint::Length(3),
        Constraint::Length(1),
    ])
    .split(area);

    render_header(frame, rows[0], view, &palette);
    render_body(frame, rows[1], view, &palette);
    render_composer(frame, rows[2], view, &palette);
    frame.render_widget(
        Paragraph::new(hint_line(&palette))
            .style(Style::default().bg(palette.canvas))
            .alignment(Alignment::Center),
        rows[3],
    );

    if view.modal.is_none() {
        render_slash_popup(frame, rows[1], view, &palette);
    }
    render_modal(frame, area, view, &palette);
}

fn render_header(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    frame.render_widget(
        Paragraph::new(header_line(view, palette)).style(palette.header()),
        area,
    );
}

fn render_body(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    if area.height == 0 || area.width == 0 {
        return;
    }
    let show_sidebar = view.show_sidebar
        && area.width >= SIDEBAR_MIN_WIDTH
        && area.width > SIDEBAR_WIDTH.saturating_add(40);

    if show_sidebar {
        let columns = Layout::horizontal([
            Constraint::Min(40),
            Constraint::Length(1),
            Constraint::Length(SIDEBAR_WIDTH),
        ])
        .split(area);
        render_transcript(frame, columns[0], view, palette);
        render_sidebar(frame, columns[2], view, palette);
    } else {
        render_transcript(frame, area, view, palette);
    }
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    let count = view.transcript.len();
    let title = if count == 0 {
        " Transcript ".to_owned()
    } else {
        format!(" Transcript  {count} ")
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.border_subtle))
        .style(Style::default().bg(palette.canvas))
        .title(Line::from(vec![
            Span::styled(
                title,
                Style::default()
                    .fg(palette.text_secondary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if view.is_streaming { " live " } else { "" },
                Style::default().fg(palette.info),
            ),
        ]));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    if view.is_empty() {
        render_welcome(frame, inner, view, palette);
        return;
    }

    let lines = transcript_lines(view, palette, usize::from(inner.width));
    let width = usize::from(inner.width.max(1));
    let total: usize = lines
        .iter()
        .map(|line| line.width().max(1).div_ceil(width))
        .sum();
    let paragraph = Paragraph::new(Text::from(lines))
        .style(Style::default().fg(palette.text_primary).bg(palette.canvas))
        .wrap(Wrap { trim: false });
    let scroll = total.saturating_sub(usize::from(inner.height));
    frame.render_widget(
        paragraph.scroll((u16::try_from(scroll).unwrap_or(u16::MAX), 0)),
        inner,
    );
}

fn render_welcome(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    let lines = welcome_lines(view, palette);
    let desired_height = u16::try_from(lines.len().saturating_add(2)).unwrap_or(u16::MAX);
    let height = desired_height.min(area.height);
    let width = area.width.saturating_sub(4).clamp(12, 76).min(area.width);
    let card = Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    );
    if card.width < 4 || card.height < 3 {
        return;
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.border_subtle))
        .style(Style::default().bg(palette.surface));
    let inner = block.inner(card);
    frame.render_widget(block, card);
    if inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(Text::from(lines))
            .style(Style::default().bg(palette.surface))
            .alignment(Alignment::Center)
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn render_sidebar(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.border_subtle))
        .style(Style::default().bg(palette.canvas))
        .title(Line::from(Span::styled(
            " Context ",
            Style::default()
                .fg(palette.text_secondary)
                .add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(Text::from(sidebar_lines(view, palette)))
            .style(Style::default().bg(palette.canvas))
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn render_composer(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.accent_primary))
        .style(Style::default().bg(palette.surface))
        .title(Line::from(Span::styled(
            " Compose ",
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(composer_line(view, palette, inner.width))
            .style(Style::default().bg(palette.surface)),
        inner,
    );
}

fn render_slash_popup(frame: &mut Frame<'_>, body: Rect, view: &UiView, palette: &Palette) {
    if view.slash_suggestions.is_empty() || body.width < 30 || body.height < 6 {
        return;
    }
    let rows = u16::try_from(view.slash_suggestions.len().min(6)).unwrap_or(6);
    let height = rows.saturating_add(2);
    if body.height <= height.saturating_add(1) {
        return;
    }
    let width = body.width.saturating_sub(4).clamp(28, 68);
    let area = Rect::new(
        body.x.saturating_add(1),
        body.y + body.height.saturating_sub(height),
        width.min(body.width),
        height,
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.accent_primary))
        .style(Style::default().bg(palette.elevated))
        .title(Line::from(Span::styled(
            " Commands ",
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(Clear, area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(Text::from(slash_popup_lines(view, palette, inner.width)))
            .style(Style::default().bg(palette.elevated)),
        inner,
    );
}

fn render_modal(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    let Some(modal) = view.modal else {
        return;
    };
    let (title, width, height, lines) = match modal {
        ModalView::Approval => (
            " Approval Required ",
            72,
            12,
            approval_modal_lines(view, palette),
        ),
        ModalView::CommandPalette => (
            " Command Palette ",
            74,
            20,
            command_palette_lines(view, palette),
        ),
        ModalView::SessionPicker => (
            " Session Picker ",
            68,
            18,
            session_picker_lines(view, palette),
        ),
        ModalView::Help => (" Help ", 66, 20, help_modal_lines(palette)),
    };
    let modal_area = centered_rect(area, width, height);
    if modal_area.width < 4 || modal_area.height < 3 {
        return;
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.accent_primary))
        .style(Style::default().bg(palette.elevated))
        .title(Line::from(Span::styled(
            title.to_owned(),
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )))
        .title_alignment(Alignment::Center);
    let inner = block.inner(modal_area);
    frame.render_widget(Clear, modal_area);
    frame.render_widget(block, modal_area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let padded = Rect::new(
        inner.x.saturating_add(1),
        inner.y,
        inner.width.saturating_sub(2),
        inner.height,
    );
    frame.render_widget(
        Paragraph::new(Text::from(lines))
            .style(
                Style::default()
                    .fg(palette.text_primary)
                    .bg(palette.elevated),
            )
            .wrap(Wrap { trim: false }),
        padded,
    );
}

fn centered_rect(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2)).max(1);
    let height = height.min(area.height.saturating_sub(2)).max(1);
    Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    )
}
