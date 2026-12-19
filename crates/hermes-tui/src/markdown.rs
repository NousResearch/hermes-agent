//! Streaming-friendly Markdown rendering into styled terminal lines.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::theme::Palette;

/// Renders CommonMark input as owned, styled ratatui lines.
///
/// Headings, emphasis, strong text, inline code, fenced code language pills,
/// lists, and blockquotes receive semantic palette styles. Text is wrapped at
/// word boundaries using terminal display width rather than UTF-8 byte length;
/// long words and code fragments are split only when necessary.
#[must_use]
pub fn render_markdown(input: &str, palette: &Palette, max_width: usize) -> Vec<Line<'static>> {
    if max_width == 0 {
        return Vec::new();
    }

    let parser = Parser::new_ext(input, Options::ENABLE_STRIKETHROUGH);
    let mut renderer = MarkdownRenderer::new(palette, max_width);
    for event in parser {
        renderer.handle_event(event);
    }
    renderer.finish()
}

#[derive(Debug, Clone)]
struct StyledText {
    text: String,
    style: Style,
}

#[derive(Debug, Clone)]
struct WrapToken {
    text: String,
    style: Style,
    whitespace: bool,
}

#[derive(Debug, Clone)]
struct ItemPrefix {
    first: String,
    continuation: String,
}

#[derive(Debug)]
struct ListContext {
    next_number: Option<u64>,
    item: Option<ItemPrefix>,
}

#[derive(Debug)]
struct CodeBuffer {
    language: String,
    text: String,
    fenced: bool,
}

struct MarkdownRenderer<'a> {
    palette: &'a Palette,
    width: usize,
    lines: Vec<Line<'static>>,
    inline: Vec<StyledText>,
    styles: Vec<Style>,
    lists: Vec<ListContext>,
    quote_depth: usize,
    code: Option<CodeBuffer>,
}

impl<'a> MarkdownRenderer<'a> {
    fn new(palette: &'a Palette, width: usize) -> Self {
        Self {
            palette,
            width,
            lines: Vec::new(),
            inline: Vec::new(),
            styles: vec![palette.surface()],
            lists: Vec::new(),
            quote_depth: 0,
            code: None,
        }
    }

    fn handle_event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start_tag(tag),
            Event::End(tag) => self.end_tag(tag),
            Event::Text(text) => {
                if let Some(code) = &mut self.code {
                    code.text.push_str(text.as_ref());
                } else {
                    self.push_text(text.as_ref(), self.current_style());
                }
            }
            Event::Code(code) => {
                let style = self.current_style().patch(self.palette.code_block());
                self.push_text(code.as_ref(), style);
            }
            Event::SoftBreak => self.push_text(" ", self.current_style()),
            Event::HardBreak => self.flush_inline(false),
            Event::Rule => {
                self.flush_inline(true);
                self.lines.push(Line::from(Span::styled(
                    "─".repeat(self.width),
                    self.palette.border(),
                )));
                self.push_blank();
            }
            _ => {}
        }
    }

    fn start_tag(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => self.flush_inline(false),
            Tag::Heading { level, .. } => {
                self.flush_inline(true);
                self.styles.push(self.heading_style(level));
            }
            Tag::BlockQuote(_) => {
                self.flush_inline(false);
                self.quote_depth = self.quote_depth.saturating_add(1);
            }
            Tag::CodeBlock(kind) => {
                self.flush_inline(false);
                let (language, fenced) = match kind {
                    CodeBlockKind::Fenced(language) => {
                        let label = language.split_whitespace().next().unwrap_or("").to_owned();
                        (label, true)
                    }
                    CodeBlockKind::Indented => (String::new(), false),
                };
                self.code = Some(CodeBuffer {
                    language,
                    text: String::new(),
                    fenced,
                });
            }
            Tag::List(first_number) => {
                self.flush_inline(false);
                self.lists.push(ListContext {
                    next_number: first_number,
                    item: None,
                });
            }
            Tag::Item => {
                self.flush_inline(false);
                self.start_list_item();
            }
            Tag::Strong => {
                let style = self.current_style().add_modifier(Modifier::BOLD);
                self.styles.push(style);
            }
            Tag::Emphasis => {
                let modifier = if self.palette.no_color {
                    Modifier::DIM
                } else {
                    Modifier::ITALIC
                };
                let style = self.current_style().add_modifier(modifier);
                self.styles.push(style);
            }
            Tag::Strikethrough => {
                let modifier = if self.palette.no_color {
                    Modifier::DIM
                } else {
                    Modifier::CROSSED_OUT
                };
                let style = self.current_style().add_modifier(modifier);
                self.styles.push(style);
            }
            Tag::Link { .. } | Tag::Image { .. } => {
                let style = if self.palette.no_color {
                    self.current_style().add_modifier(Modifier::REVERSED)
                } else {
                    self.current_style()
                        .fg(self.palette.accent_hover)
                        .add_modifier(Modifier::UNDERLINED)
                };
                self.styles.push(style);
            }
            _ => {}
        }
    }

    fn end_tag(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => {
                let separate = self.lists.is_empty() && self.quote_depth == 0;
                self.flush_inline(separate);
            }
            TagEnd::Heading(_) => {
                self.flush_inline(true);
                self.pop_style();
            }
            TagEnd::BlockQuote(_) => {
                self.flush_inline(false);
                self.quote_depth = self.quote_depth.saturating_sub(1);
                self.push_blank();
            }
            TagEnd::CodeBlock => {
                if let Some(code) = self.code.take() {
                    self.render_code_block(&code);
                }
            }
            TagEnd::List(_) => {
                self.flush_inline(false);
                let _ = self.lists.pop();
                if self.lists.is_empty() {
                    self.push_blank();
                }
            }
            TagEnd::Item => {
                self.flush_inline(false);
                if let Some(list) = self.lists.last_mut() {
                    list.item = None;
                }
            }
            TagEnd::Strong
            | TagEnd::Emphasis
            | TagEnd::Strikethrough
            | TagEnd::Link
            | TagEnd::Image => self.pop_style(),
            _ => {}
        }
    }

    fn current_style(&self) -> Style {
        self.styles
            .last()
            .copied()
            .unwrap_or_else(|| self.palette.surface())
    }

    fn pop_style(&mut self) {
        if self.styles.len() > 1 {
            let _ = self.styles.pop();
        }
    }

    fn heading_style(&self, level: HeadingLevel) -> Style {
        if self.palette.no_color {
            return self.palette.header();
        }
        let foreground = match level {
            HeadingLevel::H1 => self.palette.accent_primary,
            HeadingLevel::H2 => self.palette.accent_hover,
            _ => self.palette.text_primary,
        };
        self.current_style()
            .fg(foreground)
            .add_modifier(Modifier::BOLD)
    }

    fn push_text(&mut self, text: &str, style: Style) {
        if text.is_empty() {
            return;
        }
        if let Some(last) = self.inline.last_mut()
            && last.style == style
        {
            last.text.push_str(text);
            return;
        }
        self.inline.push(StyledText {
            text: text.to_owned(),
            style,
        });
    }

    fn start_list_item(&mut self) {
        let depth = self.lists.len();
        let Some(list) = self.lists.last_mut() else {
            return;
        };
        let marker = match list.next_number {
            Some(number) => {
                list.next_number = Some(number.saturating_add(1));
                format!("{number}.")
            }
            None => "•".to_owned(),
        };
        let indentation = "  ".repeat(depth.saturating_sub(1));
        let first = format!("{indentation}{marker} ");
        let continuation = " ".repeat(UnicodeWidthStr::width(first.as_str()));
        list.item = Some(ItemPrefix {
            first,
            continuation,
        });
    }

    fn active_item(&self) -> Option<ItemPrefix> {
        self.lists.iter().rev().find_map(|list| list.item.clone())
    }

    fn flush_inline(&mut self, space_after: bool) {
        let has_text = self
            .inline
            .iter()
            .any(|segment| segment.text.chars().any(|ch| !ch.is_whitespace()));
        if has_text {
            let quote = "│ ".repeat(self.quote_depth);
            let item = self.active_item();
            let (item_first, item_continuation) = match item {
                Some(item) => (item.first, item.continuation),
                None => (String::new(), String::new()),
            };
            let first = format!("{quote}{item_first}");
            let continuation = format!("{quote}{item_continuation}");
            let segments = std::mem::take(&mut self.inline);
            let wrapped = wrap_inline_segments(
                &segments,
                &first,
                &continuation,
                self.palette.muted(),
                self.width,
            );
            self.lines.extend(wrapped);
        } else {
            self.inline.clear();
        }
        if space_after {
            self.push_blank();
        }
    }

    fn render_code_block(&mut self, code: &CodeBuffer) {
        if code.fenced {
            let raw_label = if code.language.is_empty() {
                "code"
            } else {
                code.language.as_str()
            };
            let label = truncate_to_width(raw_label, self.width.saturating_sub(2));
            let pill = format!(" {label} ");
            let remaining = self
                .width
                .saturating_sub(UnicodeWidthStr::width(pill.as_str()));
            let rule = if remaining > 1 {
                format!(" {}", "─".repeat(remaining - 1))
            } else {
                String::new()
            };
            let mut spans = vec![Span::styled(pill, self.palette.accent_badge())];
            if !rule.is_empty() {
                spans.push(Span::styled(rule, self.palette.border()));
            }
            self.lines.push(Line::from(spans));
        }

        let content_width = self.width.saturating_sub(2).max(1);
        let code_style = self.palette.code_block();
        let mut source_lines = code.text.lines().peekable();
        if source_lines.peek().is_none() {
            self.lines.push(Line::from(Span::styled("  ", code_style)));
        }
        for source_line in source_lines {
            for wrapped in wrap_code_line(source_line, content_width) {
                self.lines
                    .push(Line::from(Span::styled(format!("  {wrapped}"), code_style)));
            }
        }
        self.push_blank();
    }

    fn push_blank(&mut self) {
        if self.lines.is_empty() {
            return;
        }
        if self.lines.last().is_some_and(line_is_blank) {
            return;
        }
        if self.quote_depth > 0 {
            let bars = "│ ".repeat(self.quote_depth);
            self.lines.push(Line::from(Span::styled(
                bars.trim_end().to_owned(),
                self.palette.muted(),
            )));
        } else {
            self.lines.push(Line::default());
        }
    }

    fn finish(mut self) -> Vec<Line<'static>> {
        self.flush_inline(false);
        while self.lines.last().is_some_and(line_is_blank) {
            let _ = self.lines.pop();
        }
        self.lines
    }
}

fn wrap_inline_segments(
    segments: &[StyledText],
    first_prefix: &str,
    continuation_prefix: &str,
    prefix_style: Style,
    width: usize,
) -> Vec<Line<'static>> {
    let mut tokens = tokenize(segments);
    let mut lines = Vec::new();
    let mut first_line = true;

    while !tokens.is_empty() {
        while tokens.front().is_some_and(|token| token.whitespace) {
            let _ = tokens.pop_front();
        }
        if tokens.is_empty() {
            break;
        }

        let raw_prefix = if first_line {
            first_prefix
        } else {
            continuation_prefix
        };
        let prefix = truncate_to_width(raw_prefix, width.saturating_sub(1));
        let available = width
            .saturating_sub(UnicodeWidthStr::width(prefix.as_str()))
            .max(1);
        let mut content = Vec::new();
        let mut used = 0usize;
        let mut pending_space = None;

        while let Some(token) = tokens.pop_front() {
            if token.whitespace {
                if used > 0 {
                    pending_space = Some(token.style);
                }
                continue;
            }

            let separator_width = usize::from(used > 0 && pending_space.is_some());
            let token_width = UnicodeWidthStr::width(token.text.as_str());
            if used
                .saturating_add(separator_width)
                .saturating_add(token_width)
                <= available
            {
                if separator_width == 1 {
                    let style = pending_space.unwrap_or(token.style);
                    push_styled_text(&mut content, " ".to_owned(), style);
                    used = used.saturating_add(1);
                }
                used = used.saturating_add(token_width);
                push_styled_text(&mut content, token.text, token.style);
                pending_space = None;
                continue;
            }

            if used > 0 {
                tokens.push_front(token);
                break;
            }

            let (head, tail) = split_at_width(&token.text, available);
            let head_width = UnicodeWidthStr::width(head.as_str());
            if !tail.is_empty() {
                tokens.push_front(WrapToken {
                    text: tail,
                    style: token.style,
                    whitespace: false,
                });
            }
            push_styled_text(&mut content, head, token.style);
            used = used.saturating_add(head_width);
            break;
        }

        if used == 0 {
            continue;
        }
        let mut line_spans = Vec::new();
        if !prefix.is_empty() {
            line_spans.push(Span::styled(prefix, prefix_style));
        }
        line_spans.extend(
            content
                .into_iter()
                .map(|segment| Span::styled(segment.text, segment.style)),
        );
        lines.push(Line::from(line_spans));
        first_line = false;
    }

    lines
}

fn tokenize(segments: &[StyledText]) -> VecDeque<WrapToken> {
    let mut tokens = VecDeque::new();
    for segment in segments {
        let mut current = String::new();
        let mut current_kind = None;
        for ch in segment.text.chars() {
            let whitespace = ch.is_whitespace();
            if current_kind.is_some_and(|kind| kind != whitespace) && !current.is_empty() {
                tokens.push_back(WrapToken {
                    text: std::mem::take(&mut current),
                    style: segment.style,
                    whitespace: current_kind.unwrap_or(false),
                });
            }
            current_kind = Some(whitespace);
            current.push(ch);
        }
        if !current.is_empty() {
            tokens.push_back(WrapToken {
                text: current,
                style: segment.style,
                whitespace: current_kind.unwrap_or(false),
            });
        }
    }
    tokens
}

fn push_styled_text(output: &mut Vec<StyledText>, text: String, style: Style) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = output.last_mut()
        && last.style == style
    {
        last.text.push_str(&text);
        return;
    }
    output.push(StyledText { text, style });
}

fn wrap_code_line(text: &str, width: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }
    let expanded = text.replace('\t', "    ");
    let mut remaining = expanded;
    let mut output = Vec::new();
    while UnicodeWidthStr::width(remaining.as_str()) > width {
        let (head, tail) = split_at_width(&remaining, width);
        if head.is_empty() {
            break;
        }
        output.push(head);
        remaining = tail;
    }
    output.push(remaining);
    output
}

fn split_at_width(text: &str, width: usize) -> (String, String) {
    if text.is_empty() {
        return (String::new(), String::new());
    }
    let mut used = 0usize;
    let mut split_at = text.len();
    for (index, ch) in text.char_indices() {
        let character_width = UnicodeWidthChar::width(ch).unwrap_or(0);
        if used > 0 && used.saturating_add(character_width) > width {
            split_at = index;
            break;
        }
        if used == 0 && character_width > width {
            split_at = index + ch.len_utf8();
            break;
        }
        used = used.saturating_add(character_width);
    }
    (text[..split_at].to_owned(), text[split_at..].to_owned())
}

fn truncate_to_width(text: &str, width: usize) -> String {
    let mut output = String::new();
    let mut used = 0usize;
    for ch in text.chars() {
        let character_width = UnicodeWidthChar::width(ch).unwrap_or(0);
        if used.saturating_add(character_width) > width {
            break;
        }
        output.push(ch);
        used = used.saturating_add(character_width);
    }
    output
}

fn line_is_blank(line: &Line<'_>) -> bool {
    line.spans.iter().all(|span| span.content.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::wrap_code_line;

    #[test]
    fn wrap_code_line_handles_ascii_utf8_and_degenerate_inputs() {
        assert_eq!(wrap_code_line("abcdefgh", 3), ["abc", "def", "gh"]);
        assert_eq!(wrap_code_line("é界🙂z", 2), ["é", "界", "🙂", "z"]);
        assert_eq!(wrap_code_line("a界", 0), ["a", "界", ""]);
        assert_eq!(wrap_code_line("", 0), [""]);
    }
}
