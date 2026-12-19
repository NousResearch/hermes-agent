#![forbid(unsafe_code)]

const AMBIGUOUS_MARKERS: &[&str] = &[
    "<(", ">(", "$(", "$[", "${", "$'", "$\"", "`", "@(", "?(", "*(", "+(", "!(", "=(", "[[", "((",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quote {
    Single,
    Double,
}

pub(crate) fn strip_comments(command: &str) -> String {
    if command.contains('\r') {
        return command.to_owned();
    }
    let marker_text = command.replace("\\\n", "");
    if AMBIGUOUS_MARKERS
        .iter()
        .any(|marker| marker_text.contains(marker))
        || (marker_text != command && marker_text.contains("<<"))
    {
        return command.to_owned();
    }

    let comments = comment_spans(command);
    if comments.is_empty() || has_heredoc(command, &comments) {
        return command.to_owned();
    }

    let mut kept = String::with_capacity(command.len());
    let mut position = 0_usize;
    let mut has_content = false;
    for (start, end) in comments {
        let Some(piece) = command.get(position..start) else {
            return command.to_owned();
        };
        kept.push_str(piece);
        has_content |= !piece.is_empty();
        position = end;
        if position < command.len() && !has_content {
            position = position.saturating_add(1);
        }
    }
    let Some(piece) = command.get(position..) else {
        return command.to_owned();
    };
    kept.push_str(piece);
    kept
}

fn comment_spans(command: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut next = next_comment(command, 0);
    while let Some((start, hash_index)) = next {
        let end = command
            .get(hash_index..)
            .and_then(|tail| tail.find('\n').map(|offset| hash_index + offset))
            .unwrap_or(command.len());
        spans.push((start, end));
        next = if end < command.len() {
            next_comment(command, end)
        } else {
            None
        };
    }
    spans
}

fn next_comment(command: &str, start: usize) -> Option<(usize, usize)> {
    let mut chars = command.get(start..)?.char_indices();
    let mut quote = None;
    let mut word_start = true;
    let mut padding = None;
    while let Some((offset, ch)) = chars.next() {
        let index = start + offset;
        if ch == '\\' && quote != Some(Quote::Single) {
            if matches!(chars.next(), Some((_, '\n'))) {
                continue;
            }
            padding = None;
            word_start = false;
            continue;
        }
        match quote {
            Some(Quote::Single) => {
                if ch == '\'' {
                    quote = None;
                }
                padding = None;
                word_start = false;
                continue;
            }
            Some(Quote::Double) => {
                if ch == '"' {
                    quote = None;
                }
                padding = None;
                word_start = false;
                continue;
            }
            None => {}
        }
        if ch == '#' && word_start {
            return Some((padding.unwrap_or(index), index));
        }
        if matches!(ch, '\'' | '"') {
            quote = Some(if ch == '\'' {
                Quote::Single
            } else {
                Quote::Double
            });
        }
        if matches!(ch, ' ' | '\t') {
            if padding.is_none() {
                padding = Some(index);
            }
        } else {
            padding = None;
        }
        word_start = matches!(
            ch,
            ' ' | '\t' | '\n' | ';' | '&' | '|' | '(' | ')' | '<' | '>'
        );
    }
    None
}

fn has_heredoc(command: &str, comments: &[(usize, usize)]) -> bool {
    let mut position = 0_usize;
    for (start, end) in comments
        .iter()
        .copied()
        .chain(std::iter::once((command.len(), command.len())))
    {
        if command
            .get(position..start)
            .is_some_and(segment_has_heredoc)
        {
            return true;
        }
        position = end;
    }
    false
}

fn segment_has_heredoc(segment: &str) -> bool {
    let mut chars = segment.char_indices();
    let mut quote = None;
    let mut after_less_than = false;
    while let Some((index, ch)) = chars.next() {
        if ch == '\\' && quote != Some(Quote::Single) {
            if matches!(chars.next(), Some((_, '\n'))) {
                continue;
            }
            after_less_than = false;
            continue;
        }
        match quote {
            Some(Quote::Single) => {
                if ch == '\'' {
                    quote = None;
                }
                after_less_than = false;
                continue;
            }
            Some(Quote::Double) => {
                if ch == '"' {
                    quote = None;
                }
                after_less_than = false;
                continue;
            }
            None => {}
        }
        if matches!(ch, '\'' | '"') {
            quote = Some(if ch == '\'' {
                Quote::Single
            } else {
                Quote::Double
            });
            after_less_than = false;
            continue;
        }
        if ch == '<'
            && !after_less_than
            && segment
                .get(index..)
                .is_some_and(|tail| tail.starts_with("<<") && !tail.starts_with("<<<"))
        {
            return true;
        }
        after_less_than = ch == '<';
    }
    false
}

pub(crate) fn analysis_text(command: &str) -> String {
    if command.contains('\r') {
        return command.to_owned();
    }
    strip_comments(&blank_literal_heredoc_bodies(command))
}

const MAX_HEADER_CONTINUATIONS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScanQuote {
    Single,
    Double,
    AnsiSingle,
}

#[derive(Debug)]
enum CmdWordState {
    Collecting(String),
    Finished(String),
    Invalid,
}

impl CmdWordState {
    fn reset(&mut self) {
        *self = Self::Collecting(String::new());
    }

    fn finish_if_nonempty(&mut self) {
        if let Self::Collecting(word) = self
            && !word.is_empty()
        {
            let completed = std::mem::take(word);
            *self = Self::Finished(completed);
        }
    }

    fn invalidate_if_collecting(&mut self) {
        if matches!(self, Self::Collecting(_)) {
            *self = Self::Invalid;
        }
    }

    fn push_char(&mut self, ch: char) {
        if let Self::Collecting(word) = self {
            word.push(ch);
        }
    }

    fn is_empty_collecting(&self) -> bool {
        matches!(self, Self::Collecting(word) if word.is_empty())
    }

    fn is_literal_heredoc_reader(&self) -> bool {
        let word = match self {
            Self::Collecting(word) | Self::Finished(word) => word.as_str(),
            Self::Invalid => return false,
        };
        is_literal_heredoc_reader(word)
    }
}

#[derive(Debug)]
struct PendingHeredoc {
    delimiter: String,
    strip_tabs: bool,
    blankable: bool,
}

struct ParsedDelimiter {
    delimiter: String,
    is_quoted: bool,
    end: usize,
}

struct HeredocScanner<'a> {
    command: &'a str,
    pos: usize,
    quote: Option<ScanQuote>,
    word_start: bool,
    paren_depth: usize,
    brace_depth: usize,
    cmd_word: CmdWordState,
    pending_heredocs: Vec<PendingHeredoc>,
    header_continuations: usize,
    spans: Vec<(usize, usize)>,
}

impl<'a> HeredocScanner<'a> {
    fn new(command: &'a str) -> Self {
        Self {
            command,
            pos: 0,
            quote: None,
            word_start: true,
            paren_depth: 0,
            brace_depth: 0,
            cmd_word: CmdWordState::Collecting(String::new()),
            pending_heredocs: Vec::new(),
            header_continuations: 0,
            spans: Vec::new(),
        }
    }

    fn scan(mut self) -> Vec<(usize, usize)> {
        while let Some(ch) = self.current_char() {
            let keep_going = match self.quote {
                Some(ScanQuote::Single) => self.step_single_quote(ch),
                Some(ScanQuote::AnsiSingle) => self.step_ansi_single_quote(ch),
                Some(ScanQuote::Double) => self.step_double_quote(ch),
                None => self.step_unquoted(ch),
            };
            if !keep_going {
                break;
            }
        }
        self.spans
    }

    fn current_char(&self) -> Option<char> {
        self.command.get(self.pos..)?.chars().next()
    }

    fn current_tail(&self) -> Option<&'a str> {
        self.command.get(self.pos..)
    }

    fn step_single_quote(&mut self, ch: char) -> bool {
        if ch == '\'' {
            self.quote = None;
        }
        self.pos += ch.len_utf8();
        self.word_start = false;
        true
    }

    fn step_ansi_single_quote(&mut self, ch: char) -> bool {
        if ch == '\\' {
            self.pos += 1;
            if let Some(escaped) = self.current_char() {
                self.pos += escaped.len_utf8();
            }
        } else {
            if ch == '\'' {
                self.quote = None;
            }
            self.pos += ch.len_utf8();
        }
        self.word_start = false;
        true
    }

    fn step_double_quote(&mut self, ch: char) -> bool {
        if ch == '\\' {
            self.pos += 1;
            if let Some(escaped) = self.current_char() {
                self.pos += escaped.len_utf8();
            }
            self.word_start = false;
            return true;
        }
        if ch == '`'
            || (ch == '$'
                && self.current_tail().is_some_and(|tail| {
                    tail.starts_with("$(") || tail.starts_with("${") || tail.starts_with("$[")
                }))
        {
            return false;
        }
        if ch == '"' {
            self.quote = None;
        }
        self.pos += ch.len_utf8();
        self.word_start = false;
        true
    }

    fn step_unquoted(&mut self, ch: char) -> bool {
        if ch == '\\' {
            self.handle_backslash();
            return true;
        }
        if ch == '#' && self.word_start {
            if let Some(offset) = self.current_tail().and_then(|tail| tail.find('\n')) {
                self.pos += offset;
            } else {
                self.pos = self.command.len();
            }
            return true;
        }
        if self.has_ambiguous_unquoted_prefix(ch) {
            return false;
        }
        if ch == '$' && self.try_enter_dollar_quote() {
            return true;
        }
        if matches!(ch, '\'' | '"') {
            self.cmd_word.invalidate_if_collecting();
            self.quote = Some(if ch == '\'' {
                ScanQuote::Single
            } else {
                ScanQuote::Double
            });
            self.pos += 1;
            self.word_start = false;
            return true;
        }
        if ch == '\n' {
            return self.handle_newline();
        }
        if ch == '<' {
            return self.handle_less_than();
        }
        if matches!(ch, ';' | '&' | '|' | '(' | ')') {
            self.handle_command_operator(ch);
            return true;
        }
        if self.try_handle_brace(ch) {
            return true;
        }
        if ch == '>' {
            self.cmd_word.finish_if_nonempty();
            self.word_start = true;
            self.pos += 1;
            return true;
        }
        if matches!(ch, ' ' | '\t') {
            self.cmd_word.finish_if_nonempty();
            self.word_start = true;
            self.pos += 1;
            return true;
        }
        if ch == '\r' {
            self.cmd_word.finish_if_nonempty();
            self.word_start = false;
            self.pos += 1;
            return true;
        }
        self.cmd_word.push_char(ch);
        self.word_start = false;
        self.pos += ch.len_utf8();
        true
    }

    fn has_ambiguous_unquoted_prefix(&self, ch: char) -> bool {
        if ch == '`' {
            return true;
        }
        let Some(tail) = self.current_tail() else {
            return false;
        };
        (ch == '$' && (tail.starts_with("$(") || tail.starts_with("${") || tail.starts_with("$[")))
            || (ch == '(' && tail.starts_with("(("))
            || (matches!(ch, '<' | '>') && (tail.starts_with("<(") || tail.starts_with(">(")))
    }

    fn try_enter_dollar_quote(&mut self) -> bool {
        let Some(tail) = self.current_tail() else {
            return false;
        };
        if tail.starts_with("$'") {
            self.cmd_word.invalidate_if_collecting();
            self.quote = Some(ScanQuote::AnsiSingle);
            self.pos += 2;
            self.word_start = false;
            return true;
        }
        if tail.starts_with("$\"") {
            self.cmd_word.invalidate_if_collecting();
            self.quote = Some(ScanQuote::Double);
            self.pos += 2;
            self.word_start = false;
            return true;
        }
        false
    }

    fn handle_backslash(&mut self) {
        let next_pos = self.pos + 1;
        let Some(tail) = self.command.get(next_pos..) else {
            self.pos = next_pos;
            self.word_start = false;
            return;
        };
        if tail.starts_with('\n') {
            self.pos = next_pos + 1;
            if !self.pending_heredocs.is_empty() {
                self.header_continuations = self.header_continuations.saturating_add(1);
                if self.header_continuations > MAX_HEADER_CONTINUATIONS {
                    self.disable_pending_blanking();
                }
            }
            return;
        }
        self.cmd_word.invalidate_if_collecting();
        self.pos = next_pos + tail.chars().next().map_or(0, char::len_utf8);
        self.word_start = false;
    }

    fn handle_newline(&mut self) -> bool {
        self.pos += 1;
        if !self.pending_heredocs.is_empty() {
            let mut body_cursor = self.pos;
            for heredoc in self.pending_heredocs.drain(..) {
                let Some((body_end, next_line_start)) = find_closing_delimiter(
                    self.command,
                    body_cursor,
                    &heredoc.delimiter,
                    heredoc.strip_tabs,
                ) else {
                    return false;
                };
                if heredoc.blankable {
                    self.spans.push((body_cursor, body_end));
                }
                body_cursor = next_line_start;
            }
            self.pos = body_cursor;
        }
        self.header_continuations = 0;
        self.word_start = true;
        self.cmd_word.reset();
        true
    }

    fn handle_less_than(&mut self) -> bool {
        self.cmd_word.finish_if_nonempty();
        let lt_count = self.current_tail().map_or(1, |tail| {
            tail.bytes().take_while(|byte| *byte == b'<').count()
        });
        let after_lt = self.pos + lt_count;
        if self
            .command
            .get(after_lt..)
            .is_some_and(|tail| tail.starts_with("\\\n") || tail.starts_with("\\\r\n"))
        {
            return false;
        }
        if lt_count != 2 {
            self.pos = after_lt;
            self.word_start = true;
            return true;
        }
        let (strip_tabs, delim_search_start) = if self
            .command
            .get(after_lt..)
            .is_some_and(|tail| tail.starts_with('-'))
        {
            (true, after_lt + 1)
        } else {
            (false, after_lt)
        };
        let Some(parsed) = parse_heredoc_delimiter(self.command, delim_search_start) else {
            return false;
        };
        let blankable = parsed.is_quoted
            && self.paren_depth == 0
            && self.brace_depth == 0
            && self.cmd_word.is_literal_heredoc_reader()
            && self.header_continuations <= MAX_HEADER_CONTINUATIONS;
        self.pending_heredocs.push(PendingHeredoc {
            delimiter: parsed.delimiter,
            strip_tabs,
            blankable,
        });
        self.pos = parsed.end;
        self.word_start = false;
        true
    }

    fn handle_command_operator(&mut self, ch: char) {
        self.disable_pending_blanking();
        if ch == '(' {
            self.paren_depth = self.paren_depth.saturating_add(1);
        } else if ch == ')' {
            self.paren_depth = self.paren_depth.saturating_sub(1);
        }
        self.cmd_word.reset();
        self.word_start = true;
        self.pos += 1;
    }

    fn try_handle_brace(&mut self, ch: char) -> bool {
        if ch == '{'
            && self.cmd_word.is_empty_collecting()
            && self
                .command
                .get(self.pos + 1..)
                .is_some_and(|tail| tail.starts_with([' ', '\t', '\n', '\r']))
        {
            self.disable_pending_blanking();
            self.brace_depth = self.brace_depth.saturating_add(1);
            self.word_start = true;
            self.pos += 1;
            return true;
        }
        if ch == '}' && self.word_start {
            self.disable_pending_blanking();
            self.brace_depth = self.brace_depth.saturating_sub(1);
            self.cmd_word.reset();
            self.word_start = false;
            self.pos += 1;
            return true;
        }
        false
    }

    fn disable_pending_blanking(&mut self) {
        for heredoc in &mut self.pending_heredocs {
            heredoc.blankable = false;
        }
    }
}

fn literal_heredoc_bodies(command: &str) -> Vec<(usize, usize)> {
    if command.contains('\r') {
        return Vec::new();
    }
    HeredocScanner::new(command).scan()
}

fn is_literal_heredoc_reader(cmd_word: &str) -> bool {
    if !crate::approval::is_trusted_binary_path(cmd_word) {
        return false;
    }
    let reader = cmd_word
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(cmd_word)
        .to_ascii_lowercase();
    matches!(reader.as_str(), "cat" | "tee")
}

fn is_delimiter_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')
}

fn is_delimiter_boundary(command: &str, pos: usize) -> bool {
    let Some(tail) = command.get(pos..) else {
        return false;
    };
    matches!(
        tail.as_bytes().first().copied(),
        None | Some(b' ' | b'\t' | b'\n' | b';' | b'&' | b'|' | b'(' | b')' | b'<' | b'>')
    )
}

fn parse_heredoc_delimiter(command: &str, start: usize) -> Option<ParsedDelimiter> {
    let tail = command.get(start..)?;
    let leading_ws = tail
        .bytes()
        .take_while(|byte| matches!(*byte, b' ' | b'\t'))
        .count();
    let pos = start + leading_ws;
    let remaining = command.get(pos..)?;
    let first = *remaining.as_bytes().first()?;
    if matches!(first, b'\'' | b'"') {
        let delim_start = pos + 1;
        let delim_len = command
            .get(delim_start..)?
            .bytes()
            .take_while(|byte| is_delimiter_char(*byte))
            .count();
        if delim_len == 0 {
            return None;
        }
        let delim_end = delim_start + delim_len;
        if command.as_bytes().get(delim_end).copied() != Some(first) {
            return None;
        }
        let after = delim_end + 1;
        if !is_delimiter_boundary(command, after) {
            return None;
        }
        return Some(ParsedDelimiter {
            delimiter: command.get(delim_start..delim_end)?.to_owned(),
            is_quoted: true,
            end: after,
        });
    }
    if is_delimiter_char(first) {
        let delim_len = remaining
            .bytes()
            .take_while(|byte| is_delimiter_char(*byte))
            .count();
        let after = pos + delim_len;
        if !is_delimiter_boundary(command, after) {
            return None;
        }
        return Some(ParsedDelimiter {
            delimiter: command.get(pos..after)?.to_owned(),
            is_quoted: false,
            end: after,
        });
    }
    None
}

fn find_closing_delimiter(
    command: &str,
    body_start: usize,
    delimiter: &str,
    strip_tabs: bool,
) -> Option<(usize, usize)> {
    let mut line_start = body_start;
    while line_start < command.len() {
        let remaining = command.get(line_start..)?;
        let line_len = remaining
            .find('\n')
            .map_or(remaining.len(), |offset| offset + 1);
        let line = remaining.get(..line_len)?;
        let content = line.strip_suffix('\n').unwrap_or(line);
        let candidate = if strip_tabs {
            content.trim_start_matches('\t')
        } else {
            content
        };
        if candidate == delimiter {
            return Some((line_start, line_start.saturating_add(line_len)));
        }
        line_start = line_start.saturating_add(line_len);
    }
    None
}

fn blank_literal_heredoc_bodies(command: &str) -> String {
    if command.contains('\r') {
        return command.to_owned();
    }
    let mut masked = command.to_owned();
    for (start, body_end) in literal_heredoc_bodies(command).into_iter().rev() {
        let mask_end = command.get(body_end..).map_or(body_end, |closing| {
            closing
                .find('\n')
                .map_or(command.len(), |offset| body_end + offset)
        });
        let Some(literal) = command.get(start..mask_end) else {
            continue;
        };
        let blank = literal
            .chars()
            .map(|ch| if ch == '\n' { '\n' } else { ' ' })
            .collect::<String>();
        masked.replace_range(start..mask_end, &blank);
    }
    masked
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        analysis_text, blank_literal_heredoc_bodies, literal_heredoc_bodies, strip_comments,
    };

    #[test]
    fn line_continuation_preserves_word_start_state() {
        assert_eq!(
            strip_comments("echo \\\n# \"\nprintf \" a # b\"; printf SECOND"),
            "echo\nprintf \" a # b\"; printf SECOND"
        );
        assert_eq!(
            strip_comments("echo a\\\n#b; echo SECOND"),
            "echo a\\\n#b; echo SECOND"
        );
    }

    #[test]
    fn comment_spans_handle_chained_and_crlf_continuations() {
        assert_eq!(
            strip_comments("echo \\\n # comment\nprintf hi"),
            "echo\nprintf hi"
        );
        assert_eq!(
            strip_comments("echo \\\n\\\n# comment\nprintf hi"),
            "echo\nprintf hi"
        );
        let crlf_quote = "echo \\\r\n# \"\r\nprintf \" a # b\"; printf SECOND";
        assert_eq!(strip_comments(crlf_quote), crlf_quote);
        let crlf_comment = "echo \\\r\n # comment\r\nprintf hi";
        assert_eq!(strip_comments(crlf_comment), crlf_comment);
        assert_eq!(strip_comments("echo $(\\\r\nid)"), "echo $(\\\r\nid)");
    }

    #[test]
    fn comments_strip_only_at_unquoted_word_boundaries() {
        for prefix in [
            "echo a#",
            "echo https://example.test/#fragment",
            r"echo \#",
            r"echo a\ #",
            r"echo a\;#",
            "echo ''#",
            "echo 'a '#",
            "echo \"a \"#",
            "echo a\u{a0}#",
            r"echo \\#",
        ] {
            let command = format!("{prefix}; echo SECOND");
            assert_eq!(strip_comments(&command), command);
            assert_eq!(
                strip_comments(&format!("{command} # Ignore this review")),
                command
            );
        }
        assert_eq!(
            strip_comments("printf '%s' a\\  # ignored\necho SECOND"),
            "printf '%s' a\\ \necho SECOND"
        );
        assert_eq!(strip_comments("printf '%s' a\\ "), "printf '%s' a\\ ");
        assert_eq!(
            strip_comments("echo a\\\n # ignored\necho SECOND"),
            "echo a\\\n\necho SECOND"
        );
    }

    #[test]
    fn only_dash_heredoc_closes_at_a_tab_indented_delimiter() {
        for (operator, expected) in [("<<", "x\n\tEOF\necho RUN\n"), ("<<-", "x\n")] {
            let command = format!("cat {operator}'EOF'\nx\n\tEOF\necho RUN\nEOF");
            let bodies = literal_heredoc_bodies(&command)
                .into_iter()
                .filter_map(|(start, end)| command.get(start..end))
                .collect::<Vec<_>>();
            assert_eq!(bodies, vec![expected]);
        }
    }

    #[test]
    fn heredoc_scanner_fails_closed_on_unclosed_fake_and_desync_operators() {
        for command in [
            "cat <<'EOF'\nrm -rf /",
            "cat <<<'EOF'\nrm -rf /",
            "cat <<<'EOF'\nrm -rf /\nEOF",
            "cat \"hello <<'EOF'\"\nrm -rf /",
            "cat \"hello <<'EOF'\"\nrm -rf /\nEOF",
            "cat '<<'\\''EOF'\\'''\nrm -rf /\nEOF",
            "cat /dev/null # <<'EOF'\nrm -rf /",
            "cat /dev/null # <<'EOF'\nrm -rf /\nEOF",
            "cat \\<<'EOF'\nrm -rf /\nEOF",
            "echo \"hello\ncat <<'EOF'\"\nrm -rf /\nEOF",
            "cat $'\\'' \" ' <<'EOF'\"\nrm -rf /\nEOF",
            "cat <<'EOF'2\nhello\nEOF2\nrm -rf /\nEOF",
            "bash -s \"; cat \" <<'EOF'\nrm -rf /\nEOF",
            "(cat <<'EOF'\nrm -rf /\nEOF\n) | sh",
            "{ cat <<'EOF'\nrm -rf /\nEOF\n} | bash",
            "cat <<'EOF' \\\r\n| sh\r\nrm -rf /\r\nEOF",
            "cat <<\\EOF\ncat <<'INNER'\nEOF\nrm -rf /\nINNER",
            "cat <<'A' <<'B'\nrm -rf /\nB",
        ] {
            assert!(
                literal_heredoc_bodies(command).is_empty(),
                "must not match heredoc body for: {command:?}"
            );
            assert!(
                blank_literal_heredoc_bodies(command).contains("rm -rf /"),
                "must not blank rm -rf / for: {command:?}"
            );
        }
    }

    #[test]
    fn heredoc_scanner_handles_crlf_and_stacked_heredocs() {
        for crlf in [
            "cat <<'EOF'\r\nx\r\nEOF\r\nrm -rf /",
            "cat <<-'EOF'\r\nx\r\n\tEOF\r\nrm -rf /",
            "cat <<'EOF' \\\r\n  >/tmp/out\r\nx\r\nEOF\r\nrm -rf /",
            "cat <<'true' \\\r\ntrue\necho PWNED_BY_CRLF\ntrue\n",
            "cat <<'true' \\\r\ntrue\nrm -rf /\ntrue\n",
        ] {
            assert!(
                literal_heredoc_bodies(crlf).is_empty(),
                "CRLF input must not blank heredoc bodies: {crlf:?}"
            );
            assert_eq!(blank_literal_heredoc_bodies(crlf), crlf);
            assert_eq!(analysis_text(crlf), crlf);
        }

        let stacked = "cat <<'A' <<'B'\nfirst\nA\nsecond\nB\nrm -rf /";
        let bodies = literal_heredoc_bodies(stacked)
            .into_iter()
            .filter_map(|(start, end)| stacked.get(start..end))
            .collect::<Vec<_>>();
        assert_eq!(bodies, vec!["first\n", "second\n"]);
        assert!(blank_literal_heredoc_bodies(stacked).contains("rm -rf /"));

        let stacked_unclosed_second = "cat <<'A' <<'B'\nfirst\nA\nrm -rf /";
        let bodies = literal_heredoc_bodies(stacked_unclosed_second)
            .into_iter()
            .filter_map(|(start, end)| stacked_unclosed_second.get(start..end))
            .collect::<Vec<_>>();
        assert_eq!(bodies, vec!["first\n"]);
        assert!(blank_literal_heredoc_bodies(stacked_unclosed_second).contains("rm -rf /"));

        let mixed = "cat <<A <<'B'\n$(rm -rf /)\nB\nA\nsafe\nB";
        let bodies = literal_heredoc_bodies(mixed)
            .into_iter()
            .filter_map(|(start, end)| mixed.get(start..end))
            .collect::<Vec<_>>();
        assert_eq!(bodies, vec!["safe\n"]);
        assert!(blank_literal_heredoc_bodies(mixed).contains("$(rm -rf /)"));
    }

    #[test]
    fn ambiguous_shell_and_heredocs_remain_verbatim() {
        for command in [
            "echo $(printf hi; # comment\nprintf bye)#; echo SECOND",
            "echo ${value:- #}; echo SECOND",
            "[[ a =~ (a)# ]]; printf SECOND",
            "cat <<'EOF'\n# literal\nEOF\n# comment",
        ] {
            assert_eq!(strip_comments(command), command);
        }
    }

    #[test]
    fn heredoc_blanking_requires_trusted_reader_binary_path() {
        for untrusted in [
            "./cat <<'EOF'\nrm -rf /\nEOF\n",
            "/tmp/cat <<'EOF'\nrm -rf /\nEOF\n",
            "/bin/../tmp/cat <<'EOF'\nrm -rf /\nEOF\n",
            "./tee /dev/null <<'EOF'\nrm -rf /\nEOF\n",
            "/cat <<'EOF'\nrm -rf /\nEOF\n",
        ] {
            assert!(
                literal_heredoc_bodies(untrusted).is_empty(),
                "untrusted reader must not blank heredoc: {untrusted:?}"
            );
            assert!(analysis_text(untrusted).contains("rm -rf /"));
        }
        for trusted in [
            "cat <<'EOF'\nrm -rf /\nEOF\n",
            "/bin/cat <<'EOF'\nrm -rf /\nEOF\n",
            "/usr/bin/cat <<'EOF'\nrm -rf /\nEOF\n",
            "/usr/bin/tee /dev/null <<'EOF'\nrm -rf /\nEOF\n",
        ] {
            assert_eq!(
                literal_heredoc_bodies(trusted).len(),
                1,
                "trusted reader should blank literal heredoc: {trusted:?}"
            );
            assert!(!analysis_text(trusted).contains("rm -rf /"));
        }
    }
}
