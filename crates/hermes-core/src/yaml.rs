//! Hardened YAML pre-parse guard rejecting anchors, aliases, merge keys, and non-ASCII line breaks.
//!
//! Call [`reject_yaml_aliases`] before passing untrusted YAML documents to `serde_yaml_ng` so
//! billion-laughs alias expansion and lexer-desync tricks (such as continuation-line quotes,
//! flow plain-colon quote desyncs, flow explicit keys, block-scalar quote leaks, and Unicode line
//! breaks) are rejected in linear time with constant stack space.

use crate::error::{HermesError, HermesResult};

#[derive(Clone, Copy)]
struct BlockScalarState {
    parent_indent: usize,
    content_indent: Option<usize>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LinePhase {
    #[default]
    Indent,
    AfterTab,
    AfterDash,
    Body,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LastToken {
    #[default]
    ValueStart,
    Plain,
    Other,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum BlockContext {
    #[default]
    None,
    Pending(usize),
    PlainContinuation(usize),
}

#[derive(Default)]
struct YamlScanState {
    quote: Option<u8>,
    escaped: bool,
    comment: bool,
    block_scalar: Option<BlockScalarState>,
    last_token: LastToken,
    block_context: BlockContext,
    mapping_indent: Option<usize>,
    last_dash_indent: Option<usize>,
    line_phase: LinePhase,
    line_start: usize,
    line_indent: usize,
    parent_indent: usize,
    flow_depth: usize,
}

impl YamlScanState {
    fn new() -> Self {
        Self::default()
    }

    fn reset_line_position(&mut self, index: usize) {
        self.mapping_indent = None;
        self.last_dash_indent = None;
        self.line_phase = LinePhase::Indent;
        self.line_start = index;
        self.line_indent = 0;
        self.parent_indent = 0;
    }

    fn reset_line(&mut self, index: usize) {
        self.last_token = LastToken::ValueStart;
        self.block_context = BlockContext::None;
        self.reset_line_position(index);
    }

    fn finish_line(&mut self, index: usize) {
        if self.flow_depth > 0 {
            self.reset_line_position(index);
            return;
        }
        let next_context = if matches!(self.line_phase, LinePhase::Indent | LinePhase::AfterTab) {
            self.block_context
        } else {
            let has_block_indicator =
                self.mapping_indent.is_some() || self.last_dash_indent.is_some();
            let owner_indent = self
                .mapping_indent
                .or(self.last_dash_indent)
                .unwrap_or(self.line_indent);
            match self.last_token {
                LastToken::ValueStart => {
                    if has_block_indicator {
                        BlockContext::Pending(owner_indent)
                    } else {
                        self.block_context
                    }
                }
                LastToken::Plain => match self.block_context {
                    BlockContext::PlainContinuation(indent) => {
                        BlockContext::PlainContinuation(indent)
                    }
                    BlockContext::Pending(indent) if !has_block_indicator => {
                        BlockContext::PlainContinuation(indent)
                    }
                    _ => BlockContext::PlainContinuation(owner_indent),
                },
                LastToken::Other => BlockContext::None,
            }
        };
        self.reset_line(index);
        self.block_context = next_context;
    }

    fn step_block_scalar(&mut self, bytes: &[u8], mut index: usize) -> usize {
        let Some(mut state) = self.block_scalar else {
            return index;
        };
        let line_begin = index;
        let mut spaces = 0_usize;
        while bytes.get(index) == Some(&b' ') {
            spaces += 1;
            index += 1;
        }
        if bytes
            .get(index)
            .is_none_or(|next| matches!(*next, b'\n' | b'\r'))
        {
            return skip_ascii_line_break(bytes, index);
        }
        let min_indent = state
            .content_indent
            .unwrap_or_else(|| state.parent_indent.saturating_add(1));
        if spaces <= state.parent_indent || spaces < min_indent {
            self.block_scalar = None;
            self.reset_line(line_begin);
            return line_begin;
        }
        if state.content_indent.is_none() {
            state.content_indent = Some(spaces);
            self.block_scalar = Some(state);
        }
        while bytes
            .get(index)
            .is_some_and(|next| !matches!(*next, b'\n' | b'\r'))
        {
            index += 1;
        }
        skip_ascii_line_break(bytes, index)
    }

    fn step_quote(&mut self, bytes: &[u8], index: usize, delimiter: u8) -> usize {
        let byte = bytes[index];
        match delimiter {
            b'"' => {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.quote = None;
                    self.last_token = LastToken::Other;
                }
            }
            b'\'' if byte == b'\'' => {
                if bytes.get(index + 1) == Some(&b'\'') {
                    return index + 2;
                }
                self.quote = None;
                self.last_token = LastToken::Other;
            }
            _ => {}
        }
        index + 1
    }

    fn update_indent(&mut self, bytes: &[u8], index: usize, byte: u8) {
        if self.flow_depth == 0
            && matches!(self.line_phase, LinePhase::Indent | LinePhase::AfterTab)
        {
            let is_deeper_than = |parent: usize| {
                self.line_indent > parent
                    || (self.line_phase == LinePhase::AfterTab && self.line_indent >= parent)
            };
            match self.block_context {
                BlockContext::PlainContinuation(parent) if is_deeper_than(parent) => {
                    self.last_token = LastToken::Other;
                }
                BlockContext::Pending(parent) if is_deeper_than(parent) => {}
                BlockContext::PlainContinuation(_) | BlockContext::Pending(_) => {
                    self.block_context = BlockContext::None;
                }
                BlockContext::None => {}
            }
        }
        let is_seq_dash = self.last_token == LastToken::ValueStart
            && byte == b'-'
            && is_yaml_space_or_eol(bytes.get(index + 1).copied());
        match self.line_phase {
            LinePhase::Indent => {
                self.line_phase = if is_seq_dash {
                    LinePhase::AfterDash
                } else {
                    LinePhase::Body
                };
            }
            LinePhase::AfterDash => {
                if !is_seq_dash {
                    self.line_phase = LinePhase::Body;
                    if !matches!(byte, b'|' | b'>') {
                        self.parent_indent = index.saturating_sub(self.line_start);
                    }
                }
            }
            LinePhase::AfterTab => {
                self.line_phase = LinePhase::Body;
            }
            LinePhase::Body => {}
        }
    }

    fn starts_mapping_indicator(&self, byte: u8, next: Option<u8>, at_value_start: bool) -> bool {
        match byte {
            b':' => {
                is_yaml_space_or_eol(next)
                    || (self.flow_depth > 0
                        && (self.last_token != LastToken::Plain
                            || matches!(next, Some(b',' | b'[' | b']' | b'{' | b'}'))))
            }
            b'?' => at_value_start && (self.flow_depth > 0 || is_yaml_space_or_eol(next)),
            _ => false,
        }
    }

    fn step_plain(&mut self, bytes: &[u8], mut index: usize) -> HermesResult<usize> {
        let byte = bytes[index];
        if byte == b'#' && (index == 0 || is_yaml_space_or_eol(Some(bytes[index - 1]))) {
            self.comment = true;
            return Ok(index + 1);
        }
        self.update_indent(bytes, index, byte);
        let at_value_start = self.last_token == LastToken::ValueStart;
        match byte {
            b'|' | b'>' if self.flow_depth == 0 && at_value_start => {
                if let Some((explicit_indent, next_index)) =
                    parse_block_scalar_header(bytes, index + 1)
                {
                    self.block_scalar = Some(BlockScalarState {
                        parent_indent: self.parent_indent,
                        content_indent: explicit_indent
                            .map(|d| self.parent_indent.saturating_add(d)),
                    });
                    self.last_token = LastToken::Other;
                    self.block_context = BlockContext::None;
                    return Ok(next_index);
                }
                self.last_token = LastToken::Plain;
            }
            b'"' | b'\'' if at_value_start => {
                self.quote = Some(byte);
                self.escaped = false;
                self.last_token = LastToken::Other;
            }
            b'!' if at_value_start => {
                while bytes.get(index).is_some_and(|next| {
                    !is_yaml_space_or_eol(Some(*next))
                        && !matches!(*next, b',' | b'[' | b']' | b'{' | b'}')
                }) {
                    index += 1;
                }
                return Ok(index);
            }
            b'[' | b'{' if at_value_start => {
                self.flow_depth = self.flow_depth.saturating_add(1);
                self.last_token = LastToken::ValueStart;
            }
            b']' | b'}' if self.flow_depth > 0 => {
                self.flow_depth -= 1;
                self.last_token = LastToken::Other;
            }
            b',' if self.flow_depth > 0 => self.last_token = LastToken::ValueStart,
            b':' | b'?'
                if self.starts_mapping_indicator(
                    byte,
                    bytes.get(index + 1).copied(),
                    at_value_start,
                ) =>
            {
                if self.flow_depth == 0 {
                    self.mapping_indent = Some(self.parent_indent);
                }
                self.last_token = LastToken::ValueStart;
            }
            b'-' if self.flow_depth == 0
                && at_value_start
                && is_yaml_space_or_eol(bytes.get(index + 1).copied()) =>
            {
                if self.line_phase == LinePhase::AfterDash {
                    self.last_dash_indent = Some(index.saturating_sub(self.line_start));
                }
                self.last_token = LastToken::ValueStart;
            }
            b'<' if starts_merge_key(bytes, index) => {
                return Err(HermesError::Security(
                    "YAML merge keys are forbidden".to_owned(),
                ));
            }
            b'&' | b'*' if starts_anchor_or_alias(bytes, index, at_value_start) => {
                return Err(HermesError::Security(
                    "YAML anchors and aliases are forbidden".to_owned(),
                ));
            }
            _ => self.last_token = LastToken::Plain,
        }
        Ok(index + 1)
    }
}

/// Reject YAML anchors, aliases, merge keys, and non-ASCII line breaks before deserialization.
pub fn reject_yaml_aliases(yaml: &str) -> HermesResult<()> {
    if yaml
        .chars()
        .any(|ch| matches!(ch, '\u{0085}' | '\u{2028}' | '\u{2029}'))
    {
        return Err(HermesError::Security(
            "YAML document contains a forbidden Unicode line break".to_owned(),
        ));
    }

    let bytes = yaml.as_bytes();
    let mut state = YamlScanState::new();
    let mut index = 0_usize;
    while index < bytes.len() {
        if state.block_scalar.is_some() {
            index = state.step_block_scalar(bytes, index);
            continue;
        }
        let byte = bytes[index];
        if state.comment {
            if matches!(byte, b'\n' | b'\r') {
                state.comment = false;
                index = skip_ascii_line_break(bytes, index);
                state.finish_line(index);
            } else {
                index += 1;
            }
            continue;
        }
        if let Some(delimiter) = state.quote {
            index = state.step_quote(bytes, index, delimiter);
            continue;
        }
        if matches!(byte, b'\n' | b'\r') {
            index = skip_ascii_line_break(bytes, index);
            state.finish_line(index);
        } else if matches!(byte, b' ' | b'\t') {
            if state.line_phase == LinePhase::Indent {
                if byte == b' ' {
                    state.line_indent += 1;
                    state.parent_indent = state.line_indent;
                } else {
                    state.line_phase = LinePhase::AfterTab;
                }
            }
            index += 1;
        } else {
            index = state.step_plain(bytes, index)?;
        }
    }
    if state.quote.is_some() {
        return Err(HermesError::Security(
            "unterminated quoted string in YAML document".to_owned(),
        ));
    }
    Ok(())
}

fn starts_merge_key(bytes: &[u8], index: usize) -> bool {
    if bytes.get(index + 1) != Some(&b'<') {
        return false;
    }
    let mut colon = index + 2;
    while bytes
        .get(colon)
        .is_some_and(|next| matches!(*next, b' ' | b'\t'))
    {
        colon += 1;
    }
    bytes.get(colon) == Some(&b':')
}

fn starts_anchor_or_alias(bytes: &[u8], index: usize, at_value_start: bool) -> bool {
    (at_value_start && is_yaml_anchor_start(bytes.get(index + 1).copied()))
        || (is_yaml_token_boundary(bytes, index)
            && bytes
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_alphanumeric() || matches!(*next, b'_' | b'-')))
}

fn skip_ascii_line_break(bytes: &[u8], index: usize) -> usize {
    match bytes.get(index).copied() {
        Some(b'\r') if bytes.get(index + 1) == Some(&b'\n') => index + 2,
        Some(b'\r' | b'\n') => index + 1,
        _ => index,
    }
}

fn is_yaml_space_or_eol(byte: Option<u8>) -> bool {
    byte.is_none_or(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

fn is_yaml_anchor_start(byte: Option<u8>) -> bool {
    byte.is_some_and(|b| {
        !matches!(
            b,
            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'[' | b']' | b'{' | b'}'
        )
    })
}

fn parse_block_scalar_header(bytes: &[u8], mut index: usize) -> Option<(Option<usize>, usize)> {
    let mut explicit_indent = None;
    while let Some(byte) = bytes.get(index).copied() {
        match byte {
            b'1'..=b'9' => {
                explicit_indent = Some(usize::from(byte - b'0'));
            }
            b'-' | b'+' | b'0' => {}
            _ => break,
        }
        index += 1;
    }
    let mut saw_space = false;
    while bytes
        .get(index)
        .is_some_and(|next| matches!(*next, b' ' | b'\t'))
    {
        saw_space = true;
        index += 1;
    }
    if bytes.get(index) == Some(&b'#') && saw_space {
        while bytes
            .get(index)
            .is_some_and(|next| !matches!(*next, b'\n' | b'\r'))
        {
            index += 1;
        }
    }
    if bytes
        .get(index)
        .is_none_or(|next| matches!(*next, b'\n' | b'\r'))
    {
        Some((explicit_indent, skip_ascii_line_break(bytes, index)))
    } else {
        None
    }
}

fn is_yaml_token_boundary(bytes: &[u8], index: usize) -> bool {
    index == 0
        || matches!(
            bytes[index - 1],
            b' ' | b'\t' | b'\r' | b'\n' | b':' | b'-' | b'[' | b',' | b'{'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_anchors_after_continuation_line_quotes() {
        let cases = [
            "name: s\ndescription: hello\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            "name: s\ndescription: hello\n  'stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  'close\n",
            "name: s\ndescription:\n  hello\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            "name: s\ndescription: hello\n\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            "name: s\ndescription: hello\n\t\"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n\t\"close\n",
            "name: s\ntags:\n  - hello\n    \"stray\nauthor: &a x\nversion: ok\n  \"close\n",
            "name: s\ntags: [hello\n  \"stray, &a, *a, \"close\"]\n",
        ];
        for (idx, yaml) in cases.iter().enumerate() {
            assert!(
                matches!(reject_yaml_aliases(yaml), Err(HermesError::Security(_))),
                "case {idx} must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn catches_flow_plain_colon_quote_desync_and_explicit_keys() {
        let cases = [
            "extra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]",
            "extra: [a:\"]\n<<: *x\nz: [b:\"]",
            "extra: [a:']\nanchor: &x 1\nalias: *x\nz: [b:']",
            "extra: [a:']\n<<: *x\nz: [b:']",
            "? &$a\n: 1",
            "{\"a\":&x 1}",
            "{\"a\":*x}",
            "{\"a\": &$a}",
            "{\"a\":\"b\", \"c\":&$x 1}",
            "[a: &x 1]",
            "[a:\"x\", &y 2]",
            "tags: [foo? \"stray, &x a, *x, bar? \"close]",
            "{?&a 1: 2, ?*a: 3}",
            "[?&a 1, ?*a]",
            "{\"a\" :&x 1}",
            "{?&a: 1}",
            "{?:\"&x\", \"b\": &y 1}",
            "{?:&x}",
            "a: 1 # comment\u{2028}b: &x 2\nc: *x\n",
            "a: \"unterminated\n",
        ];
        for yaml in cases {
            assert!(
                matches!(reject_yaml_aliases(yaml), Err(HermesError::Security(_))),
                "must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn allows_benign_quoted_strings_comments_flow_colons_and_block_scalars() {
        let cases = [
            "foo: \"a * b\"\n",
            "url: \"https://x?a=1&b=2\"\n",
            "pattern: \"*.rs\"\n",
            "# *not_an_alias &also_not\nkey: value\n",
            "note: |\n  \"unmatched\n  *literal &anchor\n  <<: not-merge\nnext: ok\n",
            "note: >-\n  *literal and &anchor\nnext: ok\n",
            "{\"a\":\"&not-an-anchor\"}",
            "{\"a\":'b'}",
            "{\"a\":[1]}",
            "{\"a\":,}",
            "extra: [https://example.com]",
            "extra: [http://example.com]",
            "{\"url\": \"https://example.com\"}",
            "extra: [a:\"]",
            "extra: [a:']",
            "{?\"&x\": 1}",
            "{?\"}\": 1, \"a &x\": 2}",
            "{? :\"&x\"}",
            "{?:\"&x\"}",
            "{\"a\"\t:\"b\"}",
            "name: s\ndescription:\n  \"R&D * safe &anchor *alias\"\n",
            "name: s\ntags: [\n  \"a & b\",\n  # comment\n  \"c * d\"\n]\n",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "must be allowed:\n{yaml}"
            );
        }
    }
}
