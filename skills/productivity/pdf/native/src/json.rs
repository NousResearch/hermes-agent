//! Minimal zero-dependency UTF-8 JSON serializer and flat-object parser.
//!
//! Explicit bounds protect against hostile input files.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Maximum JSON input size accepted for form-value files (16 MiB).
pub const MAX_JSON_INPUT_BYTES: usize = 16 << 20;
/// Maximum number of top-level keys accepted in a form-value JSON object.
pub const MAX_JSON_ENTRIES: usize = 65_536;

/// JSON value variants emitted or parsed by `hermes-pdfc`.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl From<bool> for JsonValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i64> for JsonValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<usize> for JsonValue {
    fn from(v: usize) -> Self {
        Self::Int(i64::try_from(v).unwrap_or(i64::MAX))
    }
}

impl From<f64> for JsonValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<String> for JsonValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

impl From<&str> for JsonValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}

impl JsonValue {
    /// Serializes this value as compact UTF-8 JSON (matching `json.dumps` with `ensure_ascii=False`).
    #[must_use]
    pub fn to_compact_string(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_into(&mut out, None, 0);
        out
    }

    /// Serializes this value as 2-space indented UTF-8 JSON.
    #[must_use]
    pub fn to_pretty_string(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_into(&mut out, Some(2), 0);
        out
    }

    fn write_into(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(f) => {
                if f.is_finite() {
                    if f.fract() == 0.0 && f.abs() < 1e15 {
                        let _ = write!(out, "{f:.1}");
                    } else {
                        let _ = write!(out, "{f}");
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::Str(s) => write_escaped_str(out, s),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        push_spaces(out, (depth + 1) * step);
                    } else if i > 0 {
                        out.push(' ');
                    }
                    item.write_into(out, indent, depth + 1);
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, depth * step);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        push_spaces(out, (depth + 1) * step);
                    } else if i > 0 {
                        out.push(' ');
                    }
                    write_escaped_str(out, k);
                    out.push_str(": ");
                    v.write_into(out, indent, depth + 1);
                }
                if let Some(step) = indent {
                    out.push('\n');
                    push_spaces(out, depth * step);
                }
                out.push('}');
            }
        }
    }
}

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Converts a `BTreeMap<String, String>` into a `JsonValue::Object`.
#[must_use]
pub fn map_to_object(map: BTreeMap<String, String>) -> JsonValue {
    JsonValue::Object(
        map.into_iter()
            .map(|(k, v)| (k, JsonValue::Str(v)))
            .collect(),
    )
}

/// Parsed scalar value for `fill-form` JSON files.
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarValue {
    Null,
    Bool(bool),
    Str(String),
}

/// Parses a flat JSON object (`{"field": "value" | true | false | null | number}`).
///
/// Preserves key order from the JSON file.
///
/// # Errors
/// Returns an error message on malformed JSON or exceeded bounds.
pub fn parse_flat_object(input: &str) -> Result<Vec<(String, ScalarValue)>, String> {
    if input.len() > MAX_JSON_INPUT_BYTES {
        return Err("JSON input exceeds maximum allowed size".to_owned());
    }
    let bytes = input.strip_prefix('\u{feff}').unwrap_or(input).as_bytes();
    let mut pos = 0_usize;
    skip_ws(bytes, &mut pos);
    expect_byte(bytes, &mut pos, b'{')?;
    skip_ws(bytes, &mut pos);
    let mut entries = Vec::new();
    if peek(bytes, pos) == Some(b'}') {
        pos += 1;
        skip_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err("trailing content after JSON object".to_owned());
        }
        return Ok(entries);
    }
    loop {
        if entries.len() >= MAX_JSON_ENTRIES {
            return Err("JSON object exceeds maximum entry count".to_owned());
        }
        skip_ws(bytes, &mut pos);
        let key = parse_string(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        expect_byte(bytes, &mut pos, b':')?;
        skip_ws(bytes, &mut pos);
        let value = parse_scalar(bytes, &mut pos)?;
        entries.push((key, value));
        skip_ws(bytes, &mut pos);
        match peek(bytes, pos) {
            Some(b',') => {
                pos += 1;
            }
            Some(b'}') => {
                pos += 1;
                break;
            }
            _ => return Err(format!("expected ',' or '}}' at byte {pos}")),
        }
    }
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err("trailing content after JSON object".to_owned());
    }
    Ok(entries)
}

fn peek(bytes: &[u8], pos: usize) -> Option<u8> {
    bytes.get(pos).copied()
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while let Some(&b) = bytes.get(*pos) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            *pos += 1;
        } else {
            break;
        }
    }
}

fn expect_byte(bytes: &[u8], pos: &mut usize, expected: u8) -> Result<(), String> {
    match peek(bytes, *pos) {
        Some(b) if b == expected => {
            *pos += 1;
            Ok(())
        }
        _ => Err(format!("expected '{}' at byte {}", expected as char, *pos)),
    }
}

fn parse_scalar(bytes: &[u8], pos: &mut usize) -> Result<ScalarValue, String> {
    match peek(bytes, *pos) {
        Some(b'"') => parse_string(bytes, pos).map(ScalarValue::Str),
        Some(b't') if bytes[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(ScalarValue::Bool(true))
        }
        Some(b'f') if bytes[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(ScalarValue::Bool(false))
        }
        Some(b'n') if bytes[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(ScalarValue::Null)
        }
        Some(b'-' | b'0'..=b'9') => {
            let start = *pos;
            while let Some(&b) = bytes.get(*pos) {
                if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                    *pos += 1;
                } else {
                    break;
                }
            }
            let raw = std::str::from_utf8(&bytes[start..*pos])
                .map_err(|_| "invalid UTF-8 in number".to_owned())?;
            Ok(ScalarValue::Str(raw.to_owned()))
        }
        _ => Err(format!("unsupported JSON value at byte {}", *pos)),
    }
}

fn parse_string(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    expect_byte(bytes, pos, b'"')?;
    let mut out = String::new();
    while let Some(&b) = bytes.get(*pos) {
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            let esc = peek(bytes, *pos).ok_or_else(|| "unterminated escape".to_owned())?;
            *pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let code = parse_hex4(bytes, pos)?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if bytes.get(*pos..*pos + 2) != Some(b"\\u") {
                            return Err("unpaired UTF-16 high surrogate".to_owned());
                        }
                        *pos += 2;
                        let low = parse_hex4(bytes, pos)?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err("invalid UTF-16 low surrogate".to_owned());
                        }
                        let cp = 0x10000
                            + ((u32::from(code) - 0xD800) << 10)
                            + (u32::from(low) - 0xDC00);
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| "invalid Unicode scalar".to_owned())?;
                        out.push(ch);
                    } else {
                        let ch = char::from_u32(u32::from(code))
                            .ok_or_else(|| "invalid Unicode scalar".to_owned())?;
                        out.push(ch);
                    }
                }
                _ => return Err(format!("invalid escape sequence at byte {}", *pos)),
            }
        } else if b < 0x20 {
            return Err(format!("unescaped control character at byte {}", *pos));
        } else {
            let slice = &bytes[*pos..];
            let s = std::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in string".to_owned())?;
            let ch = s
                .chars()
                .next()
                .ok_or_else(|| "unexpected end of string".to_owned())?;
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    Err("unterminated JSON string".to_owned())
}

fn parse_hex4(bytes: &[u8], pos: &mut usize) -> Result<u16, String> {
    let slice = bytes
        .get(*pos..*pos + 4)
        .ok_or_else(|| "truncated \\u escape".to_owned())?;
    let hex = std::str::from_utf8(slice).map_err(|_| "invalid \\u escape".to_owned())?;
    let val = u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hex escape {hex:?}"))?;
    *pos += 4;
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flat_object_with_bom_unicode_and_escapes() {
        let input = "\u{feff}{\"name\": \"Фамилия \\u2014 \\\"ok\\\"\", \"agree\": true, \"off\": false, \"empty\": null, \"num\": 42, \"emoji\": \"\\uD83D\\uDE00\"}";
        let parsed = parse_flat_object(input);
        assert_eq!(
            parsed,
            Ok(vec![
                (
                    "name".to_owned(),
                    ScalarValue::Str("Фамилия — \"ok\"".to_owned())
                ),
                ("agree".to_owned(), ScalarValue::Bool(true)),
                ("off".to_owned(), ScalarValue::Bool(false)),
                ("empty".to_owned(), ScalarValue::Null),
                ("num".to_owned(), ScalarValue::Str("42".to_owned())),
                ("emoji".to_owned(), ScalarValue::Str("😀".to_owned())),
            ])
        );
    }

    #[test]
    fn rejects_malformed_and_oversized_json() {
        assert!(parse_flat_object("[]").is_err());
        assert!(parse_flat_object("{\"a\": \"unterminated").is_err());
        assert!(parse_flat_object("{\"a\": 1} trailing").is_err());
        assert!(parse_flat_object("{\"a\": \"\\uD83D\"}").is_err());
    }
}
