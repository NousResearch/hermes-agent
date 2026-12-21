#![forbid(unsafe_code)]

//! Bounded live voice transcript metadata helpers.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::{HermesError, HermesResult};

/// Display metadata key carrying a live voice transcript.
pub const VOICE_TRANSCRIPT_METADATA_KEY: &str = "voice_live_transcript";

/// Number of newest Unicode scalar values retained for voice context.
pub const VOICE_CONTEXT_LIMIT: usize = 6_000;

/// Header prepended to a formatted live voice transcript block.
pub const VOICE_TRANSCRIPT_HEADER: &str =
    "[Spoken in the live voice call before this message (transcript, newest last):\n";

/// Maximum number of rolling windows accepted in one merge operation.
pub const MAX_VOICE_WINDOWS: usize = 512;

/// Maximum UTF-8 byte length accepted for one rolling window.
pub const MAX_VOICE_WINDOW_BYTES: usize = 262_144;

/// Maximum number of display metadata envelopes accepted in one batch.
pub const MAX_VOICE_ENVELOPES: usize = 512;

/// Maximum number of transcript lines accepted from one window.
pub const MAX_VOICE_LINES: usize = 8_192;

/// Maximum nesting depth accepted in one display metadata map.
pub const MAX_VOICE_METADATA_DEPTH: usize = 32;

/// Maximum number of JSON nodes accepted in one display metadata map.
pub const MAX_VOICE_METADATA_NODES: usize = 4_096;

/// Maximum UTF-8 byte length accepted across all display metadata keys and string values.
pub const MAX_VOICE_METADATA_BYTES: usize = 524_288;

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(message.into())
}

fn validate_metadata_bounds(metadata: &Map<String, Value>) -> HermesResult<()> {
    if metadata.len().saturating_add(1) > MAX_VOICE_METADATA_NODES {
        return Err(validation(format!(
            "display metadata exceeds the {MAX_VOICE_METADATA_NODES} node limit"
        )));
    }

    let mut total_bytes = 0usize;
    for key in metadata.keys() {
        total_bytes = total_bytes.saturating_add(key.len());
    }
    if total_bytes > MAX_VOICE_METADATA_BYTES {
        return Err(validation(format!(
            "display metadata exceeds the {MAX_VOICE_METADATA_BYTES} byte limit"
        )));
    }

    let mut nodes = 1usize;
    let mut pending: Vec<(&Value, usize)> =
        metadata.values().map(|value| (value, 2usize)).collect();
    while let Some((value, depth)) = pending.pop() {
        nodes = nodes.saturating_add(1);
        if depth > MAX_VOICE_METADATA_DEPTH {
            return Err(validation(format!(
                "display metadata exceeds the {MAX_VOICE_METADATA_DEPTH} depth limit"
            )));
        }
        if nodes > MAX_VOICE_METADATA_NODES {
            return Err(validation(format!(
                "display metadata exceeds the {MAX_VOICE_METADATA_NODES} node limit"
            )));
        }
        match value {
            Value::Array(sequence) => {
                if nodes.saturating_add(sequence.len()) > MAX_VOICE_METADATA_NODES {
                    return Err(validation(format!(
                        "display metadata exceeds the {MAX_VOICE_METADATA_NODES} node limit"
                    )));
                }
                let child_depth = depth.saturating_add(1);
                for element in sequence {
                    pending.push((element, child_depth));
                }
            }
            Value::Object(fields) => {
                if nodes.saturating_add(fields.len()) > MAX_VOICE_METADATA_NODES {
                    return Err(validation(format!(
                        "display metadata exceeds the {MAX_VOICE_METADATA_NODES} node limit"
                    )));
                }
                let child_depth = depth.saturating_add(1);
                for (key, field) in fields {
                    total_bytes = total_bytes.saturating_add(key.len());
                    if total_bytes > MAX_VOICE_METADATA_BYTES {
                        return Err(validation(format!(
                            "display metadata exceeds the {MAX_VOICE_METADATA_BYTES} byte limit"
                        )));
                    }
                    pending.push((field, child_depth));
                }
            }
            Value::String(text) => {
                total_bytes = total_bytes.saturating_add(text.len());
                if total_bytes > MAX_VOICE_METADATA_BYTES {
                    return Err(validation(format!(
                        "display metadata exceeds the {MAX_VOICE_METADATA_BYTES} byte limit"
                    )));
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
    Ok(())
}

fn py_splitlines(value: &str) -> Vec<&str> {
    if value.is_empty() {
        return Vec::new();
    }

    let mut parts = Vec::new();
    let mut chunk_start = 0usize;
    let mut cursor = value.char_indices().peekable();
    while let Some((index, scalar)) = cursor.next() {
        let resume_at = match scalar {
            '\r' => {
                if cursor.peek().is_some_and(|(_, next)| *next == '\n') {
                    cursor.next();
                    Some(index + 2)
                } else {
                    Some(index + scalar.len_utf8())
                }
            }
            '\n' | '\u{000b}' | '\u{000c}' | '\u{001c}' | '\u{001d}' | '\u{001e}' | '\u{0085}'
            | '\u{2028}' | '\u{2029}' => Some(index + scalar.len_utf8()),
            _ => None,
        };
        if let Some(resume_at) = resume_at {
            parts.push(&value[chunk_start..index]);
            chunk_start = resume_at;
        }
    }
    if chunk_start < value.len() {
        parts.push(&value[chunk_start..]);
    }
    parts
}

fn char_tail(value: &str, limit: usize) -> &str {
    let total = value.chars().count();
    if total <= limit {
        return value;
    }
    match value.char_indices().nth(total - limit) {
        Some((index, _)) => &value[index..],
        None => "",
    }
}

fn scalar_count_as_i128(value: &str) -> i128 {
    i128::try_from(value.chars().count()).unwrap_or(i128::MAX)
}

/// Merge rolling live voice windows in submission order.
///
/// A repeated opening of at least two lines is kept once. Empty windows reset overlap
/// matching, and the newest [`VOICE_CONTEXT_LIMIT`] scalar values are retained.
pub fn merge_voice_windows(windows: &[&str]) -> HermesResult<String> {
    if windows.len() > MAX_VOICE_WINDOWS {
        return Err(validation(format!(
            "voice transcript exceeds the {MAX_VOICE_WINDOWS} window limit"
        )));
    }

    let mut collected: Vec<&str> = Vec::new();
    let mut prior_window_len = 0usize;
    for entry in windows {
        if entry.len() > MAX_VOICE_WINDOW_BYTES {
            return Err(validation(format!(
                "a voice transcript window exceeds the {MAX_VOICE_WINDOW_BYTES} byte limit"
            )));
        }

        let incoming = py_splitlines(entry.trim());
        let ceiling = prior_window_len.min(incoming.len());
        let overlap = if ceiling >= 2 {
            (2..=ceiling)
                .rev()
                .find(|candidate| {
                    collected.len() >= *candidate
                        && collected[collected.len() - *candidate..] == incoming[..*candidate]
                })
                .unwrap_or_default()
        } else {
            0
        };

        let added = incoming.len() - overlap;
        let Some(total_after_merge) = collected.len().checked_add(added) else {
            return Err(validation(format!(
                "voice transcript exceeds the {MAX_VOICE_LINES} line limit"
            )));
        };
        if total_after_merge > MAX_VOICE_LINES {
            return Err(validation(format!(
                "voice transcript exceeds the {MAX_VOICE_LINES} line limit"
            )));
        }
        collected.extend_from_slice(&incoming[overlap..]);
        prior_window_len = incoming.len();
    }

    let joined = collected.join("\n");
    Ok(char_tail(&joined, VOICE_CONTEXT_LIMIT).trim().to_owned())
}

/// Return a copy of display metadata without the live voice transcript key.
pub fn without_voice_transcript(metadata: &Map<String, Value>) -> HermesResult<Map<String, Value>> {
    validate_metadata_bounds(metadata)?;
    let mut remainder = (*metadata).clone();
    remainder.remove(VOICE_TRANSCRIPT_METADATA_KEY);
    Ok(remainder)
}

/// Fold display metadata from queued envelopes into one bounded map.
///
/// Shared remainder metadata is retained only when every non-empty envelope agrees.
/// String transcripts are merged in envelope order.
pub fn merged_batch_display_metadata(
    envelopes: &[Option<Map<String, Value>>],
) -> HermesResult<Option<Map<String, Value>>> {
    if envelopes.len() > MAX_VOICE_ENVELOPES {
        return Err(validation(format!(
            "voice transcript batch exceeds the {MAX_VOICE_ENVELOPES} envelope limit"
        )));
    }
    for item in envelopes.iter().flatten() {
        validate_metadata_bounds(item)?;
    }

    let mut spoken: Vec<&str> = Vec::new();
    let mut remainder_maps: Vec<Map<String, Value>> = Vec::new();
    for item in envelopes.iter().flatten() {
        if item.is_empty() {
            continue;
        }
        if let Some(Value::String(text)) = item.get(VOICE_TRANSCRIPT_METADATA_KEY) {
            spoken.push(text);
        }
        let mut cleaned = (*item).clone();
        cleaned.remove(VOICE_TRANSCRIPT_METADATA_KEY);
        if !cleaned.is_empty() {
            remainder_maps.push(cleaned);
        }
    }

    let mut combined = match remainder_maps.first() {
        Some(anchor) if remainder_maps.iter().all(|entry| entry == anchor) => (*anchor).clone(),
        _ => Map::new(),
    };
    if !spoken.is_empty() {
        let folded = merge_voice_windows(&spoken)?;
        combined.insert(
            VOICE_TRANSCRIPT_METADATA_KEY.to_owned(),
            Value::String(folded),
        );
    }
    if combined.is_empty() {
        Ok(None)
    } else {
        Ok(Some(combined))
    }
}

/// Append a live voice transcript block to a user row's content.
///
/// Already quoted user lines can be filtered, and an optional character budget keeps
/// the newest fitting lines while skipping individually oversized lines.
pub fn user_row_content(
    role: &str,
    content: &str,
    display_metadata: Option<&Map<String, Value>>,
    quoted_lines: Option<&BTreeSet<String>>,
    budget: Option<usize>,
) -> HermesResult<String> {
    if content.len() > MAX_VOICE_WINDOW_BYTES {
        return Err(validation(format!(
            "row content exceeds the {MAX_VOICE_WINDOW_BYTES} byte limit"
        )));
    }
    if role != "user" {
        return Ok(content.to_owned());
    }
    let Some(row_fields) = display_metadata else {
        return Ok(content.to_owned());
    };
    validate_metadata_bounds(row_fields)?;
    let Some(Value::String(transcript)) = row_fields.get(VOICE_TRANSCRIPT_METADATA_KEY) else {
        return Ok(content.to_owned());
    };
    if transcript.len() > MAX_VOICE_WINDOW_BYTES {
        return Err(validation(format!(
            "a voice transcript window exceeds the {MAX_VOICE_WINDOW_BYTES} byte limit"
        )));
    }

    let mut parts = py_splitlines(transcript);
    if parts.len() > MAX_VOICE_LINES {
        return Err(validation(format!(
            "voice transcript exceeds the {MAX_VOICE_LINES} line limit"
        )));
    }
    if let Some(already_quoted) = quoted_lines {
        parts.retain(|entry| entry.starts_with("User:") && !already_quoted.contains(*entry));
    }
    if let Some(limit) = budget {
        let limit_i128 = i128::try_from(limit).unwrap_or(i128::MAX);
        let mut remaining = limit_i128
            - scalar_count_as_i128(content)
            - scalar_count_as_i128(VOICE_TRANSCRIPT_HEADER)
            - 2;
        let mut selected: Vec<&str> = Vec::new();
        for entry in parts.iter().rev() {
            let cost = scalar_count_as_i128(entry) + 1;
            if cost <= remaining {
                remaining -= cost;
                selected.push(*entry);
            }
        }
        selected.reverse();
        parts = selected;
    }

    if parts.is_empty() {
        Ok(content.to_owned())
    } else {
        let block = parts.join("\n");
        Ok(format!("{content}\n{VOICE_TRANSCRIPT_HEADER}{block}\n]"))
    }
}

#[cfg(test)]
mod tests {
    use super::py_splitlines;

    #[test]
    fn splitlines_matches_python_line_boundaries() {
        assert_eq!(py_splitlines(""), Vec::<&str>::new());
        assert_eq!(py_splitlines("a\r\n"), vec!["a"]);
        assert_eq!(py_splitlines("\r\n"), vec![""]);
        assert_eq!(
            py_splitlines(
                "a\r\nb\nc\rd\u{000b}e\u{000c}f\u{001c}g\u{001d}h\u{001e}i\u{0085}j\u{2028}k\u{2029}l"
            ),
            vec!["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]
        );
    }
}
