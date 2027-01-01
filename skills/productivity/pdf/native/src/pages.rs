//! Shared PDF loading, page-range parsing, and page metadata helpers.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use pdfc::core::{Document, Object, ObjectId};
use pdfc::ops;

/// Maximum input PDF file size read into memory (512 MiB).
pub const MAX_INPUT_BYTES: u64 = 512 << 20;
/// Maximum number of output pages selected by a single page-range spec.
pub const MAX_SELECTED_PAGES: usize = 100_000;
/// Maximum depth when walking `/Parent` chains for inherited page attributes.
const MAX_PARENT_DEPTH: usize = 64;

/// Structured command failure carrying the exact exit code expected by the skill CLI.
#[derive(Debug)]
pub struct CliError {
    pub code: i32,
    pub message: String,
}

impl CliError {
    #[must_use]
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Reads an input file with an explicit upper size bound.
pub fn read_bounded(path: &Path) -> Result<Vec<u8>, CliError> {
    let meta = fs::metadata(path)
        .map_err(|e| CliError::new(1, format!("Cannot read {}: {e}", path.display())))?;
    if meta.len() > MAX_INPUT_BYTES {
        return Err(CliError::new(
            1,
            format!(
                "Input file {} exceeds {} MiB limit",
                path.display(),
                MAX_INPUT_BYTES >> 20
            ),
        ));
    }
    fs::read(path).map_err(|e| CliError::new(1, format!("Cannot read {}: {e}", path.display())))
}

/// Opened document plus whether the input was encrypted.
pub struct LoadedPdf<'a> {
    pub doc: Document<'a>,
    pub encrypted: bool,
}

/// Opens a PDF, returning whether it was encrypted and decrypting with `password` when needed.
///
/// If the file is encrypted and `password` is `None` or wrong, returns `Err(CliError { code: 3, .. })`.
pub fn open_pdf<'a>(bytes: &'a [u8], password: Option<&str>) -> Result<LoadedPdf<'a>, CliError> {
    let probe =
        Document::load(bytes).map_err(|e| CliError::new(1, format!("Failed to parse PDF: {e}")))?;
    let encrypted = probe.is_encrypted() || probe.was_encrypted();
    drop(probe);
    if !encrypted {
        let doc = ops::doc::open(bytes)
            .map_err(|e| CliError::new(1, format!("Failed to open PDF: {e}")))?;
        return Ok(LoadedPdf {
            doc,
            encrypted: false,
        });
    }
    let Some(pw) = password else {
        return Err(CliError::new(3, "File is encrypted; pass --password."));
    };
    let doc = ops::doc::open_with_password(bytes, pw.as_bytes())
        .map_err(|_| CliError::new(3, "File is encrypted; pass --password."))?;
    Ok(LoadedPdf {
        doc,
        encrypted: true,
    })
}

/// Parses a 1-based page spec like `"1-3,5,9-"` into 0-based indices, preserving order and repeats.
pub fn parse_pages_ordered(spec: &str, page_count: usize) -> Result<Vec<usize>, String> {
    let mut indices = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (start, end) = parse_range_part(part, page_count)?;
        if start < 1 || end > page_count || start > end {
            return Err(format!(
                "Page range {part:?} out of bounds (1-{page_count})"
            ));
        }
        let span = end - start + 1;
        if indices.len().saturating_add(span) > MAX_SELECTED_PAGES {
            return Err("Selected page count exceeds limit".to_owned());
        }
        for p in start..=end {
            indices.push(p - 1);
        }
    }
    Ok(indices)
}

/// Parses a 1-based page spec into sorted, unique 1-based page numbers.
pub fn parse_pages_unique_1based(spec: &str, page_count: usize) -> Result<Vec<usize>, String> {
    let mut pages = BTreeSet::new();
    let mut bad = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (start, end) = parse_range_part(part, page_count)?;
        if start > end {
            return Err(format!("invalid page range {part:?}"));
        }
        if start < 1 || end > page_count {
            for p in start..=end {
                if p < 1 || p > page_count {
                    bad.push(p);
                }
            }
            continue;
        }
        let span = end - start + 1;
        if pages.len().saturating_add(span) > MAX_SELECTED_PAGES {
            return Err("Selected page count exceeds limit".to_owned());
        }
        for p in start..=end {
            pages.insert(p);
        }
    }
    if !bad.is_empty() {
        bad.sort_unstable();
        bad.dedup();
        return Err(format!("pages out of range 1-{page_count}: {bad:?}"));
    }
    Ok(pages.into_iter().collect())
}

fn parse_range_part(part: &str, page_count: usize) -> Result<(usize, usize), String> {
    if let Some((start_s, end_s)) = part.split_once('-') {
        let start = if start_s.is_empty() {
            1
        } else {
            start_s
                .parse::<usize>()
                .map_err(|_| format!("invalid page number {start_s:?}"))?
        };
        let end = if end_s.is_empty() {
            page_count
        } else {
            end_s
                .parse::<usize>()
                .map_err(|_| format!("invalid page number {end_s:?}"))?
        };
        Ok((start, end))
    } else {
        let single = part
            .parse::<usize>()
            .map_err(|_| format!("invalid page number {part:?}"))?;
        Ok((single, single))
    }
}

/// Returns the effective `/Rotate` integer for `page_id`, following inherited `/Parent` entries.
#[must_use]
pub fn page_rotation(doc: &Document<'_>, page_id: ObjectId) -> i64 {
    let mut current = Some(page_id);
    for _ in 0..MAX_PARENT_DEPTH {
        let Some(id) = current else {
            break;
        };
        let Ok(dict) = doc.get_dictionary(id) else {
            break;
        };
        if let Ok(val) = dict.get(b"Rotate")
            && let Ok(rot) = doc.dereference(val).as_i64()
        {
            return rot;
        }
        current = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
    }
    0
}

/// Ensures `page_id` owns a private copy of its `/Resources` dictionary (and immediate
/// sub-dictionaries) so adding resources to one page cannot leak into another page that
/// shared the original resource dictionary.
pub fn isolate_page_resources(doc: &mut Document<'_>, page_id: ObjectId) -> Result<(), CliError> {
    let existing = doc
        .get_dictionary(page_id)
        .map_err(|e| CliError::new(1, format!("Invalid page dictionary: {e}")))?
        .get(b"Resources")
        .ok()
        .cloned();
    let mut res_dict = match existing {
        Some(obj) => doc.dereference(&obj).as_dict().cloned().unwrap_or_default(),
        None => pdfc::core::Dictionary::new(),
    };
    for key in [b"Font".as_slice(), b"XObject", b"ExtGState"] {
        if let Ok(sub) = res_dict.get(key)
            && matches!(sub, Object::Reference(_))
        {
            let cloned = doc.dereference(sub).as_dict().cloned().unwrap_or_default();
            res_dict.set(key, Object::Dictionary(cloned));
        }
    }
    let dict = doc
        .get_dictionary_mut(page_id)
        .map_err(|e| CliError::new(1, format!("Invalid page dictionary: {e}")))?;
    dict.set("Resources", Object::Dictionary(res_dict));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ordered_and_unique_page_ranges() {
        assert_eq!(
            parse_pages_ordered("1-3,5,2,9-", 10),
            Ok(vec![0, 1, 2, 4, 1, 8, 9])
        );
        assert_eq!(parse_pages_ordered("-2", 5), Ok(vec![0, 1]));
        assert_eq!(
            parse_pages_unique_1based("3,1-2,2,5-", 6),
            Ok(vec![1, 2, 3, 5, 6])
        );
    }

    #[test]
    fn rejects_out_of_bounds_and_invalid_ranges() {
        assert!(parse_pages_ordered("0", 5).is_err());
        assert!(parse_pages_ordered("6", 5).is_err());
        assert!(parse_pages_ordered("4-2", 5).is_err());
        assert!(parse_pages_unique_1based("1-9", 5).is_err());
        assert!(parse_pages_unique_1based("abc", 5).is_err());
    }
}
