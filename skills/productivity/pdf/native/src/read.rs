//! Read operations: per-page text, metadata/scanned detection, and AcroForm fields.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use pdfc::core::Document;
use pdfc::ops;
use pdfc::ops::boxes::PageBox;
use pdfc::ops::forms::{FieldKind, FieldValue};
use pdfc::text::{ReadingOrder, TextOptions, text_content};

use crate::json::{JsonValue, map_to_object};
use crate::pages::{CliError, open_pdf, page_rotation, read_bounded};

/// Implements `pdf_read.py --text`.
pub fn cmd_read_text(path: &Path, password: Option<&str>) -> Result<JsonValue, CliError> {
    let bytes = read_bounded(path)?;
    let loaded = open_pdf(&bytes, password)?;
    let page_count = ops::pages::page_count(&loaded.doc);
    let opts = TextOptions::default().order(ReadingOrder::TopDown);
    let mut pages = Vec::with_capacity(page_count);
    for idx in 1..=page_count {
        let p = u32::try_from(idx).map_err(|_| CliError::new(1, "page count overflow"))?;
        let text = match text_content(&loaded.doc, p, &opts) {
            Ok(tc) => tc.text(),
            Err(_) => String::new(),
        };
        pages.push(JsonValue::Str(text));
    }
    Ok(JsonValue::Object(vec![
        ("page_count".to_owned(), JsonValue::from(page_count)),
        ("pages".to_owned(), JsonValue::Array(pages)),
    ]))
}

/// Implements `pdf_read.py --meta`.
pub fn cmd_read_meta(path: &Path, password: Option<&str>) -> Result<JsonValue, CliError> {
    let bytes = read_bounded(path)?;
    let loaded = match open_pdf(&bytes, password) {
        Ok(loaded) => loaded,
        Err(err) if err.code == 3 => {
            return Ok(JsonValue::Object(vec![
                ("encrypted".to_owned(), JsonValue::Bool(true)),
                (
                    "note".to_owned(),
                    JsonValue::Str(
                        "Provide --password to read metadata of an encrypted file.".to_owned(),
                    ),
                ),
            ]));
        }
        Err(err) => return Err(err),
    };
    let doc = &loaded.doc;
    let info: BTreeMap<String, String> = ops::metadata::read_info(doc);
    let page_ids = doc.page_ids();
    let page_count = page_ids.len();
    let mut pages = Vec::with_capacity(page_count);
    for (idx, &page_id) in page_ids.iter().enumerate() {
        let rect = ops::boxes::page_box(doc, idx, PageBox::Media)
            .map_err(|e| CliError::new(1, format!("Failed to read page box: {e}")))?;
        let rot = page_rotation(doc, page_id);
        pages.push(JsonValue::Object(vec![
            ("page".to_owned(), JsonValue::from(idx + 1)),
            ("width".to_owned(), JsonValue::Float(rect.width())),
            ("height".to_owned(), JsonValue::Float(rect.height())),
            ("rotation".to_owned(), JsonValue::Int(rot)),
        ]));
    }
    // Scanned-page heuristic: only pages with at least one image XObject can be
    // image-only scans, so skip text extraction entirely on text-only pages.
    let image_pages: BTreeSet<usize> = ops::inventory::list_images(doc)
        .into_iter()
        .map(|img| img.page)
        .collect();
    let opts = TextOptions::default();
    let mut likely_scanned = Vec::new();
    for page_idx in image_pages {
        if let Ok(p) = u32::try_from(page_idx + 1) {
            let empty = text_content(doc, p, &opts)
                .map(|tc| tc.text().trim().is_empty())
                .unwrap_or(false);
            if empty {
                likely_scanned.push(JsonValue::from(page_idx + 1));
            }
        }
    }
    let has_scanned = !likely_scanned.is_empty();
    let mut entries = vec![
        ("encrypted".to_owned(), JsonValue::Bool(loaded.encrypted)),
        ("page_count".to_owned(), JsonValue::from(page_count)),
        ("metadata".to_owned(), map_to_object(info)),
        ("pages".to_owned(), JsonValue::Array(pages)),
        (
            "likely_scanned_pages".to_owned(),
            JsonValue::Array(likely_scanned),
        ),
    ];
    if has_scanned {
        entries.push((
            "note".to_owned(),
            JsonValue::Str(
                "Image-only pages detected: no text layer to extract. \
                 Use the references/ocr-extraction.md in this skill for OCR."
                    .to_owned(),
            ),
        ));
    }
    Ok(JsonValue::Object(entries))
}

/// Implements `pdf_read.py --fields`.
pub fn cmd_read_fields(path: &Path, password: Option<&str>) -> Result<JsonValue, CliError> {
    let bytes = read_bounded(path)?;
    let loaded = open_pdf(&bytes, password)?;
    let doc = &loaded.doc;
    let form_fields = ops::forms::list_fields(doc)
        .map_err(|e| CliError::new(1, format!("Failed to read form fields: {e}")))?;
    let mut out_fields = Vec::with_capacity(form_fields.len());
    for field in form_fields {
        let ftype = match field.kind {
            FieldKind::Text { .. } => "text",
            FieldKind::CheckBox | FieldKind::Radio | FieldKind::PushButton => "button",
            FieldKind::Choice { .. } => "choice",
            FieldKind::Signature => "signature",
            _ => "None",
        };
        let value = match &field.value {
            FieldValue::None => JsonValue::Null,
            FieldValue::Text(s) => JsonValue::Str(s.clone()),
            FieldValue::State(s) => {
                if s.starts_with('/') {
                    JsonValue::Str(s.clone())
                } else {
                    JsonValue::Str(format!("/{s}"))
                }
            }
            FieldValue::Choices(v) => match v.as_slice() {
                [] => JsonValue::Null,
                [single] => JsonValue::Str(single.clone()),
                many => JsonValue::Array(many.iter().cloned().map(JsonValue::Str).collect()),
            },
        };
        let mut entry = vec![
            ("type".to_owned(), JsonValue::Str(ftype.to_owned())),
            ("value".to_owned(), value),
        ];
        let options = field_options_for_json(doc, &field);
        if !options.is_empty() {
            entry.push((
                "options".to_owned(),
                JsonValue::Array(options.into_iter().map(JsonValue::Str).collect()),
            ));
        }
        out_fields.push((field.name, JsonValue::Object(entry)));
    }
    Ok(JsonValue::Object(vec![
        ("field_count".to_owned(), JsonValue::from(out_fields.len())),
        ("fields".to_owned(), JsonValue::Object(out_fields)),
    ]))
}

/// Collects options matching `pypdf`'s `/_States_` convention:
/// checkboxes/radios carry leading `/` state names (including `/Off` when present on widgets),
/// while choice fields carry plain export strings.
fn field_options_for_json(doc: &Document<'_>, field: &ops::forms::FormField) -> Vec<String> {
    match field.kind {
        FieldKind::CheckBox | FieldKind::Radio => {
            let mut states = BTreeSet::new();
            for widget in &field.widgets {
                if let Ok(dict) = doc.get_dictionary(widget.id)
                    && let Ok(ap) = dict.get(b"AP")
                    && let Ok(ap_dict) = doc.dereference(ap).as_dict()
                    && let Ok(n) = ap_dict.get(b"N")
                    && let Ok(n_dict) = doc.dereference(n).as_dict()
                {
                    for (k, _) in n_dict.iter() {
                        let name = String::from_utf8_lossy(k);
                        states.insert(format!("/{name}"));
                    }
                }
            }
            for opt in &field.options {
                if opt.export.starts_with('/') {
                    states.insert(opt.export.clone());
                } else {
                    states.insert(format!("/{}", opt.export));
                }
            }
            if matches!(field.kind, FieldKind::CheckBox) && !states.is_empty() {
                states.insert("/Off".to_owned());
            }
            let mut ordered: Vec<String> = Vec::with_capacity(states.len());
            if states.remove("/Off") {
                ordered.push("/Off".to_owned());
            }
            ordered.extend(states);
            ordered
        }
        FieldKind::Choice { .. } => field.options.iter().map(|opt| opt.export.clone()).collect(),
        _ => Vec::new(),
    }
}

/// Returns true if the PDF has an `/Encrypt` dictionary or was encrypted on load.
#[allow(dead_code)]
pub fn is_encrypted_bytes(bytes: &[u8]) -> Result<bool, CliError> {
    let doc =
        Document::load(bytes).map_err(|e| CliError::new(1, format!("Failed to parse PDF: {e}")))?;
    Ok(doc.is_encrypted() || doc.was_encrypted())
}

/// Helper to dereference an indirect name from a dictionary.
#[allow(dead_code)]
pub fn dict_name<'a>(
    doc: &'a Document<'a>,
    dict: &'a pdfc::core::Dictionary<'a>,
    key: &[u8],
) -> Option<&'a [u8]> {
    dict.get(key)
        .ok()
        .and_then(|o| doc.dereference(o).as_name().ok())
}
