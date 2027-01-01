//! AcroForm filling and flattening backed by `pdfc::ops::forms`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use pdfc::core::{Document, Object, ObjectId};
use pdfc::ops;
use pdfc::ops::forms::{FieldKind, FieldValue, FormField};

use crate::json::{JsonValue, ScalarValue, parse_flat_object};
use crate::pages::{CliError, isolate_page_resources, open_pdf, read_bounded};

/// Implements `pdf_fill_form.py`.
pub fn cmd_fill_form(
    input: &Path,
    fields_json: &Path,
    output: &Path,
    flatten: bool,
    password: Option<&str>,
) -> Result<JsonValue, CliError> {
    let raw_json = fs::read_to_string(fields_json).map_err(|e| {
        CliError::new(
            1,
            format!("Cannot read fields JSON {}: {e}", fields_json.display()),
        )
    })?;
    let values = parse_flat_object(&raw_json)
        .map_err(|e| CliError::new(1, format!("Invalid fields JSON: {e}")))?;

    let bytes = read_bounded(input)?;
    let mut loaded = open_pdf(&bytes, password)
        .map_err(|e| CliError::new(e.code, "Error: input is encrypted; pass --password"))?;
    let doc = &mut loaded.doc;

    let form_fields = ops::forms::list_fields(doc)
        .map_err(|e| CliError::new(1, format!("Failed to list form fields: {e}")))?;
    let by_name: HashMap<String, FormField> = form_fields
        .into_iter()
        .map(|f| (f.name.clone(), f))
        .collect();

    let mut filled = Vec::new();
    let mut missing = Vec::new();

    for (name, raw_val) in &values {
        let Some(field) = by_name.get(name) else {
            missing.push(name.clone());
            continue;
        };
        let typed = to_field_value(field, raw_val);
        ops::forms::set_field(doc, name, &typed)
            .map_err(|e| CliError::new(1, format!("Failed to fill field {name:?}: {e}")))?;
        filled.push(name.clone());
    }

    if !missing.is_empty() {
        eprintln!("Warning: fields not found in form, skipped: {missing:?}");
    }

    if flatten {
        // Ensure every field — including pre-filled fields omitted from the JSON —
        // has a freshly generated PDF 2.0 appearance stream before burning into pages.
        ops::forms::generate_appearances(doc)
            .map_err(|e| CliError::new(1, format!("Failed to generate appearances: {e}")))?;
        flatten_widgets(doc)?;
    }

    let saved = ops::doc::save(doc);
    fs::write(output, saved)
        .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;

    filled.sort();

    Ok(JsonValue::Object(vec![
        (
            "output".to_owned(),
            JsonValue::Str(output.to_string_lossy().into_owned()),
        ),
        (
            "filled".to_owned(),
            JsonValue::Array(filled.into_iter().map(JsonValue::Str).collect()),
        ),
        (
            "skipped".to_owned(),
            JsonValue::Array(missing.into_iter().map(JsonValue::Str).collect()),
        ),
        ("flattened".to_owned(), JsonValue::Bool(flatten)),
    ]))
}

fn to_field_value(field: &FormField, raw: &ScalarValue) -> FieldValue {
    match (field.kind, raw) {
        (_, ScalarValue::Null) => FieldValue::None,
        (FieldKind::CheckBox | FieldKind::Radio, ScalarValue::Bool(checked)) => {
            if *checked {
                let on_state = field
                    .options
                    .iter()
                    .find(|opt| opt.export != "Off")
                    .map_or_else(|| "Yes".to_owned(), |opt| opt.export.clone());
                FieldValue::State(on_state)
            } else {
                FieldValue::State("Off".to_owned())
            }
        }
        (FieldKind::CheckBox | FieldKind::Radio, ScalarValue::Str(s)) => {
            let clean = s.strip_prefix('/').unwrap_or(s);
            FieldValue::State(clean.to_owned())
        }
        (FieldKind::Choice { .. }, ScalarValue::Str(s)) => FieldValue::Choices(vec![s.clone()]),
        (FieldKind::Choice { .. }, ScalarValue::Bool(b)) => {
            FieldValue::Choices(vec![b.to_string()])
        }
        (_, ScalarValue::Str(s)) => FieldValue::Text(s.clone()),
        (_, ScalarValue::Bool(b)) => FieldValue::Text(b.to_string()),
    }
}

/// Burns every widget's active normal appearance (`/AP /N`) into its page content
/// stream, removes widget annotations while keeping unrelated annotations (links,
/// comments), and removes `/AcroForm` from the catalog.
fn flatten_widgets(doc: &mut Document<'_>) -> Result<(), CliError> {
    let page_ids = doc.page_ids();
    for page_id in page_ids {
        let annots_vec = match doc
            .get_dictionary(page_id)
            .ok()
            .and_then(|d| d.get(b"Annots").ok())
        {
            Some(obj) => doc.dereference(obj).as_array().cloned().unwrap_or_default(),
            None => continue,
        };
        if annots_vec.is_empty() {
            continue;
        }

        let mut kept: Vec<Object<'static>> = Vec::with_capacity(annots_vec.len());
        let mut draw_items: Vec<(ObjectId, [f64; 4], [f64; 4])> = Vec::new();
        let mut saw_widget = false;

        for annot in &annots_vec {
            let Ok(adict) = doc.dereference(annot).as_dict() else {
                kept.push(annot.clone().into_owned());
                continue;
            };
            let is_widget =
                adict.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Widget".as_slice());
            if !is_widget {
                kept.push(annot.clone().into_owned());
                continue;
            }
            saw_widget = true;
            if let Some((ap_id, rect, bbox)) = resolve_widget_appearance(doc, adict) {
                draw_items.push((ap_id, rect, bbox));
            }
        }

        if !saw_widget {
            continue;
        }

        if !draw_items.is_empty() {
            isolate_page_resources(doc, page_id)?;
            let mut ops_buf = String::with_capacity(draw_items.len() * 96);
            for (ap_id, rect, bbox) in draw_items {
                let xobj_name = ops::doc::add_resource(
                    doc,
                    page_id,
                    b"XObject",
                    "Flat",
                    Object::Reference(ap_id),
                )
                .map_err(|e| CliError::new(1, format!("Failed to add flattened XObject: {e}")))?;
                let name_str = String::from_utf8_lossy(&xobj_name);
                let rw = rect[2] - rect[0];
                let rh = rect[3] - rect[1];
                let bw = bbox[2] - bbox[0];
                let bh = bbox[3] - bbox[1];
                if rw.abs() > 1e-6 && rh.abs() > 1e-6 && bw.abs() > 1e-6 && bh.abs() > 1e-6 {
                    let sx = rw / bw;
                    let sy = rh / bh;
                    let tx = rect[0] - bbox[0] * sx;
                    let ty = rect[1] - bbox[1] * sy;
                    let _ = writeln!(
                        ops_buf,
                        "q {sx:.6} 0 0 {sy:.6} {tx:.4} {ty:.4} cm /{name_str} Do Q"
                    );
                }
            }
            if !ops_buf.is_empty() {
                let stream_id = ops::doc::add_content_stream(doc, ops_buf.into_bytes());
                ops::doc::wrap_contents(doc, page_id, &[], &[stream_id]).map_err(|e| {
                    CliError::new(1, format!("Failed to attach flattened content: {e}"))
                })?;
            }
        }

        if let Ok(page_dict) = doc.get_dictionary_mut(page_id) {
            if kept.is_empty() {
                page_dict.remove(b"Annots");
            } else {
                page_dict.set("Annots", Object::Array(kept));
            }
        }
    }

    if let Ok(root_ref) = doc.trailer.get(b"Root").and_then(Object::as_reference)
        && let Ok(catalog) = doc.get_dictionary_mut(root_ref)
    {
        catalog.remove(b"AcroForm");
    }
    Ok(())
}

fn resolve_widget_appearance(
    doc: &Document<'_>,
    widget: &pdfc::core::Dictionary<'_>,
) -> Option<(ObjectId, [f64; 4], [f64; 4])> {
    let rect = read_rect(doc, widget.get(b"Rect").ok()?)?;
    let ap_dict = doc.dereference(widget.get(b"AP").ok()?).as_dict().ok()?;
    let n_obj = ap_dict.get(b"N").ok()?;
    let ap_id = match n_obj {
        Object::Reference(id) => match doc.get_object(*id).ok()? {
            Object::Stream(_) => *id,
            Object::Dictionary(sub) => {
                let state = widget
                    .get(b"AS")
                    .ok()
                    .and_then(|o| doc.dereference(o).as_name().ok())
                    .unwrap_or(b"Off");
                sub.get(state).ok()?.as_reference().ok()?
            }
            _ => return None,
        },
        Object::Dictionary(sub) => {
            let state = widget
                .get(b"AS")
                .ok()
                .and_then(|o| doc.dereference(o).as_name().ok())
                .unwrap_or(b"Off");
            sub.get(state).ok()?.as_reference().ok()?
        }
        _ => return None,
    };
    let stream = doc.get_object(ap_id).ok()?.as_stream().ok()?;
    let bbox = stream
        .dict
        .get(b"BBox")
        .ok()
        .and_then(|o| read_rect(doc, o))
        .unwrap_or([0.0, 0.0, rect[2] - rect[0], rect[3] - rect[1]]);
    Some((ap_id, rect, bbox))
}

fn read_rect(doc: &Document<'_>, obj: &Object<'_>) -> Option<[f64; 4]> {
    let arr = doc.dereference(obj).as_array().ok()?;
    if arr.len() != 4 {
        return None;
    }
    let x0 = arr[0].as_f64().ok()?;
    let y0 = arr[1].as_f64().ok()?;
    let x1 = arr[2].as_f64().ok()?;
    let y1 = arr[3].as_f64().ok()?;
    if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
        return None;
    }
    Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
}
