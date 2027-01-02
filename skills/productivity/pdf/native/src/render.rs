//! Multi-core page rasterization to PNG via `pdfc-view` + `pdfc-png`.

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use pdfc::ops;
use pdfc::png::{ColorType, EncodeOptions};

use crate::json::JsonValue;
use crate::pages::{CliError, open_pdf, parse_pages_unique_1based, read_bounded};

/// Maximum render DPI allowed to prevent excessive pixel allocations.
const MAX_DPI: u32 = 1200;

/// Implements `pdf_page_image.py`.
pub fn cmd_render(
    input: &Path,
    pages_spec: &str,
    dpi: u32,
    out_dir: &Path,
    prefix: &str,
    password: Option<&str>,
) -> Result<JsonValue, CliError> {
    if dpi == 0 || dpi > MAX_DPI {
        return Err(CliError::new(
            2,
            format!("Error: --dpi must be between 1 and {MAX_DPI}"),
        ));
    }
    let raw_bytes = read_bounded(input)?;
    let loaded = open_pdf(&raw_bytes, password)?;
    let page_count = ops::pages::page_count(&loaded.doc);
    let selected_1based = parse_pages_unique_1based(pages_spec, page_count)
        .map_err(|msg| CliError::new(4, format!("Error: {msg}")))?;

    let view_bytes = if loaded.encrypted {
        ops::doc::save(&loaded.doc)
    } else {
        drop(loaded);
        raw_bytes
    };

    let view_doc = Arc::new(
        pdfc_view::Document::open(view_bytes)
            .map_err(|e| CliError::new(1, format!("Failed to open PDF for rendering: {e}")))?,
    );
    fs::create_dir_all(out_dir)
        .map_err(|e| CliError::new(1, format!("Cannot create {}: {e}", out_dir.display())))?;

    let scale = f64::from(dpi) / 72.0;
    let render_opts = pdfc_view::RenderOptions::default();
    let mut png_opts = EncodeOptions::new(ColorType::Rgb);
    png_opts.level = 1;

    let first_err: Mutex<Option<String>> = Mutex::new(None);
    view_doc.render_pages(&selected_1based, scale, &render_opts, |pageno, res| {
        let out_path = out_dir.join(format!("{prefix}{pageno:03}.png"));
        let outcome: Result<(), String> = res
            .map_err(|e| format!("render page {pageno}: {e}"))
            .and_then(|bmp| {
                pdfc::png::encode(&bmp.rgb, bmp.width, bmp.height, &png_opts)
                    .map_err(|e| format!("encode PNG for page {pageno}: {e}"))
            })
            .and_then(|png_bytes| {
                fs::write(&out_path, png_bytes)
                    .map_err(|e| format!("write {}: {e}", out_path.display()))
            });
        if let Err(msg) = outcome
            && let Ok(mut guard) = first_err.lock()
            && guard.is_none()
        {
            *guard = Some(msg);
        }
    });

    if let Ok(mut guard) = first_err.lock()
        && let Some(err) = guard.take()
    {
        return Err(CliError::new(1, err));
    }

    let files: Vec<JsonValue> = selected_1based
        .iter()
        .map(|pageno| {
            let p = out_dir.join(format!("{prefix}{pageno:03}.png"));
            JsonValue::Str(p.to_string_lossy().into_owned())
        })
        .collect();

    Ok(JsonValue::Object(vec![
        ("rendered".to_owned(), JsonValue::Bool(true)),
        ("dpi".to_owned(), JsonValue::Int(i64::from(dpi))),
        ("page_count".to_owned(), JsonValue::from(page_count)),
        ("files".to_owned(), JsonValue::Array(files)),
    ]))
}
