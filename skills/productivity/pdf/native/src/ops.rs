//! Document manipulation operations: merge, split/rotate/compress, metadata/attachments,
//! AES-256 encryption/decryption, watermarks, and coordinate text/image stamps.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use pdfc::compress::{Policy, compress};
use pdfc::core::{
    Dictionary, Document, EncryptionAlgorithm, EncryptionSettings, Object, Permissions, Stream,
};
use pdfc::ops;
use pdfc::ops::attach::AttachmentOptions;
use pdfc::ops::merge::MergeOptions;
use pdfc::ops::outline::Bookmark;
use pdfc::ops::rotate::Turn;
use pdfc::ops::stamp::{Anchor, PageStamp, Placement};
use pdfc::ops::std14::StandardFont;

use crate::json::JsonValue;
use crate::pages::{
    CliError, isolate_page_resources, open_pdf, parse_pages_ordered, parse_pages_unique_1based,
    read_bounded,
};

/// Maximum image dimension or pixel count accepted for image stamps.
const MAX_STAMP_IMAGE_PIXELS: u64 = 32_000_000;

/// Implements `pdf_merge.py`.
pub fn cmd_merge(
    inputs: &[PathBuf],
    output: &Path,
    bookmarks: bool,
) -> Result<JsonValue, CliError> {
    if inputs.is_empty() {
        return Err(CliError::new(2, "At least one input PDF is required."));
    }
    let mut page_starts: Vec<(String, usize)> = Vec::with_capacity(inputs.len());
    let mut total_pages: usize = 0;
    for path in inputs {
        let bytes = read_bounded(path)?;
        let doc = Document::load(&bytes)
            .map_err(|e| CliError::new(1, format!("Failed to parse {}: {e}", path.display())))?;
        if doc.is_encrypted() || doc.was_encrypted() {
            return Err(CliError::new(
                3,
                format!(
                    "Error: {} is encrypted; decrypt it first with pdf_secure.py --decrypt",
                    path.display()
                ),
            ));
        }
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        page_starts.push((stem, total_pages));
        total_pages = total_pages
            .checked_add(ops::pages::page_count(&doc))
            .ok_or_else(|| CliError::new(1, "Total page count overflow"))?;
    }

    if !bookmarks {
        let out_file = File::create(output)
            .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;
        let mut writer = BufWriter::new(out_file);
        ops::merge_files(inputs, &MergeOptions::default(), &mut writer)
            .map_err(|e| CliError::new(1, format!("Merge failed: {e}")))?;
    } else {
        let mut buf = Vec::new();
        ops::merge_files(inputs, &MergeOptions::default(), &mut buf)
            .map_err(|e| CliError::new(1, format!("Merge failed: {e}")))?;
        let mut merged = ops::doc::open(&buf)
            .map_err(|e| CliError::new(1, format!("Failed to reopen merged PDF: {e}")))?;
        let mut outline = ops::outline::read_bookmarks(&merged).unwrap_or_default();
        for (title, page) in page_starts {
            outline.push(Bookmark::new(title, page));
        }
        ops::outline::write_bookmarks(&mut merged, &outline)
            .map_err(|e| CliError::new(1, format!("Failed to write bookmarks: {e}")))?;
        let final_bytes = ops::doc::save(&merged);
        fs::write(output, final_bytes)
            .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;
    }

    Ok(JsonValue::Object(vec![
        (
            "output".to_owned(),
            JsonValue::Str(output.to_string_lossy().into_owned()),
        ),
        ("inputs".to_owned(), JsonValue::from(inputs.len())),
        ("page_count".to_owned(), JsonValue::from(total_pages)),
    ]))
}

/// Implements `pdf_split.py`.
pub fn cmd_split(
    input: &Path,
    pages_spec: &str,
    output: &Path,
    rotate: i32,
    do_compress: bool,
    password: Option<&str>,
) -> Result<JsonValue, CliError> {
    if rotate % 90 != 0 {
        return Err(CliError::new(2, "Error: --rotate must be a multiple of 90"));
    }
    let bytes = read_bounded(input)?;
    let mut loaded = open_pdf(&bytes, password)
        .map_err(|e| CliError::new(e.code, "Error: input is encrypted; pass --password"))?;
    let total = ops::pages::page_count(&loaded.doc);
    let indices = parse_pages_ordered(pages_spec, total)
        .map_err(|msg| CliError::new(2, format!("Error: {msg}")))?;
    if indices.is_empty() {
        return Err(CliError::new(2, "Error: page selection is empty"));
    }
    ops::pages::select_pages(&mut loaded.doc, &indices)
        .map_err(|e| CliError::new(1, format!("Failed to select pages: {e}")))?;
    if rotate != 0 {
        ops::rotate::rotate_pages(&mut loaded.doc, None, Turn::By(rotate))
            .map_err(|e| CliError::new(1, format!("Failed to rotate pages: {e}")))?;
    }
    let saved = ops::doc::save(&loaded.doc);
    let final_bytes = if do_compress {
        compress(&saved, Policy::Lossless)
            .map_err(|e| CliError::new(1, format!("Compression failed: {e}")))?
    } else {
        saved
    };
    fs::write(output, final_bytes)
        .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;
    Ok(JsonValue::Object(vec![
        (
            "output".to_owned(),
            JsonValue::Str(output.to_string_lossy().into_owned()),
        ),
        ("page_count".to_owned(), JsonValue::from(indices.len())),
        ("rotated".to_owned(), JsonValue::Int(i64::from(rotate))),
    ]))
}

/// Mode for `cmd_meta`.
pub enum MetaMode {
    SetMeta {
        title: Option<String>,
        author: Option<String>,
        subject: Option<String>,
        keywords: Option<String>,
    },
    ClearMeta,
    Attach(PathBuf),
    ListAttachments,
    ExtractAttachments(PathBuf),
}

/// Implements `pdf_meta.py`.
pub fn cmd_meta(
    input: &Path,
    mode: MetaMode,
    output: Option<&Path>,
    password: Option<&str>,
) -> Result<(JsonValue, bool), CliError> {
    let bytes = read_bounded(input)?;
    let mut loaded = open_pdf(&bytes, password)
        .map_err(|e| CliError::new(e.code, "Error: input is encrypted; pass --password"))?;

    match mode {
        MetaMode::ListAttachments => {
            let names: Vec<JsonValue> = ops::attach::list_attachments(&loaded.doc)
                .into_iter()
                .map(|a| JsonValue::Str(a.name))
                .collect();
            let result = JsonValue::Object(vec![
                ("attachment_count".to_owned(), JsonValue::from(names.len())),
                ("attachments".to_owned(), JsonValue::Array(names)),
            ]);
            Ok((result, true))
        }
        MetaMode::ExtractAttachments(out_dir) => {
            fs::create_dir_all(&out_dir).map_err(|e| {
                CliError::new(1, format!("Cannot create {}: {e}", out_dir.display()))
            })?;
            let list = ops::attach::list_attachments(&loaded.doc);
            let mut written = Vec::with_capacity(list.len());
            for item in list {
                let data =
                    ops::attach::extract_attachment(&loaded.doc, &item.name).map_err(|e| {
                        CliError::new(1, format!("Failed to extract {}: {e}", item.name))
                    })?;
                let safe = Path::new(&item.file_name)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty() && s != "." && s != "..")
                    .unwrap_or_else(|| "attachment.bin".to_owned());
                let target = out_dir.join(safe);
                fs::write(&target, data).map_err(|e| {
                    CliError::new(1, format!("Cannot write {}: {e}", target.display()))
                })?;
                written.push(JsonValue::Str(target.to_string_lossy().into_owned()));
            }
            let result =
                JsonValue::Object(vec![("extracted".to_owned(), JsonValue::Array(written))]);
            Ok((result, true))
        }
        write_mode => {
            let Some(out_path) = output else {
                return Err(CliError::new(
                    4,
                    "Error: -o/--output is required for write modes",
                ));
            };
            let result = match write_mode {
                MetaMode::SetMeta {
                    title,
                    author,
                    subject,
                    keywords,
                } => {
                    let mut set_entries = Vec::new();
                    for (key, val) in [
                        ("Title", title),
                        ("Author", author),
                        ("Subject", subject),
                        ("Keywords", keywords),
                    ] {
                        if let Some(v) = val {
                            ops::metadata::set_info(&mut loaded.doc, key, Some(&v));
                            set_entries.push((key.to_owned(), JsonValue::Str(v)));
                        }
                    }
                    if set_entries.is_empty() {
                        return Err(CliError::new(
                            4,
                            "Error: --set-meta needs at least one of --title/--author/--subject/--keywords",
                        ));
                    }
                    JsonValue::Object(vec![
                        (
                            "output".to_owned(),
                            JsonValue::Str(out_path.to_string_lossy().into_owned()),
                        ),
                        ("set".to_owned(), JsonValue::Object(set_entries)),
                    ])
                }
                MetaMode::ClearMeta => {
                    ops::metadata::clear_info(&mut loaded.doc);
                    JsonValue::Object(vec![
                        (
                            "output".to_owned(),
                            JsonValue::Str(out_path.to_string_lossy().into_owned()),
                        ),
                        ("cleared".to_owned(), JsonValue::Bool(true)),
                    ])
                }
                MetaMode::Attach(attach_path) => {
                    let data = read_bounded(&attach_path)?;
                    let name = attach_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| CliError::new(1, "Invalid attachment path"))?;
                    ops::attach::add_attachment(
                        &mut loaded.doc,
                        &name,
                        &data,
                        &AttachmentOptions::default(),
                    )
                    .map_err(|e| CliError::new(1, format!("Failed to attach file: {e}")))?;
                    JsonValue::Object(vec![
                        (
                            "output".to_owned(),
                            JsonValue::Str(out_path.to_string_lossy().into_owned()),
                        ),
                        ("attached".to_owned(), JsonValue::Str(name)),
                    ])
                }
                MetaMode::ListAttachments | MetaMode::ExtractAttachments(_) => {
                    return Err(CliError::new(1, "Unexpected read mode"));
                }
            };
            let saved = ops::doc::save(&loaded.doc);
            fs::write(out_path, saved).map_err(|e| {
                CliError::new(1, format!("Cannot write {}: {e}", out_path.display()))
            })?;
            Ok((result, false))
        }
    }
}

/// Implements `pdf_secure.py`.
pub fn cmd_secure(
    input: &Path,
    output: &Path,
    encrypt: bool,
    user_password: Option<&str>,
    owner_password: Option<&str>,
    password: Option<&str>,
) -> Result<JsonValue, CliError> {
    let bytes = read_bounded(input)?;
    let probe = Document::load(&bytes)
        .map_err(|e| CliError::new(1, format!("Failed to parse PDF: {e}")))?;
    let is_enc = probe.is_encrypted() || probe.was_encrypted();
    drop(probe);

    if encrypt {
        let Some(upw) = user_password.filter(|s| !s.is_empty()) else {
            return Err(CliError::new(
                2,
                "Error: --encrypt requires --user-password",
            ));
        };
        if is_enc {
            return Err(CliError::new(
                3,
                "Error: input already encrypted; decrypt first",
            ));
        }
        let doc = ops::doc::open(&bytes)
            .map_err(|e| CliError::new(1, format!("Failed to open PDF: {e}")))?;
        let page_count = ops::pages::page_count(&doc);
        let opw = owner_password.filter(|s| !s.is_empty()).unwrap_or(upw);
        let settings = EncryptionSettings {
            algorithm: EncryptionAlgorithm::Aes256,
            user_password: upw.as_bytes().to_vec(),
            owner_password: opw.as_bytes().to_vec(),
            permissions: Permissions::ALL,
            encrypt_metadata: true,
            seed: None,
            integrity_check: false,
        };
        let enc_bytes = ops::doc::save_encrypted(&doc, &settings)
            .map_err(|e| CliError::new(1, format!("Encryption failed: {e}")))?;
        fs::write(output, enc_bytes)
            .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;
        Ok(JsonValue::Object(vec![
            (
                "output".to_owned(),
                JsonValue::Str(output.to_string_lossy().into_owned()),
            ),
            ("action".to_owned(), JsonValue::Str("encrypted".to_owned())),
            ("page_count".to_owned(), JsonValue::from(page_count)),
        ]))
    } else {
        if !is_enc {
            return Err(CliError::new(3, "Error: input is not encrypted"));
        }
        let Some(pw) = password else {
            return Err(CliError::new(4, "Error: wrong or missing --password"));
        };
        let doc = ops::doc::open_with_password(&bytes, pw.as_bytes())
            .map_err(|_| CliError::new(4, "Error: wrong or missing --password"))?;
        let page_count = ops::pages::page_count(&doc);
        let dec_bytes = ops::doc::save(&doc);
        fs::write(output, dec_bytes)
            .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;
        Ok(JsonValue::Object(vec![
            (
                "output".to_owned(),
                JsonValue::Str(output.to_string_lossy().into_owned()),
            ),
            ("action".to_owned(), JsonValue::Str("decrypted".to_owned())),
            ("page_count".to_owned(), JsonValue::from(page_count)),
        ]))
    }
}

/// Implements `pdf_watermark.py`.
pub fn cmd_watermark(
    input: &Path,
    stamp_path: &Path,
    output: &Path,
    under: bool,
    password: Option<&str>,
) -> Result<JsonValue, CliError> {
    let bytes = read_bounded(input)?;
    let mut loaded = open_pdf(&bytes, password)
        .map_err(|e| CliError::new(e.code, "Error: input is encrypted; pass --password"))?;
    let stamp_bytes = read_bounded(stamp_path)?;
    let stamp_doc = ops::doc::open(&stamp_bytes)
        .map_err(|e| CliError::new(1, format!("Failed to open stamp PDF: {e}")))?;

    let page_stamp = PageStamp {
        placement: Placement {
            anchor: Anchor::BottomLeft,
            offset_pt: (0.0, 0.0),
            rotation_deg: 0.0,
            opacity: 1.0,
            underneath: under,
        },
        ..PageStamp::default()
    };
    ops::stamp::stamp_page(&mut loaded.doc, &stamp_doc, 0, None, &page_stamp)
        .map_err(|e| CliError::new(1, format!("Watermark failed: {e}")))?;

    let page_count = ops::pages::page_count(&loaded.doc);
    let saved = ops::doc::save(&loaded.doc);
    fs::write(output, saved)
        .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", output.display())))?;
    Ok(JsonValue::Object(vec![
        (
            "output".to_owned(),
            JsonValue::Str(output.to_string_lossy().into_owned()),
        ),
        ("page_count".to_owned(), JsonValue::from(page_count)),
        (
            "mode".to_owned(),
            JsonValue::Str(if under { "under" } else { "over" }.to_owned()),
        ),
    ]))
}

/// Arguments for `cmd_stamp`.
pub struct StampArgs {
    pub input: PathBuf,
    pub output: PathBuf,
    pub text: Option<String>,
    pub image: Option<PathBuf>,
    pub x: f64,
    pub y: f64,
    pub pages: String,
    pub font: String,
    pub font_size: f64,
    pub color: String,
    pub rotation: f64,
    pub opacity: f64,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub under: bool,
    pub password: Option<String>,
}

/// Implements `pdf_stamp.py` with exact bottom-left `(x, y)` coordinates, rotation,
/// opacity, standard-14 fonts, and PNG/JPEG image embedding, keeping unstamped pages
/// sharing `/Contents` or `/Resources` completely untouched.
pub fn cmd_stamp(args: &StampArgs) -> Result<JsonValue, CliError> {
    if !args.x.is_finite()
        || !args.y.is_finite()
        || !args.font_size.is_finite()
        || args.font_size <= 0.0
        || !args.rotation.is_finite()
        || !args.opacity.is_finite()
        || !(0.0..=1.0).contains(&args.opacity)
    {
        return Err(CliError::new(2, "Invalid numeric stamp parameters"));
    }
    let bytes = read_bounded(&args.input)?;
    let mut loaded = open_pdf(&bytes, args.password.as_deref())
        .map_err(|e| CliError::new(e.code, "Error: input is encrypted; pass --password"))?;
    let doc = &mut loaded.doc;
    let page_ids = doc.page_ids();
    let selected_1based = parse_pages_unique_1based(&args.pages, page_ids.len())
        .map_err(|msg| CliError::new(4, format!("Error: {msg}")))?;

    let gs_id = if args.opacity < 1.0 {
        let mut gs = Dictionary::with_capacity(3);
        gs.set("Type", Object::name("ExtGState"));
        gs.set("ca", Object::Real(args.opacity));
        gs.set("CA", Object::Real(args.opacity));
        Some(doc.add_object(gs))
    } else {
        None
    };

    let (kind, font_obj, image_obj) = if let Some(text) = &args.text {
        let std_font = parse_standard_font(&args.font);
        let font_id = std_font.add_to(doc);
        ("text", Some((std_font, font_id, text.as_str())), None)
    } else if let Some(img_path) = &args.image {
        let (img_id, draw_w, draw_h) = embed_stamp_image(doc, img_path, args.width, args.height)?;
        ("image", None, Some((img_id, draw_w, draw_h)))
    } else {
        return Err(CliError::new(2, "Either --text or --image is required"));
    };

    let rgb = parse_hex_color(&args.color)?;
    let rad = args.rotation.to_radians();
    let (sin_r, cos_r) = rad.sin_cos();

    for &pageno in &selected_1based {
        let page_id = page_ids[pageno - 1];
        isolate_page_resources(doc, page_id)?;

        let gs_name = if let Some(id) = gs_id {
            Some(
                ops::doc::add_resource(doc, page_id, b"ExtGState", "GS", Object::Reference(id))
                    .map_err(|e| CliError::new(1, format!("Failed to add ExtGState: {e}")))?,
            )
        } else {
            None
        };

        let mut content = String::with_capacity(192);
        content.push_str("q\n");
        if let Some(gs) = gs_name {
            let gs_str = String::from_utf8_lossy(&gs);
            let _ = writeln!(content, "/{gs_str} gs");
        }
        let _ = writeln!(
            content,
            "{cos_r:.6} {sin_r:.6} {:.6} {cos_r:.6} {:.4} {:.4} cm",
            -sin_r, args.x, args.y
        );

        if let Some((std_font, font_id, text)) = font_obj {
            let font_name =
                ops::doc::add_resource(doc, page_id, b"Font", "Fs", Object::Reference(font_id))
                    .map_err(|e| CliError::new(1, format!("Failed to add Font resource: {e}")))?;
            let font_str = String::from_utf8_lossy(&font_name);
            let encoded = std_font.encode(text);
            let _ = writeln!(
                content,
                "{:.4} {:.4} {:.4} rg\nBT\n/{font_str} {:.4} Tf\n0 0 Td",
                rgb[0], rgb[1], rgb[2], args.font_size
            );
            push_pdf_hex_string(&mut content, &encoded);
            content.push_str(" Tj\nET\n");
        } else if let Some((img_id, draw_w, draw_h)) = image_obj {
            let img_name =
                ops::doc::add_resource(doc, page_id, b"XObject", "Im", Object::Reference(img_id))
                    .map_err(|e| CliError::new(1, format!("Failed to add XObject resource: {e}")))?;
            let img_str = String::from_utf8_lossy(&img_name);
            let _ = writeln!(content, "{draw_w:.4} 0 0 {draw_h:.4} 0 0 cm\n/{img_str} Do");
        }
        content.push_str("Q\n");

        let stream_id = ops::doc::add_content_stream(doc, content.into_bytes());
        if args.under {
            ops::doc::wrap_contents(doc, page_id, &[stream_id], &[])
        } else {
            ops::doc::wrap_contents(doc, page_id, &[], &[stream_id])
        }
        .map_err(|e| CliError::new(1, format!("Failed to attach stamp content: {e}")))?;
    }

    let saved = ops::doc::save(doc);
    fs::write(&args.output, saved)
        .map_err(|e| CliError::new(1, format!("Cannot write {}: {e}", args.output.display())))?;

    Ok(JsonValue::Object(vec![
        (
            "output".to_owned(),
            JsonValue::Str(args.output.to_string_lossy().into_owned()),
        ),
        (
            "stamped_pages".to_owned(),
            JsonValue::Array(selected_1based.into_iter().map(JsonValue::from).collect()),
        ),
        ("kind".to_owned(), JsonValue::Str(kind.to_owned())),
    ]))
}

fn parse_standard_font(name: &str) -> StandardFont {
    StandardFont::from_name(name.as_bytes()).unwrap_or(StandardFont::Helvetica)
}

fn parse_hex_color(hex: &str) -> Result<[f64; 3], CliError> {
    let trimmed = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if trimmed.len() != 6 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CliError::new(2, format!("Invalid #RRGGBB color: {hex:?}")));
    }
    let parse_chan = |s: &str| -> Result<f64, CliError> {
        let v = u8::from_str_radix(s, 16)
            .map_err(|_| CliError::new(2, format!("Invalid color channel {s:?}")))?;
        Ok(f64::from(v) / 255.0)
    };
    Ok([
        parse_chan(&trimmed[0..2])?,
        parse_chan(&trimmed[2..4])?,
        parse_chan(&trimmed[4..6])?,
    ])
}

fn push_pdf_hex_string(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    out.push('<');
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0F)]));
    }
    out.push('>');
}

fn embed_stamp_image(
    doc: &mut Document<'_>,
    img_path: &Path,
    req_w: Option<f64>,
    req_h: Option<f64>,
) -> Result<(pdfc::core::ObjectId, f64, f64), CliError> {
    let data = read_bounded(img_path)?;
    // Try JPEG first (0xFF 0xD8), then PNG (0x89 'P' 'N' 'G').
    if data.starts_with(&[0xFF, 0xD8]) {
        let info = pdfc::jpeg::read_info(&data)
            .map_err(|e| CliError::new(1, format!("Invalid JPEG image: {e}")))?;
        let (w, h) = (u32::from(info.width), u32::from(info.height));
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > MAX_STAMP_IMAGE_PIXELS {
            return Err(CliError::new(1, "Unsupported JPEG dimensions"));
        }
        if !matches!(info.components, 1 | 3) || info.bits_per_component != 8 {
            return Err(CliError::new(1, "Unsupported JPEG color layout"));
        }
        let cs = if info.components == 1 {
            "DeviceGray"
        } else {
            "DeviceRGB"
        };
        let mut dict = Dictionary::with_capacity(7);
        dict.set("Type", Object::name("XObject"));
        dict.set("Subtype", Object::name("Image"));
        dict.set("Width", Object::Integer(i64::from(w)));
        dict.set("Height", Object::Integer(i64::from(h)));
        dict.set("BitsPerComponent", Object::Integer(8));
        dict.set("ColorSpace", Object::name(cs));
        dict.set("Filter", Object::name("DCTDecode"));
        let id = doc.add_object(Stream::new(dict, data));
        let (dw, dh) = resolve_image_draw_size(f64::from(w), f64::from(h), req_w, req_h)?;
        return Ok((id, dw, dh));
    }

    if data.starts_with(&[0x89, b'P', b'N', b'G']) {
        let mut opts = pdfc::png::DecodeOptions {
            output: pdfc::png::OutputFormat::Rgba8,
            ..Default::default()
        };
        opts.limits.max_pixels = MAX_STAMP_IMAGE_PIXELS;
        opts.limits.max_output_bytes = 128 << 20;
        let decoded = pdfc::png::decode_with(&data, &opts)
            .map_err(|e| CliError::new(1, format!("Invalid PNG image: {e}")))?;
        let (w, h) = (decoded.width_px(), decoded.height_px());
        let pixel_count = usize::try_from(u64::from(w) * u64::from(h))
            .map_err(|_| CliError::new(1, "PNG pixel count overflow"))?;
        let mut rgb = Vec::with_capacity(pixel_count * 3);
        let mut alpha = Vec::with_capacity(pixel_count);
        for chunk in decoded.pixels.as_chunks::<4>().0 {
            rgb.extend_from_slice(&chunk[..3]);
            alpha.push(chunk[3]);
        }
        let mut dict = Dictionary::with_capacity(7);
        dict.set("Type", Object::name("XObject"));
        dict.set("Subtype", Object::name("Image"));
        dict.set("Width", Object::Integer(i64::from(w)));
        dict.set("Height", Object::Integer(i64::from(h)));
        dict.set("BitsPerComponent", Object::Integer(8));
        dict.set("ColorSpace", Object::name("DeviceRGB"));
        let mut stream = Stream::new(dict, rgb);
        stream.compress(6);
        if alpha.iter().any(|&a| a != 255) {
            let mut mdict = Dictionary::with_capacity(6);
            mdict.set("Type", Object::name("XObject"));
            mdict.set("Subtype", Object::name("Image"));
            mdict.set("Width", Object::Integer(i64::from(w)));
            mdict.set("Height", Object::Integer(i64::from(h)));
            mdict.set("BitsPerComponent", Object::Integer(8));
            mdict.set("ColorSpace", Object::name("DeviceGray"));
            let mut mstream = Stream::new(mdict, alpha);
            mstream.compress(6);
            let smask_id = doc.add_object(mstream);
            stream.dict.set("SMask", Object::Reference(smask_id));
        }
        let id = doc.add_object(stream);
        let (dw, dh) = resolve_image_draw_size(f64::from(w), f64::from(h), req_w, req_h)?;
        return Ok((id, dw, dh));
    }

    Err(CliError::new(
        1,
        "Unsupported image format (expected PNG or JPEG)",
    ))
}

fn resolve_image_draw_size(
    img_w: f64,
    img_h: f64,
    req_w: Option<f64>,
    req_h: Option<f64>,
) -> Result<(f64, f64), CliError> {
    if img_w <= 0.0 || img_h <= 0.0 {
        return Err(CliError::new(1, "Image has zero dimension"));
    }
    let (w, h) = match (req_w, req_h) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, w * img_h / img_w),
        (None, Some(h)) => (h * img_w / img_h, h),
        (None, None) => (img_w, img_h),
    };
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(CliError::new(2, "Invalid image stamp width/height"));
    }
    Ok((w, h))
}
