#![forbid(unsafe_code)]

//! Validation and extraction of inbound Telegram media metadata.
//!
//! The helpers in this module operate on untrusted Telegram API update payloads.
//! They retain only bounded, printable identifiers and sanitized metadata, and
//! they reject paths that could escape a caller-controlled download directory.

use serde_json::{Map, Value};

use TelegramInboundMediaKind::{Animation, Audio, Document, Photo, Sticker, Video, Voice};

/// Maximum accepted size, in bytes, for one inbound Telegram media object.
pub const MAX_TELEGRAM_MEDIA_BYTES: u64 = 20 * 1024 * 1024;

/// Maximum accepted byte length of a Telegram media identifier.
pub const MAX_TELEGRAM_MEDIA_ID_LEN: usize = 256;

/// Maximum accepted byte length of a Telegram API `getFile` path.
pub const MAX_TELEGRAM_FILE_PATH_LEN: usize = 512;

/// Maximum accepted byte length of a sanitized Telegram media file name.
pub const MAX_TELEGRAM_FILE_NAME_LEN: usize = 128;

const MAX_TELEGRAM_MIME_TYPE_LEN: usize = 128;

/// Telegram message fields that can carry one inbound media reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelegramInboundMediaKind {
    /// A voice note.
    Voice,
    /// An audio track.
    Audio,
    /// A photo size variant.
    Photo,
    /// A generic document.
    Document,
    /// A video.
    Video,
    /// An animated GIF or video.
    Animation,
    /// A sticker.
    Sticker,
}

/// A validated reference to media attached to an inbound Telegram message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelegramInboundMediaRef {
    /// The media kind that produced this reference.
    pub kind: TelegramInboundMediaKind,
    /// The opaque Telegram API identifier used to download the media.
    pub file_id: String,
    /// The stable, cross-client media identifier when Telegram supplied a valid one.
    pub file_unique_id: Option<String>,
    /// A sanitized base name for the media, without path components.
    pub file_name: Option<String>,
    /// A normalized printable MIME type.
    pub mime_type: Option<String>,
    /// The declared media size in bytes, when present and within the limit.
    pub file_size: Option<u64>,
    /// The media duration in whole seconds, when supplied by Telegram.
    pub duration_secs: Option<u64>,
}

/// Extract validated inbound media references from a Telegram message object.
///
/// References are emitted in this order: voice, audio, the largest valid photo,
/// document, video, animation, and sticker. Photo entries are compared by
/// `(file_size.unwrap_or(0), width.saturating_mul(height))`. Entries with an
/// invalid identifier, an oversized declared file size, or the wrong JSON shape
/// are skipped fail-closed.
#[must_use]
pub fn extract_telegram_media_refs(message: &Value) -> Vec<TelegramInboundMediaRef> {
    let Some(message) = message.as_object() else {
        return Vec::new();
    };

    let mut media_refs = Vec::with_capacity(7);
    for (field, kind) in [("voice", Voice), ("audio", Audio)] {
        append_single_media(&mut media_refs, message, field, kind);
    }

    if let Some(photo) = extract_largest_telegram_photo(message) {
        media_refs.push(photo);
    }

    for (field, kind) in [
        ("document", Document),
        ("video", Video),
        ("animation", Animation),
        ("sticker", Sticker),
    ] {
        append_single_media(&mut media_refs, message, field, kind);
    }

    media_refs
}

/// Validate a Telegram API `getFile` response path.
///
/// The path must be relative, use `/` separators, contain no empty, `.` or `..`
/// component, no drive-prefixed first component, and no whitespace, control
/// character, NUL, backslash, query, fragment, or URL scheme. At most
/// [`MAX_TELEGRAM_FILE_PATH_LEN`] bytes are accepted.
///
/// # Errors
///
/// Returns a static description when the path violates any validation rule.
pub fn validate_telegram_file_path(file_path: &str) -> Result<&str, &'static str> {
    if file_path.is_empty() {
        return Err("Telegram file path must not be empty");
    }
    if file_path.len() > MAX_TELEGRAM_FILE_PATH_LEN {
        return Err("Telegram file path exceeds the byte limit");
    }
    if file_path.starts_with('/') {
        return Err("Telegram file path must be relative");
    }
    if file_path
        .split('/')
        .next()
        .is_some_and(|segment| segment.contains(':'))
    {
        return Err("Telegram file path must not contain a drive prefix");
    }
    if file_path.contains('\\') {
        return Err("Telegram file path must not contain backslashes");
    }
    if file_path.contains("://") {
        return Err("Telegram file path must not contain a URL scheme");
    }
    if file_path.contains('?') || file_path.contains('#') {
        return Err("Telegram file path must not contain a query or fragment");
    }
    if file_path
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err("Telegram file path must not contain control characters or whitespace");
    }
    if file_path
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err("Telegram file path contains an unsafe component");
    }

    Ok(file_path)
}

fn append_single_media(
    media_refs: &mut Vec<TelegramInboundMediaRef>,
    message: &Map<String, Value>,
    field: &str,
    kind: TelegramInboundMediaKind,
) {
    if let Some(media_ref) = message
        .get(field)
        .and_then(Value::as_object)
        .and_then(|media| media_ref_from_object(kind, media))
    {
        media_refs.push(media_ref);
    }
}

fn extract_largest_telegram_photo(message: &Map<String, Value>) -> Option<TelegramInboundMediaRef> {
    message
        .get("photo")?
        .as_array()?
        .iter()
        .filter_map(Value::as_object)
        .filter_map(|photo| {
            let media_ref = media_ref_from_object(Photo, photo)?;
            let file_size = media_ref.file_size.unwrap_or_default();
            let width = photo
                .get("width")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let height = photo
                .get("height")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            Some((file_size, width.saturating_mul(height), media_ref))
        })
        .max_by_key(|(file_size, dimensions, _)| (*file_size, *dimensions))
        .map(|(_, _, media_ref)| media_ref)
}

fn media_ref_from_object(
    kind: TelegramInboundMediaKind,
    object: &Map<String, Value>,
) -> Option<TelegramInboundMediaRef> {
    let file_id = object.get("file_id").and_then(Value::as_str)?;
    if !is_valid_telegram_media_id(file_id) {
        return None;
    }

    let file_size = match object.get("file_size") {
        None => None,
        Some(value) => {
            let bytes = value.as_u64()?;
            if bytes > MAX_TELEGRAM_MEDIA_BYTES {
                return None;
            }
            Some(bytes)
        }
    };

    let file_unique_id = object
        .get("file_unique_id")
        .and_then(Value::as_str)
        .filter(|value| is_valid_telegram_media_id(value))
        .map(str::to_owned);
    let file_name = object
        .get("file_name")
        .and_then(Value::as_str)
        .and_then(sanitize_telegram_file_name);
    let mime_type = object
        .get("mime_type")
        .and_then(Value::as_str)
        .and_then(sanitize_telegram_mime_type);

    Some(TelegramInboundMediaRef {
        kind,
        file_id: file_id.to_owned(),
        file_unique_id,
        file_name,
        mime_type,
        file_size,
        duration_secs: object.get("duration").and_then(Value::as_u64),
    })
}

fn is_valid_telegram_media_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_TELEGRAM_MEDIA_ID_LEN
        && value.bytes().all(|byte| byte.is_ascii_graphic())
}

fn sanitize_telegram_file_name(raw: &str) -> Option<String> {
    let final_segment = raw
        .split(['/', '\\'])
        .rfind(|segment| !segment.is_empty())?;
    if final_segment == "." || final_segment == ".." || final_segment.chars().any(char::is_control)
    {
        return None;
    }

    let truncated = truncate_on_char_boundary(final_segment, MAX_TELEGRAM_FILE_NAME_LEN);
    if truncated.is_empty() {
        return None;
    }

    Some(truncated.to_owned())
}

fn sanitize_telegram_mime_type(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_TELEGRAM_MIME_TYPE_LEN
        || !trimmed.bytes().all(|byte| byte.is_ascii_graphic())
    {
        return None;
    }

    Some(trimmed.to_owned())
}

fn truncate_on_char_boundary(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }

    let mut end = max_bytes;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::TelegramInboundMediaKind::{
        Animation, Audio, Document, Photo, Sticker, Video, Voice,
    };
    use super::{
        MAX_TELEGRAM_FILE_NAME_LEN, MAX_TELEGRAM_FILE_PATH_LEN, MAX_TELEGRAM_MEDIA_BYTES,
        MAX_TELEGRAM_MEDIA_ID_LEN, MAX_TELEGRAM_MIME_TYPE_LEN, TelegramInboundMediaRef,
        extract_telegram_media_refs, validate_telegram_file_path,
    };

    #[test]
    fn extracts_all_media_kinds_in_required_order() {
        let message = json!({
            "voice": {
                "file_id": "voice-1",
                "file_unique_id": "voice-unique-1",
                "file_name": "note.ogg",
                "mime_type": "audio/ogg",
                "file_size": 100,
                "duration": 3
            },
            "audio": {
                "file_id": "audio-1",
                "file_unique_id": "audio-unique-1",
                "file_name": "song.mp3",
                "mime_type": "audio/mpeg",
                "file_size": 200,
                "duration": 120
            },
            "photo": [
                {
                    "file_id": "photo-small",
                    "file_size": 50,
                    "width": 90,
                    "height": 90
                },
                {
                    "file_id": "photo-large",
                    "file_unique_id": "photo-unique-1",
                    "file_size": 150,
                    "width": 640,
                    "height": 480
                }
            ],
            "document": {
                "file_id": "document-1",
                "file_unique_id": "document-unique-1",
                "file_name": "report.pdf",
                "mime_type": "application/pdf",
                "file_size": 300
            },
            "video": {
                "file_id": "video-1",
                "file_unique_id": "video-unique-1",
                "file_name": "clip.mp4",
                "mime_type": "video/mp4",
                "file_size": 400,
                "duration": 15
            },
            "animation": {
                "file_id": "animation-1",
                "file_unique_id": "animation-unique-1",
                "file_name": "loop.gif",
                "mime_type": "image/gif",
                "file_size": 500,
                "duration": 2
            },
            "sticker": {
                "file_id": "sticker-1",
                "file_unique_id": "sticker-unique-1",
                "mime_type": "image/webp",
                "file_size": 600
            }
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 7);
        assert_eq!(
            media_refs
                .iter()
                .map(|media_ref| media_ref.kind)
                .collect::<Vec<_>>(),
            vec![Voice, Audio, Photo, Document, Video, Animation, Sticker]
        );
        assert_eq!(
            media_refs
                .iter()
                .map(|media_ref| media_ref.file_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "voice-1",
                "audio-1",
                "photo-large",
                "document-1",
                "video-1",
                "animation-1",
                "sticker-1"
            ]
        );
        assert_eq!(
            media_refs[0].file_unique_id.as_deref(),
            Some("voice-unique-1")
        );
        assert_eq!(media_refs[0].file_name.as_deref(), Some("note.ogg"));
        assert_eq!(media_refs[0].mime_type.as_deref(), Some("audio/ogg"));
        assert_eq!(media_refs[0].file_size, Some(100));
        assert_eq!(media_refs[0].duration_secs, Some(3));
        assert_eq!(media_refs[1].duration_secs, Some(120));
        assert_eq!(media_refs[4].duration_secs, Some(15));
        assert_eq!(media_refs[5].duration_secs, Some(2));
        assert_eq!(media_refs[6].duration_secs, None);
    }

    #[test]
    fn accepts_values_at_exact_limits() {
        let max_id = "i".repeat(MAX_TELEGRAM_MEDIA_ID_LEN);
        let max_name = "n".repeat(MAX_TELEGRAM_FILE_NAME_LEN);
        let max_mime = "m".repeat(MAX_TELEGRAM_MIME_TYPE_LEN);
        let message = json!({
            "document": {
                "file_id": max_id,
                "file_size": MAX_TELEGRAM_MEDIA_BYTES,
                "file_name": max_name,
                "mime_type": max_mime
            },
            "sticker": {"file_id": "sticker-without-size"}
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 2);
        assert_eq!(media_refs[0].file_id.len(), MAX_TELEGRAM_MEDIA_ID_LEN);
        assert_eq!(media_refs[0].file_size, Some(MAX_TELEGRAM_MEDIA_BYTES));
        assert_eq!(
            media_refs[0].file_name.as_deref().map(str::len),
            Some(MAX_TELEGRAM_FILE_NAME_LEN)
        );
        assert_eq!(
            media_refs[0].mime_type.as_deref().map(str::len),
            Some(MAX_TELEGRAM_MIME_TYPE_LEN)
        );
        assert_eq!(media_refs[1].file_size, None);

        let max_path = "p".repeat(MAX_TELEGRAM_FILE_PATH_LEN);
        assert_eq!(
            validate_telegram_file_path(&max_path),
            Ok(max_path.as_str())
        );
    }

    #[test]
    fn prefers_larger_file_size_even_with_smaller_dimensions() {
        let message = json!({
            "photo": [
                {
                    "file_id": "large-dimensions",
                    "file_size": 10,
                    "width": 4_000,
                    "height": 3_000
                },
                {
                    "file_id": "larger-file-size",
                    "file_size": 20,
                    "width": 8,
                    "height": 8
                }
            ]
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 1);
        assert_eq!(media_refs[0].kind, Photo);
        assert_eq!(media_refs[0].file_id, "larger-file-size");
        assert_eq!(media_refs[0].file_size, Some(20));
    }

    #[test]
    fn rejects_malformed_file_sizes_fail_closed() {
        let message = json!({
            "voice": {"file_id": "voice-1", "file_size": "20971521"},
            "audio": {"file_id": "audio-1", "file_size": -1},
            "document": {"file_id": "document-1", "file_size": 1.5},
            "video": {"file_id": "video-1", "file_size": null},
            "animation": {"file_id": "animation-1", "file_size": {}},
            "sticker": {"file_id": "sticker-1", "file_size": true},
            "photo": [
                {"file_id": "photo-string", "file_size": "1024"},
                {"file_id": "photo-array", "file_size": []}
            ]
        });

        assert_eq!(
            extract_telegram_media_refs(&message),
            Vec::<TelegramInboundMediaRef>::new()
        );
    }

    #[test]
    fn ignores_non_object_messages_and_media_fields() {
        for message in [json!(null), json!([]), json!("message"), json!(42)] {
            assert_eq!(
                extract_telegram_media_refs(&message),
                Vec::<TelegramInboundMediaRef>::new()
            );
        }

        let message = json!({
            "voice": "not-an-object",
            "audio": 42,
            "photo": {},
            "document": null,
            "video": [],
            "animation": false,
            "sticker": "not-an-object"
        });

        assert_eq!(
            extract_telegram_media_refs(&message),
            Vec::<TelegramInboundMediaRef>::new()
        );
    }

    #[test]
    fn selects_largest_valid_photo_and_skips_oversized_entries() {
        let message = json!({
            "photo": [
                {
                    "file_id": "small-dimensions",
                    "file_size": 10,
                    "width": 100,
                    "height": 100
                },
                {
                    "file_id": "largest-dimensions",
                    "file_size": 10,
                    "width": 200,
                    "height": 200
                },
                {
                    "file_id": "oversized",
                    "file_size": MAX_TELEGRAM_MEDIA_BYTES + 1,
                    "width": 10_000,
                    "height": 10_000
                },
                {
                    "file_id": "no-file-size",
                    "width": 9_999,
                    "height": 9_999
                }
            ]
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 1);
        assert_eq!(media_refs[0].kind, Photo);
        assert_eq!(media_refs[0].file_id, "largest-dimensions");
        assert_eq!(media_refs[0].file_size, Some(10));
    }

    #[test]
    fn skips_invalid_file_ids_and_clears_invalid_unique_ids() {
        let oversized_id = "x".repeat(MAX_TELEGRAM_MEDIA_ID_LEN + 1);
        let message = json!({
            "voice": {"file_id": "bad id"},
            "audio": {"file_id": ""},
            "document": {"file_id": "line\nbreak"},
            "video": {"file_id": "non-ascii-\u{00e9}"},
            "animation": {
                "file_id": "valid-animation",
                "file_unique_id": "bad unique id"
            },
            "sticker": {"file_id": oversized_id}
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 1);
        assert_eq!(media_refs[0].kind, Animation);
        assert_eq!(media_refs[0].file_id, "valid-animation");
        assert_eq!(media_refs[0].file_unique_id, None);
    }

    #[test]
    fn sanitizes_file_names_and_rejects_traversal_components() {
        let truncated_name = "a".repeat(MAX_TELEGRAM_FILE_NAME_LEN - 1);
        let long_name = format!("{truncated_name}\u{00e9}");
        let message = json!({
            "voice": {
                "file_id": "voice-1",
                "file_name": "bad\u{0000}name.ogg"
            },
            "audio": {
                "file_id": "audio-1",
                "file_name": "../../etc/passwd"
            },
            "document": {
                "file_id": "document-1",
                "file_name": "..\\..\\secret.pdf"
            },
            "video": {
                "file_id": "video-1",
                "file_name": ".."
            },
            "animation": {
                "file_id": "animation-1",
                "file_name": long_name
            },
            "sticker": {
                "file_id": "sticker-1",
                "file_name": "."
            }
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 6);
        assert_eq!(media_refs[0].file_name, None);
        assert_eq!(media_refs[1].file_name.as_deref(), Some("passwd"));
        assert_eq!(media_refs[2].file_name.as_deref(), Some("secret.pdf"));
        assert_eq!(media_refs[3].file_name, None);
        assert_eq!(
            media_refs[4].file_name.as_deref(),
            Some(truncated_name.as_str())
        );
        assert_eq!(media_refs[5].file_name, None);
    }

    #[test]
    fn sanitizes_mime_types() {
        let oversized_mime = format!("{}/plain", "a".repeat(MAX_TELEGRAM_MIME_TYPE_LEN + 1));
        let message = json!({
            "voice": {"file_id": "voice-1", "mime_type": "  audio/ogg  "},
            "audio": {"file_id": "audio-1", "mime_type": "audio/ ogg"},
            "document": {"file_id": "document-1", "mime_type": "application/pdf\u{0000}"},
            "video": {"file_id": "video-1", "mime_type": "video/mp4\u{00e9}"},
            "animation": {"file_id": "animation-1", "mime_type": oversized_mime},
            "sticker": {"file_id": "sticker-1", "mime_type": "image/webp"}
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 6);
        assert_eq!(media_refs[0].mime_type.as_deref(), Some("audio/ogg"));
        assert_eq!(media_refs[1].mime_type, None);
        assert_eq!(media_refs[2].mime_type, None);
        assert_eq!(media_refs[3].mime_type, None);
        assert_eq!(media_refs[4].mime_type, None);
        assert_eq!(media_refs[5].mime_type.as_deref(), Some("image/webp"));
    }

    #[test]
    fn validates_telegram_file_paths() {
        for path in ["photos/file_1.jpg", "documents/2026/report.pdf", "a.b-c_d"] {
            assert_eq!(validate_telegram_file_path(path), Ok(path));
        }

        let oversized_path = "a".repeat(MAX_TELEGRAM_FILE_PATH_LEN + 1);
        for path in [
            "",
            "/etc/passwd",
            ".",
            "..",
            "../secret",
            "photos/../secret",
            "photos/./file",
            "photos//file",
            "photos/",
            "photos/file.jpg?size=1",
            "photos/file.jpg#fragment",
            "https://example.invalid/file",
            "C:/outside/file.txt",
            "C:outside.txt",
            "photos\\file.jpg",
            "photos/fi\u{0000}le.jpg",
            "photos/file\nname.jpg",
            "photos/final report.jpg",
            oversized_path.as_str(),
        ] {
            assert!(
                validate_telegram_file_path(path).is_err(),
                "accepted unsafe path {path:?}"
            );
        }
    }
}
