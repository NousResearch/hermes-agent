#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden checks for the video analysis entrypoint contract and the explicit
//! classification of GUI-only desktop surface capabilities.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use hermes_core::{
    HermesError, MAX_VIDEO_BASE64_BYTES, MAX_VIDEO_BYTES, Message, TokenUsage, VideoInput,
};
use hermes_providers::{ChatResponse, LlmProvider, MockProvider};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{LocalTerminal, TerminalBackend};
use hermes_tools::registry::{UPSTREAM_TOOLSET_DEFINITIONS, upstream_toolset_members};
use hermes_tools::{
    Tool, ToolContext, VIDEO_MIME_TYPES, VideoAnalyzeTool, build_default_registry,
    detect_video_mime_type, resolve_toolset_members,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "d1cde52d3c10b38d0adb2d58ac1810fb9435ee42";
const UPSTREAM_PATHS: &[&str] = &[
    "tools/vision_tools.py",
    "tools/react_to_message_tool.py",
    "tools/toolsets.py",
];
const DERIVATION: &str = "Derived from the upstream video understanding entrypoint, desktop surface reaction behavior, and capability-group membership at the pinned revision.";
const FAMILY: &str = "video_and_gui_tools_contract";
const CASE_COUNT: usize = 63;

// Mirrors the private argument bounds enforced by the entrypoint; the pinned
// rejection messages in this fixture lock the exact byte ceilings.
const MAX_QUESTION_BYTES: usize = 64 * 1024;
const MAX_VIDEO_URL_BYTES: usize = 4096;

const MP4_BYTES: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00";
const MOV_BYTES: &[u8] = b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00";
const WEBM_BYTES: &[u8] = b"\x1a\x45\xdf\xa3\x01\x00\x00\x00";
const AVI_BYTES: &[u8] = b"RIFF\x00\x00\x00\x00AVI LIST";
const MPEG_PS_BYTES: &[u8] = b"\x00\x00\x01\xba\x44\x00\x04\x00";
const FLV_BYTES: &[u8] = b"FLV\x01\x00\x00\x00\x00";
const TEXT_BYTES: &[u8] = b"not-a-video-file";

/// Two consecutive 188-byte MPEG-TS packets: the packet rhythm, not a lone
/// sync byte, proves the container.
fn mpeg_ts_bytes() -> Vec<u8> {
    let mut bytes = vec![0_u8; 376];
    bytes[0] = 0x47;
    bytes[188] = 0x47;
    bytes
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    mode: Mode,
    input: String,
    expected: Expected,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    ToolSchema,
    MimeMap,
    MimeTable,
    InputValidation,
    DebugRedaction,
    ExecuteRejection,
    ExecuteOffline,
    ExecuteProvider,
    ToolsetClassification,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(untagged)]
enum Expected {
    ToolSchema(ToolSchemaEvaluation),
    MimeMap(MimeMapEvaluation),
    MimeTable(MimeTableEvaluation),
    Input(InputEvaluation),
    Debug(DebugEvaluation),
    Rejection(RejectionEvaluation),
    Offline(OfflineEvaluation),
    Provider(ProviderEvaluation),
    Classification(ClassificationEvaluation),
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct ToolSchemaEvaluation {
    name: String,
    toolset: String,
    required: Vec<String>,
    properties: Vec<String>,
    additional_properties: bool,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct MimeMapEvaluation {
    mime_type: Option<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct MimeTableEvaluation {
    table: Vec<[String; 2]>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct InputEvaluation {
    accepted: bool,
    media_type: Option<String>,
    decoded_bytes: Option<usize>,
    error_kind: Option<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct DebugEvaluation {
    redacted: bool,
    media_type: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct RejectionEvaluation {
    error_kind: String,
    message: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
struct OfflineEvaluation {
    is_error: bool,
    success: bool,
    error_contains_not_configured: bool,
    output_equals_metadata: bool,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
struct ProviderEvaluation {
    is_error: bool,
    success: bool,
    analysis: String,
    media_type: String,
    bytes: u64,
    model: String,
    stream: bool,
    video_attachments: usize,
    image_attachments: usize,
    prompt_prefix: String,
    prompt_contains_question: bool,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct ClassificationEvaluation {
    owner_toolsets: Vec<String>,
    classification: String,
    in_default_registry: bool,
}

fn error_kind(error: &HermesError) -> &'static str {
    match error {
        HermesError::Config(_) => "config",
        HermesError::Io(_) => "io",
        HermesError::Serialization(_) => "serialization",
        HermesError::NotFound(_) => "not_found",
        HermesError::Security(_) => "security",
        HermesError::Provider(_) => "provider",
        HermesError::Tool(_) => "tool",
        HermesError::Storage(_) => "storage",
        HermesError::Conflict(_) => "conflict",
        HermesError::Protocol(_) => "protocol",
        HermesError::Validation(_) => "validation",
        HermesError::Cancelled(_) => "cancelled",
        HermesError::Timeout(_) => "timeout",
    }
}

fn context(root: &Path) -> ToolContext {
    let home = hermes_core::HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: None,
        workspace_root: root.to_path_buf(),
        path_policy: hermes_security::PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
            mode: hermes_core::ApprovalMode::Yolo,
            ..hermes_core::ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(StateStore::open_in_memory().unwrap()),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        hermes_home: home,
        terminal,
        bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
            root.to_path_buf(),
        )),
        session_id: hermes_core::SessionId::generate(),
        secrets: Arc::new(hermes_core::SecretScope::in_memory()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
    }
}

fn accepted_eval(result: Result<VideoInput, HermesError>) -> Expected {
    match result {
        Ok(video) => Expected::Input(InputEvaluation {
            accepted: true,
            media_type: Some(video.media_type.clone()),
            decoded_bytes: Some(video.decoded_len()),
            error_kind: None,
        }),
        Err(error) => rejected_eval(&error),
    }
}

fn rejected_eval(error: &HermesError) -> Expected {
    Expected::Input(InputEvaluation {
        accepted: false,
        media_type: None,
        decoded_bytes: None,
        error_kind: Some(error_kind(error).to_owned()),
    })
}

fn evaluate_schema() -> Expected {
    let tool = VideoAnalyzeTool::new();
    let schema = tool.parameters_schema();
    let mut properties: Vec<String> = schema
        .get("properties")
        .and_then(Value::as_object)
        .map_or_default(|properties| properties.keys().cloned().collect());
    properties.sort();
    Expected::ToolSchema(ToolSchemaEvaluation {
        name: tool.name().to_owned(),
        toolset: tool.toolset().to_owned(),
        required: schema
            .get("required")
            .and_then(Value::as_array)
            .map_or_default(|values| {
                values
                    .iter()
                    .filter_map(|value| value.as_str().map(str::to_owned))
                    .collect()
            }),
        properties,
        additional_properties: schema
            .get("additionalProperties")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    })
}

fn evaluate_mime_map(input: &str) -> Expected {
    let file_name = format!("clip{input}");
    Expected::MimeMap(MimeMapEvaluation {
        mime_type: detect_video_mime_type(Path::new(&file_name)).map(str::to_owned),
    })
}

fn evaluate_mime_table() -> Expected {
    Expected::MimeTable(MimeTableEvaluation {
        table: VIDEO_MIME_TYPES
            .iter()
            .map(|(extension, media_type)| [(*extension).to_owned(), (*media_type).to_owned()])
            .collect(),
    })
}

fn evaluate_video_input(input: &str) -> Expected {
    match input {
        "mp4_ftyp_box" => accepted_eval(VideoInput::from_bytes("video/mp4", MP4_BYTES)),
        "mov_ftyp_box" => accepted_eval(VideoInput::from_bytes("video/mov", MOV_BYTES)),
        "webm_ebml_header" => accepted_eval(VideoInput::from_bytes("video/webm", WEBM_BYTES)),
        "avi_riff_declared_mp4" => accepted_eval(VideoInput::from_bytes("video/mp4", AVI_BYTES)),
        "mkv_ebml_declared_mp4" => accepted_eval(VideoInput::from_bytes("video/mp4", WEBM_BYTES)),
        "mpeg_program_stream" => accepted_eval(VideoInput::from_bytes("video/mpeg", MPEG_PS_BYTES)),
        "mpeg_transport_stream" => {
            accepted_eval(VideoInput::from_bytes("video/mpeg", &mpeg_ts_bytes()))
        }
        "lone_sync_byte" => accepted_eval(VideoInput::from_bytes("video/mpeg", b"G")),
        "quicktime_alias" => accepted_eval(VideoInput::from_bytes("video/quicktime", MOV_BYTES)),
        "base64_roundtrip" => accepted_eval(
            VideoInput::from_bytes("video/mp4", MP4_BYTES)
                .and_then(|video| VideoInput::new("video/mp4", video.data_base64)),
        ),
        "empty_bytes" => accepted_eval(VideoInput::from_bytes("video/mp4", b"")),
        "text_magic_bytes" => accepted_eval(VideoInput::from_bytes("video/mp4", TEXT_BYTES)),
        "container_mime_mismatch" => accepted_eval(VideoInput::from_bytes("video/webm", MP4_BYTES)),
        "unsupported_media_type" => accepted_eval(VideoInput::from_bytes("video/x-flv", FLV_BYTES)),
        "invalid_base64_characters" => accepted_eval(VideoInput::new("video/mp4", "not*base64")),
        "non_canonical_media_spelling" => {
            let video = match VideoInput::from_bytes("video/mov", MOV_BYTES) {
                Ok(video) => video,
                Err(error) => return rejected_eval(&error),
            };
            let non_canonical = VideoInput {
                media_type: "video/quicktime".to_owned(),
                data_base64: video.data_base64,
            };
            match non_canonical.validate() {
                Ok(()) => accepted_eval(Ok(non_canonical)),
                Err(error) => rejected_eval(&error),
            }
        }
        "raw_payload_over_37_mib" => accepted_eval(VideoInput::from_bytes(
            "video/mp4",
            &vec![0_u8; MAX_VIDEO_BYTES + 1],
        )),
        "base64_payload_over_50_mib" => accepted_eval(VideoInput::new(
            "video/mp4",
            "A".repeat(MAX_VIDEO_BASE64_BYTES + 4),
        )),
        other => panic!("unknown input validation scenario: {other}"),
    }
}

fn evaluate_debug_redaction(input: &str) -> Expected {
    let video = match input {
        "mp4_ftyp_box" => VideoInput::from_bytes("video/mp4", MP4_BYTES),
        other => panic!("unknown debug redaction scenario: {other}"),
    }
    .unwrap();
    let rendered = format!("{video:?}");
    Expected::Debug(DebugEvaluation {
        redacted: !rendered.contains(&video.data_base64) && rendered.contains("redacted"),
        media_type: video.media_type.clone(),
    })
}

fn rejection_args(input: &str) -> Value {
    match input {
        "missing_question" => json!({"video_url": "clip.mp4"}),
        "missing_video_url" => json!({"question": "Inspect"}),
        "oversized_question" => json!({
            "video_url": "clip.mp4",
            "question": "x".repeat(MAX_QUESTION_BYTES + 1)
        }),
        "oversized_video_url" => json!({
            "video_url": format!("{}.mp4", "a".repeat(MAX_VIDEO_URL_BYTES)),
            "question": "Inspect"
        }),
        other => json!({"video_url": other, "question": "Inspect"}),
    }
}

async fn evaluate_rejection(input: &str) -> Expected {
    let directory = tempfile::tempdir().unwrap();
    let ctx = context(directory.path());
    let args = rejection_args(input);
    match VideoAnalyzeTool::new().execute(args, &ctx).await {
        Ok(_) => Expected::Rejection(RejectionEvaluation {
            error_kind: "none".to_owned(),
            message: String::new(),
        }),
        Err(error) => Expected::Rejection(RejectionEvaluation {
            error_kind: error_kind(&error).to_owned(),
            message: error.to_string(),
        }),
    }
}

async fn evaluate_offline(input: &str) -> Expected {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join(input), MP4_BYTES).unwrap();
    let ctx = context(directory.path());
    let result = VideoAnalyzeTool::new()
        .execute(
            json!({"video_url": input, "question": "What is shown?"}),
            &ctx,
        )
        .await
        .unwrap();
    Expected::Offline(OfflineEvaluation {
        is_error: result.is_error,
        success: result
            .metadata
            .get("success")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        error_contains_not_configured: result
            .metadata
            .get("error")
            .and_then(Value::as_str)
            .is_some_and(|message| message.contains("not configured")),
        output_equals_metadata: serde_json::from_str::<Value>(&result.output)
            .is_ok_and(|decoded| decoded == result.metadata),
    })
}

async fn evaluate_provider(input: &str) -> Expected {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join(input), MP4_BYTES).unwrap();
    let ctx = context(directory.path());
    let provider = Arc::new(MockProvider::new(vec![ChatResponse {
        message: Message::assistant("A bounded analysis.", None, Vec::new()),
        usage: TokenUsage::default(),
        finish_reason: "stop".to_owned(),
        model: "video-test".to_owned(),
    }]));
    let backend: Arc<dyn LlmProvider> = provider.clone();
    let tool = VideoAnalyzeTool::with_provider(backend, "video-test");
    let Ok(result) = tool
        .execute(
            json!({"video_url": input, "question": "Describe the action"}),
            &ctx,
        )
        .await
    else {
        return Expected::Provider(ProviderEvaluation {
            is_error: true,
            success: false,
            analysis: String::new(),
            media_type: String::new(),
            bytes: 0,
            model: String::new(),
            stream: false,
            video_attachments: 0,
            image_attachments: 0,
            prompt_prefix: String::new(),
            prompt_contains_question: false,
        });
    };
    let requests = provider.recorded_requests();
    let request = requests.first();
    Expected::Provider(ProviderEvaluation {
        is_error: result.is_error,
        success: result.metadata.get("success") == Some(&json!(true)),
        analysis: result
            .metadata
            .get("analysis")
            .and_then(Value::as_str)
            .map_or_default(str::to_owned),
        media_type: result
            .metadata
            .get("media_type")
            .and_then(Value::as_str)
            .map_or_default(str::to_owned),
        bytes: result
            .metadata
            .get("bytes")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        model: request.map_or_else(String::new, |request| request.model.clone()),
        stream: request.is_some_and(|request| request.stream),
        video_attachments: request.map_or(0, |request| {
            request
                .messages
                .first()
                .map_or(0, |message| message.videos.len())
        }),
        image_attachments: request.map_or(0, |request| {
            request
                .messages
                .first()
                .map_or(0, |message| message.images.len())
        }),
        prompt_prefix: request
            .and_then(|request| request.messages.first())
            .map_or_else(String::new, |message| {
                message
                    .content
                    .split_once("\n\n")
                    .map_or_else(|| message.content.clone(), |(prefix, _)| prefix.to_owned())
            }),
        prompt_contains_question: request
            .and_then(|request| request.messages.first())
            .is_some_and(|message| message.content.ends_with("Describe the action")),
    })
}

/// Upstream tools whose only surface is the desktop GUI and that no toolset
/// owns directly.
const DESKTOP_ONLY_SURFACE_TOOLS: &[&str] = &["desktop_project", "manage_catalog", "setup_beat"];

/// Independently classify an upstream tool against the ported surface.
///
/// The native implemented set comes from the tool implementations themselves;
/// everything else must be listed in the `desktop_ui` toolset or the
/// desktop-only surface table, otherwise this fixture is covering a tool it
/// cannot classify and fails closed.
fn classification_of(tool: &str) -> &'static str {
    let video_analyze = VideoAnalyzeTool::new();
    let native_implemented = [video_analyze.name(), "computer_use"];
    let in_desktop_ui_toolset = UPSTREAM_TOOLSET_DEFINITIONS.iter().any(|definition| {
        definition.name == "desktop_ui" && definition.direct_tools.contains(&tool)
    });
    if native_implemented.contains(&tool) {
        "implemented"
    } else if in_desktop_ui_toolset || DESKTOP_ONLY_SURFACE_TOOLS.contains(&tool) {
        "not_applicable_desktop_ui"
    } else {
        panic!("tool '{tool}' is outside the native and desktop-surface classification")
    }
}

fn evaluate_classification(case: &ContractCase) -> Expected {
    let owner_toolsets: Vec<String> = UPSTREAM_TOOLSET_DEFINITIONS
        .iter()
        .filter(|definition| definition.direct_tools.contains(&case.input.as_str()))
        .map(|definition| definition.name.to_owned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Expected::Classification(ClassificationEvaluation {
        owner_toolsets,
        classification: classification_of(&case.input).to_owned(),
        in_default_registry: build_default_registry().get(&case.input).is_some(),
    })
}

async fn evaluate(case: &ContractCase) -> Expected {
    match case.mode {
        Mode::ToolSchema => evaluate_schema(),
        Mode::MimeMap => evaluate_mime_map(&case.input),
        Mode::MimeTable => evaluate_mime_table(),
        Mode::InputValidation => evaluate_video_input(&case.input),
        Mode::DebugRedaction => evaluate_debug_redaction(&case.input),
        Mode::ExecuteRejection => evaluate_rejection(&case.input).await,
        Mode::ExecuteOffline => evaluate_offline(&case.input).await,
        Mode::ExecuteProvider => evaluate_provider(&case.input).await,
        Mode::ToolsetClassification => evaluate_classification(case),
    }
}

#[tokio::test]
async fn video_and_gui_tools_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>>
{
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/video_and_gui_tools_contract.json"
    ))?;

    assert_eq!(fixture.family, FAMILY);
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(
        fixture.upstream_paths,
        UPSTREAM_PATHS
            .iter()
            .map(|path| (*path).to_owned())
            .collect::<Vec<_>>()
    );
    assert_eq!(fixture.derivation, DERIVATION);
    assert_ne!(fixture.description, "");
    assert_eq!(fixture.description.trim(), fixture.description);
    assert_eq!(fixture.cases.len(), CASE_COUNT);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case).await;
        let second = evaluate(case).await;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected evaluation");
    }

    let mut gui_classified: BTreeSet<String> = BTreeSet::new();
    let mut implemented: BTreeSet<String> = BTreeSet::new();
    for case in &fixture.cases {
        if case.mode != Mode::ToolsetClassification {
            continue;
        }
        let Expected::Classification(evaluation) = &case.expected else {
            panic!("{} expected a classification evaluation", case.name);
        };
        match evaluation.classification.as_str() {
            "implemented" => {
                implemented.insert(case.input.clone());
            }
            "not_applicable_desktop_ui" => {
                gui_classified.insert(case.input.clone());
                assert!(
                    !evaluation.in_default_registry,
                    "{} must stay out of the headless default registry",
                    case.name
                );
            }
            other => panic!("{} has an unknown classification: {other}", case.name),
        }
    }

    let mut required_gui: BTreeSet<String> = UPSTREAM_TOOLSET_DEFINITIONS
        .iter()
        .find(|definition| definition.name == "desktop_ui")
        .map_or_default(|definition| {
            definition
                .direct_tools
                .iter()
                .map(|tool| (*tool).to_owned())
                .collect()
        });
    for extra in ["desktop_project", "manage_catalog", "setup_beat"] {
        required_gui.insert(extra.to_owned());
    }
    assert_eq!(
        gui_classified, required_gui,
        "every GUI-only desktop surface capability must be classified"
    );

    let mut expected_implemented = BTreeSet::new();
    expected_implemented.insert("video_analyze".to_owned());
    expected_implemented.insert("computer_use".to_owned());
    assert_eq!(
        implemented, expected_implemented,
        "only the ported video entrypoint and desktop control count as carried over"
    );

    assert_eq!(
        upstream_toolset_members("video"),
        Some(&["video_analyze"][..])
    );
    assert_eq!(
        resolve_toolset_members("video"),
        Some(vec!["video_analyze".to_owned()])
    );

    Ok(())
}
