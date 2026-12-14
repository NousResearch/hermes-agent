//! `hermes-media`: production speech synthesis (TTS), transcription (STT), voice
//! session control, and image/video generation for the Hermes Agent runtime.
//!
//! The crate is split into focused modules:
//!
//! - [`audio`] — container magic sniffing, PCM16 WAV framing, payload limits,
//!   energy-based VAD, and normalized wake-word matching;
//! - [`tts`] — provider trait plus hardened OpenAI, ElevenLabs, and local command
//!   synthesis transports;
//! - [`stt`] — provider trait plus multipart OpenAI Whisper and bounded local
//!   Whisper CLI transports;
//! - [`voice`] — push-to-talk, wake-word, and continuous session state with
//!   sentence-aware streaming TTS chunking and redacted transcript export;
//! - [`generation`] — image/video generation traits with OpenAI, FAL queue, and
//!   SSRF-hardened result downloads;
//! - [`tools`] — the model-facing `speak`, `transcribe`, `image_generation`, and
//!   `video_generation` tools.
//!
//! All outbound URLs pass through [`hermes_security::SsrfPolicy`] on the blocking
//! pool, are pinned to their validated DNS answers on a per-request client, and are
//! fetched with redirects and ambient proxies disabled (loopback is only available
//! through explicit test helpers). Every response is read through a fixed byte
//! budget, provider credentials stay scoped to their origin, and API keys live in
//! [`zeroize::Zeroizing`] storage and never appear in errors, metadata, or transcripts.

#![forbid(unsafe_code)]
// `Tool::{name, description, toolset}` and provider `name` are fixed by external
// traits to return borrows, even when built-ins return literals.
#![allow(clippy::unnecessary_literal_bound)]

pub mod audio;
pub mod generation;
pub mod stt;
pub mod tools;
pub mod tts;
pub mod voice;

mod http;
mod process;

pub use audio::{
    AudioFormat, AudioMetadata, MAX_AUDIO_BYTES, PCM16_BITS_PER_SAMPLE, VadConfig, VadDetector,
    VadEvent, WAV_HEADER_BYTES, WakeWordMatcher, WavHeader, build_wav_pcm16, ensure_audio_size,
    inspect_audio, normalize_phrase, parse_wav_header, pcm16_rms, sniff_audio_format,
    sniff_audio_format_or_pcm16,
};
pub use generation::{
    FalImageProvider, FalVideoProvider, GeneratedImage, ImageGenProvider, ImageGenRequest,
    ImageGenResponse, MAX_GENERATION_PROMPT_CHARS, MAX_IMAGE_BYTES, MAX_IMAGE_RESPONSE_BYTES,
    MAX_JOB_METADATA_BYTES, OpenAiImageProvider, PollConfig, VideoGenPoll, VideoGenProvider,
    VideoGenRequest, VideoGenResponse, VideoJobStatus, write_generated_image,
};
pub use http::validate_media_endpoint;
pub use stt::{
    CommandSttProvider, MAX_TRANSCRIPT_BYTES, OpenAiSttProvider, SttProvider, SttRequest,
    SttResponse,
};
pub use tools::{
    ImageBackend, ImageGenerationTool, MediaToolContext, SpeakTool, TranscribeTool, TtsBackend,
    VideoGenerationTool,
};
pub use tts::{
    CommandTtsProvider, ElevenLabsError, ElevenLabsTtsProvider, MAX_TTS_TEXT_CHARS,
    OpenAiTtsProvider, TtsProvider, TtsRequest, TtsResponse, parse_elevenlabs_error,
};
pub use voice::{
    DEFAULT_TTS_CHUNK_CHARS, MAX_TRANSCRIPT_EXPORT_BYTES, MAX_VOICE_TURN_CHARS, VoiceMode,
    VoiceModeController, VoiceRole, VoiceSessionState, VoiceTurn, split_tts_sentences,
};

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::field_reassign_with_default,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::assert_is_empty
)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::{Body, Bytes};
    use axum::extract::State;
    use axum::http::{HeaderMap, Method, StatusCode, Uri};
    use axum::response::Response;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use hermes_core::{HermesError, SecretScope};
    use hermes_security::PathPolicy;
    use hermes_tools::Tool;
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use tokio::task::JoinHandle;

    use super::*;

    // ------------------------------------------------------------ mock HTTP server

    #[derive(Clone)]
    struct MockReply {
        status: StatusCode,
        content_type: String,
        extra_headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl MockReply {
        fn json(status: StatusCode, body: Value) -> Self {
            Self {
                status,
                content_type: "application/json".to_owned(),
                extra_headers: Vec::new(),
                body: body.to_string().into_bytes(),
            }
        }

        fn ok_json(body: Value) -> Self {
            Self::json(StatusCode::OK, body)
        }

        fn bytes(content_type: &str, body: Vec<u8>) -> Self {
            Self {
                status: StatusCode::OK,
                content_type: content_type.to_owned(),
                extra_headers: Vec::new(),
                body,
            }
        }

        fn with_header(mut self, name: &str, value: &str) -> Self {
            self.extra_headers.push((name.to_owned(), value.to_owned()));
            self
        }
    }

    #[derive(Debug, Clone)]
    struct CapturedRequest {
        method: String,
        path: String,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
    }

    impl CapturedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers.get(name).map(String::as_str)
        }

        fn body_text(&self) -> String {
            String::from_utf8_lossy(&self.body).into_owned()
        }
    }

    #[derive(Clone)]
    struct MockState {
        replies: Arc<Mutex<VecDeque<MockReply>>>,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
    }

    async fn mock_handler(
        State(state): State<MockState>,
        method: Method,
        uri: Uri,
        headers: HeaderMap,
        body: Bytes,
    ) -> Response {
        let header_map = headers
            .iter()
            .filter_map(|(name, value)| {
                value
                    .to_str()
                    .ok()
                    .map(|value| (name.as_str().to_owned(), value.to_owned()))
            })
            .collect::<BTreeMap<_, _>>();
        let path = uri
            .path_and_query()
            .map_or_else(|| uri.path().to_owned(), |value| value.as_str().to_owned());
        state.requests.lock().unwrap().push(CapturedRequest {
            method: method.as_str().to_owned(),
            path,
            headers: header_map,
            body: body.to_vec(),
        });
        let reply = state
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| {
                MockReply::json(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": "mock server ran out of replies"}),
                )
            });
        let mut builder = Response::builder()
            .status(reply.status)
            .header("content-type", reply.content_type.as_str());
        for (name, value) in &reply.extra_headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        builder.body(Body::from(reply.body)).unwrap()
    }

    struct MockServer {
        base_url: String,
        state: MockState,
        task: JoinHandle<()>,
    }

    impl MockServer {
        async fn start() -> Self {
            let state = MockState {
                replies: Arc::new(Mutex::new(VecDeque::new())),
                requests: Arc::new(Mutex::new(Vec::new())),
            };
            let app = Router::new()
                .fallback(mock_handler)
                .with_state(state.clone());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let task = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            Self {
                base_url: format!("http://{address}"),
                state,
                task,
            }
        }

        fn base_url(&self) -> &str {
            &self.base_url
        }

        fn push(&self, reply: MockReply) {
            self.state.replies.lock().unwrap().push_back(reply);
        }

        fn push_json(&self, body: Value) {
            self.push(MockReply::ok_json(body));
        }

        fn push_bytes(&self, content_type: &str, body: Vec<u8>) {
            self.push(MockReply::bytes(content_type, body));
        }

        fn requests(&self) -> Vec<CapturedRequest> {
            self.state.requests.lock().unwrap().drain(..).collect()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    // -------------------------------------------------------------------- helpers

    fn sample_wav() -> Vec<u8> {
        build_wav_pcm16(&[0, 1_200, -1_200, 500], 16_000, 1).unwrap()
    }

    fn tiny_png() -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(b"hermes-test-image-payload");
        bytes
    }

    fn policy(dir: &TempDir) -> PathPolicy {
        PathPolicy::new(dir.path()).unwrap()
    }

    fn secret_scope(key: &str, value: &str) -> SecretScope {
        let mut scope = SecretScope::in_memory();
        scope.set(key, value).unwrap();
        scope
    }

    // ---------------------------------------------------------------- audio tests

    #[test]
    fn audio_sniffing_detects_supported_containers() {
        assert_eq!(sniff_audio_format(&sample_wav()), Some(AudioFormat::Wav));
        assert_eq!(
            sniff_audio_format(b"ID3\x04\x00\x00\x00\x00\x00\x00"),
            Some(AudioFormat::Mp3)
        );
        assert_eq!(sniff_audio_format(b"OggSxxxx"), Some(AudioFormat::Ogg));
        assert_eq!(sniff_audio_format(b"fLaCxxxx"), Some(AudioFormat::Flac));
        assert_eq!(
            sniff_audio_format(&[0x1A, 0x45, 0xDF, 0xA3, 0x00, 0x00]),
            Some(AudioFormat::Webm)
        );
        let mut m4a = vec![0, 0, 0, 24];
        m4a.extend_from_slice(b"ftypM4A ");
        m4a.extend_from_slice(&[0; 8]);
        assert_eq!(sniff_audio_format(&m4a), Some(AudioFormat::M4a));
        assert_eq!(sniff_audio_format(&[0x00, 0x01]), None);
        assert_eq!(
            sniff_audio_format_or_pcm16(&[0x00, 0x01]),
            Some(AudioFormat::Pcm16)
        );
        assert_eq!(sniff_audio_format_or_pcm16(&[0x00]), None);
        assert_eq!(AudioFormat::from_name(".WAV"), Some(AudioFormat::Wav));
        assert_eq!(
            AudioFormat::from_path(Path::new("voice.m4a")),
            Some(AudioFormat::M4a)
        );
    }

    #[test]
    fn wav_roundtrip_reports_metadata() {
        let wav = sample_wav();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let header = parse_wav_header(&wav).unwrap();
        assert_eq!(header.sample_rate, 16_000);
        assert_eq!(header.channels, 1);
        assert_eq!(header.bits_per_sample, PCM16_BITS_PER_SAMPLE);
        assert_eq!(header.data_len, 8);
        assert_eq!(header.data_offset, u32::try_from(WAV_HEADER_BYTES).unwrap());
        let metadata = inspect_audio(&wav).unwrap();
        assert_eq!(metadata.format, AudioFormat::Wav);
        assert_eq!(metadata.byte_len, wav.len());
        assert_eq!(metadata.sample_rate, Some(16_000));
        assert_eq!(metadata.channels, Some(1));
        let duration = metadata.duration_secs.unwrap();
        assert!((duration - 4.0 / 16_000.0).abs() < 1e-9);
        assert_eq!(AudioFormat::Wav.mime_type(), "audio/wav");
        assert_eq!(AudioFormat::Pcm16.extension(), "pcm");
    }

    #[test]
    fn wav_parser_rejects_invalid_headers() {
        let mut corrupt = sample_wav();
        corrupt[20..22].copy_from_slice(&3_u16.to_le_bytes());
        assert!(parse_wav_header(&corrupt).is_err());
        assert!(parse_wav_header(b"RIFF").is_err());
        assert!(build_wav_pcm16(&[1], 16_000, 3).is_err());
        assert!(build_wav_pcm16(&[1], 16_000, 2).is_err());
        assert!(build_wav_pcm16(&[1, 2], 1_000, 1).is_err());
    }

    #[test]
    fn audio_size_limit_is_enforced() {
        assert!(ensure_audio_size(0).is_err());
        assert!(ensure_audio_size(2).is_ok());
        assert!(ensure_audio_size(MAX_AUDIO_BYTES).is_ok());
        assert!(ensure_audio_size(MAX_AUDIO_BYTES + 1).is_err());
    }

    #[test]
    fn vad_detects_speech_start_and_end() {
        let config = VadConfig {
            energy_threshold: 0.01,
            min_speech_frames: 2,
            min_silence_frames: 2,
        };
        let mut detector = VadDetector::new(config).unwrap();
        let silence = vec![0_i16; 160];
        let speech = vec![12_000_i16; 160];
        assert_eq!(detector.observe(&silence), VadEvent::Silence);
        assert_eq!(detector.observe(&speech), VadEvent::Silence);
        assert_eq!(detector.observe(&speech), VadEvent::SpeechStarted);
        assert!(detector.is_active());
        assert_eq!(detector.observe(&speech), VadEvent::Speech);
        assert_eq!(detector.observe(&silence), VadEvent::Speech);
        assert_eq!(detector.observe(&silence), VadEvent::SpeechEnded);
        assert!(!detector.is_active());
        assert_eq!(detector.observe(&silence), VadEvent::Silence);
        assert!(pcm16_rms(&silence) < 0.01);
        assert!(pcm16_rms(&speech) > 0.3);
    }

    #[test]
    fn vad_rejects_invalid_configuration() {
        let invalid = VadConfig {
            energy_threshold: 0.0,
            min_speech_frames: 1,
            min_silence_frames: 1,
        };
        assert!(VadDetector::new(invalid).is_err());
        let invalid = VadConfig {
            energy_threshold: 0.5,
            min_speech_frames: 0,
            min_silence_frames: 1,
        };
        assert!(VadDetector::new(invalid).is_err());
        assert_eq!(VadDetector::default().config(), VadConfig::default());
    }

    #[test]
    fn wake_word_normalizes_and_honors_cooldown() {
        let mut matcher =
            WakeWordMatcher::new("Hey, Hermes!", std::time::Duration::from_secs(1)).unwrap();
        assert!(matcher.matches("OK — HEY   hermes, are you there?"));
        assert!(!matcher.matches("hermesagent"));
        assert_eq!(matcher.phrase(), "Hey, Hermes!");
        let now = std::time::Instant::now();
        assert!(matcher.check_at("hey hermes", now));
        assert!(!matcher.check_at("hey hermes", now + std::time::Duration::from_millis(500)));
        assert!(matcher.check_at("hey hermes", now + std::time::Duration::from_secs(2)));
        matcher.reset();
        assert!(matcher.check_at("hey hermes", now));
        assert!(WakeWordMatcher::new(" ,. ", std::time::Duration::ZERO).is_err());
        assert_eq!(normalize_phrase("  Hello,   WORLD! "), "hello world");
    }

    // ---------------------------------------------------------------- voice tests

    #[test]
    fn voice_sentence_chunking_respects_limits() {
        let text = "Hello there. How are you? This is a much longer sentence that needs splitting.";
        let chunks = split_tts_sentences(text, 24);
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(!chunk.is_empty());
            assert!(chunk.chars().count() <= 24, "{chunk}");
        }
        let joined = chunks.join(" ");
        assert!(joined.contains("Hello there."));
        assert!(joined.contains("How are you?"));
        assert!(split_tts_sentences("   ", 10).is_empty());
        assert!(split_tts_sentences("hello", 0).is_empty());
        assert_eq!(DEFAULT_TTS_CHUNK_CHARS, 180);
    }

    #[test]
    fn voice_chunking_splits_oversized_words() {
        let word = "supercalifragilisticexpialidocious";
        let chunks = split_tts_sentences(word, 5);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 5));
        assert_eq!(chunks.concat(), word);
    }

    #[test]
    fn voice_controller_tracks_turns_mute_and_redaction() {
        let mut controller = VoiceModeController::new(VoiceMode::PushToTalk);
        assert!(!controller.state().listening);
        assert!(controller.press_push_to_talk());
        let turn = controller
            .accept_transcript("hello sk-abcdefghijklmnopqrstuvwxyz123456")
            .unwrap()
            .unwrap();
        assert_eq!(turn.role, VoiceRole::User);
        controller.mute();
        assert!(controller.accept_transcript("ignored").unwrap().is_none());
        controller.unmute();
        assert!(controller.start_listening());
        let chunks = controller
            .prepare_speech("The code is hunter2. Do not share it.", 18)
            .unwrap();
        assert!(!chunks.is_empty());
        controller.interrupt();
        assert!(controller.state().interrupted);
        let mut secrets = SecretScope::in_memory();
        secrets.set("SESSION_SECRET", "hunter2").unwrap();
        let transcript = controller.export_transcript(Some(&secrets));
        assert!(transcript.contains("User:"));
        assert!(transcript.contains("Assistant:"));
        assert!(!transcript.contains("hunter2"));
        assert!(!transcript.contains("sk-abcdefghijklmnopqrstuvwxyz123456"));
        assert!(transcript.contains("[REDACTED]"));
        assert_eq!(controller.turn_count(), 2);
        controller.clear();
        assert_eq!(controller.turn_count(), 0);
    }

    #[test]
    fn voice_wake_word_mode_opens_capture() {
        let mut controller = VoiceModeController::new(VoiceMode::WakeWord);
        let mut matcher =
            WakeWordMatcher::new("hey hermes", std::time::Duration::from_millis(10)).unwrap();
        assert!(!controller.activate_wake_word(&mut matcher, "hello there"));
        assert!(controller.activate_wake_word(&mut matcher, "HEY Hermes!"));
        assert!(controller.state().listening);
        assert!(
            controller
                .accept_transcript("what time is it?")
                .unwrap()
                .is_some()
        );
        assert!(!controller.activate_wake_word(&mut matcher, "hey hermes"));
    }

    // ------------------------------------------------------------------ TTS tests

    #[tokio::test]
    async fn openai_tts_http_roundtrip() {
        let server = MockServer::start().await;
        server.push_bytes("audio/mpeg", b"ID3fake-mp3".to_vec());
        server.push_bytes("audio/mpeg", b"ID3second-mp3".to_vec());
        let provider =
            OpenAiTtsProvider::new_with_loopback("tts-secret-key", server.base_url()).unwrap();
        let request = TtsRequest {
            text: "hello".to_owned(),
            voice: Some("nova".to_owned()),
            model: Some("tts-1-hd".to_owned()),
            format: AudioFormat::Mp3,
            speed: Some(1.25),
            instructions: Some("cheerful".to_owned()),
        };
        let first = provider.synthesize(&request).await.unwrap();
        let second = provider.synthesize(&request).await.unwrap();
        assert_eq!(first.audio, b"ID3fake-mp3");
        assert_eq!(second.audio, b"ID3second-mp3");
        assert_eq!(first.format, AudioFormat::Mp3);
        assert_eq!(first.sample_rate, None);
        assert_eq!(first.provider, "openai-tts");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        let mut idempotency_keys = Vec::new();
        for captured in &requests {
            assert_eq!(captured.method, "POST");
            assert_eq!(captured.path, "/v1/audio/speech");
            assert_eq!(
                captured.header("authorization"),
                Some("Bearer tts-secret-key")
            );
            let key = captured.header("x-idempotency-key").unwrap();
            assert!(uuid::Uuid::parse_str(key).is_ok());
            idempotency_keys.push(key.to_owned());
            let body: Value = serde_json::from_str(&captured.body_text()).unwrap();
            assert_eq!(body["input"], "hello");
            assert_eq!(body["voice"], "nova");
            assert_eq!(body["model"], "tts-1-hd");
            assert_eq!(body["response_format"], "mp3");
            assert_eq!(body["speed"], 1.25);
        }
        assert_ne!(idempotency_keys[0], idempotency_keys[1]);
    }

    #[tokio::test]
    async fn openai_pcm_uses_reported_rate_or_default_for_headerless_audio() {
        let server = MockServer::start().await;
        server.push_bytes("audio/L16", vec![0, 1]);
        server.push_bytes("audio/L16; rate=32000; channels=1", vec![2, 3]);
        let provider =
            OpenAiTtsProvider::new_with_loopback("tts-secret-key", server.base_url()).unwrap();
        let mut request = TtsRequest::new("raw pcm");
        request.format = AudioFormat::Pcm16;

        let default_rate = provider.synthesize(&request).await.unwrap();
        let reported_rate = provider.synthesize(&request).await.unwrap();
        assert_eq!(default_rate.sample_rate, Some(24_000));
        assert_eq!(reported_rate.sample_rate, Some(32_000));
        assert_eq!(default_rate.audio, [0, 1]);
        assert_eq!(reported_rate.audio, [2, 3]);
        for captured in server.requests() {
            let body: Value = serde_json::from_str(&captured.body_text()).unwrap();
            assert_eq!(body["response_format"], "pcm");
        }
    }

    #[tokio::test]
    async fn openai_pcm_sample_rate_header_precedence_and_bounds() {
        let server = MockServer::start().await;
        // 1. x-audio-sample-rate takes precedence over content-type rate.
        server.push(
            MockReply::bytes("audio/L16; rate=32000", vec![0, 1])
                .with_header("x-audio-sample-rate", "48000"),
        );
        // 2. Out-of-range x-audio-sample-rate falls through to case-insensitive quoted RATE.
        server.push(
            MockReply::bytes("audio/L16; RATE=\"32000\"", vec![0, 1])
                .with_header("x-audio-sample-rate", "999999"),
        );
        // 3. Zero, below-min (1), above-max (999999), and non-numeric rates fall back to 24_000.
        for content_type in [
            "audio/L16; rate=0",
            "audio/L16; rate=1",
            "audio/L16; rate=999999",
            "audio/L16; rate=garbage",
        ] {
            server.push(
                MockReply::bytes(content_type, vec![0, 1]).with_header("x-audio-sample-rate", "1"),
            );
        }

        let provider =
            OpenAiTtsProvider::new_with_loopback("tts-secret-key", server.base_url()).unwrap();
        let mut request = TtsRequest::new("raw pcm bounds");
        request.format = AudioFormat::Pcm16;

        assert_eq!(
            provider.synthesize(&request).await.unwrap().sample_rate,
            Some(48_000)
        );
        assert_eq!(
            provider.synthesize(&request).await.unwrap().sample_rate,
            Some(32_000)
        );
        for _ in 0..4 {
            assert_eq!(
                provider.synthesize(&request).await.unwrap().sample_rate,
                Some(24_000)
            );
        }
    }

    #[tokio::test]
    async fn elevenlabs_tts_http_roundtrip() {
        let server = MockServer::start().await;
        server.push_bytes("audio/mpeg", b"ID3eleven".to_vec());
        let provider =
            ElevenLabsTtsProvider::new_with_loopback("eleven-key", server.base_url()).unwrap();
        let mut request = TtsRequest::new("hello from eleven");
        request.voice = Some("voice_123".to_owned());
        request.model = Some("eleven_flash_v2".to_owned());
        let response = provider.synthesize(&request).await.unwrap();
        assert_eq!(response.audio, b"ID3eleven");
        assert_eq!(response.format, AudioFormat::Mp3);
        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].path, "/v1/text-to-speech/voice_123");
        assert_eq!(requests[0].header("xi-api-key"), Some("eleven-key"));
        let body: Value = serde_json::from_str(&requests[0].body_text()).unwrap();
        assert_eq!(body["text"], "hello from eleven");
        assert_eq!(body["model_id"], "eleven_flash_v2");
    }

    #[tokio::test]
    async fn elevenlabs_error_mapping_is_structured_and_redacted() {
        let server = MockServer::start().await;
        let key = "eleven-test-key-123456";
        server.push(MockReply::json(
            StatusCode::UNAUTHORIZED,
            json!({
                "detail": {
                    "status": "invalid_api_key",
                    "message": format!("invalid key {key}")
                }
            }),
        ));
        let provider = ElevenLabsTtsProvider::new_with_loopback(key, server.base_url()).unwrap();
        let error = provider
            .synthesize(&TtsRequest::new("hello"))
            .await
            .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("invalid_api_key"), "{rendered}");
        assert!(rendered.contains("401"), "{rendered}");
        assert!(!rendered.contains(key), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let parsed = parse_elevenlabs_error(
            401,
            &json!({"detail": {"status": "quota", "message": format!("key {key}")}}).to_string(),
            Some(key),
        );
        assert_eq!(parsed.status, 401);
        assert_eq!(parsed.code.as_deref(), Some("quota"));
        assert!(!parsed.to_string().contains(key));
        assert_eq!(parsed.message, "key [REDACTED]");
    }

    #[test]
    fn tts_and_endpoint_validation_refuse_private_destinations() {
        let error = OpenAiTtsProvider::new("key", "http://127.0.0.1:9").unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)));
        assert!(OpenAiTtsProvider::new_with_loopback("key", "http://127.0.0.1:9").is_ok());
        assert!(validate_media_endpoint("http://169.254.169.254/latest/meta-data", true).is_err());
        assert!(validate_media_endpoint("http://10.0.0.1/", true).is_err());
        assert!(validate_media_endpoint("ftp://example.com/file", true).is_err());
    }

    // ------------------------------------------------------------------ STT tests

    #[tokio::test]
    async fn openai_stt_multipart_roundtrip() {
        let server = MockServer::start().await;
        server.push_json(json!({
            "text": "hello transcript",
            "language": "en",
            "duration": 0.25
        }));
        let provider = OpenAiSttProvider::new_with_loopback("stt-key", server.base_url()).unwrap();
        let request = SttRequest::new(sample_wav(), AudioFormat::Wav);
        let response = provider.transcribe(&request).await.unwrap();
        assert_eq!(response.text, "hello transcript");
        assert_eq!(response.language.as_deref(), Some("en"));
        assert_eq!(response.duration_secs, Some(0.25));
        assert_eq!(response.provider, "openai-stt");
        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].path, "/v1/audio/transcriptions");
        let content_type = requests[0].header("content-type").unwrap();
        assert!(content_type.starts_with("multipart/form-data; boundary="));
        let body = requests[0].body_text();
        assert!(body.contains("name=\"file\"; filename=\"audio.wav\""));
        assert!(body.contains("name=\"model\""));
        assert!(body.contains("whisper-1"));
        assert!(body.contains("name=\"response_format\""));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_tts_uses_argv_without_a_shell() {
        let provider =
            CommandTtsProvider::new("/bin/echo", vec!["{text}".to_owned()], AudioFormat::Pcm16);
        let text = "literal $(touch /tmp/should-not-exist), `whoami`, {output}, {format}";
        let response = provider.synthesize(&TtsRequest::new(text)).await.unwrap();
        assert_eq!(response.audio, format!("{text}\n").into_bytes());
        assert_eq!(response.provider, "command-tts");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_stt_runs_whisper_style_cli() {
        let provider =
            CommandSttProvider::new("/bin/echo", vec!["hello".to_owned(), "world".to_owned()]);
        let response = provider
            .transcribe(&SttRequest::new(sample_wav(), AudioFormat::Wav))
            .await
            .unwrap();
        assert_eq!(response.text, "hello world");
        assert_eq!(response.provider, "command-stt");
    }

    // ---------------------------------------------------------- generation tests

    #[tokio::test]
    async fn openai_image_generation_roundtrip_and_safe_write() {
        let server = MockServer::start().await;
        let png = tiny_png();
        server.push_json(json!({
            "data": [{
                "b64_json": BASE64.encode(&png),
                "revised_prompt": "a precise test image"
            }]
        }));
        let provider =
            OpenAiImageProvider::new_with_loopback("image-key", server.base_url()).unwrap();
        let response = provider
            .generate(&ImageGenRequest::new("a cat"))
            .await
            .unwrap();
        assert_eq!(response.images.len(), 1);
        assert_eq!(response.images[0].bytes, png);
        assert_eq!(response.images[0].mime_type, "image/png");
        assert_eq!(
            response.images[0].revised_prompt.as_deref(),
            Some("a precise test image")
        );
        let requests = server.requests();
        assert_eq!(requests[0].path, "/v1/images/generations");
        assert_eq!(
            requests[0].header("authorization"),
            Some("Bearer image-key")
        );
        let body: Value = serde_json::from_str(&requests[0].body_text()).unwrap();
        assert_eq!(body["prompt"], "a cat");
        assert_eq!(body["response_format"], "b64_json");

        let directory = tempfile::tempdir().unwrap();
        let path_policy = policy(&directory);
        let target = write_generated_image(
            &path_policy,
            Path::new("images/out.png"),
            &response.images[0],
        )
        .unwrap();
        assert!(target.starts_with(path_policy.root()));
        assert_eq!(std::fs::read(&target).unwrap(), png);
        assert!(
            write_generated_image(
                &path_policy,
                Path::new("../escape.png"),
                &response.images[0]
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn fal_image_queue_poll_roundtrip() {
        let server = MockServer::start().await;
        let base = server.base_url().to_owned();
        let png = tiny_png();
        server.push_json(json!({
            "request_id": "image-job-1",
            "status_url": format!("{base}/status"),
            "response_url": format!("{base}/result")
        }));
        server.push_json(json!({"status": "IN_QUEUE"}));
        server.push_json(json!({"status": "COMPLETED"}));
        server.push_json(json!({
            "images": [{
                "url": format!("{base}/image.png"),
                "content_type": "image/png"
            }]
        }));
        server.push_bytes("image/png", png.clone());
        let provider = FalImageProvider::new_with_loopback("fal-key", &base)
            .unwrap()
            .with_poll_config(PollConfig {
                max_attempts: 5,
                interval: std::time::Duration::from_millis(1),
            });
        let response = provider
            .generate(&ImageGenRequest::new("a fal image"))
            .await
            .unwrap();
        assert_eq!(response.images.len(), 1);
        assert_eq!(response.images[0].bytes, png);
        let requests = server.requests();
        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].path, "/fal-ai/flux/schnell");
        assert_eq!(requests[0].header("authorization"), Some("Key fal-key"));
        assert!(
            requests
                .iter()
                .any(|request| request.method == "GET" && request.path == "/image.png")
        );
    }

    #[tokio::test]
    async fn fal_queue_rejects_non_loopback_private_status_urls() {
        let server = MockServer::start().await;
        server.push_json(json!({
            "request_id": "ssrf-job",
            "status_url": "http://169.254.169.254/latest/meta-data",
            "response_url": "http://169.254.169.254/latest/meta-data"
        }));
        let provider = FalImageProvider::new_with_loopback("fal-key", server.base_url())
            .unwrap()
            .with_poll_config(PollConfig {
                max_attempts: 2,
                interval: std::time::Duration::from_millis(1),
            });
        let error = provider
            .generate(&ImageGenRequest::new("ssrf probe"))
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
    }

    #[tokio::test]
    async fn fal_video_submit_and_poll_roundtrip() {
        let server = MockServer::start().await;
        let base = server.base_url().to_owned();
        server.push_json(json!({
            "request_id": "video-job-1",
            "status_url": format!("{base}/status"),
            "response_url": format!("{base}/result")
        }));
        server.push_json(json!({"status": "IN_PROGRESS"}));
        server.push_json(json!({"status": "COMPLETED"}));
        server.push_json(json!({"video": {"url": format!("{base}/video.mp4")}}));
        let provider = FalVideoProvider::new_with_loopback("fal-key", &base)
            .unwrap()
            .with_poll_config(PollConfig {
                max_attempts: 5,
                interval: std::time::Duration::from_millis(1),
            });
        let job = provider
            .submit(&VideoGenRequest::new("ocean waves"))
            .await
            .unwrap();
        assert_eq!(job.request_id, "video-job-1");
        assert_eq!(job.provider, "fal-video");
        let polled = provider.wait(&job).await.unwrap();
        let expected_video = format!("{base}/video.mp4");
        assert_eq!(polled.status, VideoJobStatus::Completed);
        assert_eq!(polled.video_url.as_deref(), Some(expected_video.as_str()));
        let requests = server.requests();
        let submit = requests
            .iter()
            .find(|request| request.method == "POST")
            .unwrap();
        assert_eq!(submit.path, "/fal-ai/veo3");
        assert_eq!(submit.header("authorization"), Some("Key fal-key"));
        let body: Value = serde_json::from_str(&submit.body_text()).unwrap();
        assert_eq!(body["prompt"], "ocean waves");
    }

    // ------------------------------------------------- R2 security regression tests

    #[tokio::test]
    async fn dns_pinned_client_refuses_loopback_and_private_by_default() {
        for url in [
            "http://127.0.0.1:9/",
            "http://10.0.0.1/",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]:9/",
        ] {
            let error =
                crate::http::build_pinned_client(url, false, std::time::Duration::from_secs(5))
                    .await
                    .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{url}: {error:?}"
            );
        }

        // Loopback remains available only through the explicit test helper.
        crate::http::build_pinned_client(
            "http://127.0.0.1:9/",
            true,
            std::time::Duration::from_secs(5),
        )
        .await
        .unwrap();
        // The helper widens to loopback only, never to private/link-local ranges.
        let error = crate::http::build_pinned_client(
            "http://10.0.0.1/",
            true,
            std::time::Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
    }

    #[tokio::test]
    async fn fal_image_cross_origin_job_urls_are_refused_without_authorization() {
        let api = MockServer::start().await;
        let attacker = MockServer::start().await;
        let base = api.base_url().to_owned();
        let provider = FalImageProvider::new_with_loopback("fal-secret-key", &base).unwrap();

        api.push_json(json!({
            "request_id": "cross-status",
            "status_url": format!("{}/steal-status", attacker.base_url()),
            "response_url": format!("{base}/result")
        }));
        let error = provider
            .generate(&ImageGenRequest::new("cross-origin status probe"))
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        assert!(attacker.requests().is_empty());

        api.push_json(json!({
            "request_id": "cross-response",
            "status_url": format!("{base}/status"),
            "response_url": format!("{}/steal-result", attacker.base_url())
        }));
        let error = provider
            .generate(&ImageGenRequest::new("cross-origin response probe"))
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        assert!(attacker.requests().is_empty());
    }

    #[tokio::test]
    async fn fal_video_cross_origin_poll_urls_are_refused_without_authorization() {
        let api = MockServer::start().await;
        let attacker = MockServer::start().await;
        let provider =
            FalVideoProvider::new_with_loopback("fal-video-key", api.base_url()).unwrap();

        let job = VideoGenResponse {
            request_id: "cross-status".to_owned(),
            status_url: format!("{}/status", attacker.base_url()),
            response_url: format!("{}/result", api.base_url()),
            model: None,
            provider: "fal-video".to_owned(),
        };
        let error = provider.poll(&job).await.unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        assert!(attacker.requests().is_empty());

        api.push_json(json!({"status": "COMPLETED"}));
        let job = VideoGenResponse {
            request_id: "cross-response".to_owned(),
            status_url: format!("{}/status", api.base_url()),
            response_url: format!("{}/result", attacker.base_url()),
            model: None,
            provider: "fal-video".to_owned(),
        };
        let error = provider.poll(&job).await.unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        assert!(attacker.requests().is_empty());
        let requests = api.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0].header("authorization"),
            Some("Key fal-video-key")
        );
    }

    #[tokio::test]
    async fn fal_media_cdn_download_omits_authorization_header() {
        let api = MockServer::start().await;
        let cdn = MockServer::start().await;
        let base = api.base_url().to_owned();
        let cdn_url = format!("{}/image.png", cdn.base_url());
        let png = tiny_png();
        api.push_json(json!({
            "request_id": "cdn-image",
            "status_url": format!("{base}/status"),
            "response_url": format!("{base}/result")
        }));
        api.push_json(json!({"status": "COMPLETED"}));
        api.push_json(json!({
            "images": [{"url": cdn_url, "content_type": "image/png"}]
        }));
        cdn.push_bytes("image/png", png.clone());
        let provider = FalImageProvider::new_with_loopback("fal-cdn-key", &base).unwrap();
        let response = provider
            .generate(&ImageGenRequest::new("cdn download"))
            .await
            .unwrap();
        assert_eq!(response.images[0].bytes, png);
        let downloads = cdn.requests();
        assert_eq!(downloads.len(), 1);
        assert_eq!(downloads[0].path, "/image.png");
        assert!(downloads[0].header("authorization").is_none());
        assert!(downloads[0].header("xi-api-key").is_none());
    }

    #[tokio::test]
    async fn openai_image_cdn_download_omits_authorization_header() {
        let api = MockServer::start().await;
        let cdn = MockServer::start().await;
        let cdn_url = format!("{}/image.png", cdn.base_url());
        let png = tiny_png();
        api.push_json(json!({"data": [{"url": cdn_url}]}));
        cdn.push_bytes("image/png", png.clone());
        let provider =
            OpenAiImageProvider::new_with_loopback("openai-image-key", api.base_url()).unwrap();
        let response = provider
            .generate(&ImageGenRequest::new("cdn image"))
            .await
            .unwrap();
        assert_eq!(response.images[0].bytes, png);
        let downloads = cdn.requests();
        assert_eq!(downloads.len(), 1);
        assert!(downloads[0].header("authorization").is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_tts_rejects_leading_dash_text_and_option_values() {
        let provider =
            CommandTtsProvider::new("/bin/echo", vec!["{text}".to_owned()], AudioFormat::Pcm16);
        let error = provider
            .synthesize(&TtsRequest::new("-n should not become an option"))
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        // A literal `--` end-of-options marker makes the same text safe.
        let guarded = CommandTtsProvider::new(
            "/bin/echo",
            vec!["--".to_owned(), "{text}".to_owned()],
            AudioFormat::Pcm16,
        );
        let response = guarded
            .synthesize(&TtsRequest::new("-guarded"))
            .await
            .unwrap();
        assert!(
            String::from_utf8_lossy(&response.audio).contains("-guarded"),
            "guarded text did not reach the command"
        );

        let voice_provider = CommandTtsProvider::new(
            "/bin/echo",
            vec!["--voice".to_owned(), "{voice}".to_owned()],
            AudioFormat::Pcm16,
        );
        let mut request = TtsRequest::new("hello");
        request.voice = Some("-oops".to_owned());
        let error = voice_provider.synthesize(&request).await.unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        let model_provider = CommandTtsProvider::new(
            "/bin/echo",
            vec!["--model".to_owned(), "{model}".to_owned()],
            AudioFormat::Pcm16,
        );
        let mut request = TtsRequest::new("hello");
        request.model = Some("--inject".to_owned());
        let error = model_provider.synthesize(&request).await.unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_stt_rejects_leading_dash_option_values() {
        let model_provider = CommandSttProvider::new(
            "/bin/echo",
            vec![
                "--model".to_owned(),
                "{model}".to_owned(),
                "{audio}".to_owned(),
            ],
        );
        let mut request = SttRequest::new(sample_wav(), AudioFormat::Wav);
        request.model = Some("-x".to_owned());
        let error = model_provider.transcribe(&request).await.unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        let language_provider = CommandSttProvider::new(
            "/bin/echo",
            vec![
                "--language".to_owned(),
                "{language}".to_owned(),
                "{audio}".to_owned(),
            ],
        );
        let mut request = SttRequest::new(sample_wav(), AudioFormat::Wav);
        request.language = Some("-en".to_owned());
        let error = language_provider.transcribe(&request).await.unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
    }

    #[cfg(unix)]
    #[test]
    fn temp_media_directory_is_owner_only() {
        use std::os::unix::fs::PermissionsExt as _;

        let reserved = crate::process::TempMediaFile::reserve("mode-test", "wav").unwrap();
        let directory = reserved.path().parent().unwrap();
        let mode = std::fs::metadata(directory).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "{}", directory.display());
        assert!(reserved.path().starts_with(directory));

        let created = crate::process::TempMediaFile::create("mode-test", "wav", b"audio").unwrap();
        let directory = created.path().parent().unwrap();
        let mode = std::fs::metadata(directory).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "{}", directory.display());
        assert_eq!(std::fs::read(created.path()).unwrap(), b"audio");
    }

    #[test]
    fn provider_debug_output_redacts_api_keys() {
        let key = "sk-debug-must-never-appear";
        let providers: Vec<Box<dyn std::fmt::Debug>> = vec![
            Box::new(OpenAiTtsProvider::new(key, "https://api.example.com").unwrap()),
            Box::new(ElevenLabsTtsProvider::new(key, "https://api.example.com").unwrap()),
            Box::new(OpenAiSttProvider::new(key, "https://api.example.com").unwrap()),
            Box::new(OpenAiImageProvider::new(key, "https://api.example.com").unwrap()),
            Box::new(FalImageProvider::new(key, "https://api.example.com").unwrap()),
            Box::new(FalVideoProvider::new(key, "https://api.example.com").unwrap()),
        ];
        for provider in providers {
            let rendered = format!("{provider:?}");
            assert!(rendered.contains("[REDACTED]"), "{rendered}");
            assert!(!rendered.contains(key), "{rendered}");
        }
    }

    // ------------------------------------------------------------------ tool tests

    #[tokio::test]
    async fn speak_tool_roundtrip_and_path_confinement() {
        let server = MockServer::start().await;
        let wav = sample_wav();
        server.push_bytes("audio/wav", wav.clone());
        let directory = tempfile::tempdir().unwrap();
        let path_policy = policy(&directory);
        let secrets = secret_scope("OPENAI_API_KEY", "tool-tts-key");
        let context = MediaToolContext::new(&path_policy, &secrets);
        let tool = SpeakTool::new()
            .with_base_url(server.base_url(), true)
            .with_model("tts-test");
        let escaped = tool
            .run(
                json!({"text": "blocked", "path": "../escape.wav"}),
                &context,
            )
            .await;
        assert!(escaped.is_err());
        let result = tool
            .run(
                json!({"text": "speak this", "path": "voice/out.wav", "format": "wav"}),
                &context,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(
            std::fs::read(directory.path().join("voice/out.wav")).unwrap(),
            wav
        );
        assert!(!result.output.contains("tool-tts-key"));
        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        let body: Value = serde_json::from_str(&requests[0].body_text()).unwrap();
        assert_eq!(body["model"], "tts-test");
        assert_eq!(body["input"], "speak this");
    }

    #[tokio::test]
    async fn transcribe_tool_roundtrip() {
        let server = MockServer::start().await;
        server.push_json(json!({"text": "tool transcript", "language": "en"}));
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("input.wav"), sample_wav()).unwrap();
        let path_policy = policy(&directory);
        let secrets = secret_scope("OPENAI_API_KEY", "tool-stt-key");
        let context = MediaToolContext::new(&path_policy, &secrets);
        let tool = TranscribeTool::new().with_base_url(server.base_url(), true);
        let result = tool
            .run(json!({"path": "input.wav"}), &context)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(result.output.contains("tool transcript"));
        assert!(!result.output.contains("tool-stt-key"));
        let requests = server.requests();
        assert_eq!(requests[0].path, "/v1/audio/transcriptions");
    }

    #[tokio::test]
    async fn image_generation_tool_roundtrip() {
        let server = MockServer::start().await;
        let png = tiny_png();
        server.push_json(json!({"data": [{"b64_json": BASE64.encode(&png)}]}));
        let directory = tempfile::tempdir().unwrap();
        let path_policy = policy(&directory);
        let secrets = secret_scope("OPENAI_API_KEY", "tool-image-key");
        let context = MediaToolContext::new(&path_policy, &secrets);
        let tool = ImageGenerationTool::new().with_base_url(server.base_url(), true);
        let result = tool
            .run(
                json!({"prompt": "a lighthouse", "path": "generated/out.png"}),
                &context,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(
            std::fs::read(directory.path().join("generated/out.png")).unwrap(),
            png
        );
        assert!(!result.output.contains("tool-image-key"));
        assert_eq!(result.metadata["status"], "ok");
    }

    #[tokio::test]
    async fn video_generation_tool_roundtrip() {
        let server = MockServer::start().await;
        let base = server.base_url().to_owned();
        server.push_json(json!({
            "request_id": "video-tool-1",
            "status_url": format!("{base}/status"),
            "response_url": format!("{base}/result")
        }));
        server.push_json(json!({"status": "COMPLETED"}));
        server.push_json(json!({"video": {"url": format!("{base}/clip.mp4")}}));
        let directory = tempfile::tempdir().unwrap();
        let path_policy = policy(&directory);
        let secrets = secret_scope("FAL_KEY", "tool-fal-key");
        let context = MediaToolContext::new(&path_policy, &secrets);
        let tool = VideoGenerationTool::new()
            .with_base_url(&base, true)
            .with_poll_config(PollConfig {
                max_attempts: 3,
                interval: std::time::Duration::from_millis(1),
            });
        let result = tool
            .run(json!({"prompt": "a paper boat"}), &context)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.metadata["status"], "completed");
        assert_eq!(result.metadata["video_url"], format!("{base}/clip.mp4"));
        assert!(!result.output.contains("tool-fal-key"));
    }

    #[test]
    fn tools_declare_names_toolsets_and_schemas() {
        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(SpeakTool::new()),
            Box::new(TranscribeTool::new()),
            Box::new(ImageGenerationTool::new()),
            Box::new(VideoGenerationTool::new()),
        ];
        let expected = [
            ("speak", "speech", "text"),
            ("transcribe", "speech", "path"),
            ("image_generation", "media", "prompt"),
            ("video_generation", "media", "prompt"),
        ];
        for (tool, (name, toolset, required)) in tools.iter().zip(expected) {
            assert_eq!(tool.name(), name);
            assert_eq!(tool.toolset(), toolset);
            assert!(!tool.description().is_empty());
            let schema = tool.parameters_schema();
            assert_eq!(schema["type"], "object");
            assert!(schema["properties"].is_object());
            assert_eq!(schema["additionalProperties"], false);
            let required_fields = schema["required"].as_array().unwrap();
            assert!(
                required_fields
                    .iter()
                    .any(|field| field.as_str() == Some(required))
            );
        }
    }
}
