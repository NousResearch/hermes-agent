//! Voice-session state, transcript turns, push-to-talk/wake-word/continuous controls,
//! and low-latency sentence chunking for streaming TTS playback.

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use time::OffsetDateTime;

use crate::audio::WakeWordMatcher;

/// Maximum characters accepted in one voice turn.
pub const MAX_VOICE_TURN_CHARS: usize = 64 * 1024;

/// Maximum committed turns retained by a voice session.
pub const DEFAULT_MAX_VOICE_TURNS: usize = 512;

/// Maximum bytes emitted by [`VoiceModeController::export_transcript`].
pub const MAX_TRANSCRIPT_EXPORT_BYTES: usize = 1024 * 1024;

/// Default target chunk size for streaming text-to-speech playback.
pub const DEFAULT_TTS_CHUNK_CHARS: usize = 180;

/// Speaker role attached to a transcript turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoiceRole {
    /// Speech captured from the user.
    User,
    /// Text spoken back by the assistant.
    Assistant,
}

/// Interaction model controlling when the microphone is captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    /// Capture only while the push-to-talk control is held.
    PushToTalk,
    /// Capture only after a wake word activates the session.
    WakeWord,
    /// Capture continuously until muted or stopped.
    Continuous,
}

/// One committed transcript turn.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VoiceTurn {
    /// Speaker role.
    pub role: VoiceRole,
    /// Clean transcript text.
    pub text: String,
    /// Time at which the turn was recorded.
    #[serde(with = "time::serde::rfc3339")]
    pub timestamp: OffsetDateTime,
}

impl VoiceTurn {
    /// Build a user turn stamped with the current time.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: VoiceRole::User,
            text: text.into(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }

    /// Build an assistant turn stamped with the current time.
    #[must_use]
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: VoiceRole::Assistant,
            text: text.into(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }
}

/// Observable state of one voice session.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSessionState {
    /// Active interaction model.
    pub mode: VoiceMode,
    /// Whether captured audio is currently admitted.
    pub listening: bool,
    /// Whether capture has been muted by the user.
    pub muted: bool,
    /// Whether playback/interaction was interrupted.
    pub interrupted: bool,
    /// Committed transcript turns in chronological order.
    pub turns: Vec<VoiceTurn>,
}

/// State machine coordinating push-to-talk, wake-word, and continuous voice loops.
#[derive(Debug, Clone)]
pub struct VoiceModeController {
    state: VoiceSessionState,
}

impl VoiceModeController {
    /// Create a controller for `mode` with no committed turns.
    #[must_use]
    pub fn new(mode: VoiceMode) -> Self {
        Self {
            state: VoiceSessionState {
                mode,
                listening: mode == VoiceMode::Continuous,
                muted: false,
                interrupted: false,
                turns: Vec::new(),
            },
        }
    }

    /// Borrow the current session state.
    #[must_use]
    pub fn state(&self) -> &VoiceSessionState {
        &self.state
    }

    /// Active interaction model.
    #[must_use]
    pub const fn mode(&self) -> VoiceMode {
        self.state.mode
    }

    /// Committed turns in chronological order.
    #[must_use]
    pub fn turns(&self) -> &[VoiceTurn] {
        &self.state.turns
    }

    /// Switch interaction modes, resetting capture according to the new mode.
    pub fn set_mode(&mut self, mode: VoiceMode) {
        self.state.mode = mode;
        self.state.listening = mode == VoiceMode::Continuous && !self.state.muted;
        self.state.interrupted = false;
    }

    /// Begin capture unless the session is muted.
    pub fn start_listening(&mut self) -> bool {
        if self.state.muted {
            return false;
        }
        self.state.listening = true;
        true
    }

    /// Stop capturing audio.
    pub fn stop_listening(&mut self) {
        self.state.listening = false;
    }

    /// Press the push-to-talk control.
    pub fn press_push_to_talk(&mut self) -> bool {
        if self.state.mode != VoiceMode::PushToTalk || self.state.muted {
            return false;
        }
        self.state.listening = true;
        self.state.interrupted = false;
        true
    }

    /// Release the push-to-talk control.
    pub fn release_push_to_talk(&mut self) {
        if self.state.mode == VoiceMode::PushToTalk {
            self.state.listening = false;
        }
    }

    /// Feed a transcript to the wake-word matcher and open the capture window on hit.
    pub fn activate_wake_word(&mut self, matcher: &mut WakeWordMatcher, transcript: &str) -> bool {
        if self.state.mode != VoiceMode::WakeWord || self.state.muted {
            return false;
        }
        if !matcher.check(transcript) {
            return false;
        }
        self.state.listening = true;
        self.state.interrupted = false;
        true
    }

    /// Mute capture and close the listening window.
    pub fn mute(&mut self) {
        self.state.muted = true;
        self.state.listening = false;
    }

    /// Unmute capture; continuous mode resumes listening immediately.
    pub fn unmute(&mut self) {
        self.state.muted = false;
        if self.state.mode == VoiceMode::Continuous {
            self.state.listening = true;
        }
    }

    /// Flag the current spoken response as interrupted and stop capture.
    pub fn interrupt(&mut self) {
        self.state.interrupted = true;
        self.state.listening = false;
    }

    /// Clear the interrupt flag without changing capture state.
    pub fn clear_interrupt(&mut self) {
        self.state.interrupted = false;
    }

    /// Commit a user transcript when the session is listening and unmuted.
    ///
    /// Empty or whitespace-only transcripts are ignored. Returns the newly committed
    /// turn so callers can drive downstream reasoning.
    pub fn accept_transcript(&mut self, transcript: &str) -> HermesResult<Option<VoiceTurn>> {
        if self.state.muted || !self.state.listening {
            return Ok(None);
        }
        let text = transcript.trim();
        if text.is_empty() {
            return Ok(None);
        }
        validate_turn_text(text)?;
        let turn = VoiceTurn::user(text);
        self.push_turn(turn.clone());
        self.state.interrupted = false;
        Ok(Some(turn))
    }

    /// Record an assistant response and split it into low-latency playback chunks.
    pub fn prepare_speech(&mut self, text: &str, max_chars: usize) -> HermesResult<Vec<String>> {
        let text = text.trim();
        validate_turn_text(text)?;
        if max_chars == 0 {
            return Err(HermesError::Validation(
                "TTS chunk size must be at least one character".to_owned(),
            ));
        }
        let chunks = split_tts_sentences(text, max_chars);
        self.push_turn(VoiceTurn::assistant(text));
        self.state.interrupted = false;
        Ok(chunks)
    }

    /// Commit a turn, discarding the oldest turns above the retention limit.
    fn push_turn(&mut self, turn: VoiceTurn) {
        self.state.turns.push(turn);
        let excess = self
            .state
            .turns
            .len()
            .saturating_sub(DEFAULT_MAX_VOICE_TURNS);
        if excess > 0 {
            drop(self.state.turns.drain(..excess));
        }
    }

    /// Drop every committed turn without changing mode or capture state.
    pub fn clear(&mut self) {
        self.state.turns.clear();
    }

    /// Number of committed turns.
    #[must_use]
    pub fn turn_count(&self) -> usize {
        self.state.turns.len()
    }

    /// Export a clean, role-prefixed transcript with secrets redacted.
    ///
    /// Both built-in credential shapes and values held in `secrets` are replaced with
    /// `[REDACTED]`. Output is capped at [`MAX_TRANSCRIPT_EXPORT_BYTES`].
    #[must_use]
    pub fn export_transcript(&self, secrets: Option<&SecretScope>) -> String {
        let mut output = String::new();
        for turn in &self.state.turns {
            let role = match turn.role {
                VoiceRole::User => "User",
                VoiceRole::Assistant => "Assistant",
            };
            let text = Redactor::redact_text(&turn.text, secrets);
            let line = format!("{role}: {text}\n");
            if output.len().saturating_add(line.len()) > MAX_TRANSCRIPT_EXPORT_BYTES {
                output.push_str("[transcript truncated]\n");
                break;
            }
            output.push_str(&line);
        }
        output
    }
}

impl Default for VoiceModeController {
    fn default() -> Self {
        Self::new(VoiceMode::PushToTalk)
    }
}

/// Validate one transcript or assistant response before committing it.
fn validate_turn_text(text: &str) -> HermesResult<()> {
    if text.is_empty() {
        return Err(HermesError::Validation(
            "voice turn text must not be empty".to_owned(),
        ));
    }
    if text.contains('\0') {
        return Err(HermesError::Validation(
            "voice turn text must not contain NUL bytes".to_owned(),
        ));
    }
    let characters = text.chars().count();
    if characters > MAX_VOICE_TURN_CHARS {
        return Err(HermesError::Validation(format!(
            "voice turn of {characters} characters exceeds the {MAX_VOICE_TURN_CHARS}-character limit"
        )));
    }
    Ok(())
}

/// Split `text` into sentence-aware chunks no longer than `max_chars` characters.
///
/// Sentences are packed together while they fit, which reduces TTS request overhead;
/// a sentence longer than the limit is split on word boundaries (and, as a last
/// resort, inside an oversized word). Every returned chunk is non-empty and respects
/// the character limit, making it safe for low-latency streaming playback.
#[must_use]
pub fn split_tts_sentences(text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return Vec::new();
    }
    let characters: Vec<char> = normalized.chars().collect();
    let mut sentences = Vec::new();
    let mut current = String::new();
    for (index, character) in characters.iter().enumerate() {
        current.push(*character);
        let at_sentence_end = matches!(character, '.' | '!' | '?');
        let followed_by_break = characters
            .get(index + 1)
            .is_none_or(|next| next.is_whitespace());
        if at_sentence_end && followed_by_break {
            let sentence = current.trim();
            if !sentence.is_empty() {
                sentences.push(sentence.to_owned());
            }
            current.clear();
        }
    }
    let remainder = current.trim();
    if !remainder.is_empty() {
        sentences.push(remainder.to_owned());
    }

    let mut chunks: Vec<String> = Vec::new();
    for sentence in sentences {
        let sentence_chars = sentence.chars().count();
        if sentence_chars > max_chars {
            split_long_sentence(&sentence, max_chars, &mut chunks);
            continue;
        }
        if let Some(last) = chunks.last_mut() {
            let combined = last.chars().count() + 1 + sentence_chars;
            if combined <= max_chars {
                last.push(' ');
                last.push_str(&sentence);
                continue;
            }
        }
        chunks.push(sentence);
    }
    chunks
}

/// Split one oversized sentence on word boundaries into bounded chunks.
fn split_long_sentence(sentence: &str, max_chars: usize, chunks: &mut Vec<String>) {
    let mut current = String::new();
    for word in sentence.split_whitespace() {
        let word_chars = word.chars().count();
        if word_chars > max_chars {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            let mut piece = String::new();
            for character in word.chars() {
                piece.push(character);
                if piece.chars().count() == max_chars {
                    chunks.push(std::mem::take(&mut piece));
                }
            }
            if !piece.is_empty() {
                chunks.push(piece);
            }
            continue;
        }
        if current.is_empty() {
            current.push_str(word);
            continue;
        }
        if current.chars().count() + 1 + word_chars <= max_chars {
            current.push(' ');
            current.push_str(word);
        } else {
            chunks.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn voice_turn_history_keeps_newest_turns_within_limit() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        for index in 0..=DEFAULT_MAX_VOICE_TURNS {
            let transcript = format!("user {index}");
            assert!(controller.accept_transcript(&transcript).unwrap().is_some());
        }
        assert_eq!(controller.turn_count(), DEFAULT_MAX_VOICE_TURNS);
        assert_eq!(controller.turns().first().unwrap().text, "user 1");
        assert_eq!(
            controller.turns().last().unwrap().text,
            format!("user {DEFAULT_MAX_VOICE_TURNS}")
        );

        for index in 0..3 {
            let chunks = controller
                .prepare_speech(&format!("assistant {index}"), 180)
                .unwrap();
            assert_eq!(chunks.len(), 1);
        }

        assert_eq!(controller.turn_count(), DEFAULT_MAX_VOICE_TURNS);
        assert_eq!(controller.turns().first().unwrap().text, "user 4");
        assert_eq!(
            controller.turns().last().unwrap().role,
            VoiceRole::Assistant
        );
        let expected = (4..=DEFAULT_MAX_VOICE_TURNS)
            .map(|index| format!("user {index}"))
            .chain((0..3).map(|index| format!("assistant {index}")))
            .collect::<Vec<_>>();
        let actual = controller
            .turns()
            .iter()
            .map(|turn| turn.text.clone())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
}
