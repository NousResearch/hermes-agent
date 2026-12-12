#![forbid(unsafe_code)]

//! Prefix-stable streaming delivery for chat platforms.
//!
//! [`PrefixStableStreamer`] accepts arbitrary UTF-8 model deltas and emits
//! bounded chunks.  Every emitted chunk is an exact continuation of the text
//! emitted before it: chunks never overlap, never rewrite earlier text, and
//! never split a Unicode scalar value.  Consequently the concatenation of all
//! emitted chunks is always a prefix of all deltas received so far.
//!
//! Chunks are normally released once the buffer reaches the configured platform
//! limit, preferring a nearby newline or whitespace boundary without exceeding
//! that limit.  [`PrefixStableStreamer::flush`] drains the final partial chunk
//! at end of turn.

/// Telegram's per-message character limit.
pub const TELEGRAM_MAX_CHARS: usize = 4_096;

/// Discord's per-message character limit.
pub const DISCORD_MAX_CHARS: usize = 2_000;

/// Slack's per-message character limit.
pub const SLACK_MAX_CHARS: usize = 3_000;

/// Streaming chunker with a monotonic, append-only delivery contract.
#[derive(Debug, Clone)]
pub struct PrefixStableStreamer {
    /// Maximum number of Unicode scalar values in one emitted chunk.
    max_chunk_chars: usize,

    /// Text received but not emitted yet.
    pending: String,

    /// Number of Unicode scalar values currently in `pending`.
    pending_chars: usize,

    /// Total number of Unicode scalar values emitted over the stream's life.
    emitted_chars: usize,
}

impl PrefixStableStreamer {
    /// Create a streamer with a custom character limit.
    ///
    /// A zero limit is clamped to one so a chunk can always make progress.
    pub fn new(max_chunk_chars: usize) -> Self {
        Self {
            max_chunk_chars: max_chunk_chars.max(1),
            pending: String::new(),
            pending_chars: 0,
            emitted_chars: 0,
        }
    }

    /// Create a streamer sized for Telegram text messages (4096 characters).
    pub fn for_telegram() -> Self {
        Self::new(TELEGRAM_MAX_CHARS)
    }

    /// Create a streamer sized for Discord messages (2000 characters).
    pub fn for_discord() -> Self {
        Self::new(DISCORD_MAX_CHARS)
    }

    /// Create a streamer sized for Slack messages (3000 characters).
    pub fn for_slack() -> Self {
        Self::new(SLACK_MAX_CHARS)
    }

    /// Alias for [`PrefixStableStreamer::for_telegram`].
    pub fn telegram() -> Self {
        Self::for_telegram()
    }

    /// Alias for [`PrefixStableStreamer::for_discord`].
    pub fn discord() -> Self {
        Self::for_discord()
    }

    /// Alias for [`PrefixStableStreamer::for_slack`].
    pub fn slack() -> Self {
        Self::for_slack()
    }

    /// Configured maximum chunk size in Unicode scalar values.
    pub fn max_chunk_chars(&self) -> usize {
        self.max_chunk_chars
    }

    /// Text received but not yet emitted.
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Number of Unicode scalar values awaiting emission.
    pub fn pending_chars(&self) -> usize {
        self.pending_chars
    }

    /// Total number of Unicode scalar values emitted so far.
    pub fn emitted_chars(&self) -> usize {
        self.emitted_chars
    }

    /// Whether no text is currently buffered.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Append a model delta and return one ready chunk, if any.
    ///
    /// A chunk becomes ready when the buffered text reaches
    /// [`Self::max_chunk_chars`].  Text shorter than the limit remains buffered
    /// until more deltas arrive or [`Self::flush`] is called.  The returned
    /// chunk is always a suffix of the newly accumulated, not-yet-emitted text,
    /// preserving the append-only prefix contract.
    pub fn push_delta(&mut self, delta: &str) -> Option<String> {
        if delta.is_empty() {
            return None;
        }

        self.pending.push_str(delta);
        self.pending_chars = self.pending_chars.saturating_add(delta.chars().count());

        if self.pending_chars >= self.max_chunk_chars {
            self.take_chunk()
        } else {
            None
        }
    }

    /// Drain every remaining buffered character into bounded chunks.
    ///
    /// The returned chunks are ordered from oldest to newest.  The final chunk
    /// may be shorter than the configured limit and may be empty to indicate
    /// that nothing remained.
    pub fn flush(&mut self) -> Vec<String> {
        let mut chunks = Vec::new();
        while self.pending_chars > 0 {
            let Some(chunk) = self.take_chunk() else {
                break;
            };
            chunks.push(chunk);
        }
        chunks
    }

    /// Remove and return the next bounded chunk from the pending buffer.
    fn take_chunk(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }

        let boundary = self.chunk_boundary();
        let tail = self.pending.split_off(boundary);
        let chunk = std::mem::replace(&mut self.pending, tail);
        let chunk_chars = chunk.chars().count();

        self.pending_chars = self.pending_chars.saturating_sub(chunk_chars);
        self.emitted_chars = self.emitted_chars.saturating_add(chunk_chars);
        Some(chunk)
    }

    /// Choose a UTF-8 safe chunk boundary no larger than the configured limit.
    ///
    /// Newlines are preferred, then any whitespace character, but only when the
    /// candidate boundary is at least halfway through the allowed window.  This
    /// avoids pathological one-character chunks while keeping prose readable.
    /// If no suitable boundary exists, the exact character limit is used.
    fn chunk_boundary(&self) -> usize {
        let max_chars = self.max_chunk_chars.min(self.pending_chars).max(1);
        let max_byte = byte_index_at_char(&self.pending, max_chars);
        let minimum_chars = (max_chars / 2).max(1);
        let minimum_byte = byte_index_at_char(&self.pending, minimum_chars.min(max_chars));
        let candidate = &self.pending[..max_byte];

        let newline_boundary = candidate.rfind('\n').map(|index| index + 1);
        let whitespace_boundary = candidate.rfind(char::is_whitespace).and_then(|index| {
            candidate[index..]
                .chars()
                .next()
                .map(|character| index + character.len_utf8())
        });
        let preferred = newline_boundary.or(whitespace_boundary);

        match preferred {
            Some(boundary) if boundary >= minimum_byte && boundary <= max_byte => boundary,
            _ => max_byte,
        }
        .max(1)
    }
}

impl Default for PrefixStableStreamer {
    /// Create a Telegram-sized streamer.
    fn default() -> Self {
        Self::for_telegram()
    }
}

/// Return the byte index of the `target`-th character boundary in `text`.
///
/// An index at or beyond the text length returns `text.len()`.
fn byte_index_at_char(text: &str, target: usize) -> usize {
    text.char_indices()
        .nth(target)
        .map_or(text.len(), |(index, _)| index)
}
