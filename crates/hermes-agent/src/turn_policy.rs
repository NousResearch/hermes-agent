//! Pure policy helpers for failed-turn retry guidance.

#![forbid(unsafe_code)]

use hermes_core::{Message, Role, STEER_DISPLAY_KIND};

const RETRY_NOTICE: &str = "The Hermes turn failed safely; please retry.";
pub(crate) const VERIFY_EFFECTS_NOTICE: &str = "This turn did not complete. Some actions may already have run; verify their effects before resending.";

/// Notice written when a chat turn was lost while Hermes restarted uncleanly. The request is
/// never re-run; the chat is told so and keeps accepting messages.
pub const LOST_CHAT_TURN_NOTICE: &str = "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally.";

/// Display kind of the Hermes-authored assistant row that closes a failed turn.
pub const FAILED_TURN_DISPLAY_KIND: &str = "failed_turn";

/// Return [`FAILED_TURN_DISPLAY_KIND`] for an untyped failed-turn boundary row persisted before
/// the closers tagged it, mirroring the upstream read-side helper. The notice comparison trims
/// surrounding whitespace but is otherwise exact, so a real reply quoting a notice stays a reply.
#[must_use]
pub fn untyped_failed_turn_display_kind(role: Role, content: &str) -> Option<&'static str> {
    (role == Role::Assistant
        && matches!(
            content.trim(),
            RETRY_NOTICE | VERIFY_EFFECTS_NOTICE | LOST_CHAT_TURN_NOTICE
        ))
    .then_some(FAILED_TURN_DISPLAY_KIND)
}

/// Select the message suffix relevant to failed-turn retry guidance.
///
/// A `current_turn_user_idx` that points to a non-steer user message takes precedence
/// over `storage_offset`, allowing callers to retain the correct boundary after in-place
/// compaction. An absent, non-user, steer-tagged, or out-of-range anchor is rejected and
/// uses `storage_offset` when it is in bounds. An offset beyond the message count falls
/// back to the last user message, or an empty slice when no user message exists. The
/// returned slice is also empty when the selected boundary resolves to the end of
/// `messages`.
#[must_use]
pub fn failed_turn_slice(
    messages: &[Message],
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
) -> &[Message] {
    let start = match current_turn_user_idx {
        Some(index)
            if messages.get(index).is_some_and(|message| {
                message.role == Role::User
                    && message.display_kind.as_deref() != Some(STEER_DISPLAY_KIND)
            }) =>
        {
            index
        }
        _ if storage_offset <= messages.len() => storage_offset,
        _ => messages
            .iter()
            .rposition(|message| message.role == Role::User)
            .unwrap_or(messages.len()),
    };
    &messages[start..]
}

/// Return retry guidance based only on activity in the failed turn's message suffix.
///
/// A valid current-turn user anchor takes precedence over the storage offset, as
/// described by [`failed_turn_slice`]. A tool result or structured call in the
/// selected suffix produces verify-effects guidance; no activity or an empty suffix
/// produces plain retry guidance.
#[must_use]
pub fn failed_turn_notice(
    messages: &[Message],
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
) -> &'static str {
    if failed_turn_slice(messages, current_turn_user_idx, storage_offset)
        .iter()
        .any(|message| message.role == Role::Tool || !message.tool_calls.is_empty())
    {
        VERIFY_EFFECTS_NOTICE
    } else {
        RETRY_NOTICE
    }
}

#[cfg(test)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;

    fn assistant_call(id: &str) -> Message {
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: "example".to_owned(),
                arguments: json!({}),
            }],
        )
    }

    fn quiet_history() -> Vec<Message> {
        vec![
            Message::user("earlier"),
            assistant_call("earlier"),
            Message::user("current"),
            Message::assistant("pending", None, Vec::new()),
        ]
    }

    #[test]
    fn valid_anchor_ignores_earlier_retained_calls() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, Some(2), 0), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, Some(2), 0), RETRY_NOTICE);
    }

    #[test]
    fn compaction_shifted_anchor_scopes_current_turn_activity() {
        let compacted = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::user("current"),
            assistant_call("current"),
        ];

        assert_eq!(failed_turn_slice(&compacted, Some(2), 0), &compacted[2..]);
        assert_eq!(
            failed_turn_notice(&compacted, Some(2), 0),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn missing_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, None, 2), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, None, 2), RETRY_NOTICE);
    }

    #[test]
    fn non_user_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, Some(1), 2), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, Some(1), 2), RETRY_NOTICE);
    }

    #[test]
    fn steer_anchor_falls_back_to_storage_offset() {
        let mut steer = Message::user("steer");
        steer.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        let messages = vec![
            Message::user("opening"),
            Message::assistant("working", None, Vec::new()),
            steer,
        ];

        assert_eq!(failed_turn_slice(&messages, Some(2), 1), &messages[1..]);
    }

    #[test]
    fn out_of_range_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(
            failed_turn_slice(&messages, Some(usize::MAX), 2),
            &messages[2..]
        );
        assert_eq!(
            failed_turn_notice(&messages, Some(usize::MAX), 2),
            RETRY_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_scans_backward_to_last_user() {
        let messages = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::user("current"),
            assistant_call("current"),
            Message::tool_result("current", "example", "completed"),
        ];

        assert_eq!(
            failed_turn_slice(&messages, None, messages.len() + 1),
            &messages[2..]
        );
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_without_user_returns_empty() {
        let messages = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::tool_result("retained", "example", "completed"),
        ];

        assert_eq!(failed_turn_slice(&messages, None, messages.len() + 1), []);
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            RETRY_NOTICE
        );
    }

    #[test]
    fn end_and_empty_inputs_return_empty_scope_and_plain_notice() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, None, messages.len()), []);
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len()),
            RETRY_NOTICE
        );
        assert_eq!(failed_turn_slice(&[], Some(0), usize::MAX), []);
        assert_eq!(failed_turn_notice(&[], Some(0), usize::MAX), RETRY_NOTICE);
    }

    #[test]
    fn tool_result_alone_toggles_guidance() {
        let messages = vec![
            Message::user("current"),
            Message::tool_result("current", "example", "completed"),
        ];

        assert_eq!(
            failed_turn_notice(&messages, Some(0), 0),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn scoped_call_presence_toggles_guidance() {
        let mut messages = vec![
            Message::user("current"),
            Message::assistant("pending", None, Vec::new()),
        ];

        assert_eq!(failed_turn_notice(&messages, Some(0), 0), RETRY_NOTICE);
        messages.push(assistant_call("current"));
        assert_eq!(
            failed_turn_notice(&messages, Some(0), 0),
            VERIFY_EFFECTS_NOTICE
        );
        messages.truncate(2);
        assert_eq!(failed_turn_notice(&messages, Some(0), 0), RETRY_NOTICE);
    }

    #[test]
    fn lost_chat_turn_notice_is_recognized_as_failed_turn_display_kind() {
        assert_eq!(
            LOST_CHAT_TURN_NOTICE,
            "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally."
        );
        for notice in [RETRY_NOTICE, VERIFY_EFFECTS_NOTICE, LOST_CHAT_TURN_NOTICE] {
            assert_eq!(
                untyped_failed_turn_display_kind(Role::Assistant, notice),
                Some(FAILED_TURN_DISPLAY_KIND)
            );
        }
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::Assistant,
                &format!("\n{LOST_CHAT_TURN_NOTICE}\t")
            ),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
        assert_eq!(
            untyped_failed_turn_display_kind(Role::User, LOST_CHAT_TURN_NOTICE),
            None
        );
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::Assistant,
                &format!("Quoted: {LOST_CHAT_TURN_NOTICE}")
            ),
            None
        );
    }
}
