//! Fail-closed eligibility checks for finishing a lost turn with answer only.

#![forbid(unsafe_code)]

use crate::display_kinds::is_machinery_display_kind;
use crate::tool_outcomes::is_unfinished_tool_result;
use crate::types::{Message, Role};

/// Why a stored turn is or is not eligible for answer-only continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuationReason {
    /// Every stored tool call completed, followed by no post-tool assistant step.
    Eligible,
    /// At least one caller-provided safety fence could not be read.
    FenceUnreadable,
    /// A detached worker still holds an unverified action.
    UnverifiedWorkerHold,
    /// The user stopped the turn or a stored row carries an interruption stop mark.
    UserStopped,
    /// Approval, clarification, or another wait is still pending.
    PendingWait,
    /// A post-tool follow-up has already started.
    FollowupAlreadyStarted,
    /// The supplied rows do not start at their stored user turn.
    MissingTurnAnchor,
    /// A raw stored row is not a well-formed mapping.
    MalformedRow,
    /// A non-machinery user row interrupts the tool sequence.
    UnexpectedUserRow,
    /// A row with an unexpected role appears in the tool sequence.
    UnexpectedMessageRole,
    /// A visible assistant response already answered the turn.
    AlreadyAnswered,
    /// An assistant row requested zero-verifiable serial execution or a parallel round.
    ParallelToolRound,
    /// A tool call has an empty or previously completed identifier.
    UnidentifiedToolCall,
    /// A requested tool call has no stored matching result.
    UnansweredToolCall,
    /// A tool result does not match the currently awaited call.
    UnmatchedToolResult,
    /// A result has cancelled, interrupted, timed out, or otherwise unknown effects.
    UnverifiedToolResult,
    /// No tool result has been verified as completed.
    NoVerifiedToolResult,
}

impl ContinuationReason {
    /// Stable wire identifier for this reason.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eligible => "verified_post_tool_answer_only",
            Self::FenceUnreadable => "fence_unreadable",
            Self::UnverifiedWorkerHold => "unverified_worker_hold",
            Self::UserStopped => "user_stopped",
            Self::PendingWait => "pending_wait",
            Self::FollowupAlreadyStarted => "followup_already_started",
            Self::MissingTurnAnchor => "missing_turn_anchor",
            Self::MalformedRow => "malformed_row",
            Self::UnexpectedUserRow => "unexpected_user_row",
            Self::UnexpectedMessageRole => "unexpected_message_role",
            Self::AlreadyAnswered => "already_answered",
            Self::ParallelToolRound => "parallel_tool_round",
            Self::UnidentifiedToolCall => "unidentified_tool_call",
            Self::UnansweredToolCall => "unanswered_tool_call",
            Self::UnmatchedToolResult => "unmatched_tool_result",
            Self::UnverifiedToolResult => "unverified_tool_result",
            Self::NoVerifiedToolResult => "no_verified_tool_result",
        }
    }
}

/// Result of an answer-only continuation eligibility check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeContinuationVerdict {
    /// Whether the turn may be finished with answer only.
    pub eligible: bool,
    /// The stable reason for the eligibility decision.
    pub reason: ContinuationReason,
    /// Tool call IDs verified before the decision, in stored order.
    pub completed_tool_call_ids: Vec<String>,
}

/// Three-state safety fences, each independently read by the caller.
///
/// `None` means unreadable and always refuses. There is intentionally no default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationFences {
    /// A detached worker may still hold an action with unverified effects.
    pub has_unverified_hold: Option<bool>,
    /// The user stopped this turn.
    pub user_stopped: Option<bool>,
    /// Approval, clarification, or another wait is pending.
    pub pending_wait: Option<bool>,
    /// A post-tool follow-up already began.
    pub followup_started: Option<bool>,
}

/// A stored message plus metadata retained separately from canonical `Message` values.
#[derive(Debug, Clone, Copy)]
pub struct StoredTurnRow<'a> {
    /// The canonical stored message.
    pub message: &'a Message,
    /// Optional persisted display kind used for machinery and hidden-row checks.
    pub display_kind: Option<&'a str>,
    /// Optional provider finish reason; `interrupted` is a stop mark.
    pub finish_reason: Option<&'a str>,
    /// Display metadata marking an interrupted partial reply.
    pub interrupted: bool,
    /// Optional executor classification of the result's side effects.
    pub effect_disposition: Option<&'a str>,
}

impl<'a> From<&'a Message> for StoredTurnRow<'a> {
    fn from(message: &'a Message) -> Self {
        Self {
            message,
            display_kind: None,
            finish_reason: None,
            interrupted: false,
            effect_disposition: None,
        }
    }
}

impl<'a> StoredTurnRow<'a> {
    /// Attach a persisted display kind.
    pub fn with_display_kind(mut self, display_kind: &'a str) -> Self {
        self.display_kind = Some(display_kind);
        self
    }

    /// Attach a persisted provider finish reason.
    pub fn with_finish_reason(mut self, finish_reason: &'a str) -> Self {
        self.finish_reason = Some(finish_reason);
        self
    }

    /// Attach the interrupted display-metadata flag.
    pub fn with_interrupted(mut self, interrupted: bool) -> Self {
        self.interrupted = interrupted;
        self
    }

    /// Attach a persisted effect disposition.
    pub fn with_effect_disposition(mut self, disposition: &'a str) -> Self {
        self.effect_disposition = Some(disposition);
        self
    }
}

/// Return whether a stored turn row fails to prove its tool call finished.
pub fn is_unfinished_stored_turn_result(row: &StoredTurnRow<'_>) -> bool {
    is_unfinished_tool_result(&row.message.content, row.effect_disposition)
}

fn verdict(
    reason: ContinuationReason,
    completed_tool_call_ids: Vec<String>,
) -> SafeContinuationVerdict {
    SafeContinuationVerdict {
        eligible: reason == ContinuationReason::Eligible,
        reason,
        completed_tool_call_ids,
    }
}

fn fence_reason(fences: ContinuationFences) -> Option<ContinuationReason> {
    for (value, reason) in [
        (
            fences.has_unverified_hold,
            ContinuationReason::UnverifiedWorkerHold,
        ),
        (fences.user_stopped, ContinuationReason::UserStopped),
        (fences.pending_wait, ContinuationReason::PendingWait),
        (
            fences.followup_started,
            ContinuationReason::FollowupAlreadyStarted,
        ),
    ] {
        if value == Some(true) {
            return Some(reason);
        }
    }
    if [
        fences.has_unverified_hold,
        fences.user_stopped,
        fences.pending_wait,
        fences.followup_started,
    ]
    .iter()
    .any(Option::is_none)
    {
        return Some(ContinuationReason::FenceUnreadable);
    }
    None
}

fn answer_step_reason(row: &StoredTurnRow<'_>) -> ContinuationReason {
    if row.display_kind.is_none() && !row.message.content.trim().is_empty() {
        ContinuationReason::AlreadyAnswered
    } else {
        ContinuationReason::FollowupAlreadyStarted
    }
}

/// Evaluate whether a stored turn can safely end with an answer-only step.
///
/// The rows must start with the turn's user message and be exactly as stored, not a
/// repaired replay. Every tool round must be serial, uniquely identified, paired with
/// a matching finished tool result, and followed by no post-tool assistant row.
pub fn evaluate_safe_continuation(
    rows: &[StoredTurnRow<'_>],
    fences: &ContinuationFences,
) -> SafeContinuationVerdict {
    if let Some(reason) = fence_reason(*fences) {
        return verdict(reason, Vec::new());
    }
    if rows
        .first()
        .is_none_or(|row| row.message.role != Role::User)
    {
        return verdict(ContinuationReason::MissingTurnAnchor, Vec::new());
    }

    let mut awaiting: Option<&str> = None;
    let mut completed = Vec::new();
    for row in &rows[1..] {
        let message = row.message;
        match message.role {
            Role::User => {
                if !is_machinery_display_kind(row.display_kind) {
                    return verdict(ContinuationReason::UnexpectedUserRow, completed);
                }
            }
            Role::Assistant => {
                if row.finish_reason == Some("interrupted") || row.interrupted {
                    return verdict(ContinuationReason::UserStopped, completed);
                }
                if awaiting.is_some() {
                    return verdict(ContinuationReason::UnansweredToolCall, completed);
                }
                if message.tool_calls.is_empty() {
                    return verdict(answer_step_reason(row), completed);
                }
                if message.tool_calls.len() != 1 {
                    return verdict(ContinuationReason::ParallelToolRound, completed);
                }
                let Some(call) = message.tool_calls.first() else {
                    return verdict(ContinuationReason::ParallelToolRound, completed);
                };
                let call_id = call.id.trim();
                if call_id.is_empty() || completed.iter().any(|done| done == call_id) {
                    return verdict(ContinuationReason::UnidentifiedToolCall, completed);
                }
                awaiting = Some(call_id);
            }
            Role::Tool => {
                let tool_call_id = message.tool_call_id.as_deref().map_or("", str::trim);
                if awaiting != Some(tool_call_id) {
                    return verdict(ContinuationReason::UnmatchedToolResult, completed);
                }
                if is_unfinished_stored_turn_result(row) {
                    return verdict(ContinuationReason::UnverifiedToolResult, completed);
                }
                let Some(call_id) = awaiting else {
                    return verdict(ContinuationReason::UnmatchedToolResult, completed);
                };
                completed.push(call_id.to_owned());
                awaiting = None;
            }
            Role::System => {
                return verdict(ContinuationReason::UnexpectedMessageRole, completed);
            }
        }
    }
    if awaiting.is_some() {
        return verdict(ContinuationReason::UnansweredToolCall, completed);
    }
    if completed.is_empty() {
        return verdict(ContinuationReason::NoVerifiedToolResult, completed);
    }
    verdict(ContinuationReason::Eligible, completed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolCall;

    fn clear_fences() -> ContinuationFences {
        ContinuationFences {
            has_unverified_hold: Some(false),
            user_stopped: Some(false),
            pending_wait: Some(false),
            followup_started: Some(false),
        }
    }

    fn call(id: &str) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: "terminal".to_owned(),
            arguments: serde_json::json!({}),
        }
    }

    fn assistant_call(id: &str) -> Message {
        Message::assistant("", None, vec![call(id)])
    }

    fn serial_turn() -> Vec<Message> {
        vec![
            Message::user("append once"),
            assistant_call("c1"),
            Message::tool_result("c1", "terminal", "APPENDED:M1"),
        ]
    }

    fn rows(messages: &[Message]) -> Vec<StoredTurnRow<'_>> {
        messages.iter().map(StoredTurnRow::from).collect()
    }

    fn evaluate(messages: &[Message]) -> SafeContinuationVerdict {
        evaluate_safe_continuation(&rows(messages), &clear_fences())
    }

    #[test]
    fn all_seventeen_reason_wire_strings_are_exact() {
        let cases = [
            (
                ContinuationReason::Eligible,
                "verified_post_tool_answer_only",
            ),
            (ContinuationReason::FenceUnreadable, "fence_unreadable"),
            (
                ContinuationReason::UnverifiedWorkerHold,
                "unverified_worker_hold",
            ),
            (ContinuationReason::UserStopped, "user_stopped"),
            (ContinuationReason::PendingWait, "pending_wait"),
            (
                ContinuationReason::FollowupAlreadyStarted,
                "followup_already_started",
            ),
            (ContinuationReason::MissingTurnAnchor, "missing_turn_anchor"),
            (ContinuationReason::MalformedRow, "malformed_row"),
            (ContinuationReason::UnexpectedUserRow, "unexpected_user_row"),
            (
                ContinuationReason::UnexpectedMessageRole,
                "unexpected_message_role",
            ),
            (ContinuationReason::AlreadyAnswered, "already_answered"),
            (ContinuationReason::ParallelToolRound, "parallel_tool_round"),
            (
                ContinuationReason::UnidentifiedToolCall,
                "unidentified_tool_call",
            ),
            (
                ContinuationReason::UnansweredToolCall,
                "unanswered_tool_call",
            ),
            (
                ContinuationReason::UnmatchedToolResult,
                "unmatched_tool_result",
            ),
            (
                ContinuationReason::UnverifiedToolResult,
                "unverified_tool_result",
            ),
            (
                ContinuationReason::NoVerifiedToolResult,
                "no_verified_tool_result",
            ),
        ];
        for (reason, wire) in cases {
            assert_eq!(reason.as_str(), wire);
            assert_ne!(reason.as_str(), "");
        }
    }

    #[test]
    fn finished_serial_turns_are_eligible_with_ordered_ids() {
        let messages = serial_turn();
        let verdict = evaluate(&messages);
        assert!(verdict.eligible);
        assert_eq!(verdict.reason, ContinuationReason::Eligible);
        assert_eq!(verdict.completed_tool_call_ids, ["c1"]);

        let mut serial = serial_turn();
        serial.extend([
            Message::user("background job finished"),
            assistant_call("c2"),
            Message::tool_result("c2", "terminal", "second step"),
        ]);
        let mut decorated = rows(&serial);
        decorated[3] = decorated[3].with_display_kind("process_complete");
        decorated[5] = decorated[5].with_effect_disposition("none");
        let verdict = evaluate_safe_continuation(&decorated, &clear_fences());
        assert!(verdict.eligible);
        assert_eq!(verdict.completed_tool_call_ids, ["c1", "c2"]);
    }

    #[test]
    fn machinery_rows_are_skipped_but_other_user_rows_refuse() {
        let mut messages = serial_turn();
        messages.push(Message::user("background job finished"));
        let mut rows = rows(&messages);
        for kind in [
            "internal_notification",
            "process_complete",
            "async_delegation_complete",
        ] {
            rows[3] = StoredTurnRow::from(&messages[3]).with_display_kind(kind);
            assert!(evaluate_safe_continuation(&rows, &clear_fences()).eligible);
        }
        rows[3] = StoredTurnRow::from(&messages[3]).with_display_kind("steer");
        assert_eq!(
            evaluate_safe_continuation(&rows, &clear_fences()).reason,
            ContinuationReason::UnexpectedUserRow
        );
    }

    #[test]
    fn each_set_or_unreadable_fence_refuses_before_scanning() {
        let empty_rows = Vec::new();
        for (index, reason) in [
            ContinuationReason::UnverifiedWorkerHold,
            ContinuationReason::UserStopped,
            ContinuationReason::PendingWait,
            ContinuationReason::FollowupAlreadyStarted,
        ]
        .into_iter()
        .enumerate()
        {
            let mut fences = clear_fences();
            let values = [
                &mut fences.has_unverified_hold,
                &mut fences.user_stopped,
                &mut fences.pending_wait,
                &mut fences.followup_started,
            ];
            *values[index] = Some(true);
            let verdict = evaluate_safe_continuation(&empty_rows, &fences);
            assert!(!verdict.eligible);
            assert_eq!(verdict.reason, reason);
            assert_eq!(verdict.completed_tool_call_ids, Vec::<String>::new());

            let mut fences = clear_fences();
            let values = [
                &mut fences.has_unverified_hold,
                &mut fences.user_stopped,
                &mut fences.pending_wait,
                &mut fences.followup_started,
            ];
            *values[index] = None;
            assert_eq!(
                evaluate_safe_continuation(&rows(&serial_turn()), &fences).reason,
                ContinuationReason::FenceUnreadable
            );
        }
    }

    #[test]
    fn true_fences_precede_unreadable_ones_in_upstream_order() {
        let fences = ContinuationFences {
            has_unverified_hold: None,
            user_stopped: Some(true),
            pending_wait: None,
            followup_started: Some(true),
        };
        assert_eq!(
            evaluate_safe_continuation(&[], &fences).reason,
            ContinuationReason::UserStopped
        );
        let fences = ContinuationFences {
            has_unverified_hold: Some(true),
            user_stopped: Some(true),
            pending_wait: Some(true),
            followup_started: Some(true),
        };
        assert_eq!(
            evaluate_safe_continuation(&[], &fences).reason,
            ContinuationReason::UnverifiedWorkerHold
        );
    }

    #[test]
    fn turn_anchor_and_finished_tool_result_are_required() {
        assert_eq!(evaluate(&[]).reason, ContinuationReason::MissingTurnAnchor);
        assert_eq!(
            evaluate(&[Message::assistant("not an anchor", None, Vec::new())]).reason,
            ContinuationReason::MissingTurnAnchor
        );
        assert_eq!(
            evaluate(&[Message::user("hello")]).reason,
            ContinuationReason::NoVerifiedToolResult
        );
        assert_eq!(
            evaluate(&[Message::user("hello"), assistant_call("c1")]).reason,
            ContinuationReason::UnansweredToolCall
        );
    }

    #[test]
    fn parallel_empty_and_repeated_calls_fail_closed() {
        let parallel = vec![
            Message::user("run two"),
            Message::assistant("", None, vec![call("c1"), call("c2")]),
            Message::tool_result("c1", "terminal", "first"),
            Message::tool_result("c2", "terminal", "second"),
        ];
        assert_eq!(
            evaluate(&parallel).reason,
            ContinuationReason::ParallelToolRound
        );

        let empty = vec![
            Message::user("call"),
            assistant_call("   "),
            Message::tool_result("   ", "terminal", "done"),
        ];
        assert_eq!(
            evaluate(&empty).reason,
            ContinuationReason::UnidentifiedToolCall
        );

        let repeated = vec![
            Message::user("call"),
            assistant_call("c1"),
            Message::tool_result("c1", "terminal", "done"),
            assistant_call("c1"),
            Message::tool_result("c1", "terminal", "done"),
        ];
        let verdict = evaluate(&repeated);
        assert_eq!(verdict.reason, ContinuationReason::UnidentifiedToolCall);
        assert_eq!(verdict.completed_tool_call_ids, ["c1"]);
    }

    #[test]
    fn unmatched_results_and_calls_during_an_open_round_refuse() {
        let mismatched = vec![
            Message::user("call"),
            assistant_call("c1"),
            Message::tool_result("wrong", "terminal", "done"),
        ];
        assert_eq!(
            evaluate(&mismatched).reason,
            ContinuationReason::UnmatchedToolResult
        );

        let unpaired_tool = vec![
            Message::user("call"),
            Message::tool_result("c1", "terminal", "done"),
        ];
        assert_eq!(
            evaluate(&unpaired_tool).reason,
            ContinuationReason::UnmatchedToolResult
        );

        let nested_call = vec![
            Message::user("call"),
            assistant_call("c1"),
            assistant_call("c2"),
            Message::tool_result("c2", "terminal", "done"),
        ];
        assert_eq!(
            evaluate(&nested_call).reason,
            ContinuationReason::UnansweredToolCall
        );
    }

    #[test]
    fn assistant_rows_after_tools_distinguish_answered_from_followup() {
        let mut messages = serial_turn();
        messages.push(Message::assistant("Done!", None, Vec::new()));
        assert_eq!(
            evaluate(&messages).reason,
            ContinuationReason::AlreadyAnswered
        );

        let mut hidden = rows(&messages);
        hidden[3] = hidden[3].with_display_kind("hidden");
        assert_eq!(
            evaluate_safe_continuation(&hidden, &clear_fences()).reason,
            ContinuationReason::FollowupAlreadyStarted
        );

        let mut placeholder = serial_turn();
        placeholder.push(Message::assistant("", None, Vec::new()));
        assert_eq!(
            evaluate(&placeholder).reason,
            ContinuationReason::FollowupAlreadyStarted
        );
    }

    #[test]
    fn either_form_of_stored_stop_mark_refuses() {
        let messages = {
            let mut messages = serial_turn();
            messages.push(Message::assistant("Partial reply", None, Vec::new()));
            messages
        };
        let mut finish_reason = rows(&messages);
        finish_reason[3] = finish_reason[3].with_finish_reason("interrupted");
        assert_eq!(
            evaluate_safe_continuation(&finish_reason, &clear_fences()).reason,
            ContinuationReason::UserStopped
        );

        let mut metadata = rows(&messages);
        metadata[3] = metadata[3].with_interrupted(true);
        assert_eq!(
            evaluate_safe_continuation(&metadata, &clear_fences()).reason,
            ContinuationReason::UserStopped
        );
    }

    #[test]
    fn cancelled_and_unknown_effect_results_refuse_without_completed_ids() {
        for result in [
            "Turn cancelled before tool execution completed.",
            "[Tool execution cancelled — terminal was abandoned]",
            "partial\n[Command interrupted]",
            "{\"output\":\"partial\\n[execution interrupted]\",\"exit_code\":130}",
        ] {
            let messages = vec![
                Message::user("call"),
                assistant_call("c1"),
                Message::tool_result("c1", "terminal", result),
            ];
            let verdict = evaluate(&messages);
            assert!(!verdict.eligible);
            assert_eq!(verdict.reason, ContinuationReason::UnverifiedToolResult);
            assert_eq!(verdict.completed_tool_call_ids, Vec::<String>::new());
        }

        let messages = serial_turn();
        let mut rows = rows(&messages);
        rows[2] = rows[2].with_effect_disposition("unknown");
        assert_eq!(
            evaluate_safe_continuation(&rows, &clear_fences()).reason,
            ContinuationReason::UnverifiedToolResult
        );
    }

    #[test]
    fn system_rows_are_not_tool_sequence_rows() {
        let mut messages = serial_turn();
        messages.push(Message::system("note"));
        assert_eq!(
            evaluate(&messages).reason,
            ContinuationReason::UnexpectedMessageRole
        );
    }

    #[test]
    fn utf8_ids_and_tool_outputs_preserve_identity_without_panics() {
        let messages = vec![
            Message::user("東京 🦀"),
            assistant_call(" 调用-é🦀 "),
            Message::tool_result("调用-é🦀", "terminal", "完成\n[Command interrupted]"),
        ];
        let verdict = evaluate(&messages);
        assert_eq!(verdict.reason, ContinuationReason::UnverifiedToolResult);
        assert_eq!(verdict.completed_tool_call_ids, Vec::<String>::new());

        let messages = vec![
            Message::user("東京 🦀"),
            assistant_call(" 调用-é🦀 "),
            Message::tool_result("调用-é🦀", "terminal", "完成 🦀"),
        ];
        let verdict = evaluate(&messages);
        assert!(verdict.eligible);
        assert_eq!(verdict.completed_tool_call_ids, ["调用-é🦀"]);
    }
}
