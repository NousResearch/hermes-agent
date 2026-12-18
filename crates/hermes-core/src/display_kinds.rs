//! Persisted user-row display kinds that mark producer bookkeeping rather than human input.

#![forbid(unsafe_code)]

/// Display kind for a self-injected internal notification turn.
pub const INTERNAL_NOTIFICATION_DISPLAY_KIND: &str = "internal_notification";

/// Display kinds for asynchronous producer completion notices.
pub const PRODUCER_NOTICE_DISPLAY_KINDS: [&str; 2] =
    ["process_complete", "async_delegation_complete"];

/// Every persisted display kind treated as producer bookkeeping.
pub const MACHINERY_DISPLAY_KINDS: [&str; 3] = [
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    "process_complete",
    "async_delegation_complete",
];

/// Return whether a row's display kind identifies producer bookkeeping.
pub fn is_machinery_display_kind(kind: Option<&str>) -> bool {
    kind.is_some_and(|kind| MACHINERY_DISPLAY_KINDS.contains(&kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machinery_kinds_match_the_wire_contract() {
        assert_eq!(INTERNAL_NOTIFICATION_DISPLAY_KIND, "internal_notification");
        assert_ne!(INTERNAL_NOTIFICATION_DISPLAY_KIND, "");
        assert_eq!(
            PRODUCER_NOTICE_DISPLAY_KINDS,
            ["process_complete", "async_delegation_complete"]
        );
        assert_eq!(
            MACHINERY_DISPLAY_KINDS,
            [
                "internal_notification",
                "process_complete",
                "async_delegation_complete"
            ]
        );
    }

    #[test]
    fn only_known_machinery_kinds_are_recognized() {
        for kind in MACHINERY_DISPLAY_KINDS {
            assert!(is_machinery_display_kind(Some(kind)));
        }
        for kind in [None, Some(""), Some("hidden"), Some("PROCESS_COMPLETE")] {
            assert!(!is_machinery_display_kind(kind));
        }
    }
}
