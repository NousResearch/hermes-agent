//! Shared-chat privacy gating for account-facing gateway slash commands.
//!
//! Rust port of upstream `gateway/slash_access.py`'s `is_private_chat` plus the
//! `_AccountView` / `_private_account_usage_on` / `_is_private_owner_chat`
//! chain from `gateway/slash_commands_status.py`: when
//! `privacy.private_account_usage` is opted in, account plan, spend, credits,
//! and rate limits go only to the owner in a private chat; anywhere else the
//! command replies with a direct-message pointer and fetches nothing. A config
//! that cannot be read fails CLOSED (the setting reads as on), so a broken
//! config never exposes account detail in a shared chat.

#![forbid(unsafe_code)]

use std::path::Path;

use hermes_core::HermesConfig;

/// Platforms whose `dm` chat is not one person's: an ntfy topic, a Raft
/// channel, an A2A context anyone holding the peer token can join. A reply
/// there is published, not delivered.
pub const BROADCAST_DM_PLATFORMS: [&str; 3] = ["ntfy", "raft", "a2a"];

/// How much account detail a slash-command reply may carry under
/// `privacy.private_account_usage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccountUsageView {
    /// Setting off: everything, as before.
    Open,
    /// Setting on, owner's private chat: everything, missing data said so.
    Owner,
    /// Setting on, anywhere else: session stats only plus a DM invite.
    Withheld,
}

/// Whether a reply to this chat reaches one person only: a direct chat with a
/// chat id on a platform whose `dm` really is one-to-one.
///
/// A chat keyed `dm` that is actually shared (a Slack group DM) and a broadcast
/// platform's topic chat are not private.
#[must_use]
pub fn is_private_chat(
    platform: &str,
    chat_type: Option<&str>,
    chat_id: Option<&str>,
    shared_session: bool,
) -> bool {
    let chat_type = chat_type.map(str::trim).filter(|value| !value.is_empty());
    if !matches!(chat_type, Some("dm" | "private")) || shared_session {
        return false;
    }
    let chat_id = chat_id
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    chat_id && !BROADCAST_DM_PLATFORMS.contains(&platform.trim().to_ascii_lowercase().as_str())
}

/// Read the live `privacy.private_account_usage` setting from the config at
/// `path`.
///
/// Returns `None` when the config cannot be read (unreadable, unparseable,
/// oversized, or a swapped file): the caller must treat that as the setting
/// being on, failing closed. A missing file or absent key is the default
/// (off), matching upstream.
#[must_use]
pub fn private_account_usage_setting(config_path: &Path) -> Option<bool> {
    HermesConfig::load(config_path)
        .ok()
        .map(|config| config.privacy.private_account_usage)
}

/// Whether a private-chat sender is explicitly allowed to see owner account
/// details. A configured admin allowlist is authoritative; without one, only a
/// statically allowed sender qualifies. Pairing alone never does. An absent or
/// unreadable config fails closed.
#[must_use]
pub fn is_private_owner_sender(
    config_path: Option<&Path>,
    platform: &str,
    sender_id: &str,
    statically_allowed: bool,
) -> bool {
    let Some(config_path) = config_path else {
        return false;
    };
    let Ok(config) = HermesConfig::load(config_path) else {
        return false;
    };
    let admins = &config.gateway.allow_admin_from;
    if admins.is_empty() {
        return statically_allowed;
    }
    let sender_id = sender_id.trim();
    if sender_id.is_empty() {
        return false;
    }
    let qualified_sender = format!("{}:{sender_id}", platform.trim());
    admins.iter().any(|admin| {
        let admin = admin.trim();
        admin == sender_id || admin == qualified_sender
    })
}

/// How much account detail a reply to this chat may carry.
///
/// `private_account_usage` is the live `privacy.private_account_usage` value:
/// `None` means the config could not be read and fails closed (on), so a
/// broken config never exposes account detail in a shared chat.
#[must_use]
pub fn account_usage_view(
    private_account_usage: Option<bool>,
    is_private_owner_chat: bool,
) -> AccountUsageView {
    let opted_in = private_account_usage.unwrap_or(true);
    if !opted_in {
        AccountUsageView::Open
    } else if is_private_owner_chat {
        AccountUsageView::Owner
    } else {
        AccountUsageView::Withheld
    }
}

/// The direct-message pointer sent when account detail is withheld
/// (upstream locale `gateway.usage.private_only`).
#[must_use]
pub fn private_account_only_pointer(command: &str) -> String {
    format!(
        "Account usage (plan, spend and resets) is shown only to the owner in a private chat. \
         Send {command} to me in a direct message to see it."
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn is_private_chat_requires_a_one_to_one_chat_with_an_id() {
        // A direct chat with a chat id on a one-to-one platform.
        assert!(is_private_chat(
            "telegram",
            Some("private"),
            Some("-100"),
            false
        ));
        assert!(is_private_chat("slack", Some("dm"), Some("D123"), false));
        // Group chats and missing chat ids are not private.
        assert!(!is_private_chat(
            "telegram",
            Some("group"),
            Some("-100"),
            false
        ));
        assert!(!is_private_chat(
            "telegram",
            Some("supergroup"),
            Some("-100"),
            false
        ));
        assert!(!is_private_chat("telegram", Some("private"), None, false));
        assert!(!is_private_chat(
            "telegram",
            Some("private"),
            Some("  "),
            false
        ));
        assert!(!is_private_chat("telegram", None, Some("-100"), false));
        // A shared session keyed `dm` (a Slack group DM) is not private.
        assert!(!is_private_chat("slack", Some("dm"), Some("D123"), true));
        // A broadcast platform's topic chat publishes rather than delivers.
        assert!(!is_private_chat(
            "ntfy",
            Some("private"),
            Some("topic"),
            false
        ));
        assert!(!is_private_chat("raft", Some("dm"), Some("chan"), false));
        assert!(!is_private_chat("a2a", Some("dm"), Some("ctx"), false));
    }

    #[test]
    fn account_usage_view_withholds_outside_a_private_owner_chat() {
        use AccountUsageView::{Open, Owner, Withheld};

        // Setting off: everything, as before.
        assert_eq!(account_usage_view(Some(false), false), Open);
        assert_eq!(account_usage_view(Some(false), true), Open);
        // Setting on: the owner's private chat sees detail, anywhere else is
        // withheld.
        assert_eq!(account_usage_view(Some(true), true), Owner);
        assert_eq!(account_usage_view(Some(true), false), Withheld);
        // An unreadable config fails closed: the setting reads as on.
        assert_eq!(account_usage_view(None, true), Owner);
        assert_eq!(account_usage_view(None, false), Withheld);
    }

    #[test]
    fn private_account_usage_setting_reads_the_live_config_fail_closed() {
        let directory = tempfile::tempdir().unwrap();
        let path: PathBuf = directory.path().join("config.yaml");

        // A missing file is the default: off.
        assert_eq!(private_account_usage_setting(&path), Some(false));

        // An absent key inside a config is off.
        std::fs::write(&path, "model: gpt-4o\n").unwrap();
        assert_eq!(private_account_usage_setting(&path), Some(false));

        // The opted-in setting reads as on.
        std::fs::write(
            &path,
            "privacy:\n  redact_pii: true\n  private_account_usage: true\n",
        )
        .unwrap();
        assert_eq!(private_account_usage_setting(&path), Some(true));

        // An unparseable config fails closed (None = on).
        std::fs::write(&path, "privacy: [unterminated\n").unwrap();
        assert_eq!(private_account_usage_setting(&path), None);
        std::fs::write(&path, "- not a mapping\n").unwrap();
        assert_eq!(private_account_usage_setting(&path), None);

        // A non-boolean value is rejected by the typed config, failing closed.
        std::fs::write(&path, "privacy:\n  private_account_usage: \"false\"\n").unwrap();
        assert_eq!(private_account_usage_setting(&path), None);
    }

    #[test]
    fn owner_access_requires_admin_or_an_explicit_static_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("config.yaml");
        std::fs::write(
            &path,
            "gateway:\n  allow_admin_from: ['42', 'telegram:43']\n",
        )
        .unwrap();

        // Non-admin static members and unrelated qualified IDs are not owners.
        assert!(!is_private_owner_sender(
            Some(&path),
            "telegram",
            "99",
            true
        ));
        // Bare and platform-qualified admin entries both match.
        assert!(is_private_owner_sender(
            Some(&path),
            "telegram",
            "42",
            false
        ));
        assert!(is_private_owner_sender(Some(&path), "telegram", "43", true));
        assert!(!is_private_owner_sender(Some(&path), "slack", "43", true));

        // With no admins configured, static membership is the only fallback.
        std::fs::write(&path, "gateway:\n  allow_admin_from: []\n").unwrap();
        assert!(is_private_owner_sender(Some(&path), "telegram", "42", true));
        assert!(!is_private_owner_sender(
            Some(&path),
            "telegram",
            "42",
            false
        ));

        // Pairing-only and broken configurations never imply ownership.
        assert!(!is_private_owner_sender(None, "telegram", "42", true));
        std::fs::write(&path, "gateway: [unterminated\n").unwrap();
        assert!(!is_private_owner_sender(
            Some(&path),
            "telegram",
            "42",
            true
        ));
    }

    #[test]
    fn private_account_only_pointer_names_the_command() {
        let pointer = private_account_only_pointer("/topup");
        assert!(pointer.contains("/topup"));
        assert!(pointer.contains("direct message"));
    }
}
