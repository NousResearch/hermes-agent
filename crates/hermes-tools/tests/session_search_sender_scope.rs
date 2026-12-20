//! `group_sessions.recall_scope: sender`: in a shared group chat, one member's
//! recall never reaches another's sessions.
//!
//! Rust port of upstream `tests/tools/test_session_search_sender_scope.py`:
//! a group caller browsing, searching another session by id, or reading it by
//! id is limited to their own sessions, an operator also recalls their own
//! DMs, subagent/origin-less rows keep the live group scope, and an unreadable
//! config fails closed to the sender scope.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;

use hermes_core::config::{MAX_RECALL_OPERATOR_BYTES, MAX_RECALL_OPERATORS};
use hermes_core::{Message, SessionId, SessionMetadata, TokenUsage};
use hermes_skills::SkillManager;
use hermes_storage::{SessionOrigin, StateStore};
use hermes_terminal::{LocalTerminal, TerminalBackend};
use serde_json::{Value, json};
use tempfile::TempDir;
use time::OffsetDateTime;

use hermes_tools::SessionSearchTool;
use hermes_tools::trait_def::{Tool, ToolContext};

const GROUP_CHAT: &str = "-100777";

/// Seed one session with `user_id` / `chat_id` / `chat_type` origin columns and
/// a searchable message; `parent` links a delegated child to its lineage.
fn seed_session(
    ctx: &ToolContext,
    sid: &str,
    platform: &str,
    user_id: Option<&str>,
    chat_id: Option<&str>,
    chat_type: Option<&str>,
    parent: Option<&str>,
) {
    let now = OffsetDateTime::now_utc();
    ctx.store
        .create_session(&SessionMetadata {
            id: SessionId(sid.to_owned()),
            title: format!("Session {sid}"),
            platform: platform.to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        })
        .unwrap();
    ctx.store
        .set_session_origin(
            &SessionId(sid.to_owned()),
            &SessionOrigin {
                user_id: user_id.map(str::to_owned),
                chat_id: chat_id.map(str::to_owned),
                chat_type: chat_type.map(str::to_owned),
            },
        )
        .unwrap();
    ctx.store
        .append_message(
            &SessionId(sid.to_owned()),
            &Message::user(format!("{sid} private budget figure")),
        )
        .unwrap();
}

fn seed_root(
    ctx: &ToolContext,
    sid: &str,
    platform: &str,
    user_id: Option<&str>,
    chat_id: Option<&str>,
    chat_type: Option<&str>,
) {
    seed_session(ctx, sid, platform, user_id, chat_id, chat_type, None);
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
        session_id: SessionId::generate(),
        secrets: Arc::new(hermes_core::SecretScope::default()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
    }
}

/// A context whose caller session is Bob's live turn in the shared group.
fn group_caller(root: &Path) -> ToolContext {
    let mut ctx = context(root);
    ctx.session_id = SessionId("bob_now".to_owned());
    seed_root(
        &ctx,
        "bob_now",
        "telegram",
        Some("222"),
        Some(GROUP_CHAT),
        Some("group"),
    );
    ctx
}

/// Seed Alice and Bob's group sessions, both DMs, and one anonymous group row.
fn seed_shared_group(ctx: &ToolContext) {
    for (sid, user, chat_id, chat_type) in [
        ("alice_group", Some("111"), Some(GROUP_CHAT), Some("group")),
        ("bob_group", Some("222"), Some(GROUP_CHAT), Some("group")),
        ("anon_group", None, Some(GROUP_CHAT), Some("group")),
        ("alice_dm", Some("111"), Some("111"), Some("dm")),
        ("bob_dm", Some("222"), Some("222"), Some("dm")),
    ] {
        seed_root(ctx, sid, "telegram", user, chat_id, chat_type);
    }
}

fn set_config(root: &Path, text: &str) {
    std::fs::write(root.join("config.yaml"), text).unwrap();
}

async fn search(ctx: &ToolContext, args: Value) -> Value {
    let result = SessionSearchTool::new().execute(args, ctx).await.unwrap();
    serde_json::from_str(&result.output).unwrap()
}

/// Root sessions a browse lists; the tool itself skips the caller's lineage
/// root (it is already in the caller's live context), mirroring upstream.
fn browsed_ids(payload: &Value) -> Vec<String> {
    payload["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|session| session["id"].as_str().unwrap().to_owned())
        .collect()
}

fn sorted(mut ids: Vec<String>) -> Vec<String> {
    ids.sort();
    ids
}

const SENDER: &str = "group_sessions:\n  recall_scope: sender\n";

#[tokio::test]
async fn group_member_recall_is_limited_to_their_own_sessions() {
    let directory = TempDir::new().unwrap();
    let ctx = group_caller(directory.path());
    seed_shared_group(&ctx);

    // Default `shared`: today's behaviour, every seeded session is listed.
    set_config(directory.path(), "");
    let all = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(sorted(browsed_ids(&all)).len(), 5);

    // `sender`: Bob's browse keeps only his own group session.
    set_config(directory.path(), SENDER);
    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&found), vec!["bob_group".to_owned()]);

    // Reading another member's session reads as a miss, not a refusal.
    let read_alice = SessionSearchTool::new()
        .execute(json!({"session_id": "alice_group"}), &ctx)
        .await
        .unwrap();
    assert!(read_alice.is_error);
    assert!(read_alice.output.contains("not found"));

    // Searching inside another member's session reads as a miss too.
    let search_alice = SessionSearchTool::new()
        .execute(
            json!({"session_id": "alice_group", "query": "budget"}),
            &ctx,
        )
        .await
        .unwrap();
    assert!(search_alice.is_error);

    // Bob's own session is still readable and searchable.
    let read_bob = search(&ctx, json!({"session_id": "bob_group"})).await;
    assert_eq!(read_bob["session"]["session_id"], "bob_group");
    let in_bob = search(&ctx, json!({"session_id": "bob_group", "query": "budget"})).await;
    assert_eq!(in_bob["count"], 1);
}

#[tokio::test]
async fn operator_listed_sender_also_recalls_their_own_dms_only() {
    let directory = TempDir::new().unwrap();
    let ctx = group_caller(directory.path());
    seed_shared_group(&ctx);
    set_config(
        directory.path(),
        "group_sessions:\n  recall_scope: sender\n  recall_operators: ['telegram:222']\n",
    );

    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(
        sorted(browsed_ids(&found)),
        vec!["bob_dm".to_owned(), "bob_group".to_owned()]
    );
}

#[tokio::test]
async fn subagent_row_without_chat_type_keeps_the_live_group_scope() {
    // A delegated subagent's (or legacy) session row carries no chat origin of
    // its own; running inside Bob's group turn, its recall stays scoped to the
    // live group caller.
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("subagent_now".to_owned());
    seed_root(
        &ctx,
        "bob_now",
        "telegram",
        Some("222"),
        Some(GROUP_CHAT),
        Some("group"),
    );
    seed_session(
        &ctx,
        "subagent_now",
        "telegram",
        None,
        None,
        None,
        Some("bob_now"),
    );
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);

    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&found), vec!["bob_group".to_owned()]);
}

#[tokio::test]
async fn cli_caller_without_a_group_row_keeps_unlimited_recall() {
    // A CLI/Desktop caller (no chat origin anywhere in its lineage) keeps
    // today's recall.
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("cli_now".to_owned());
    seed_root(&ctx, "cli_now", "cli", None, None, None);
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);

    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(sorted(browsed_ids(&found)).len(), 5);
}

#[tokio::test]
async fn group_caller_with_no_sender_id_admits_nothing() {
    // An anonymous group turn (no stored sender) gets a scope that admits
    // nothing, failing closed.
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("anon_now".to_owned());
    seed_root(
        &ctx,
        "anon_now",
        "telegram",
        None,
        Some(GROUP_CHAT),
        Some("group"),
    );
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);

    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&found), Vec::<String>::new());
}

#[tokio::test]
async fn unparseable_config_does_not_reopen_shared_group_recall() {
    let directory = TempDir::new().unwrap();
    let ctx = group_caller(directory.path());
    seed_shared_group(&ctx);
    set_config(
        directory.path(),
        "group_sessions:\n  recall_scope: sender\n  recall_operators: [unterminated\n",
    );

    // The group caller stays scoped to their own sessions.
    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&found), vec!["bob_group".to_owned()]);

    // A CLI caller keeps today's recall even with the broken config.
    let mut cli = context(directory.path());
    cli.session_id = SessionId("cli_broken".to_owned());
    seed_root(&cli, "cli_broken", "cli", None, None, None);
    seed_shared_group(&cli);
    let cli_found = search(&cli, json!({"limit": 10})).await;
    assert_eq!(sorted(browsed_ids(&cli_found)).len(), 5);
}

#[tokio::test]
async fn shared_scope_and_plain_search_keep_today_s_behavior() {
    // The plain query-only search stays isolated to the current session, and
    // `recall_scope: shared` keeps every session reachable by id.
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("bob_now".to_owned());
    seed_root(
        &ctx,
        "bob_now",
        "telegram",
        Some("222"),
        Some(GROUP_CHAT),
        Some("group"),
    );
    seed_shared_group(&ctx);
    set_config(directory.path(), "");

    let own = search(&ctx, json!({"query": "budget", "limit": 10})).await;
    assert_eq!(own["count"], 1);
    assert_eq!(own["hits"][0]["session_id"], "bob_now");

    let read_alice = search(&ctx, json!({"session_id": "alice_group"})).await;
    assert_eq!(read_alice["session"]["session_id"], "alice_group");
}

async fn assert_recall_fails_closed(ctx: &ToolContext) {
    let own = search(ctx, json!({"query": "budget", "limit": 10})).await;
    assert_eq!(own["count"], 0, "{own}");
    assert!(own["hits"].as_array().unwrap().is_empty(), "{own}");

    let explicit = SessionSearchTool::new()
        .execute(json!({"session_id": "alice_group", "query": "budget"}), ctx)
        .await
        .unwrap();
    assert!(explicit.is_error, "{}", explicit.output);
    assert!(explicit.output.contains("not found"));

    let browsed = search(ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&browsed), Vec::<String>::new());
}

#[tokio::test]
async fn sender_scoped_group_rows_and_mixed_legacy_rows_never_cross_senders() {
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    let alice = "telegram--100-111";
    let bob = "telegram--100-222";
    let mixed = "telegram--100";
    seed_root(
        &ctx,
        alice,
        "telegram",
        Some("111"),
        Some("-100"),
        Some("group"),
    );
    seed_root(
        &ctx,
        bob,
        "telegram",
        Some("222"),
        Some("-100"),
        Some("group"),
    );
    seed_root(
        &ctx,
        mixed,
        "telegram",
        Some("111"),
        Some("-100"),
        Some("group"),
    );
    ctx.store
        .set_session_origin(
            &SessionId(mixed.to_owned()),
            &SessionOrigin {
                user_id: Some("222".to_owned()),
                chat_id: Some("-100".to_owned()),
                chat_type: Some("group".to_owned()),
            },
        )
        .unwrap();
    assert_eq!(
        ctx.store
            .get_session_origin(&SessionId(mixed.to_owned()))
            .unwrap()
            .and_then(|origin| origin.user_id),
        Some(String::new())
    );
    set_config(directory.path(), SENDER);

    ctx.session_id = SessionId(alice.to_owned());
    let own_alice = search(&ctx, json!({"query": "budget"})).await;
    assert_eq!(own_alice["count"], 1);
    assert_eq!(own_alice["hits"][0]["session_id"], alice);
    let bob_for_alice = SessionSearchTool::new()
        .execute(json!({"session_id": bob, "query": "budget"}), &ctx)
        .await
        .unwrap();
    assert!(bob_for_alice.is_error);

    ctx.session_id = SessionId(bob.to_owned());
    let own_bob = search(&ctx, json!({"query": "budget"})).await;
    assert_eq!(own_bob["count"], 1);
    assert_eq!(own_bob["hits"][0]["session_id"], bob);
    let alice_for_bob = SessionSearchTool::new()
        .execute(json!({"session_id": alice, "query": "budget"}), &ctx)
        .await
        .unwrap();
    assert!(alice_for_bob.is_error);

    // A legacy row whose two senders would share history is denied entirely.
    ctx.session_id = SessionId(mixed.to_owned());
    let mixed_hits = search(&ctx, json!({"query": "budget"})).await;
    assert_eq!(mixed_hits["count"], 0);
}

#[tokio::test]
async fn dm_caller_recall_is_limited_to_their_own_platform_and_dms() {
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("bob_dm_now".to_owned());
    seed_root(
        &ctx,
        "bob_dm_now",
        "telegram",
        Some("222"),
        Some("222"),
        Some("dm"),
    );
    seed_root(
        &ctx,
        "bob_other_dm",
        "telegram",
        Some("222"),
        Some("D-other"),
        Some("dm"),
    );
    seed_root(
        &ctx,
        "slack_bob_dm",
        "slack",
        Some("222"),
        Some("D222"),
        Some("dm"),
    );
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);

    let found = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(
        sorted(browsed_ids(&found)),
        vec!["bob_dm".to_owned(), "bob_other_dm".to_owned()]
    );
    let own = search(&ctx, json!({"query": "budget"})).await;
    assert_eq!(own["count"], 1);
    let other_dm = search(
        &ctx,
        json!({"session_id": "bob_other_dm", "query": "budget"}),
    )
    .await;
    assert_eq!(other_dm["count"], 1);
    for session_id in ["bob_group", "alice_dm", "slack_bob_dm"] {
        let denied = SessionSearchTool::new()
            .execute(json!({"session_id": session_id, "query": "budget"}), &ctx)
            .await
            .unwrap();
        assert!(denied.is_error, "DM caller reached {session_id}");
    }
}

#[tokio::test]
async fn cyclic_origin_lineage_fails_closed() {
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("cycle_a".to_owned());
    seed_session(
        &ctx,
        "cycle_a",
        "telegram",
        None,
        None,
        None,
        Some("cycle_b"),
    );
    seed_session(
        &ctx,
        "cycle_b",
        "telegram",
        None,
        None,
        None,
        Some("cycle_a"),
    );
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);
    assert_recall_fails_closed(&ctx).await;
}

#[tokio::test]
async fn parent_walk_hop_exhaustion_fails_closed() {
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("hop_0".to_owned());
    for index in (0..=64_usize).rev() {
        let session_id = format!("hop_{index}");
        let parent = (index < 64).then(|| format!("hop_{}", index + 1));
        seed_session(
            &ctx,
            &session_id,
            "telegram",
            None,
            None,
            None,
            parent.as_deref(),
        );
    }
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);
    assert_recall_fails_closed(&ctx).await;
}

#[tokio::test]
async fn missing_origin_or_missing_ancestor_fails_closed() {
    for (session_id, chat_type) in [("missing_kind", None), ("missing_sender", Some("group"))] {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        ctx.session_id = SessionId(session_id.to_owned());
        seed_root(&ctx, session_id, "slack", None, Some("C123"), chat_type);
        seed_shared_group(&ctx);
        set_config(directory.path(), SENDER);
        assert_recall_fails_closed(&ctx).await;
    }

    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    ctx.session_id = SessionId("orphan".to_owned());
    seed_session(
        &ctx,
        "orphan",
        "telegram",
        None,
        None,
        None,
        Some("missing_parent"),
    );
    seed_shared_group(&ctx);
    set_config(directory.path(), SENDER);
    assert_recall_fails_closed(&ctx).await;
}

#[tokio::test]
async fn excessive_recall_operator_configuration_disables_dm_operator_recall() {
    let directory = TempDir::new().unwrap();
    let ctx = group_caller(directory.path());
    seed_shared_group(&ctx);

    let operators = std::iter::once("'telegram:222'".to_owned())
        .chain((0..MAX_RECALL_OPERATORS).map(|index| format!("'telegram:other-{index}'")))
        .collect::<Vec<_>>()
        .join(", ");
    set_config(
        directory.path(),
        &format!("group_sessions:\n  recall_scope: sender\n  recall_operators: [{operators}]\n"),
    );
    let count_limited = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&count_limited), vec!["bob_group".to_owned()]);

    let oversized = "x".repeat(MAX_RECALL_OPERATOR_BYTES + 1);
    set_config(
        directory.path(),
        &format!(
            "group_sessions:\n  recall_scope: sender\n  recall_operators: ['telegram:222', '{oversized}']\n"
        ),
    );
    let byte_limited = search(&ctx, json!({"limit": 10})).await;
    assert_eq!(browsed_ids(&byte_limited), vec!["bob_group".to_owned()]);
}
