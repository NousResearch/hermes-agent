# Hermes upstream parity matrix

**Baseline:** `NousResearch/hermes-agent@2c772fda0270`, tracked by PR `#172721`.

This is a row-weighted bootstrap inventory, not a claim of complete behavioral equivalence. `verified` means the implementation and in-tree regression coverage are backed by the PR's recorded passing Rust checks; `ported` means the implementation or shared assets exist without a specific passing test/build record cited for that row; `diverged` marks an intentional contract difference; `todo` marks remaining work. No checks were rerun while creating this matrix.

- **Status counts (39 rows):** 23 `verified`, 4 `ported`, 2 `diverged`, 10 `todo`.
- **Implemented-row parity:** `(verified + ported) / total = (23 + 4) / 39 = 69.23%`; the `chat -q` alias is implemented headless-only and counted under `diverged` rather than `verified` because of the upstream TTY-seeding difference.
- **Test-verified coverage:** `verified / total = 23 / 39 = 58.97%`.
- **Recorded Rust evidence:** PR `#172721` reports `cargo fmt` and locked Clippy with `-D warnings` passing, `cargo test --locked` passing, `hermes` 116/116 binary unit tests, `hermes-gateway` 241/241 unit tests plus 1/1 doc-test, and a workspace total of `1,874 passed, 0 failed, 1 ignored`. “PR Rust tests” below refers to that record, not a fresh execution.

| Upstream feature | Rust location | Status | Test / evidence |
|---|---|---|---|
| Unified CLI and headless single-turn runtime | `src/main.rs`; `src/commands.rs`; `src/commands_extra.rs` | verified | PR Rust tests; `hermes` 116/116. Global `--prompt` already provides the headless-turn counterpart; the `chat -q` spelling remains the diverged row below. |
| Profiles, configuration, canonical types, context assembly, i18n catalog | `crates/hermes-core` | verified | PR Rust tests; crate-local home/config/context/i18n coverage. `HermesHome`, `SecretScope`, and deterministic context assembly are documented in `README.md`. |
| Approvals, path confinement, SSRF, pairing, redaction | `crates/hermes-security` | verified | PR Rust tests; `PathPolicy`, IPv4/IPv6 SSRF, HMAC pairing, and `Redactor` regression coverage. |
| SQLite sessions, transcripts, memory, FTS5, compaction, backups | `crates/hermes-storage` | verified | PR Rust tests; WAL, `synchronous=FULL`, FTS5, transactional compaction, and atomic `VACUUM INTO` are present. Damaged-WAL quarantine is a separate `todo` row, not implied verified. |
| OpenAI-compatible and Anthropic providers, SSE, routing | `crates/hermes-providers` | verified | PR Rust tests; streaming, prompt caching, credential rotation, fragmented tool calls, and failure-classification coverage. |
| Skill parsing, discovery, catalog, learning | `crates/hermes-skills` | verified | PR Rust tests; frontmatter, multi-root discovery, symlink refusal, and content-addressing coverage. |
| Local/Docker/SSH/Kubernetes execution and background processes | `crates/hermes-terminal` | verified | PR Rust tests; bounded output, timeout termination, environment filtering, and backend-adapter coverage. |
| Native tools and MCP HTTP/stdio adapters | `crates/hermes-tools` | verified | PR Rust tests; 15 core native tools in this crate, 23 tools after composition with browser/media/sandbox/ecosystem tools; SHA-256 descriptor pinning and SSRF boundaries. |
| Turn engine, prompt stability, compression, delegation | `crates/hermes-agent` | verified | PR Rust tests; byte-stable index-0 prompt, strict role alternation, tools-disabled grace turn, and depth-capped subagents. |
| Persistent cron and natural-language schedules | `crates/hermes-cron` | verified | PR Rust tests; bounded execution, missed-run policy, redacted summaries, and shutdown coverage. |
| OpenAI HTTP, WebSocket JSON-RPC, webhooks, ACP, SPA serving | `crates/hermes-gateway` | verified | PR Rust tests: 241/241 unit tests plus 1/1 doc-test; covers auth, cancellation, webhooks, ACP, headers, and dashboard API surfaces. |
| Ratatui terminal UI | `crates/hermes-tui` | verified | PR Rust tests; `TestBackend` snapshot coverage, four themes, `NO_COLOR`, and panic-safe terminal restoration. |
| Browser/CDP control and computer use | `crates/hermes-browser` | verified | PR Rust tests; session tabs, URL policy, coordinate bounds, CDP frame cap, and preview redaction. External `browser_exec` daemon parity remains a separate `todo` row. |
| TTS/STT, VAD/wake word, image/video generation | `crates/hermes-media` | verified | PR Rust tests; media sniffing, bounded downloads, argv-only CLI transports, and redirect-disabled SSRF-guarded clients. Telegram inbound voice routing remains a separate `todo` row. |
| Code execution and Modal/Daytona/Vercel sandboxes | `crates/hermes-sandbox` | verified | PR Rust tests; ephemeral confined directories, environment stripping, kill-on-timeout, and DNS-pinned cloud clients. |
| Skills Hub, OAuth, plugins, Kanban, worktrees, evals, updater | `crates/hermes-ecosystem` | verified | PR Rust tests; capability/integrity checks, argv-only Git operations, strict downgrade blocking, and bounded eval coverage. |
| WhatsApp Cloud API, Microsoft Graph/Teams, delivery ledger | `crates/hermes-platforms` | verified | PR Rust tests; constant-time webhook checks, bounded ledger, media sniffing, DNS pinning, and disabled redirects. |
| React web dashboard | `web/` | ported | Dashboard and Vitest/axe-core suites are present (`web/package.json`); the cited PR verification does not record a Web test/build run. This is an independent dashboard, not hosted-service or Electron parity. |
| Hardened OCI packaging | `Containerfile` | ported | Three-stage locked Rust/Web build, pinned images, installed skills/locales/dashboard, and `USER 65532:65532` are present. The current runtime stage is Debian, not distroless; no image build is claimed here. |
| Telegram outbound-only `getUpdates` long polling | `crates/hermes-gateway/src/telegram_poller.rs`; `crates/hermes-gateway/src/adapters.rs` | verified | PR Rust tests include `readyz_reports_telegram_health_and_ready_status`, `telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed`, `telegram_poller_and_gateway_runtime_share_turn_controls`, and streaming/approval tests. No inbound listener is required. |
| `session_rules` fail-closed safe continuation | `crates/hermes-core/src/safe_continuation.rs`; `display_kinds.rs`; `tool_outcomes.rs` | verified | `all_seventeen_reason_wire_strings_are_exact`, fence-precedence, serial-only matching, interruption/unfinished-result, stop-mark, and arbitrary-UTF-8 unit cases; ported without claiming Python replay/spill machinery. |
| Literal, one-line skills/plugins audit output | `src/commands_extra.rs`; `src/tests.rs` | verified | `audit_one_line_escapes_terminal_controls_and_backslashes`, `audit_one_line_escapes_boundaries_and_path_escape_details`, and `skills_hub_audit_human_output_is_one_line_but_json_preserves_findings`; JSON findings remain raw/escaped by serialization. |
| Plugin update activation consent (`install_update`) | `crates/hermes-ecosystem/src/plugins.rs` | verified | `update_keeps_disabled_state_and_requires_explicit_enable`, `update_of_enabled_plugin_stays_enabled`, and `install_update_rejects_renamed_manifest_without_mutating_installed_plugin`; explicit enable re-verifies integrity and preserves provenance. |
| Negative `Content-Length` rejection at the HTTP edge | `crates/hermes-gateway/src/server.rs` | verified | `negative_content_length_is_rejected_at_http_edge` asserts a 200 control response and HTTP 400 for `Content-Length: -1` before handler execution. This does not implement the A2A protocol adapter (a separate `todo` row). |
| Response-size error masking/classification | `crates/hermes-providers/src/failure.rs` | verified | `response_size_errors_do_not_trigger_request_compression`, `request_history_response_caps_still_compress`, and `response_size_mask_is_utf8_safe_and_matches_upstream_boundaries` cover `mask_response_size_phrases` and exclusions. |
| Seventeen base locale catalogs and TUI overlays | `locales/*.yaml`; `crates/hermes-core/src/i18n.rs` | ported | All 17 base YAML catalogs are present, with additional `*.tui.yaml` overlays; shared keys are mirrored resources. The ledger notes no runtime translated-panel render consumer, so full UI localization is not claimed. |
| Bundled `skills/` and `optional-skills/` assets | `skills/`; `optional-skills/` | ported | Shared skill trees and venv-bootstrap manifests are present and mirrored; runtime Python is confined to these trees. Presence is not per-skill end-to-end verification. |
| `session.create` WebSocket parameter contract | `crates/hermes-gateway/src/server.rs:2862-2880` | diverged | Unknown params are silently ignored because only `session_id`/`sessionId` and `model` are read; upstream uses a closed key set. Documented intentional divergence (2026-12-18): real but pre-existing divergence, with no port required by that range. Optional strict validation is a separate `todo` row. |
| Deterministic cross-language golden parity fixtures | Proposed `tests/parity/` harness | todo | Add mocked network/time, fixed seeds, and golden fixtures first; this is the prerequisite for stronger future `verified` claims. No such harness is claimed here. |
| `chat -q` / `--query` CLI alias | `src/main.rs`; `src/commands.rs`; `src/tests.rs` | diverged | Headless-only alias onto the existing global `--prompt` path is implemented and regression-tested with conflict enforcement in both orders and empty/whitespace validation: `parses_chat_query_aliases`, `rejects_global_prompt_with_chat_query`, `parses_chat_query_with_session_and_title`, `chat_query_rejects_empty_and_whitespace_prompts`. Upstream interactive-TTY seeding and `--oneshot`/`-Q` are deferred as a documented intentional divergence (2026-12-18). |
| Optional strict `session.create` validation and `cols`/`gui` aliases | `crates/hermes-gateway/src/server.rs:2862-2880` | todo | Define opt-in strict unknown-key rejection and the `cols`/`gui` alias contract while retaining the accepted lenient default unless strict mode is selected. |
| Slack Socket Mode and interactive plugin actions | `crates/hermes-gateway/src/adapters.rs` | todo | Implement Socket Mode, interactive/action callbacks, plugin acknowledgment, and clicker allowlist. Current support is outbound webhook posting plus inbound `SenderAuth`, not interactive parity. |
| A2A protocol adapter | New adapter beside `crates/hermes-gateway` / `crates/hermes-platforms` | todo | A2A is absent. Add the protocol adapter only with bounded request handling and authentication; the already-verified negative-`Content-Length` edge test is not an A2A implementation. |
| Telegram inbound media cache and voice transcription | `crates/hermes-gateway/src/telegram_poller.rs`; `crates/hermes-media` | todo | Add inbound media download/caching and voice-note transcription/routing. The existing standalone `transcribe` tool does not supply the gateway-side pipeline. |
| `browser_exec` script harness daemon and approval contract | `crates/hermes-browser`; `crates/hermes-agent/src/engine.rs` | todo | Add the external script-execution harness/daemon, workspace binding, and dedicated approval gate if required. Existing `browser` `action=evaluate` already forces per-call approval and one-shot grants over in-process CDP. |
| Damaged-WAL quarantine and detached-result dedupe | `crates/hermes-storage/src/store.rs` | todo | If needed, design quarantine for damaged WAL behind the live `Mutex<Connection>` and detached-result dedupe. Existing WAL/sidecar hardening is not proof that corruption is impossible. |
| Python `pm/` virtual-environment dependency-build manager | No Rust counterpart; adjacent plugin locking is in `crates/hermes-ecosystem/src/plugins.rs` | todo | Intentionally omitted for the zero-Python-runtime goal. Keep low priority with the design decision pending; Rust plugin lockfiles are not `pm/` feature parity. |
| macOS `CuaDriver.app` daemon and systemd manager-environment decoding | `crates/hermes-browser/src/tools.rs`; future OS service integration | todo | OS-specific: add the pinned macOS daemon lifecycle/probe budget and systemd `$'...'`-quoted environment decoder only when those host integrations are requested. Neither exists now. |
| Nous Portal, hosted rooms, free-tier experiments, Electron desktop | Independent `web/` dashboard only; no Portal/hosted-room/Electron counterpart | todo | Low priority and out of scope unless requested. Do not count the independent dashboard or local TUI as hosted-service or Electron contract parity. |

## Script-derived upstream inventory (`2c772fda0270`)

A script pass over `NousResearch/hermes-agent` at `2c772fda0270` extracts `total_inventory_items = 930` upstream symbols, with these exact `category_counts`:

| Category | Items |
|---|---|
| `tools` | 44 |
| `toolsets` | 0 |
| `cli_commands` | 74 |
| `config_keys` | 114 |
| `gateway_methods` | 271 |
| `web_routes` | 318 |
| `prompt_modules` | 22 |
| `error_modules` | 12 |
| `contract_modules` | 25 |
| `platforms` | 50 |

The 39 rows above are a subsystem-level tracking matrix (`23/39` verified = `58.97%`, `27/39` implemented = `69.23%`), not an item-level claim: item-level expansion across the 930 extracted upstream symbols and deterministic `tests/parity/` golden fixtures for them are ongoing work.

## Security-hardening invariants

- **Memory and lint safety:** workspace crates use `#![forbid(unsafe_code)]`; `Cargo.toml` sets `unsafe_code = "forbid"` and enables Clippy `pedantic`, `unwrap_used`, and `expect_used` warnings. The recorded `-D warnings` check makes those lint warnings hard failures.
- **Filesystem and process boundaries:** `PathPolicy` canonicalizes and confines reads/writes and rejects symlink escapes. Media CLI and Git-worktree execution use argument arrays directly; terminal execution passes the caller's command string through a bounded `sh -c` invocation under a cleared, allowlisted environment and process-group kill controls.
- **Network confinement:** outbound policies fail closed by default on private, loopback, link-local, metadata, and mapped/tunneled addresses; DNS resolution is pinned to validated addresses and runtime Reqwest clients use `redirect::Policy::none()`.
- **Secret handling:** `Zeroizing` protects secret scopes, OAuth token sets, platform configuration, and gateway credentials; `Redactor` removes known secrets and token patterns from logs, errors, tool output, voice transcripts, and persisted trajectories.
- **Integrity pinning:** MCP descriptors, plugins, Skills Hub packages, and staged self-updates are SHA-256 verified; MCP pins are checked on every call, plugin updates preserve disabled state/provenance, and downgrades are blocked.
- **Dependency supply chain:** `Cargo.lock` is committed and locked builds are documented. `deny.toml` denies yanked releases, OpenSSL crates, and wildcard dependencies; it also constrains licenses and warns on duplicate versions. No fresh `cargo deny` result is claimed here.
