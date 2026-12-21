# Golden parity fixtures

Each fixture is a UTF-8 JSON object under `tests/parity/` consumed directly by a checked-in golden test. Most fixtures share these fields:

- `upstream_sha`: the full pinned source revision recorded by that fixture.
- `family`: the stable fixture family identifier.
- `description`: a short statement of the covered contract.
- `cases`: an ordered array of case records. Every record has a unique `name`.

`storage_wal_quarantine_contract.json` also carries an integer `version` field, currently `1`.

The 43 checked-in fixture families contain 1673 cases; `gateway_prompt_submit_contract.json` and `gateway_ws_rpc_contract.json` use structured contract fields rather than a `cases` array:

| Fixture | Golden test | Covered contract |
|---|---|---|
| `a2a_jsonrpc_contract.json` | `crates/hermes-gateway/tests/parity_golden_a2a.rs` | Bearer-token validation, card wire metadata, and deterministic JSON-RPC validation responses. |
| `browser_dialog_contract.json` | `crates/hermes-browser/tests/parity_golden_dialog.rs` | Native dialog acceptance, dismissal, prompt text handling, queue disambiguation, fail-closed errors, and redacted model-visible metadata. |
| `browser_exec_harness_contract.json` | `crates/hermes-browser/tests/parity_golden_exec_harness.rs` | Pure-state and mock-only script-harness contracts covering sidecar naming, workspace path confinement, positive shared-registry tab ownership, one-shot grant binding, and combined output caps. |
| `browser_url_policy_contract.json` | `crates/hermes-browser/tests/parity_golden_url_policy.rs` | Fail-closed browser navigation scheme, credential, and private-literal rejection with exact allowlist and denylist host matching. |
| `cli_commands_contract.json` | `tests/parity_golden_cli_commands.rs` | Top-level and nested CLI parent/subcommand hierarchy covering 543 upstream paths, 113 local paths, and 593 classified contract cases exercised twice via `--help`. |
| `config_keys_contract.json` | `crates/hermes-core/tests/parity_golden_config_keys.rs` | Canonical 1,197-path upstream default configuration schema registry, YAML round-trip deserialization with lossless scalar/declared-list `auxiliary` control preservation, unknown-key classification, and default checks. |
| `connector_targets_contract.json` | `crates/hermes-tools/tests/parity_golden_connector_targets.rs` | Hosted and plain-MCP connector target normalization, status filters, secret env reference extraction, mcp-remote launch blocking, loopback URL rules, literal secret hygiene, action validation, and plain-HTTP 401 credential rejection across 48 deterministic cases. |
| `cron_schedule_contract.json` | `crates/hermes-cron/tests/parity_golden_cron_schedule.rs` | Deterministic translation and canonical parsing of supported five-field cron and natural-language schedules with exact next UTC occurrences. |
| `error_surface_contract.json` | `crates/hermes-agent/tests/parity_golden_error_surface.rs` | Failed-turn result and auth-error descriptor classification covering disk-full precedence, billing and usage-window enrichment, free-tier notices, auth-kind resolution, tools_may_have_run retry suppression, and safe billing URLs across 50 deterministic cases. |
| `file_safety_and_upload_scan_contract.json` | `crates/hermes-security/tests/parity_golden_file_safety.rs` | Device and process pseudo-file classification, pseudo-filesystem write blocking, project dotenv basename folding, workspace read/write guard decisions, and scoped-secret, private-key-header, size-cap, and credential-path upload scanning. Relative cases are materialized under fixed workspace, home, and sibling-profile roles inside an ephemeral directory. |
| `gateway_detached_dispatch_contract.json` | `crates/hermes-gateway/tests/parity_golden_detached.rs` | Injective detached route keys with Unicode-whitespace rejection, canonical length-prefixed payload hashing, exactly-once delivery, active-turn deferral, display-kind persistence across reopen, redact-before-truncate byte boundaries, scoped secret redaction, and retention pruning. |
| `gateway_drain_control_contract.json` | `crates/hermes-gateway/tests/parity_golden_drain_control.rs` | Deterministic gateway drain-control marker parsing, instantiation-epoch and max-age staleness rules, notification suppression, restart-wait read allowlist, and WebSocket drain verb refusal across 55 cases. |
| `gateway_files_and_upload_transport_contract.json` | `crates/hermes-gateway/tests/parity_golden_files_upload.rs` | Pure-Rust RFC 7578 multipart framing and header sanitization, fail-closed media classification, strict Ogg page-0 BOS voice-header identification, case-insensitive remote URL handling, and workspace file confinement contracts. |
| `gateway_prompt_submit_contract.json` | `crates/hermes-gateway/tests/parity_golden_prompt_submit.rs` | Scripted prompt submission with an immediate streaming result and ordered message events. |
| `gateway_ws_rpc_contract.json` | `crates/hermes-gateway/tests/parity_golden_gateway_ws_rpc.rs` | Complete 73-method WebSocket JSON-RPC lane table, response envelope invariants, and explicit telemetry, billing, and raw-exec exclusions. |
| `i18n_panel_localization_contract.json` | `crates/hermes-tui/tests/parity_golden_i18n_panels.rs` | Optional `load_with_tui_overlay` panel and modal chrome localization, `zh-hant` script-subtag normalization, profile overlay precedence, missing-key fallback, and ANSI/OSC/bidi/control stripping. |
| `i18n_runtime_hints_contract.json` | `crates/hermes-tui/tests/parity_golden_i18n_hints.rs` | Optional catalog keybinding-hint translation, missing-key fallback, and single-line control and bidirectional-text stripping. |
| `mask_response_size_phrases.json` | `crates/hermes-providers/tests/parity_golden.rs` | Exact response-only size-phrase masking boundaries. |
| `mcp_oauth_contract.json` | `crates/hermes-tools/tests/parity_golden_mcp_oauth.rs` | Deterministic MCP OAuth RFC 8252 loopback redirect validation, pinned loopback resolution, start preflight checks, OAuthAttempt poll normalization, and callback receiver HTTP classification across 56 cases. |
| `media_endpoint_contract.json` | `crates/hermes-media/tests/parity_golden_media_endpoint.rs` | Fail-closed media endpoint scheme, loopback, credential, and private-literal URL validation without DNS, plus fixed audio container magic-byte sniffing. |
| `outbound_safety_contract.json` | `crates/hermes-security/tests/parity_golden_outbound_safety.rs` | Fail-closed outbound path validation for broad roots, home credential locations, Hermes stores, invalid device forms, and benign absolute files. |
| `platform_media_markers_contract.json` | `crates/hermes-platforms/tests/parity_golden_media_markers.rs` | Fail-closed MEDIA marker extraction with exact text stripping, first-seen deduplication, and policy filtering for remote, local, credential, traversal, and Hermes-store targets. |
| `project_verify_contract.json` | `crates/hermes-terminal/tests/parity_golden_verify.rs` | Exact argv-only recipe, loopback readiness URL, and container service output parsing contracts. |
| `prompt_caching_contract.json` | `crates/hermes-providers/tests/parity_golden_prompt_caching.rs` | Anthropic prompt caching breakpoint budget (max 4), `5m`/`1h`/default ephemeral TTL tiers, static system prefix splits, whitespace skipping, one-shot skipping, and idempotent re-planning. |
| `public_status_contract.json` | `crates/hermes-gateway/tests/parity_golden_public_status.rs` | Public gateway status allowlist projection, profile-platform key validation, private writer-stamp stripping, multi-profile merge, exit-reason classification, and RFC3339 timestamp normalization across 48 deterministic cases. |
| `replay_store_read_projection_contract.json` | `crates/hermes-core/tests/parity_golden_replay_recovery.rs` | Bounded side-effect policy, bridged call normalization, durable batch span merging, ownership matching, and store-read orphan notice projection across 40 deterministic cases. |
| `replay_tool_call_reconciliation_contract.json` | `crates/hermes-core/tests/parity_golden_replay_ids.rs` | Bounded replay tool-call identifier expansion, coalescing, unique variant ownership, provisional finish reasons, and chat tool-result reconciliation across 44 deterministic cases. |
| `sandbox_config_contract.json` | `crates/hermes-sandbox/tests/parity_golden_sandbox_config.rs` | Fail-closed code-language parsing metadata plus Modal and Daytona endpoint and sandbox identifier validation. |
| `session_rules_wire_strings.json` | `crates/hermes-core/tests/parity_golden.rs` | Ordered continuation-reason wire identifiers. |
| `skill_injection_contract.json` | `crates/hermes-skills/tests/parity_golden_skill_injection.rs` | Slash-skill name and argument parsing, whitespace trimming, permitted ASCII name characters, and fail-closed rejection of malformed invocations. |
| `slack_socket_contract.json` | `crates/hermes-gateway/tests/parity_golden_slack.rs` | Socket Mode envelope parsing and fail-closed interactive clicker allowlist contracts. |
| `steer_ticket_contract.json` | `crates/hermes-agent/tests/parity_golden_steer_tickets.rs` | Ticketed steering queue IDs, origins, withdrawal, hold parking, FIFO draining, and limits |
| `storage_wal_dedupe_contract.json` | `crates/hermes-storage/tests/parity_golden_wal_dedupe.rs` | Insert-once deduplication, presence lookup, timestamp pruning, key validation, and state-store quick-check contracts on an in-memory store. |
| `storage_wal_quarantine_contract.json` | `crates/hermes-storage/tests/parity_golden_wal_quarantine.rs` | Closed-store WAL quarantine, recovery, and integrity behavior. |
| `systemd_env_decode_contract.json` | `crates/hermes-core/tests/parity_golden_systemd_env.rs` | Systemd show-environment $'...' POSIX quoting/octal decoding and UnsetEnvironment= POSIX tokenization across 51 deterministic cases. |
| `telegram_media_contract.json` | `crates/hermes-gateway/tests/parity_golden_telegram_media.rs` | File-path validation and inbound media reference extraction contracts. |
| `tool_registry_contract.json` | `crates/hermes-tools/tests/parity_golden_tool_registry.rs` | Canonical tool alias resolution, case-sensitive alias detection, and toolset name trim, lowercase, and legacy alias normalization. |
| `tool_result_budget_contract.json` | `crates/hermes-agent/tests/parity_golden_tool_result_budget.rs` | Per-result and aggregate pruning order, protected message boundaries, exact compact stubs, and no-op cases. |
| `toolsets_membership_contract.json` | `crates/hermes-tools/tests/parity_golden_toolsets.rs` | All 49 static upstream toolsets, legacy aliases, recursive include expansion with cycle/depth bounds, and `all`/`*` platform-restriction filtering. |
| `turn_policy_retry_guidance_contract.json` | `crates/hermes-agent/tests/parity_golden_turn_policy.rs` | Failed-turn suffix boundaries and exact retry or verify-effects guidance. |
| `updater_semver_contract.json` | `crates/hermes-ecosystem/tests/parity_golden_updater_semver.rs` | Strict SemVer parsing, single lowercase `v` tag prefix stripping, and numeric component ordering. |
| `video_and_gui_tools_contract.json` | `crates/hermes-tools/tests/parity_golden_video_tools.rs` | Video input validation, provider video support, `video_analyze` tool contract, `"video"` toolset membership, and explicit GUI/desktop tool classifications across 63 deterministic cases. |
| `voice_transcripts_contract.json` | `crates/hermes-core/tests/parity_golden_voice_transcripts.rs` | Bounded live-voice window overlap merging, display metadata stripping and batch folding, and budgeted user row transcript formatting across 36 deterministic cases. |

Masking cases contain `input` and `expected` strings. Continuation cases contain `expected` wire strings in contract order.

No test takes expected values from `skills/`, `optional-skills/` or `locales/`. The `i18n_panel_localization_contract.json` cases that exercise bundled catalogs read them from the minimal checked-in subset under `tests/parity/locales/`, copied from the pinned upstream revision recorded by that fixture.

Run the golden tests for the packages named by the table's test paths.

Fixtures use only fixed inputs from the pinned revision. Generation and evaluation must not use network access, wall-clock time, random values, or environment-dependent data. Any future seeded input must use a fixed seed. Set-like arrays are sorted, contract arrays preserve their specified order, and repeated evaluation must produce byte-identical results. The checked-in tests consume the JSON directly and require no additional runtime.
