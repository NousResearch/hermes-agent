# Context Compression and Caching

Hermes Agent uses a dual compression system and Anthropic prompt caching to
manage context window usage efficiently across long conversations.

Source files: `agent/context_engine.py` (ABC), `agent/compaction/context_compressor.py` (default engine),
`agent/prompt_caching.py`, `gateway/run_turn_hygiene.py` (session hygiene), `agent/compaction/turn/runtime_bridge.py` (search for `_compress_context`)


## Bedrock context window cache

Bedrock context resolution in `agent/model_metadata.py` uses this precedence:

- **Explicit overrides win.** Configured context lengths take priority over cache,
  probes, and the static table.
- **Provider-confirmed limits persist.** A successful probe or a limit learned
  from a provider error remains authoritative, even below the static table.
  The compressor uses the same value after restart.
- **Legacy entries are revalidated.** Old scalar entries have no provenance and
  may be either probe results or fallbacks. Their size does not establish which.
- **Failed probes use the current table without persisting it.** Failures have a
  five-minute in-memory cooldown scoped to Hermes home, endpoint, model, and
  region. Expiry or explicit cache invalidation permits another attempt.

The cache remains at `context_length_cache.yaml` under the active Hermes home.
`context_lengths` retains scalar values for older readers. Additive
`bedrock_confirmed_v1` and `provider_confirmed_v1` maps bind each confirmed key
to its exact value in the same atomic write. Generic writes clear that key's
provenance. Older writers may drop the additive maps, which causes revalidation
after upgrading again. Downgrading remains readable but restores the older
runtime's resolution rules.

The static fallback for `xai.grok-4.6` (including `global.` and `us.` inference
profiles) is 500,000 tokens, per the
[AWS model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-6.html).
This is Bedrock-specific, not the direct xAI API window. Existing compression
rules still apply: without output reservation or an explicit token cap, the
small-window 75% threshold floor yields a 375,000-token trigger at this window.

## Gemini context window cache

`DEFAULT_CONTEXT_LENGTHS["gemini"]` is the catalog default for Gemini-family
routes, so the floor follows upstream catalog updates when Google changes a
model's window. A cached Gemini value below that floor is authoritative only
when it carries provider confirmation (`provider_confirmed_v1`); legacy rows
and probe guesses are invalidated at read time (including in the direct cache
readers used by tool deferral and context-pin checks) and refused on write.

- A route is Gemini-family when the model id names Gemini and either the
  provider resolves to Gemini or Vertex — aliases resolve through the provider
  alias table, covering `google`, `google-gemini`, `google-ai-studio`,
  `google-vertex`, `vertex-ai`, `gcp-vertex`, and `vertexai` — or the base URL
  is a native Gemini/Vertex host (`generativelanguage.googleapis.com`,
  `*-aiplatform.googleapis.com`). The model-name guard keeps Claude served on
  Vertex on its own window.
- A provider-confirmed smaller window (a limit stated in a provider error or a
  confirmed probe, persisted through `save_provider_context_length`) survives
  restarts and overrides the catalog default. Generic writes clear that
  provenance.
- Explicit `model.context_length` overrides still win.

## Pluggable Context Engine

Context management is built on the `ContextEngine` ABC (`agent/context_engine.py`). The built-in `ContextCompressor` is the default implementation, but plugins can replace it with alternative engines (e.g., Lossless Context Management).

```yaml
context:
  engine: "compressor"    # default — built-in lossy summarization
  engine: "lcm"           # example — plugin providing lossless context
```

The engine is responsible for:
- Deciding when compaction should fire (`should_compress()`)
- Performing compaction (`compress()`)
- Optionally exposing tools the agent can call (e.g., `lcm_grep`)
- Tracking token usage from API responses

Selection is config-driven via `context.engine` in `config.yaml`. The resolution order:
1. Check `plugins/context_engine/<name>/` directory
2. Check general plugin system (`register_context_engine()`)
3. Fall back to built-in `ContextCompressor`

Plugin engines are **never auto-activated** — the user must explicitly set `context.engine` to the plugin's name. The default `"compressor"` always uses the built-in.

Configure via `hermes plugins` → Provider Plugins → Context Engine, or edit `config.yaml` directly.

For building a context engine plugin, see [Context Engine Plugins](./context-engine-plugin.md).

## Dual Compression System

Hermes has two separate compression layers that operate independently:

```
                     ┌──────────────────────────┐
  Incoming message   │   Gateway Session Hygiene │  Fires at 85% of context
  ─────────────────► │   (pre-agent, rough est.) │  Safety net for large sessions
                     └─────────────┬────────────┘
                                   │
                                   ▼
                     ┌──────────────────────────┐
                     │   Agent ContextCompressor │  Fires at 50% of context (default)
                     │   (in-loop, real tokens)  │  Normal context management
                     └──────────────────────────┘
```

### 1. Gateway Session Hygiene (85% threshold)

Located in `gateway/run_turn_hygiene.py` (search for `Session hygiene`). This is a **safety net** that
runs before the agent processes a message. It prevents API failures when sessions
grow too large between turns (e.g., overnight accumulation in Telegram/Discord).

- **Threshold**: Fixed at 85% of model context length
- **Token source**: Prefers actual API-reported tokens from last turn, then the
  usage anchor persisted on the session row (real count + delta of what was
  appended since; survives gateway restarts), and only then the rough
  character-based estimate (`estimate_messages_tokens_rough`)
- **Fires**: Only when `len(history) >= 4` and compression is enabled
- **Purpose**: Catch sessions that escaped the agent's own compressor

The gateway hygiene threshold is intentionally higher than the agent's compressor.
Setting it at 50% (same as the agent) caused premature compression on every turn
in long gateway sessions.

### 2. Agent ContextCompressor (50% threshold, configurable)

Located in `agent/compaction/context_compressor.py`. This is the **primary compression
system** that runs inside the agent's tool loop with access to accurate,
API-reported token counts.

#### Token accounting: provider anchors and explicit heuristic fallbacks

Every compaction gate (turn-start preflight, idle, pre-API pressure, post-tool)
asks the **usage anchor** first (`agent/compaction/context_accounting.py`): the provider's last
prompt and completion token counts plus a rough estimate of ONLY the messages appended since
that response. The anchor identifies the priced transcript by a content
fingerprint, so it survives the gateway re-reading history from the DB every
turn, and it is persisted on the session row so a fresh process (`--resume`,
desktop per-turn `serve`) restores it while the durable transcript still
matches. Compaction, session reset and codex-native compaction clear it.

For the built-in engine's **turn-start and pre-API threshold gates**, without an
anchor (first request, rewind/edit-resend), a whole-context rough estimate over
threshold **waits one request** for provider evidence
(`should_defer_preflight_to_real_usage`). This includes estimates at or above the
entire context window: estimate magnitude does not prove that a request will fail.
After a model switch, old usage is cleared and the new provider adjudicates the
first request too; a genuinely oversized request can incur one rejected request
before reactive recovery.

The wait is not a disable. Once a response omits usage, the existing heuristic
fallback remains available; real usage already over threshold and provider-proven
overflow still allow compression. A post-compaction latch waits for one response
and is consumed even if that response omits usage. Recovery remains bounded by the
compression attempt budget and no-progress guards, not an indefinite resend loop.

This is **not an exact-count-only policy**, nor closure of #104462's literal
never-estimate acceptance. The following policies remain unchanged:

- An anchor includes the provider's prompt and completion tokens plus a **rough
  appended-message delta** (the first appended assistant is already covered by
  completion usage). A large new tool result can therefore still cross a threshold
  on an estimated delta. Boundary fingerprint matching does not fingerprint the
  whole prefix, model, tools, or system prompt.
- Opt-in idle compaction uses its own floor/cooldown and can act on unanchored
  pressure; it does not share the threshold gate's one-request wait.
- Pre-agent gateway hygiene retains its rough-history fallback and hard-message
  safety valve. The replay harness's `gateway` shape reloads transcript dictionaries;
  it does **not** exercise that separate hygiene policy.
- Post-tool usage-less fallback, summary/tail sizing, pruning and
  overflow progress checks still use local estimates. Native compaction keeps its
  provider-specific ownership and checkpoint latch.

Provider count endpoints remain deferred. Eliminating these remaining estimates
requires an explicit policy decision: accept the documented liveness fallbacks,
or replace them with provider evidence while defining behavior for providers that
never return usage. Simply disabling all unanchored maintenance is not equivalent.

`evals/token_accounting/replay_gates.py` covers below-window and past-window
inflation, real-over-threshold controls, reload/restore anchors, and local HTTP
overflow/usage-less recovery with real compression but fixed local summary text.
These are scripted control-flow checks, not vendor tokenizer or billing evidence.

Opaque provider blobs are never priced by their bytes (a native compaction
checkpoint alone can be 5 million characters). Replayed **reasoning** is priced
at the reasoning-token count the provider reported for the turn that produced it:
each assistant row carries that count (`display_metadata.reasoning_tokens`), and
every local estimate (preflight trigger, tail-budget walk, gateway hygiene)
charges it. Providers bill the replay as input at that count: in a live A/B with
the same request sent with and without the reasoning, gpt-5.6-sol reported 2,765
and billed +2,767, grok-4.7 reported 73 and billed +76, and claude-opus-5.5
reported 3,959 and billed +3,959 while its readable summary was about 1,016.
Compaction checkpoints still contribute 0; only real usage prices them. Rows
saved before the count existed fall back to a per-provider estimate from the
ciphertext length.

Images are priced at the per-image cost **learned from the provider's usage**
(`agent/compaction/context_accounting.py`), not a vendor formula: on a response whose delta
since the previous anchor introduced N images, the residual between the real
`prompt_tokens` and the text-only projection is N × the provider's price. The
value is kept per `model@host` in `~/.hermes/cache/image_token_costs.json` and
bound per turn so the trigger estimator, the tail-budget walk and gateway
hygiene all use the same figure. Before the first vision turn a flat 1,500
default applies.

#### Failure cooldown and provider-proven overflow

A failed or stalled summary attempt arms a per-session **failure cooldown**
(escalating 60s → 300s → 900s, never shorter than
`compression.context_timeout_seconds`, persisted in `state.db`). While it is
armed, ordinary threshold-triggered compaction is deferred so a broken summary
backend does not re-fire every turn. Timeouts and stalls escalate on one
counter; a summary that ends in `finish_reason=length` (output cap hit, the
transcript is preserved) escalates on its own counter along the same
60s → 300s → 900s rungs, so a later turn — such as an async delegation
completion arriving after the cooldown lapsed — cannot re-issue the same
capped request every 30 seconds (#69637). JSON-decode, closed-stream and
empty-content failures stay on a flat 30 s cooldown. Three paths run a real
attempt anyway:

- Manual `/compress` (`force=True`) — clears the cooldown and retries.
- The same-turn `fallback_chain` retry after a stalled primary route — the
  cancelled primary's own stall cooldown must not suppress it (`bypass_cooldown`).
  If that pinned route's summary call fails, compress() still commits its
  deterministic fallback summary (default `abort_on_summary_failure: false`);
  the log then says "committed a deterministic fallback summary", not
  "recovered".
- **Repeated stall → deterministic fallback.** A first stall keeps the
  transcript, arms the cooldown and lets the LLM route retry after it lapses.
  When the route stalls *again* while a stall-class failure is still on the
  ladder (`_consecutive_timeout_failures >= 1`), the retry ladder ends with a
  deterministic rung: the worker is re-run with the summary LLM skipped
  (`DETERMINISTIC_SUMMARY_ROUTE` pin) and commits the static fallback summary
  through the ordinary lease/fence/watermark pipeline — the same degrade a
  failed summary call gets — instead of "continuing without compression" and
  re-entering the same silent stream every turn (#112420).
  `abort_on_summary_failure: true` still aborts (nothing dropped). A committed
  compaction rebinds the compressor and resets the ladder count, so each
  compaction cycle grants the LLM route one stall before escalating; the
  persisted cooldown row still paces attempts across turns and restarts.
- **Summary provider overloaded → abort, transcript kept.** When the summary
  call fails with a provider-overload error (`overloaded`, `at capacity`,
  HTTP 529) and the one-shot main-model retry also fails, compress() aborts
  and preserves the transcript unchanged instead of committing the
  deterministic fallback; the warning names the overload
  (`failure_class=summary_overload_failure`) and `/compress` retries once
  capacity recovers. Auth/quota, network and empty-content failures already
  abort the same way. *Sustained* overload escalates (#123167): after 3
  consecutive overload aborts in one session the overload stops counting as
  terminal and compress() commits the deterministic fallback
  (`failure_class=summary_overload_degraded`) — a bounded middle-window loss
  instead of letting the transcript grow into `compression_exhausted`, which
  resets a messaging chat to a fresh session (a Desktop, TUI, CLI or API chat
  is kept: its user can pick a bigger model, `/compress` or `/new`; only a
  bot's DM still resets its Bot Chat). A messaging chat is kept too when a
  person's own `/model` switch is what made it too big, until the new model
  completes a turn. A kept chat's `/loop` is paused. A successful summary
  resets the budget; `abort_on_summary_failure: true` still hard-aborts every
  attempt.
- **Provider-proven overflow** — when the provider itself rejects the request
  with a context-length error, the recovery pass ignores the cooldown for one
  bounded attempt (`max_compression_attempts`) without clearing it. Deferring
  here would wedge the session: every turn would bounce off the provider and
  the next failure would extend the ladder (#100661). If that attempt fails,
  the cooldown is recorded normally.

#### Attempt telemetry

Every `compress_context` call that returns logs one content-free INFO line,
`context compression attempt telemetry: {...}` (logger
`agent.compaction.conversation_compression`). It never carries message text, summary
text, the focus topic or error messages.

- `trigger_source` names why the attempt ran: `manual`, `idle`,
  `turn_start_threshold`, `engine_preflight`, `pre_api`, `post_tool`,
  `gateway_hygiene` or `overflow`. An automatic caller that passes no label
  reads `auto`; a refusal before any attempt began (pool saturation) reads
  `unknown`.
- `route` is `hermes` for the local compressor and `codex_app_server` when the
  Codex thread owns compaction.
- `commit_status` is `committed`, `aborted`, `failed`, `skipped` or `blocked`.
  A `blocked` attempt was refused by an automatic guard; its `failure_class`
  names the guard (`blocked:cooldown`, `blocked:structural_backoff`,
  `blocked:ineffective`). Under the session lease, `session_ownership_lost`
  (`skipped`) means another path already rotated the session, and
  `session_ownership_unreadable` / `cooldown_state_unreadable` (`aborted`)
  mean that state could not be read. `empty_transcript` (`aborted`) means the
  engine returned no messages, so nothing was committed.
- `attempt_id` names this attempt and `session_id` the session it started
  in, even when the attempt then adopts a rotated child session or unwinds
  after a newer attempt (a stall fallback) has begun. An attempt
  that stops before the compressor runs, or rolls its state back, logs
  `method: none` and no token counts, never an earlier attempt's numbers.
- `method` says how the summary was produced: `llm_summary`,
  `aux_fallback_main` (the summary model failed and the main model wrote it),
  `deterministic_fallback` (static anchors summary; `items_dropped` counts the
  replaced messages), `provider` (Codex) or `none`.
- `summary_output_chars` measures the augmented body from a successful
  summary call or the prepared body adopted by the attempt. It uses Python
  string length (Unicode code points, rather than bytes or tokens). The
  measurement precedes handoff framing and any commit-time salvage trimming,
  so the final persisted handoff or the summary the session carries can
  differ in size.
  - The field is `null` when the record retains the attempt's compressor
    telemetry and no successful or adopted body was measured, as with a
    deterministic fallback that reaches the transcript.
  - The field is omitted from records that bypass the compressor or lack
    telemetry owned by this attempt. It is also omitted when the attempt
    did not commit and did not rewrite history, including refused, blocked,
    aborted or rolled-back attempts that leave history unchanged. A split
    failure after the rewrite can still report the measurement.
  - A numeric `0` denotes a measured empty body. It differs from `null`
    and from an omitted field.
- `messages_before` / `messages_after` and `tokens_before` / `tokens_after` /
  `tokens_reclaimed` describe the transcript that crossed the commit boundary,
  including retained `/compress here N` tail rows and boundary anchors.
  A refused or rolled-back candidate never reached the transcript, so its
  record has no `messages_after`, `tokens_after`, `tokens_reclaimed` or
  `items_dropped`.
  `token_count_method: estimate_rough` marks them as rough message-only
  estimates (system prompt and tool schemas excluded), so they compare like
  for like. `tool_results_pruned` and `reasoning_items_pruned` count the
  deterministic passes that ran before and after the summary.

The opt-in `hermes.compression.count` shared metric keeps coarse triggers
(`auto`, `manual`, `overflow`) and counts only attempts the local compressor
ran; blocked and Codex-routed attempts appear in the log line only. When the
NeMo Relay runtime is live, the same record, plus committed proactive prunes, is also emitted as a `hermes.compaction` mark (see
[NeMo Relay Shared Metrics](./relay-shared-metrics.md#compaction-marks)).


## Configuration

All compression settings are read from `config.yaml` under the `compression` key:

```yaml
compression:
  enabled: true              # Enable/disable compression (default: true)
  threshold: 0.50            # Fraction of context window (default: 0.50 = 50%)
  # model_thresholds:        # Per-model threshold overrides (substring match,
  #   "glm-5.2": 0.40        # longest key wins). See "Per-model threshold
  #   "claude-sonnet": 0.35  # overrides" below.
  target_ratio: 0.20         # How much of threshold to keep as tail (default: 0.20)
  tail_mode: lean            # Tail retention policy: lean | legacy (default: lean)
  protect_last_n: 20         # Minimum protected tail messages (default: 20)
  min_tail_user_messages: 1  # Real user messages guaranteed in the tail (default: 1)
  codex_gpt55_autoraise: true  # gpt-5.5 on Codex OAuth: raise trigger to 85% (default: true)
  codex_gpt55_autoraise_notice: true  # Show the one-time autoraise notice (default: true)
  codex_app_server_auto: native  # native|hermes|off for Codex app-server thread compaction
  codex_responses_native: auto  # Official Codex subscriptions by default; false disables native compaction
  codex_responses_compact_threshold: null  # Server trigger, used only when native compaction is active
  prepare_ahead: true        # Prepare the next summary in the background (default: true)

# Summarization model/provider configured under auxiliary:
auxiliary:
  compression:
    model: null              # Override model for summaries (default: auto-detect)
    provider: auto           # Provider: "auto", "openrouter", "nous", "main", etc.
    base_url: null           # Custom OpenAI-compatible endpoint
```

### Parameter Details

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `threshold` | `0.50` | 0.0-1.0 | Compression triggers when prompt tokens ≥ `threshold × context_length` (floored at 0.75 below 512K windows) |
| `threshold_tokens` | `null` | int or `null` | Optional absolute cap on the trigger: when set, compaction fires at the lower of the ratio trigger and this count. `null` = ratio-only |
| `model_thresholds` | `{}` | map | Per-model overrides of `threshold`. Keys are substring-matched against the model name (longest match wins); `"<provider>:<substring>"` keys apply only on that provider. The small-context floor still applies on top (see below) |
| `target_ratio` | `0.20` | 0.10-0.80 | Controls tail protection token budget: `threshold_tokens × target_ratio` (legacy mode only — `lean` uses its own clamp) |
| `tail_mode` | `lean` | `lean`, `legacy` | Tail retention policy. `legacy` keeps a `target_ratio`-sized verbatim tail (~100K+ tokens on big-window models). `lean` keeps a clamped tail of `2.5% × context window` (10K floor, 25K cap) and instead carries continuity in the summary: a detailed identifier-preserving session log (produced by the same single summary request — lean compaction makes exactly one auxiliary LLM call per attempt), a mechanically extracted anchor index (PR numbers, SHAs, paths, error strings — regex, never paraphrased), every real user message quoted verbatim (newest-first budget), and a `session_search` recovery pointer so the agent can re-access anything summarized away. Oversized regions are evenly sampled into the summarizer input (with explicit elision markers) rather than triggering extra calls. Result on 500K-token real sessions: ~49K retained vs ~162K, with higher recall when paired with recovery (see `evals/compaction/results/`). Old tool results inside the lean tail are demoted to one-line stubs carrying a recovery pointer |
| `protect_last_n` | `20` | ≥1 | Minimum number of recent messages always preserved |
| `min_tail_user_messages` | `1` | ≥1 | Minimum number of REAL (actionable) user messages guaranteed to survive in the uncompressed tail. `1` = the existing single last-user anchor (behavior-preserving default). Raise to e.g. `3` to keep the last 3 real user turns verbatim even when bulky tool outputs fill the tail token budget. Blank platform echoes, compaction handoffs, and synthetic continuation rows never count toward N. The guarantee wins over the tail token budget — the tail may exceed the budget when the anchor pulls the cut back |
| `protect_first_n` | `3` | (hardcoded) | System prompt + first exchange always preserved |
| `idle_compact_after_seconds` | `0` | ≥0 seconds | Opt-in: compact up front when a session resumes after this many seconds idle (0 = disabled); the gap is measured from the newest transcript row before the turn. The gateway also runs it in the background from its cache-edge scan (every 30 s) (`gateway/run_watchers_idle.py`, the cache-edge job with the `idle` trigger) on every route; per channel via `channel_overrides.<id>.idle_compact_after_seconds`. Skips when context ≤ threshold × target_ratio; honors cooldown/anti-thrash/lock guards |
| `codex_gpt55_autoraise` | `true` | bool | Raise the trigger to 85% for gpt-5.4/5.5/5.6 and gpt-6 Astra on the ChatGPT Codex OAuth route (see below). Set `false` to keep the global `threshold` |
| `codex_gpt55_autoraise_notice` | `true` | bool | Show the one-time Codex gpt-5.5 autoraise notice. Set `false` to keep the 85% autoraise but suppress the banner |
| `codex_app_server_auto` | `native` | `native`, `hermes`, `off` | Thread-compaction mode for Codex app-server sessions (see below) |
| `codex_responses_native` | `auto` | `auto`, `true`, `false` | Request server-side compaction automatically on official Codex OAuth. `true` also enables other eligible Responses routes, `false` disables it. Local compression remains available as a fallback. |
| `codex_responses_compact_threshold` | `null` | `null` or positive integer | Server-side compaction trigger, read **only when native compaction is active** — it never changes when local compression fires; the local trigger is `threshold` (ratio) capped by `threshold_tokens`. With `null` on the ChatGPT Codex subscription, Hermes requests the server checkpoint itself when the local trigger is reached, and the server's own trigger sits halfway between that and the full window as a safety net; on other routes `null` follows the resolved local compression trigger with an 8,192 token safety margin. A positive integer remains absolute and only clamps downward when required. Invalid values use automatic behavior. Automatic mode falls back to `200000` when no usable local trigger exists |
| `prepare_ahead` | `true` | bool | Near the trigger, write the next summary in the background and splice it at the next automatic compaction or plain `/compress` when it still covers the same messages (see below) |

Cache-edge compaction is step 2 of the prompt-cache lifecycle (`agent/prompt_cache_lifecycle/`, no key; see Prompt caching below). Every compaction path summarizes first and archives after. `CompactionWindowMixin._plan_compaction_window` (`agent/compaction/attempt.py`) is write-free and only sets the boundaries; `summary_view` puts the window's ORIGINAL tool results back for the summarizer (a `clarify` result keeps its filtered one-liner, which drops legacy headless notices), and `_commit_window` runs only once a summary exists: `tools.results.archive_compaction_drops` writes each removed or shortened original byte-exact to `cache/pruned/` (short and duplicate string results too) and points its stub at the file, `_offload_window_results` archives the window's whole results, and lean mode demotes stale tail results. The prepared pass (`agent/compaction/modes/prepared.py`) summarizes `summary_view` rows and writes nothing; the splicing `compress()` archives. An aborted summary writes no archive; a failed write keeps that result whole and the compaction proceeds; on a sandboxed backend the stub names the path the sandbox reads (`tools.results._archive_stub_path`: `cache/pruned` is in `credential_files._CACHE_DIRS`, so docker bind-mounts it and modal/ssh/daytona/vercel_sandbox sync it), and only a backend that does not publish the folder (plugin, hosted scope; `_archive_backend()` is None) keeps plain stubs.

### In-place compaction (single stable session id)

A compaction **rewrites the live message list on the same session id**: the system prompt is rebuilt, the summarized middle is swapped in, and the pre-compaction turns are soft-archived under the same id (`active=0, compacted=1` in the session store) — still searchable via `session_search` and recoverable, never deleted. There is no `parent_session_id` chain and no `name #N` renumbering; one conversation keeps one durable id for its whole life. This eliminated the session-rotation bug cluster (lost `/goal` state, orphaned sessions, search gaps across boundaries).

Consumers observe the commit rather than diffing session ids:

- The `session:compress` event carries `in_place: true` and an empty `old_session_id`.
- The gateway re-baselines transcript handling from the agent's `_last_compaction_in_place` flag.

`compression.in_place` is deprecated and ignored. The legacy rotating path, where each compaction
committed a new session id linked to the previous one via `parent_session_id`, is gone; an existing
`in_place: false` logs a one-time deprecation warning and compacts in place. Lineage that older
releases wrote stays readable: resume, session lists and search still walk `parent_session_id` chains.
An agent still bound to a parent an older build closed by compression moves onto its live
continuation at turn start, and a compaction under the lease adopts that continuation instead of
summarizing the closed parent. A compression-closed orphan (no continuation, no live compression
lease) is reopened. None of these paths creates a session.

Canonical `/compress` uses the session's frozen `min_tail_user_messages` setting too. It
soft-archives the current physical transcript, keeps the logical admission owner and
previously issued input IDs unchanged, and commits the transcript, generation, revision
and retry receipt together. Safe-mode sessions use code defaults rather than
agent compression settings.

### Auxiliary feasibility and tail retention

A smaller auxiliary compression model can lower the live compression trigger without
changing the selected tail policy. In `lean` mode the selection budget remains based
on the **main model's context window**: 2.5%, clamped to 10K–25K tokens, and never more
than 20% of that window (the 10K floor alone is 61% of a 16K local window, so without the cap a
small model's "protected" tail was the whole request and compaction reclaimed nothing), nor more than
half of a compression trigger above the 2K minimum summary budget (a `threshold_tokens` of 12K on a 1M window would otherwise keep a 25K tail, so
every pass stayed over the trigger and refused as "would grow"). For example,
a 1M main model with a 512K auxiliary model retains a 25K
selection budget even when feasibility lowers its trigger from 850K to 512K. Explicit `legacy` mode instead
recomputes `threshold_tokens × target_ratio` (102,400 tokens at 512K × 0.20).
These are tail-selection budgets, not strict limits on the entire compacted context:
protected messages, boundary alignment, summaries, and anchors can add tokens.

The lowered trigger is a durable ceiling on the compressor, so window corrections for the
same model (a provider-reported limit, a grown local window) keep it. Whenever the main
runtime changes — `/model`, fallback activation, or the restore back to the primary — the
auxiliary model is re-probed immediately: the trigger is clamped again before the first
compaction on the new window, or restored to the main model's own value when the
auxiliary model now fits.

### Per-model threshold overrides

`compression.model_thresholds` lets you trigger compaction at different points
depending on the active model — useful when you swap between models with very
different context windows (e.g. a 1M-context model can compress later while a
128K model should compress earlier):

```yaml
compression:
  threshold: 0.50
  model_thresholds:
    "glm-5.2": 0.40
    "glm-5.2-1M": 0.25
    "claude-sonnet": 0.35
    "openai-codex:astra": 0.85   # only on the Codex OAuth route (272K cap)
```

Resolution rules:

- Keys are **substring-matched** against the model name; the **longest
  matching key wins** (`glm-5.2-1M` beats `glm-5.2` for model `glm-5.2-1M`).
- Keys may be **provider-scoped** as `"<provider>:<substring>"` (e.g.
  `"openai-codex:astra": 0.85`). A scoped key only matches when the session's
  provider is that route, so the same slug served with a different window
  elsewhere (OpenRouter, Nous, direct OpenAI) keeps the global `threshold`.
  Ranking uses the model substring only, so `"astra-900k"` still beats
  `"openai-codex:astra"` for the 900K picker; a scoped key beats a bare key
  with the identical substring.
- When no key matches (or the map is empty), the global `threshold` applies.
- The override is re-resolved on every `/model` switch; switching to a model
  with no matching key falls back to the global `threshold`.
- The **small-context floor still applies on top** of overrides (raise-only):
  models with context windows below 512K are floored at `0.75`, so an
  override below the floor is raised to `0.75`, while an override above it
  (e.g. `0.80`) wins.

Plugin context engines can reuse the same resolution logic via
`from agent.compaction.context_compressor import resolve_model_threshold`; engines that
override `update_model()` own their own compaction policy and may ignore the
map.

### Codex gpt-5.x / Astra threshold autoraise

The ChatGPT Codex OAuth backend hard-caps gpt-5.4/5.5/5.6 and gpt-6 Astra at a **272K** context window
(the same slug exposes 1.05M on OpenAI's direct API and OpenRouter, and smaller
windows through some resellers). At the default 50% trigger, compaction would fire at ~136K —
half the window the model can actually use. When the active route is Codex
OAuth (`provider: openai-codex`) and the model is one of those families (Astra
matches any slug containing `astra`; the opt-in `-900k` picker variants are
excluded because they already unlock the wider window), Hermes raises the
trigger to **85%** (~231K) and shows a notice with the opt-out command. The
notice is shown once per agent — a marker under `$HERMES_HOME`
(`.codex_gpt55_autoraise_notice`) records that it ran, so repeated agent/session
inits (e.g. every inbound gateway message) don't re-emit it; if the raised
threshold later changes it re-notifies once. Only this exact route is affected;
the same models on any other provider keep your global `threshold`. To opt back down to
the global value:

```bash
hermes config set compression.codex_gpt55_autoraise false
```

To keep the 85% autoraise but hide only the one-time notice:

```bash
hermes config set compression.codex_gpt55_autoraise_notice false
```

### Codex large-context `-900k` picker variants (opt-in)

The ChatGPT Codex backend *advertises* a 272K window for the gpt-5.4, gpt-5.6
(Sol/Terra/Luna) and GPT-6 (Sol/Terra/Luna) families (500K for GPT-6.1 Sol/Terra and
GPT-6.2 Sol), but actually accepts ~911K input tokens
for ChatGPT-subscription accounts (live-verified Aug 2026). Hermes keeps the
**advertised 272K as the default** for the base slugs — a bigger window means
more tokens per request and much faster subscription-usage burn, so the large
window is strictly opt-in.

To use the large window, pick the explicit `-900k` variant in `/model` (e.g.
`gpt-6.2-sol-900k`; the desktop app shows it as a context switch in the model's Options). The account
catalog decides which models get one: every visible slug whose row publishes a `max_context_window`
larger than its `context_window` (`agent/model_metadata.py::codex_extended_window`), read per
credential and endpoint. Without a readable catalog the known list applies (gpt-6.2 Sol/Astra,
gpt-6.1 Sol/Terra, gpt-6 Sol/Luna/Astra, gpt-5.6 Sol/Terra/Luna, gpt-5.4), so saved `-900k`
selections keep working. These are Hermes-side aliases: the suffix is stripped before
the model id is sent to the backend, and pricing/usage accounting treats them
as the base model. Slugs that genuinely enforce 272K (gpt-5.5, gpt-5.4-mini)
have no `-900k` variant. When the authenticated Codex catalog publishes a
`max_context_window` below 900K for the base slug (e.g. 872K), the `-900k`
variant resolves to that live maximum instead; 900K remains the offline
fallback and a published maximum above 900K does not raise it.

Compaction thresholds follow the window: base slugs (272K) get the **85%
autoraise** described above, while `-900k` variants keep your global
`compression.threshold` (default 50%, ~450K) — the autoraise exists to stop
wasting a small window, which a 900K window doesn't need.

### Codex app-server thread compaction

Codex app-server sessions (`api_mode: codex_app_server` — the codex CLI/agent
runtime) are different from every other route: the codex agent owns the backing
thread context, so Hermes' auxiliary summarizer cannot shrink it — rewriting the
local transcript mirror leaves the real thread growing unbounded until a hard
context reset. For this runtime, compaction goes through the app-server's own
mechanism instead:

- Manual compaction (`/compress`) asks the app-server to compact the thread
  (`thread/compact/start`) and waits for the compaction turn to complete.
- Automatic compaction is controlled by `compression.codex_app_server_auto`:
  the default `native` lets the app-server decide when to compact and Hermes
  records the resulting compaction events (compression counters, session
  events). Set `hermes` to let Hermes' compression threshold initiate
  app-server compaction, or `off` to disable Hermes-initiated automatic
  compaction entirely (codex may still compact natively).
- After a Hermes-initiated compaction (manual or automatic), Hermes waits for
  the thread's next real turn to report usage before its threshold can start
  another one; the compaction turn's own usage report describes the old
  history or an estimate, not the compacted thread. A turn that is stopped or
  fails before reporting a real reading (only codex's post-compaction estimate,
  `inputTokens=0`, counts as none) keeps the wait, as does a completed turn
  whose last report is that estimate, or a reply accepted at the turn deadline
  before `turn/completed` arrived (its usage is unknown, not absent); a turn
  that completes without any usage or a context-window overflow ends it, whether codex types the overflow
  (`contextWindowExceeded`) or only names it in the error text. Replacing the
  thread or session (a retired thread, a prompt or provider change, `/new`)
  drops the wait together with the compaction it was waiting on. Hermes ends
  the wait itself, so plugin context engines need not track it. Gateway
  hygiene's hard message-count limit still applies.

Hermes' local transcript is never rewritten on this runtime — state.db records
the compaction boundary while the visible transcript stays intact. Codex OAuth
chat sessions use the separate Responses mechanism below, with Hermes summaries
as a fallback.

### Native Responses compaction

OpenAI's Responses API supports server-side compaction: when a request includes
`context_management: [{type: "compaction", compact_threshold: N}]` and the
rendered input crosses N tokens, the server prunes older context into an opaque
encrypted `compaction` output item. Hermes captures that item into the
assistant message's existing replay sidecar and sends it back on subsequent
turns, standing in for the pruned history — long-horizon recall without a
client-side summary pass, and ZDR-friendly (`store: false`, no
`previous_response_id`).

`compression.codex_responses_native` defaults to `auto`. Hermes checks the active
route on every request, including after a model switch or fallback:

- **Codex subscription OAuth:** Hermes requests compaction for every model,
  including new releases and `-900k` picker aliases. This requires both the
  `openai-codex` provider and the official `https://chatgpt.com/backend-api/codex`
  endpoint. A proxy cannot opt into this model-independent behavior.
- **Direct OpenAI API:** Requires `true`. Only the gpt-5.6 family is eligible. On `api.openai.com`,
  gpt-5.1 and gpt-5.2 have returned HTTP 500 or stalled instead of explicitly
  rejecting `context_management`.

Existing `true` and `false` values are preserved. Older installers wrote `false`
even when you hadn't made a choice. On an eligible chat Hermes offers a one-time
notice. To use the new default, run `hermes config set compression.codex_responses_native auto`
in the active profile on the gateway host. To keep Hermes summaries, leave `false`
in place. `compression.enabled: false` disables automatic compression entirely;
`compression.checkpoint_required: true` keeps Hermes in control of compression.

Requesting compaction does not guarantee a checkpoint. If the server returns
none, Hermes can still compress locally at the local threshold. If the server
explicitly rejects the compaction field, Hermes disables native compaction for
that route and retries once without it. Timeouts and 5xx errors follow normal
retry handling. Switching to an ineligible route stops both the request field
and checkpoint replay. Switching Codex models does not make a checkpoint from
a different model replayable.

`compression.codex_responses_compact_threshold` is consulted only while
native compaction is active. Otherwise local compression triggers on `threshold` /
`threshold_tokens` alone. By default, `codex_responses_compact_threshold: null`
derives the native threshold from the resolved local trigger. For example, a local trigger
of 765,000 selects 756,808. Set a positive integer to preserve an absolute
threshold such as 200,000. Invalid values select automatic behavior. If no
usable local trigger exists, automatic mode uses 200,000. The provider minimum
is 1,024 tokens, so an unusually small local trigger at or below that floor
cannot preserve strict native first ordering.

### Computed Values (for a 200K context model at defaults)

```
context_length       = 200,000
threshold_tokens     = 200,000 × 0.50 = 100,000
tail_token_budget    = 100,000 × 0.20 = 20,000
max_summary_tokens   = min(200,000 × 0.05, 12,000) = 10,000
```

:::note[Threshold is derived from the MAIN model's context window]
`threshold_tokens` is `threshold × context_length` (then capped by `compression.threshold_tokens` when set), where `context_length`
is the **main agent model's** context window — never the auxiliary/summary
model's. On a 262,144-token model at the default `0.50`, the threshold is
`262,144 × 0.50 = 131,072`. That number being close to a common "128K context"
is a coincidence of the percentage, not a sign that the auxiliary model's window
is the trigger. The auxiliary model's context window is a separate concern — see
the "Summary model context length" warning below for how it affects whether a
summary can be produced, not when compression fires.
:::


## Compression Algorithm

The `ContextCompressor.compress()` method follows a 4-phase algorithm:

### Phase 1: Prune Old Tool Results (cheap, no LLM call)

Old tool results (>200 chars) outside the protected tail are replaced with:
```
[Old tool output cleared to save context space]
```

This is a cheap pre-pass that saves significant tokens from verbose tool
outputs (file contents, terminal output, search results).

A tool round the model has not answered yet (compaction fired right after it ran, with or
without `/steer` messages delivered after it) keeps its text results verbatim and its image
results intact in the tail, so the model can use the output it requested. A round that alone
exceeds 20% of the input budget (the context window minus the output reservation) can be
summarized, and its older images are retired so compaction can still make room.

#### Loaded skills across a compaction

A skill's instructions are not kept verbatim forever, but the model is always told when they are
gone. Every `skill_view` result that a pass stubs or summarizes away (whatever its size) carries
`[SKILL_PRUNED: content lost in compression; reload with skill_view(name='…')]`, and the summary
lists each such skill under `## Pruned Skills`. Whenever a marker survives anywhere in the compacted
transcript, the handoff summary ends with a `## Skill Safety Rule` telling the model to reload the
skill before relying on it; fresh sessions never carry that rule in their system prompt, since no
marker can exist before the first compaction. Skills loaded inline by `/skill-name`, bundles,
stacked invocations and gateway channel auto-load get the same marker when their turn is
summarized, and the summary quotes that turn as typed (`/skill-name do X`) rather than the skill
body. A reload after the boundary returns the full skill again. Skills preloaded with `-s` or
`skills.auto_load` live in the system prompt and are never compacted.

### Phase 2: Determine Boundaries

```
┌─────────────────────────────────────────────────────────────┐
│  Message list                                               │
│                                                             │
│  [0..2]  ← protect_first_n (system + first exchange)        │
│  [3..N]  ← middle turns → SUMMARIZED                        │
│  [N..end] ← tail (by token budget OR protect_last_n)        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

Tail protection is **token-budget based**: walks backward from the end,
accumulating tokens until the budget is exhausted. The budget — and the 1.5× soft
ceiling whole rows may overrun it by — is capped at 20% of the context window on every
model, so `protect_last_n` is a *minimum* only up to a small count floor (8 rows) and never
forces a tail that cannot leave room to compact; only the required last-user / last-assistant
anchors and atomic tool groups may exceed the cap.

Boundaries are aligned to avoid splitting tool_call/tool_result groups.
The `_align_boundary_backward()` method walks past consecutive tool results
to find the parent assistant message, keeping groups intact.

### Phase 3: Generate Structured Summary

:::warning[Summary model context length]
The summary model must have a context window **at least as large** as the main agent model's. The entire middle section is sent to the summary model in a single `call_llm(task="compression")` call. If the summary model's context is smaller, the API returns a context-length error — `_generate_summary()` catches it, logs a warning, and returns `None`. The compressor then drops the middle turns **without a summary**, silently losing conversation context. This is the most common cause of degraded compaction quality.
:::

The middle turns are summarized using the auxiliary LLM with a structured
template:

```
## Goal
[What the user is trying to accomplish]

## Constraints & Preferences
[User preferences, coding style, constraints, important decisions]

## Progress
### Done
[Completed work — specific file paths, commands run, results]
### In Progress
[Work currently underway]
### Blocked
[Any blockers or issues encountered]

## Key Decisions
[Important technical decisions and why]

## Relevant Files
[Files read, modified, or created — with brief note on each]

## Next Steps
[What needs to happen next]

## Critical Context
[Specific values, error messages, configuration details]
```

Summary budget scales with the amount of content being compressed:
- Formula: `content_tokens × 0.20` (the `_SUMMARY_RATIO` constant)
- Minimum: 2,000 tokens
- Maximum: `min(context_length × 0.05, 12,000)` tokens

### Phase 4: Assemble Compressed Messages

The compressed message list is:
1. Head messages (with a note appended to system prompt on first compression)
2. Summary message (role chosen to avoid consecutive same-role violations)
3. Tail messages (unmodified)

Orphaned tool_call/tool_result pairs are cleaned up by `_sanitize_tool_pairs()`:
- Tool results referencing removed calls → removed
- Tool calls whose results were removed → stub result injected

### Iterative Re-compression

On subsequent compressions, the previous summary is passed to the LLM with
instructions to **update** it rather than summarize from scratch. This preserves
information across multiple compactions — items move from "In Progress" to "Done",
new progress is added, and obsolete information is removed.

The `_previous_summary` field on the compressor instance stores the last summary
text for this purpose. A deterministic fallback summary is stored there too, since
it is the handoff the transcript now carries.

In `lean` tail mode the summary's three code-built sections (the anchor index, the
verbatim user messages and the Context Recovery note) stay with code. The previous
summary reaches the summarizer without them, a copy the summarizer writes anyway is
dropped, and every compaction rebuilds all three from the region it compacts plus
two things carried from the previous summary:

- **Anchors**, as entries (category, exact value, count). The counts seed the
  ranking, so a frequent identifier is not evicted by one-offs when a category is
  full. Carried values are never re-scanned as text. Each error has an
  `error: <value>` line of its own, because an error message may contain the `, `
  that separates the values of other categories. The 7,000-character budget is
  spent per entry: first each category's top entry, then the rest. A large category
  never removes itself or the categories after it.
- **The oldest quote** (the opening brief). It renders under
  `[SENT BEFORE AN EARLIER SUMMARY]`, so any later change the narrative records
  wins over it. Other earlier asks are carried by the narrative, so the quotes stay
  as large as the region's own.

None of the sections grows with the number of compactions, and the region's own
user messages are always quoted. The oldest quoted message with something to
quote (an image-only message does not count) has its room reserved first, and may
use up to half of the 24,000-character quote budget instead of the 4,000-character
per-message cap. Since the budget can drop a correction that sits between the
brief and the newest asks, the section's note says the quotes are selective and
that later changes recorded above take precedence. The update prompt asks the
summarizer to condense older detail toward the same target a fresh summary has;
the model-written body is still hard-capped at twice that target.

### Rapid-refill pause

A compaction can clear the threshold by only a sliver, when the system prompt,
tool schemas and verbatim tail already sit near it, and then refill within a
call or two. After three consecutive compactions that leave less than 10% of the
threshold free (judged by the provider's real prompt count) and are back over it
within three calls, automatic compaction pauses and Hermes warns once, naming the
floor and suggesting `/compress <topic>` for a narrower summary or `/new`. The
pause covers only elective passes: provider-proven overflow recovery and manual
`/compress` still run. A refill caused by one large new input (a single step of at
least 25% of the threshold, such as an attachment) neither counts toward the pause
nor resets it, and any compaction that frees real headroom lifts it. The state is
in memory, so a rebuilt agent starts unpaused (`agent/compaction/attempt.py`).

### In-turn convergence pause

A turn can need more tool output visible at once than fits under the threshold, such as six
8K-token files in a 64K window. Each summary then drops some of them, the model reads them again,
and the refill triggers the next summary, so the turn never answers. Every summary clears plenty of
room, so the rapid-refill pause does not see it. `agent/compaction/turn/preflight_flow.py` judges progress by
tool output instead: it fingerprints each normalized line of tool output seen this turn (a bounded
set), and an elective (pre-API or post-tool) compaction after a cycle whose output was almost all
already-seen content is a strike. Re-reads with identical or slightly different arguments return the
same lines. A cycle with genuinely new output resets the count, so long turns making progress are
never paused. Two strikes in a row pause elective compaction for the rest of the turn with one
warning, so the working set can fill the remaining window. The pause only skips a summary while the
request plus its output cap still fits the model window; past that (or with an unknown window) the
elective summary runs as before, so a provider that clips instead of rejecting never answers from a
truncated prompt. Provider-proven overflow recovery and
manual `/compress` still run, and each user turn starts with a fresh guard on its loop state. A
working set larger than the whole window is not solved by the pause.

### Prepared compaction

When a tool result jumps from below the preparation band across the trigger and local offload
cannot make the request fit below the trigger, Hermes can start the summary immediately and
continue with the original context while it runs. To start a new background pass, Hermes
requires a warm cache and a reported cache read covering at least 75% of the estimated next
input. Otherwise it compacts inline. This check limits extra input processing, but does not
guarantee a cache hit. The request must fit with room for output, and Hermes checks the
assembled request again before sending.

With `compression.prepare_ahead` on (the default; read at agent construction, so it takes effect on the next
session or gateway agent rebuild), `agent/compaction/modes/prepared.py` writes the next summary before
the trigger fires. When the last provider-reported prompt count is within 12% of the trigger
(`threshold_tokens`) below it, the turn loop starts one background pass, before a tool batch runs or
at turn end. Turn-end passes are skipped for cron runs, delegated children and one-shot sessions
(`hermes chat -q`, `-z`), whose agents end with the turn. The pass plans the same window `compress()` plans (`_plan_compaction_window`) and calls
the same `_generate_summary` on a copy of the compressor and of the window's messages, so the live
transcript, the system prompt and the prompt cache are untouched until compaction. There is one pass
per compaction: while a summary is held, no further pass starts, however much the prompt grows.

At the next automatic threshold compaction, or a plain manual `/compress`, `compress()` splices the completed summary when it still
covers the same messages: same session, unchanged head boundary, and the same message structure up to that boundary (role, tool call ids and
names, tool result ids), each message vouched for by its durable `message_uid`. The text of a
persisted message, tool arguments and tool bodies are not compared: the no-LLM prune and plugins
rewrite them in place, and the summary still describes the same messages. A message without a uid on
one side (caller-supplied `conversation_history` that is never persisted) is compared by text, since
nothing else can tell it from a different message. A dropped or inserted message, or a rewind or
branch into the window (new `message_uid`s), is a miss. The summary then covers
`[head, candidate boundary)` and every later message, however many arrived after the pass started, is
kept as tail; tail rules such as lean-mode tool stubbing still apply to them. Where the fresh plan
would cut does not matter: a cut that moved earlier (the prune made tail rows cheaper, tool-group
alignment) or later never discards the summary, because one prepared summary per compaction is never
redone. The pass planned its own window with a full tail, so the tail is never empty. Summary placement and
alternation handling are the normal Phase 4 assembly. The splice leaves the live compressor as the
inline call would have: a pass that recovered on the main model after the summary model failed hands
over that fallback (later compactions use the main model, and the user sees the broken-model
warning), and the attempt telemetry carries the pass's aux call with `prepared_summary: true`.

When no completed candidate fits but the pass still running would, the turn loop skips compaction for
now if the next request still fits the window together with its output cap. That is the cap the last
request with the same model and settings was built with, or a higher one a plugin gave it, not just a
configured `max_tokens`. The assembled request is checked once more before it is sent. Otherwise compaction waits for that pass
instead of writing the same summary again. Each streamed chunk of the pass touches the waiting
compaction's progress hook, so the host's idle watchdog treats the wait like an inline summary
stream, and time a llama.cpp server spends reading the pass's prompt pushes the host's deadline back
as it would inline. The wait ends at the host's deadline (the compression aux timeout when there is none), on
cancellation, or when a session boundary discards the pass, and compaction then summarizes inline.

A plain manual `/compress` (no focus topic, no `here [N]`) takes the summary through the same checks and
the same bounded wait: it was prepared for exactly this compaction. The messaging gateway compacts on a
throwaway agent, so `_run_manual_compression_outcome` (messaging `/compress`, cache-expiry and idle
compaction) first hands it the cached live agent's prepared state (`modes.prepared.hand_over`), as
hygiene does.

Everything else runs inline exactly as without the flag: no candidate, a candidate or running pass
that no longer fits, `/compress <focus>` (`focus_topic`), `/compress here [N]` (`compress_context` passes
`fresh_summary` when it has a verbatim tail), provider-overflow recovery, and
compactions where a memory provider contributes summary context (the first such compaction also stops
further passes for that agent, since each would be thrown away). A running pass overtaken by compaction or a session
boundary (including a rebind to another session id on `/resume` or `/branch`) is cancelled: it
cannot publish, and its summary stream is closed rather than billed to completion. A failed pass pauses further passes but never arms the live compressor's failure cooldown.

A completed summary survives its chat closing. When the agent is released (gateway cache or idle
eviction, a rewind, `close()` at CLI/TUI/Desktop exit or gateway shutdown), the session ends, the user
switches to another chat (`/resume`, `/branch`), or the compressor is rebound to another session, the summary, its window and the message fingerprints the
splice checks are saved on the session row (`model_config` key `_prepared_compaction_summary`,
`modes.prepared.SAVED_SUMMARY_KEY`) through the compressor's bound store, which is the owning
profile's. The next agent of that session (a `--resume`, a gateway rebuild after eviction) loads it
once, deleting the row, and its next automatic compaction splices it under the rules above; a
transcript that no longer matches (rewound, branched, edited, shorter) refuses it, checked at the
first tool batch or compaction. `/new` and `/reset` drop the summary and delete any saved copy for
the session they leave. A running pass is still cancelled at close. A summary no smaller than the
window it would replace (planned when the window was smaller) never splices: the commit would refuse
it as growing the transcript and strike the anti-thrash breaker, so that compaction summarizes its
fresh window inline instead. Pass log lines carry `session=<id>`, and
opt-in shared metrics count adoption and every pass and splice outcome
(`hermes.prepared_compaction.count`, see the shared-metrics guide). Plugin context engines,
Codex app-server sessions and Responses routes where the server compacts by its own threshold are not
prepared.

#### Server checkpoints on the Codex subscription

On official Codex OAuth, Hermes asks the server for an encrypted checkpoint at its own trigger, so there the
background pass prepares that checkpoint instead of a summary (`native.checkpoint_ahead`). It uses the same
12% band, state, matching, waiting, cancelling and saving, with these differences:

- **Request.** It is the chat's last request exactly as built (kept from its send to the next pass hook),
  without `context_management` and with a final `compaction_trigger` item, so the server reads it from its
  prompt cache. It goes over HTTP and never uses the chat's WebSocket. The log line `Native compaction
  checkpoint: in=… cached=… out=…` shows what it read.
- **What it covers.** Every row before the newest assistant row. At the trigger the checkpoint is attached to
  that assistant row, so the row, its tool calls and their results, and everything later stay word for word.
- **Fit.** The model, endpoint, instructions and tools must also be the ones it was asked with. A checkpoint
  the server wrote on a later row wins, and one that leaves too many rows after it to get below the trigger
  is dropped. In every such case Hermes asks for a fresh checkpoint while the chat waits.
- **Cost.** At most one request per approach to the trigger, even when it fails, is stopped or no longer
  fits. The next one can start only after the prompt has read below the band again.
- **Stop** closes a running request. A new message does not.

It is off with `prepare_ahead: false`, `codex_responses_native: false`, `checkpoint_required: true` or a
positive `codex_responses_compact_threshold`, and for chats on Persistent reasoning. Provider-overflow recovery
and the messaging gateway's hygiene pass need fewer stored rows, so they drop a prepared checkpoint and write a
summary.


## Before/After Example

### Before Compression (45 messages, ~95K tokens)

```
[0] system:    "You are a helpful assistant..." (system prompt)
[1] user:      "Help me set up a FastAPI project"
[2] assistant: <tool_call> terminal: mkdir project </tool_call>
[3] tool:      "directory created"
[4] assistant: <tool_call> write_file: main.py </tool_call>
[5] tool:      "file written (2.3KB)"
    ... 30 more turns of file editing, testing, debugging ...
[38] assistant: <tool_call> terminal: pytest </tool_call>
[39] tool:      "8 passed, 2 failed\n..."  (5KB output)
[40] user:      "Fix the failing tests"
[41] assistant: <tool_call> read_file: tests/test_api.py </tool_call>
[42] tool:      "import pytest\n..."  (3KB)
[43] assistant: "I see the issue with the test fixtures..."
[44] user:      "Great, also add error handling"
```

### After Compression (25 messages, ~45K tokens)

```
[0] system:    "You are a helpful assistant...
               [Note: Some earlier conversation turns have been compacted...]"
[1] user:      "Help me set up a FastAPI project"
[2] assistant: "[CONTEXT COMPACTION] Earlier turns were compacted...

               ## Goal
               Set up a FastAPI project with tests and error handling

               ## Progress
               ### Done
               - Created project structure: main.py, tests/, requirements.txt
               - Implemented 5 API endpoints in main.py
               - Wrote 10 test cases in tests/test_api.py
               - 8/10 tests passing

               ### In Progress
               - Fixing 2 failing tests (test_create_user, test_delete_user)

               ## Relevant Files
               - main.py — FastAPI app with 5 endpoints
               - tests/test_api.py — 10 test cases
               - requirements.txt — fastapi, pytest, httpx

               ## Next Steps
               - Fix failing test fixtures
               - Add error handling"
[3] user:      "Fix the failing tests"
[4] assistant: <tool_call> read_file: tests/test_api.py </tool_call>
[5] tool:      "import pytest\n..."
[6] assistant: "I see the issue with the test fixtures..."
[7] user:      "Great, also add error handling"
```


## Prompt Caching (Anthropic)

Source: `agent/prompt_caching.py`

Reduces input token costs by ~75% on multi-turn conversations by caching the
conversation prefix. Uses Anthropic's `cache_control` breakpoints.

### Strategy: system_and_3

Anthropic allows a maximum of 4 `cache_control` breakpoints per request. Hermes
uses the "system_and_3" strategy:

```
Breakpoint 1: System prompt           (stable across all turns)
Breakpoint 2: 3rd-to-last non-system message  ─┐
Breakpoint 3: 2nd-to-last non-system message   ├─ Rolling window
Breakpoint 4: Last non-system message          ─┘
```

### How It Works

`apply_anthropic_cache_control()` deep-copies the messages and injects
`cache_control` markers:

```python
# Cache marker format
marker = {"type": "ephemeral"}
# Or for 1-hour TTL:
marker = {"type": "ephemeral", "ttl": "1h"}
```

The marker is applied differently based on content type:

| Content Type | Where Marker Goes |
|-------------|-------------------|
| String content | Converted to `[{"type": "text", "text": ..., "cache_control": ...}]` |
| List content | Added to the last element's dict |
| None/empty | Added as `msg["cache_control"]` |
| Tool messages | Added as `msg["cache_control"]` (native Anthropic only) |

### Cache-Aware Design Patterns

1. **Stable system prompt**: The system prompt is breakpoint 1 and cached across
   all turns. Avoid mutating it mid-conversation (compression appends a note
   only on the first compaction).

2. **Message ordering matters**: Cache hits require prefix matching. Adding or
   removing messages in the middle invalidates the cache for everything after.

3. **Compression cache interaction**: After compression, the cache is invalidated
   for the compressed region but the system prompt cache survives. The rolling
   3-message window re-establishes caching within 1-2 turns.

4. **TTL selection**: Default is `auto`: `1h` for human-paced sessions, where
   the user takes breaks between turns, and `5m` for machine-paced ones. Pin
   `5m` or `1h` to use one tier everywhere.

5. **Model identity is part of the cache key**: Provider-side caches are scoped
   to the model (and account/API key) serving the request. Any mid-conversation
   model change — an explicit `/model` switch, primary-model fallback, or a
   credential-pool rotation onto a different account — means the next request
   gets zero cache hits and re-reads the full conversation at undiscounted
   input price. This is inherent to how provider caches work, not something
   Hermes can avoid; user-facing docs for `/model`, fallback providers, and
   credential pools carry cost warnings for this reason. Don't add features
   that silently swap the model or credentials mid-session.

### Enabling Prompt Caching

Prompt caching is automatically enabled when:
- The model is an Anthropic Claude model (detected by model name)
- The provider supports `cache_control` (native Anthropic API or OpenRouter)

```yaml
# config.yaml — TTL is configurable: "auto" (default), "5m", or "1h"
prompt_caching:
  cache_ttl: "auto"
```

`"auto"` resolves once per session in `agent/agent_init.py::_init_prompt_cache_config` via `agent/prompt_caching.py::auto_cache_ttl_for_source`: `1h` for human-paced sources, `5m` for `MACHINE_PACED_SOURCES` (subagent, cron, oneshot, webhook, kanban, api, api_server, tool, batch, curator); under `auto` a side agent (`side_agent=True`: `/background`, `/btw`, `/refine`) takes `5m`, and a background-review or `/btw` fork routed to a different model is clamped to `5m` like a delegated child. Auxiliary/stub calls (`configured_cache_ttl()`) treat `auto` as `5m`.

The prompt-cache lifecycle (`agent/prompt_cache_lifecycle/`, no config key: `__init__` facade, `replay.py` replay shape and caps, `economics.py` `evaluate_economics`, `warmer.py` the controller, `edge.py` `EdgeDecision`, `human_paced` and the compaction/offload gates) is one controller per agent (`PromptCacheWarmer`, from `get_prompt_cache_warmer`) driven by the shared clock (`agent/prompt_cache_clock.py`, the only TTL source). The clock follows the API spec (`classify_route`, two rows): a request with `cache_control` markers is `anthropic_spec` on any wire or gateway (5m/1h declared as asked, clamped by `route_ttl_ceiling`); a request without markers follows the spec its provider profile declares in `prompt_cache_spec` (`prompt_caching.declared_cache_spec`: a runtime that places its own markers, such as Claude Code behind an external-process provider, so the payload cannot tell). On a marker-less `anthropic_spec` route only a reply's write split proves a tier, and a reply that names none leaves the window `unknown` (`runtime_tier_unreported`). Every other cached request is `openai_spec` (declared `30m`, a read refreshes to `max(existing, read + 30m)`), whatever the vendor or model generation. Only the expiry estimate departs from the tier (`_estimated_end`): a request sent with `prompt_cache_retention: 24h` keeps `guaranteed_until` at 30m (the warming deadline) but `estimated_until` at `read + 24h`, and an `is_local_endpoint` host has `estimated_until=None` with a known confidence, so neither is cold-pruned on the clock while `route_changed` and compaction still offload (chatgpt.com Codex strips the retention field: 30m stands). A declared `prompt_cache_spec` takes the route out of the local rule: a `process://<name>` base URL reads as an unqualified local host, but the cache behind it is the hosted API's. An undeclared process route keeps `estimated_until=None`, because cold-pruning it on the guessed 30m renewal offloaded warm 1h Claude entries (#163323). A provider profile with `prompt_cache_markers_from_catalog=True` (Nous) lets its `/models` catalog pick marker models (`prompt_caching.catalog_cache_markers`: a `cache_write` rate means markers); `agent/prompt_cache_routes.py` is the cross-session layer: `prompt_cache_clock._learn` feeds `observe` from every folded response (gap = send time minus the previous event's `sent_at`, against its tier), `PromptCacheWarmer.start`/`_refresh` apply `learned_window`, and `prompt_caching.learned_or_catalog_markers` lets a learned marker preference beat the catalog; rules need `MIN_SAMPLES` agreeing samples from `MIN_SAMPLES` distinct sessions (`observe(session_id=...)`), `_learn` skips a reply whose upstream differs from the cached one, a learned lifetime must exceed `longest_hit` (kept outside the trimmed `hit_gaps`), and facts expire after `EXPIRY_SECONDS`; the file lives under `get_hermes_home()` resolved per call. Pricing takes a catalog's `cache_write_1h` (else its single write rate) for 1h writes instead of the fixed 2x. At `cache_warming_delay_s` (5/6 of the TTL, at least 10 s before expiry) it decides once: **warm** (replay the last request with `replay_output_cap(model)`, 1 or 16 for OpenAI GPT-5/o-series, at most `WARM_BUDGET`=3 idle keep-alives per user message; while `agent._executing_tools` is set a keep-alive is booked on its run instead (`tool_warms`/`tool_spent_usd`), uncounted and bounded only by `evaluate_economics`' one-rewrite cap on that tool wait's spend; the same booking covers a request whose reply is still generating: `build_api_request` arms `start_in_flight` right after `record_attempt_sent`, a run replaying that request (`awaiting_reply`) whose window starts at this send for the tier it asks, clamped by `route_ttl_ceiling` (`_in_flight_window`: a request with `cache_control` markers declares its tier as the clock's Anthropic-spec rule does; an automatic cache needs a proven/declared event on the clock first), sized from the payload (`_request_tokens`), and each of its keep-alives moves the agent's `_prompt_cache_attempt` send time on (`_carry_renewal`) so the reply folds from the latest renewal; the reply's `start` replaces it, a retry rebuilds it, `end_turn` cancels it; a miss counts in `_miss_streak` unless `prompt_cache_clock.response_upstream` (a gateway's upstream field, else the response id family: `chatcmpl` vs `gen` on Nous) differs from the reply that cached the prefix or it still read half the stable system+tools prefix; `REAL_MISSES_TO_STOP`=2 real misses (or `ANY_MISSES_TO_STOP`=3 of any kind) in a row set `_missed_route` (`_disable_warming`), so `start` refuses every later arm on that route for the session (`WARMING_DISABLED`, shown on `/context` as `warming_off`); a retried miss's rewrite is not charged to the money limit; `_MISSED_ROUTES` keeps it per session id across agent rebuilds and carries it to the compaction child; only a route switch or `/new` (`reset_session_state`, also dropping budget and latches) clears it. The idle budget is one `_Budget` object keyed on `_user_turn_count` that every run of the turn shares, each keep-alive reserved against it at admission (`_admit`) and reconciled with its billed cost in `_record`, so a run replaced mid-flight still counts; a miss, the third keep-alive or the money cap ends it (`_end_budget`; steps 2/3 decide either way), and a later tool-round reply carries the ended budget to the prompt the turn ends on (`_carry_ended_budget`). The replay is bounded per client: `replay_cap_honoured` admits the OpenAI/Anthropic SDKs as they are and any other client only through its `effective_output_cap` (native Gemini lifts thinking requests to 65,535, so they are not warmed); `bounded_chat_replay` drops `extra_body` output caps such as Gemini's long-decode `max_output_tokens`), then **compact** (budget over, proven/declared window of any tier, context at least `COMPACT_CONTEXT_FRACTION` of `threshold_tokens`, growth guard; no warmth check, the summary is a fresh aux request), else **expire + offload** (idle, cache certainly cold, once per stretch; the owner runs `stubs.offload_cold_history`). `PromptCacheWarmer.claim_edge(*, releasing=False, now=None) -> "compact" | "offload" | None` decides and latches steps 2/3 under the warmer lock (`edge_decision(...)` is the read-only `EdgeDecision(action, compact, offload)`); owners pass the action to their job as an argument. Nothing is sent after a compaction until the next user message. A budget ends at whichever comes first, `WARM_BUDGET` keep-alives, a miss, or the owner releasing the agent: `claim_edge(releasing=True)` runs the same gates at the release moment and cancels the live run; past the window the release offloads instead. Step 4 (cold return) is `agent/compaction/stubs.turn_start_cold_prune`; `prompt_cache_clock.prompt_cache_is_cold` (the one cold reading every prune and offload uses) also answers True on `route_changed`, so a `/model` or fallback switch offloads before the first request on the new route: `stubs.route_change_offload` runs before every request assembly, so a mid-turn fallback restart offloads too (the running turn is never shortened). Economics (`evaluate_economics`): read cost, plus the replay's real output cap (`replay_output_cap`, 16 on GPT-5/o-series) and any per-request fee, below the rewrite it prevents, a budget's total at most one rewrite, known prices, prefix at least `MIN_CACHEABLE_PREFIX_TOKENS`; no dollar floor. `write-on-hit` is learned only from keep-alive replays. `prompt_cache_lifecycle/tier.py` owns the `auto` tier for a person's chat: `adaptive_start_tier` starts a 1h choice on 5m (`_cache_ttl_adaptive`), `maybe_upgrade_cache_tier` (turn start, after `_user_turn_count += 1`) switches `_cache_ttl` to 1h only when a cache-edge compaction claimed this stretch committed (the clock reads `compacted`/`session_rotated`), or when the clock holds no guarantee and the last cache touch (keep-alives included, one still in flight counted from its send; `warmer.cache_touch_snapshot` reads the clock and the in-flight mark under the lock the reply's fold takes, and `prompt_cache_is_cold` answers False while a keep-alive is in flight) is over `UPGRADE_AFTER_SECONDS` old (so markers never change on a warm prefix: on Nous Portal a 1h request over a warm 5m entry re-writes the whole prompt at 2x, and a 1h keep-alive only reads the 5m entry), the upgrade is kept per session id (`carry_cache_tier` at the compaction boundary) and re-derived from a stored clock whose `requested_ttl` is 1h; idle keep-alives run on the 5m window before the upgrade too.

- Arming: `turn_response_check.check_api_response` calls `start_prompt_cache_warming` after each response is folded into the clock; `turn_api_request.build_request_payload` cancels the run (the real request refreshes the entry). `conversation_loop.run_conversation` calls `end_turn_prompt_cache_warming` on every turn exit: `human_paced` agents keep their budget and warm while idle; subagents, side agents (`/bg`, `/btw`), cache-parity forks (`_skip_prompt_cache_warming`) and `MACHINE_PACED_SOURCES` stop.
- Step 2/3 owners poll `claim_edge()` every `CHECK_INTERVAL_SECONDS` and run `compress_now(..., trigger="cache_expiry")` (normal compression model; a ready `prepare_ahead` summary is reused because the trigger is not `force`) or the cold offload: `tui_gateway/session_reaper.py` (ticker and reapers queue jobs on at most 3 daemon workers, `_cache_expiry_submit`; profile scope per session; the action picks compaction or `_offload_expired_cache`) and `GatewaySessionWatchersMixin._compact_idle_sessions_before_cache_expiry` (its own `_cache_edge_watcher` on the same cadence, never the 300 s housekeeping pass, which landed past the entry's end; a committed compaction publishes the compacted size and a cold cache to the session's viewers, `session_usage.publish_compacted_context`; also serves `hermes chat --cli`, whose `GatewayAgent` turns run in the gateway; the due-scan runs in `asyncio.to_thread`; `claim_gate` held across load→commit, `_profile_scope_for_source`, detached Desktop chats via `route_entry`, per-session bounded jobs). No owner sends anything after a compaction. Release owners: `GatewayAgentCacheMixin._sweep_idle_cached_agents` and `_enforce_agent_cache_cap` hand each evicted agent to `GatewaySessionWatchersMixin._compact_then_release` (release claim in `asyncio.to_thread`; a due chat runs its compact or offload job, then the agent is released exactly once: task done-callback, plus `run_watchers.drain_pending_cache_releases` at shutdown), and the TUI reapers (`_reap_idle_sessions`, `_enforce_session_cap`) go through `_compact_then_close` (compact or offload, then close if still reapable). A queued TUI job whose chat closed meanwhile is refused at `_manual_compress_turn` (`_closing`).
- Archives: `_plan_compaction_window` is write-free (the prepared pass and every tool batch plan through it); `compress()` archives once, after its summary exists (`_commit_window`). `_assemble_with_archive_list` appends an `ARCHIVE_LIST_HEADING` list of every `cache/pruned` file a replaced row named that the kept rows and summary text do not, so `referenced_archive_refs` (the retention sweep) still sees each one.
- Pricing: a keep-alive reply is priced at the tier its own request declared (`prompt_cache_clock.request_write_tier` + `turn_usage.with_write_tier`), as `record_response_usage` prices loop responses, so an OpenRouter 1h write with no tier split bills at 2x input.
- Guards: each keep-alive is bound to `context_witness` at arm time and rechecked before send and before its reply is folded into the clock; `_admit` is the single admission under the lock `cancel` takes; the reset epoch and `session_totals_lock` fence the running totals; every send is bracketed by `pre/post_auxiliary_call` (`aux_task="cache_warm"`); `evaluate_economics` requires the read to cost less than the rewrite it prevents and keeps an idle budget's (or one tool wait's) billed total under that rewrite; unknown cache prices refuse arming; budget-based thinking is never replayed; usage is booked to the session and route snapshotted at arm time and folded into session totals only, never the compressor or usage anchors.

The CLI shows caching status at startup:
```
💾 Prompt caching: ENABLED (Claude via OpenRouter, 1h TTL)
```


## Context Pressure Warnings

Intermediate context-pressure warnings have been removed (see the iteration-budget block in `agent/turn_iteration_prep.py`, which notes: "No intermediate pressure warnings — they caused models to 'give up' prematurely on complex tasks"). Compression fires when prompt tokens reach the configured `compression.threshold` (default 50%) with no prior warning step; gateway session hygiene fires as the secondary safety net at 85% of the model's context window.
