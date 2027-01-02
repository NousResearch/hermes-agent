import type { ThreadMessageLike } from '@assistant-ui/react'
import {
  type BillingBlock,
  type MessageCompletePayload,
  type PersistedTurn,
  type ReplySegment,
  type ToolLabel
} from '@hermes/shared'

import type { ErrorSurface } from '@/lib/error-surface'
import type { ToolResultMetadata } from '@/lib/tool-result-metadata'
import type { ReplyTarget } from '@/store/reply-target'
import type { MessageReaction, SessionMessage, UsageStats } from '@/types/hermes'

import type { ScheduledReportContent } from './scheduled-report'

export interface TimelinePartMetadata {
  toolResultMetadata?: ToolResultMetadata
  /** Unix seconds when this visible activity segment began. Fractional values
   * preserve the millisecond precision available on live gateway events. */
  timestamp?: number
  /** Unix seconds when this segment stopped or handed off to the next one. */
  completedAt?: number
  /** A tool call the user stopped or redirected before its result arrived. */
  interrupted?: boolean
  /** Raw streamed text behind a `text` part whose MEDIA tags are already rendered,
   * so the next delta re-renders from the source instead of the render. */
  mediaSource?: string
  /** Stored reply a live `text` tail part already shows ahead of its stream (a
   * reconnect page's body the live row adopted): its raw text and the segment
   * offset it reaches, so the stream's deltas that repeat it (including ones
   * past a chunk the reconnect lost) are not drawn twice. */
  storedTail?: { end: number; text: string }
  /** Stored tool result without a matching assistant call in the loaded page.
   *  Render for history, but never treat it as authoritative Todo state. */
  unpairedStoredToolResult?: boolean
  /** Actual completed tool name when the assistant called a wrapper such as tool_call. */
  storedResultToolName?: string
  /** Durable source occurrence, even when several backend rows share a bubble. */
  sourceRowId?: number
  /** Logical assistant row retained when compaction reissues the physical row. */
  sourceMessageUid?: string
  /** The source row is compaction-archived: shown from display history, but no longer in the
   *  active transcript, so nothing can be branched through it. */
  sourceRowArchived?: true
  /** Physical session the source row belongs to; a rotated compression lineage spans several. */
  sourceSessionId?: string
  /** Physical result identity even for full responses. Never a lazy-load address. */
  storedResultRowId?: number
  /** This unpaired result is the very first row returned by the history read. */
  startsResultPage?: true
  /** Durable `messages.id` of the stored tool-result row when hydrated as a truncated preview. */
  resultRowId?: number
  /** True when the backend truncated this tool result to a bounded preview (`tool_preview_chars`). */
  resultTruncated?: boolean
  /** Full UTF-8 byte length of the stored tool result before preview truncation. */
  resultBytes?: number
  /** Full character length of the stored tool result before preview truncation. */
  resultChars?: number
  /** A clarify row's tie to the session's live request, set by the transcript re-arm
   *  (`restorePendingClarifyToolCall`): the id of the request it bound to this row, or `''` on every
   *  other open clarify row it saw. Only the row carrying the live request's id renders it. */
  clarifyRequestId?: string
}

export type ChatMessagePart = Exclude<ThreadMessageLike['content'], string>[number] & TimelinePartMetadata

/** A card a plugin posted into the conversation (display kind `plugin_card`).
 *  `directive` names a transcript directive the plugin's Desktop half claims;
 *  its attrs are untrusted strings. Without a claim the row is its text. */
export interface PluginCard {
  pluginId: string
  cardId: string
  directive?: { name: string; attrs: Record<string, string> }
}

/** The original prompt a failed-turn notice offers to resend. Captured when the
 *  boundary row is hydrated, before the notice is rendered, so the inline retry
 *  never has to reconstruct it from the composer or a newer turn. */
export interface FailedTurnRetry {
  /** Visible prompt text (attachment refs lifted out). */
  prompt: string
  /** The original `@file:` / `@image:` refs, resent with the prompt. */
  attachmentRefs?: string[]
}

export type ChatMessage = {
  id: string
  role: SessionMessage['role']
  parts: ChatMessagePart[]
  /** Display-only report projection; never replaces stored/model-facing content. */
  scheduledReport?: ScheduledReportContent
  /** Result body only; the system text remains the compact completion label. */
  asyncResult?: string
  /** How the result renders: verbatim, as a process (`process`, with the terminal glyph), a delegation (`delegation`), or a log (`log`). */
  asyncResultKind?: 'delegation' | 'log' | 'process'
  /** A process notice stored as a plain user row before producers declared presentation. */
  legacyProcessNotice?: true
  /** One live line drawn like a finished process, but no turn's prompt: a `/bg` task that ended silently. */
  processNotice?: true
  /** A plugin's card (`ctx.post_card`): the directive its Desktop half renders. */
  pluginCard?: PluginCard
  /** A command's answer as styled runs; the text part holds the same words without Markdown marks. */
  slashSegments?: ReplySegment[]
  timestamp?: number
  completedAt?: number
  pending?: boolean
  error?: string
  /** Structured layer descriptor for a failed turn (parsed error_surface).
   *  Drives the error card's layer label + actions; absent on older
   *  backends, where the card falls back to generic copy. */
  errorSurface?: ErrorSurface
  /** Paint-only (lib/chat-messages/error-cards.ts): an error a later reply in this chat
   *  already got past. Rendered as one muted history line, never as a live card. */
  resolvedError?: { error: string; surface?: ErrorSurface }
  branchGroupId?: string
  hidden?: boolean
  /** Sealed mid-turn commentary (`message.interim`) — rendered without the
   *  action footer so only the turn's final reply carries copy/refresh, and
   *  the live view matches rehydration (which merges the turn into one bubble). */
  interim?: boolean
  /** The user stopped this reply before it finished; its text is partial. */
  interrupted?: boolean
  /** A stopped reply that the next turn went on with (a hidden prompt, no visible row between): it
   *  did not end there, so its stopped mark is not drawn (use-message-stream/interrupted-reply.ts). */
  continued?: boolean
  /** The first reply of a turn whose prompt no client paints (a hidden prompt: a muted notice's
   *  wake, a goal control, a widget intent). It starts new work: the answer before it never folds into it. */
  afterHiddenPrompt?: true
  /** The only hidden prompt before this reply is a compaction summary: it can go on with the turn above. */
  afterSummary?: true
  /** The "resumed interrupted turn" notice: the prompt of the turn below it. */
  resumesTurn?: true
  /** A projected queued prompt (`user-queued-…`) whose own turn has started:
   *  `message.start` arrived after it was drawn. It is now that turn's user
   *  row, not a prompt still waiting for a later turn. */
  queuedTurnStarted?: boolean
  /** Locally recovered output not yet represented by a durable completed reply. */
  recovered?: boolean
  /** Synthesized on this client (an error card, a local notice) with no
   *  backend row behind it: nothing an older-page fetch can rebuild. Rows
   *  that came off a transcript page but carry no stored id are NOT marked:
   *  they occupy a backend-row slot and re-fetch fine. */
  localOnly?: boolean
  /** Whether hydration reached a final assistant source row, rather than a tool round. */
  durableComplete?: boolean
  /** Exact gateway receipt; whole-turn coverage is never inferred from prose. */
  persistedTurn?: PersistedTurn
  /** Whole-turn wall-clock seconds (message.start → message.complete),
   *  stamped by the desktop when it watched the turn run. Absent for
   *  messages hydrated from history — the backend doesn't persist it. */
  durationS?: number
  /** Composer attachment ref strings (`@file:...`, `@image:...`) sent with this user message. */
  attachmentRefs?: string[]
  /** Durable backend `messages.id`. Absent until the row is persisted. */
  rowId?: number
  /** Durable backend `messages.message_uid`: the turn identity a live `message.start`
   *  carries as `turn_id`. A stored card and its replayed start share it even when the
   *  row id keeps the renderer signature different. */
  messageUid?: string
  /** The send a stored prompt row holds (`display_metadata.submission_id`); its live copy's id is `user-<it>`. */
  submissionId?: string
  /** Every send a batched prompt row holds (`display_metadata.submission_ids`, `submissionId` among
   *  them): the owner ran them as this one turn. Absent on a row holding one send. */
  submissionIds?: string[]
  /** The message this user turn replied to (`display_metadata.reply_to`): the quoted
   *  header survives reload/compaction because the excerpt is stored with the row. */
  replyTo?: ReplyTarget
  /** Something said to Voice Chat while a task ran (`display_metadata.voice_aside`): the mid-turn
   *  steer row, or the turn its leftover became. It continues that voice turn; it is not a new prompt. */
  voiceAside?: true
  /** Backend transcript rows this message represents — the hydration fold
   *  merges a turn's tool rows into the assistant message they belong to, so a
   *  message is not one backend row. The older-page offset (transcript-tail) is
   *  counted in backend rows, so anything that rewinds that offset must convert
   *  through this. Absent means one row. */
  serverRowSpan?: number
  /** Emoji reactions on this message — one per author (see MessageReaction). */
  reactions?: MessageReaction[]
  /** The stored row a reaction on this message goes to, when the message joins several: the one that
   *  holds the user's reaction, else its last text. Absent means `rowId`. */
  reactionRowId?: number
  /** A safety-refused turn kept for display only. The backend dropped the whole
   *  refused turn from the model's context but retained the user's own message
   *  (projected as a `content_refused` user row). It renders as a greyed,
   *  non-interactive block showing the text plus `notice` — never a normal user
   *  bubble and never the model's reply. `notice` is absent on older backends;
   *  the renderer falls back to an i18n string. */
  contentRefused?: { notice?: string }
  /** The original prompt behind a failed-turn notice, offered for inline resend. */
  failedTurnRetry?: FailedTurnRetry
  /** `display.runtime_footer` of this reply (`display_metadata.runtime_footer`): drawn under it, never
   *  part of its text, so copying, quoting and reading aloud leave it out. */
  runtimeFooter?: string
}

export type GatewayEventPayload = {
  /** Unix seconds supplied by tests/newer gateways; the desktop falls back to
   * its local receipt clock when older gateways omit it. */
  timestamp?: number
  text?: string
  rendered?: string
  status?: string
  message?: string
  id?: string
  name?: string
  tool_id?: string
  tool_call_id?: string
  /** tool.progress: 0-100 when the MCP server sent a total. */
  percent?: number | null
  args?: unknown
  arguments?: unknown
  context?: string
  input?: unknown
  labels?: ToolLabel[]
  preview?: string
  result?: unknown
  summary?: string
  error?: string | boolean
  // error — the gateway's machine-readable cause, when it has one (currently
  // "provider_not_configured" from a failed agent init). Absent on older
  // gateways; consumers must fall back to string heuristics.
  code?: string
  /** message.complete: the reply's `display.runtime_footer`, which `text` also ends with. */
  runtime_footer?: string | null
  /** message.complete: a background wake that ended without a reply; its stored rows are hidden. */
  silent?: boolean | null
  // message.complete with status "error" — structured {layer, code, retryable}
  // descriptor naming which stack layer failed (agent/error_surface.py).
  // Absent on older gateways; consumers must fall back to string heuristics.
  error_surface?: unknown
  inline_diff?: string
  duration_s?: number
  todos?: unknown
  revision?: number
  model?: string
  provider?: string
  reasoning_effort?: string
  reasoning_effort_wire?: string
  service_tier?: string
  fast?: boolean
  approval_mode?: string
  yolo?: boolean
  running?: boolean
  turn_started_at?: number | null
  /** message.start / delta / interim: the prompt turn's wire identity (segment-identity.ts). */
  turn_id?: string
  segment?: number
  offset?: number
  /** message.start of an automation admission: its async-result card's kind
   *  (gateway/session_automation.admission_display), a visible row in history. */
  display_kind?: string
  display_text?: string
  /** message.start of a visible human turn: public prompt fields for peer viewers. */
  user_text?: string
  user_attachment_refs?: string[]
  user_submission_id?: string
  user_prompt_deferred?: boolean
  /** message.start of a compiled queue batch: the deferred prompt joins several
   *  sends into one stored row, so any live bubble covers only part of it. */
  user_prompt_batch?: boolean
  cwd?: string
  branch?: string
  terminal_backend?: string
  credential_warning?: string
  install_warning?: string
  personality?: string
  usage?: Partial<UsageStats>
  // Canonical session.usage ticks carry cumulative counters at the payload top level; older ticker frames nest the desktop Usage shape above.
  api_calls?: number | null
  cache_read_tokens?: number | null
  completion_tokens?: number | null
  compression_count?: number | null
  context_length?: number | null
  context_source?: string | null
  input_tokens?: number | null
  last_prompt_tokens?: number | null
  output_tokens?: number | null
  prompt_tokens?: number | null
  tokens_per_s?: number | null
  total_tokens?: number | null
  // agent.terminal.output — live chunk for a read-only agent terminal tab
  process_id?: string
  chunk?: string
  // clarify.request
  request_id?: string
  question?: string
  // btw.complete / background.complete — id of the side/background task
  task_id?: string
  questions?: unknown
  answers?: Record<string, unknown>
  // connection request (manage_connections MCP targets — inline approval card)
  op_id?: string
  deadline_at?: number
  targets?: unknown
  action?: string
  reason?: string
  // approval server request (dangerous command / execute_code) — session-keyed
  command?: string
  description?: string
  // False when the backend forbids a permanent allow.
  allow_permanent?: boolean
  smart_denied?: boolean
  // secret.request (skill credential capture)
  env_var?: string
  prompt?: string
  // vault.unlock.request (external password-manager unlock)
  backend?: string
  display_name?: string
  /** vault.save_login.request / vault.code.request */
  origin?: string
  site?: string
  hint?: string
  // terminal.read.request / preview.read.request (GUI agent reading the
  // in-app terminal pane or the browser/preview pane)
  start?: number
  count?: number
  // status.update (kind=process → background process completion/watch-match)
  kind?: string
  /** status.update closing a compaction (`kind: 'compacted'`): what the attempt left behind. Absent from an
   *  older backend, which then reads as a success. */
  outcome?: 'compacted' | 'deferred' | 'failed' | 'skipped'
  // pane.reveal (agent focusing a desktop pane via the focus_pane tool)
  pane?: string
  // tour.request (tour tool — agent-guided driver.js walkthrough). `action`
  // and `steps` name the tour verb and step list; `surface` picks the app's
  // own DOM vs the preview pane's guest page. tip.show (tip tool — one accent
  // bubble with an arrow, no overlay) adds no fields of its own: it reuses
  // `selector`/`side` here plus `text`/`title`, and carries no request_id
  // because a tip is fire-and-forget.
  surface?: string
  selector?: string
  side?: string
  steps?: unknown
  step_index?: number
  // preview.act.request (drive_preview tool — agent clicking/typing/scrolling in
  // the in-app browser). `action` names the verb and `selector` is shared with
  // tour above; `ref` addresses an element from the last inventory.
  ref?: string
  submit?: boolean
  key?: string
  amount?: number
  to?: string
  max?: number
  // message.reaction (agent reacting via the react_to_message tool) — the
  // durable messages.id, that row's full reaction list after the write, and
  // the row's role so a live (not-yet-round-tripped) message can be matched.
  row_id?: number
  reactions?: MessageReaction[]
  role?: string
  // session.title (live auto-title push) — stored session id + generated title
  session_id?: string
  title?: string
  // session.info — the stored (durable) session id for this runtime session.
  // Lets the desktop app map runtime→stored for background sessions it hasn't
  // opened, so the sidebar working indicator updates without opening the chat.
  stored_session_id?: string
  // moa.reference / moa.aggregating (Mixture of Agents per-model relay)
  label?: string
  index?: number
  aggregator?: string
  // moa.progress / moa.phase (Mixture of Agents fan-out progress relay)
  refs_done?: number
  refs_total?: number
  phase?: string
  // message.complete — signals the final text was already previewed via
  // interim_assistant_callback, so the UI can settle instead of duplicating.
  response_previewed?: boolean
  // message.complete — a transform_llm_output hook rewrote the final text after streaming;
  // it authoritatively replaces the current turn's streamed text even without a prefix match.
  response_transformed?: MessageCompletePayload['response_transformed']
  // message.complete — `text` is a response this turn already delivered: it adds no text.
  response_reused?: MessageCompletePayload['response_reused']
  // message.complete — an interrupted turn its interrupter continues by itself (store/paused-replies.ts).
  paused?: MessageCompletePayload['paused']
  persisted_turn?: PersistedTurn | null
  // message.complete — the new chat a reply typed into a scheduled job's chat runs in.
  continued_session_id?: MessageCompletePayload['continued_session_id']
  // message.complete — history-commit note the gateway surfaced instead of dropping.
  warning?: string
  // message.complete with status "error" — `text` is streamed partial output
  // (keep it visible), not the error string.
  partial?: boolean
  // message.complete with status "error" — the failed turn was retained
  // backend-side and will replay through session.resume's inflight payload.
  recoverable?: boolean
  // Structured billing wall forwarded on message.complete when a turn fails
  // with FailoverReason.billing (shape mirrors @hermes/shared BillingBlock).
  billing?: BillingBlock
  failure_reason?: string
}
