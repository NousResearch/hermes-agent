import type { ThreadMessage } from '@assistant-ui/react'
import type { ModelOptionsResult } from '@hermes/shared'
import { SLASH_COMMAND_RE } from '@hermes/shared'

import type { QuickModelOption } from '@/app/chat/composer/types'
import type { ClientSessionState } from '@/app/types'
import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { labelWithoutLeadingRefs } from '@/components/assistant-ui/reference-kinds'
import {
  branchRowSessions,
  type ChatMessage,
  type ChatMessagePart,
  partsText,
  textPart,
  withStringText
} from '@/lib/chat-messages'
import { foldPersonalityName } from '@/lib/personalities'
import { rememberSentImageSource } from '@/lib/sent-image-sources'
import type { ComposerAttachment } from '@/store/composer'
import type { SessionInfo } from '@/types/hermes'

export { BUILTIN_PERSONALITIES } from '@/lib/personalities'

const THINKING_STATUS_PREFIX_RE =
  /^\s*(?:(?:[^\s.]{1,16})\s+)?(?:processing|thinking|reasoning|analyzing|pondering|contemplating|musing|cogitating|ruminating|deliberating|mulling|reflecting|computing|synthesizing|formulating|brainstorming)\.\.\.\s*/i

const EMPTY_THINKING_PLACEHOLDER_RE =
  /\b(?:current rewritten thinking|next thinking to process|provide the thinking content|don't see any .*thinking)\b/i

export function createClientSessionState(
  storedSessionId: string | null = null,
  messages: ChatMessage[] = []
): ClientSessionState {
  return {
    storedSessionId,
    messages,
    branch: '',
    cwd: '',
    model: '',
    provider: '',
    reasoningEffort: '',
    reasoningEffortWire: '',
    serviceTier: '',
    fast: false,
    yolo: false,
    personality: '',
    busy: false,
    awaitingResponse: false,
    streamId: null,
    sawAssistantPayload: false,
    adoptedRunningTurn: false,
    deferredBatchPrompt: false,
    pendingBranchGroup: null,
    interrupted: false,
    interimBoundaryPending: false,
    needsInput: false,
    runtimeStartedAt: Date.now(),
    turnStartedAt: null,
    turnLive: false,
    usage: null
  }
}

/**
 * Mark a freshly resumed slice's effort as not-yet-known. The deferred-build
 * resume reply has no `reasoning_effort`, and falling through to the profile
 * default would paint a level the built agent's `session.info` then replaces
 * (#79807). A slice whose effort was already reported (a fast build can beat
 * the resume reply) keeps it.
 */
export function markReasoningEffortPending(state: ClientSessionState): ClientSessionState {
  return state.reasoningEffortPending === false ? state : { ...state, reasoningEffortPending: true }
}

export function sessionTitle(session: SessionInfo): string {
  return session.title?.trim() || labelWithoutLeadingRefs(session.preview?.trim() ?? '') || 'Untitled session'
}

/** What a session is called before it has been sent — and before its composer
 *  has been typed into, which is the only thing that can name it earlier. */
export const NEW_SESSION_TITLE = 'New session'

/** A completion's reply text and its runtime footer: `text` ends with the footer for viewers that do
 *  not draw it themselves; here it is drawn under the reply, as the stored row's is. */
export function splitRuntimeFooter(text: string, footer: unknown): { footer?: string; text: string } {
  if (typeof footer !== 'string' || !footer) {
    return { text }
  }

  return { footer, text: text.endsWith(footer) ? text.slice(0, -footer.length).trimEnd() : text }
}

export function coerceGatewayText(value: unknown): string {
  if (typeof value === 'string') {
    return value
  }

  if (value === null || value === undefined) {
    return ''
  }

  if (Array.isArray(value)) {
    return value
      .map(item => {
        if (typeof item === 'string') {
          return item
        }

        if (item && typeof item === 'object') {
          const row = item as Record<string, unknown>

          if (typeof row.text === 'string') {
            return row.text
          }

          if (typeof row.output_text === 'string') {
            return row.output_text
          }
        }

        return ''
      })
      .join('')
  }

  if (typeof value === 'object') {
    const row = value as Record<string, unknown>

    if (typeof row.text === 'string') {
      return row.text
    }

    if (typeof row.output_text === 'string') {
      return row.output_text
    }

    try {
      return JSON.stringify(value)
    } catch {
      return ''
    }
  }

  return String(value)
}

/**
 * Normalize a reasoning/thinking text payload from the gateway.
 *
 * Only the leading status prefix (e.g. "Hermes is thinking...") and the
 * obvious placeholder echoes are stripped. We deliberately do NOT trim
 * the delta — reasoning streams as small chunks (often individual tokens
 * with leading or trailing spaces), and trimming each chunk before
 * concatenation collapses adjacent words together. Whitespace between
 * tokens belongs to the data, not chrome.
 */
export function coerceThinkingText(value: unknown): string {
  const raw = coerceGatewayText(value).replace(THINKING_STATUS_PREFIX_RE, '')

  return EMPTY_THINKING_PLACEHOLDER_RE.test(raw) ? '' : raw
}

export function isImageGenerationTool(name?: string): boolean {
  return name === 'image_generate'
}

export function contextPath(path: string, cwd: string): string {
  if (!cwd) {
    return path
  }

  const normalizedCwd = cwd.endsWith('/') ? cwd : `${cwd}/`

  return path.startsWith(normalizedCwd) ? path.slice(normalizedCwd.length) : path
}

// IDs are content-derived (`kind:value`), not uuids, so upsertAttachment's
// exact-match dedupe only catches a re-attach when the raw value matches
// byte-for-byte. Normalize the value first so a trailing slash, a `\` path
// separator, etc. don't slip past dedupe as a "different" attachment.
function normalizeAttachmentValue(kind: ComposerAttachment['kind'], value: string): string {
  const trimmed = value.trim()

  if (kind === 'url') {
    try {
      // The WHATWG URL parser only collapses an EMPTY path to '/' (bare
      // origin) — it does not treat '/a' and '/a/' as equivalent, so strip a
      // trailing slash ourselves once the URL is otherwise canonicalized
      // (scheme/host case, default ports, etc.).
      return new URL(trimmed).toString().replace(/\/+$/, '')
    } catch {
      return trimmed
    }
  }

  if (kind === 'file' || kind === 'folder' || kind === 'image' || kind === 'audio' || kind === 'video') {
    const posix = trimmed.replace(/\\/g, '/')

    // Don't collapse a bare root ('/' or 'C:/') down to an empty string.
    return posix.length > 1 ? posix.replace(/\/+$/, '') : posix
  }

  return trimmed
}

export function attachmentId(kind: ComposerAttachment['kind'], value: string): string {
  return `${kind}:${normalizeAttachmentValue(kind, value)}`
}

export function pathLabel(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() || path
}

export function attachmentDisplayText(attachment: ComposerAttachment): string | null {
  // Session switches / draft restores can leave undefined holes in the
  // composer attachments array (see AttachmentList's filter(Boolean) + #49624).
  // Every consumer funnels through here, so guard the chokepoint too.
  if (!attachment) {
    return null
  }

  if (attachment.kind === 'terminal' && attachment.detail) {
    return `\`\`\`terminal\n${attachment.detail.trim()}\n\`\`\``
  }

  if (attachment.refText) {
    return attachment.refText
  }

  if (attachment.kind === 'image') {
    const id = attachment.detail || attachment.path || attachment.label

    return id ? `@image:${formatRefValue(id)}` : null
  }

  // A clip shows as an `@file:` ref in the sent bubble, which plays audio/video
  // inline (DirectiveContent's playback kind). It is never prompt text: the
  // gateway queues the clip itself via media.attach.
  if (attachment.kind === 'audio' || attachment.kind === 'video') {
    const id = attachment.path || attachment.detail

    return id ? `@file:${formatRefValue(id, 'file')}` : null
  }

  return null
}

/**
 * Display ref for the optimistic (in-flight) user bubble.
 *
 * Images prefer their bounded base64 thumbnail over a file path. A raw `data:`
 * URL renders inline with zero network, while an `@image:<localpath>` ref would
 * route through `/api/media` and can 403 in remote mode. Full-resolution bytes
 * are loaded separately for the model and on-demand lightbox, not retained in
 * the optimistic message. `blob:` previews from OS drops bypass the data-URL
 * extract path and render as a markdown image instead (#63682).
 *
 * Everything else (files, folders, terminals, post-sync `@file:` refs) falls
 * through to `attachmentDisplayText`.
 */
export function optimisticAttachmentRef(attachment: ComposerAttachment): string | null {
  if (!attachment) {
    return null
  }

  if (attachment.kind === 'image') {
    // Object-URL previews from OS drops take precedence over the path ref:
    // markdown image keeps them out of the data-URL extract path while still
    // rendering inline in the optimistic bubble (#63682).
    if (attachment.previewUrl?.startsWith('blob:')) {
      // Percent-encode the alt text: a filename with `]` or parens in it would
      // otherwise break the Markdown-image form the directive parser matches
      // below, and the raw expression would leak into visible text (#123368).
      const alt = encodeURIComponent(attachment.label || 'image')

      return `![${alt}](${attachment.previewUrl})`
    }

    // Prefer a filesystem-backed `@image:<path>` ref so the in-flight bubble
    // renders through the same DirectiveImage path as a reloaded turn. That
    // component shows a bounded thumbnail inline (no full-resolution paint, so
    // the multi-image send freeze this design guards against does not return)
    // and hands the full-resolution file to the lightbox/download — fixing the
    // live-vs-reload fidelity gap where a sent screenshot stayed 512px until a
    // session reload rehydrated it (#93204). Remote gateways resolve the same
    // path over the authenticated media API, so no /api/media 403.
    const pathRef = attachment.path || attachment.detail

    if (pathRef) {
      return `@image:${formatRefValue(pathRef)}`
    }

    if (attachment.thumbnailUrl?.startsWith('data:')) {
      // No path to rehydrate from (e.g. pasted bytes): render the bounded
      // thumbnail inline. Full bytes remain available for the model upload.
      return attachment.thumbnailUrl
    }

    if (attachment.previewUrl?.startsWith('data:')) {
      // Backward compatibility for drafts created by older shells without a
      // separate thumbnail.
      return attachment.previewUrl
    }

    // A newly attached image with no path and no thumbnail yet: the queued
    // resize is still pending. Render nothing rather than paint the full source
    // and recreate the freeze if Send wins the race.
    return null
  }

  return attachmentDisplayText(attachment)
}

/** A sent bubble's refs, with each object-URL image preview's source file recorded for a resend
 *  (`staged`: the attachments the upload already put on the gateway). */
export function sentAttachmentRefs(
  attachments: readonly (ComposerAttachment | null | undefined)[],
  staged = false
): string[] {
  return attachments.flatMap(attachment => {
    rememberSentImageSource(attachment, staged)
    const ref = attachment ? optimisticAttachmentRef(attachment) : null

    return ref ? [ref] : []
  })
}

export function personalityNamesFromConfig(config: unknown): string[] {
  const root = config && typeof config === 'object' ? (config as Record<string, unknown>) : {}
  const agent = root.agent && typeof root.agent === 'object' ? (root.agent as Record<string, unknown>) : {}

  // The Python runtime (`hermes_cli.personality.available_personalities`) overlays
  // built-ins with the root-level `personalities` block, then `agent.personalities`
  // (agent wins on a name clash). Read both here so a root-registered persona the
  // CLI/gateway honour also reaches the GUI (#123297).
  // Fold each key the way the runtime does (`available_personalities`:
  // `str(name).strip().lower()`, dropping neutral spellings) so a case-variant,
  // whitespace-padded, or neutral-named block doesn't surface a row the runtime
  // can never resolve, and a root/agent case clash dedupes to one canonical name.
  const names = new Set<string>()

  for (const block of [root.personalities, agent.personalities]) {
    if (block && typeof block === 'object' && !Array.isArray(block)) {
      for (const name of Object.keys(block as Record<string, unknown>)) {
        const key = foldPersonalityName(name)

        if (key) {
          names.add(key)
        }
      }
    }
  }

  return [...names]
}

export function normalizePersonalityValue(value: string): string {
  // Share the runtime's canonical form with the dropdown reader (foldPersonalityName),
  // which also folds the `neutral` spelling this previously missed.
  return foldPersonalityName(value)
}

// Desktop prepends attachment ref tags (@image:, @file:, @url:, @folder:,
// @terminal:, @line:, @session:, @tool:, ...) to the submitted wire text. A
// slash command typed after those refs must still be detected — strip leading
// ref lines before testing the text for a command. Mirrors the gateway's
// _ATTACHMENT_REF_RE, but covers every ref kind the composer can emit.
const ATTACHMENT_REF_LINE_RE = /^@[a-z][a-z0-9-]*:[^\n]*\n?/i

export function stripAttachmentRefs(text: string): string {
  let current = text ?? ''

  while (true) {
    const next = current.replace(ATTACHMENT_REF_LINE_RE, '')

    if (next === current) {
      break
    }

    current = next
  }

  return current
}

export function isSlashCommandText(text: string): boolean {
  return SLASH_COMMAND_RE.test(stripAttachmentRefs(text).trimStart())
}

export function quickModelOptions(
  data: ModelOptionsResult | undefined,
  currentProvider: string,
  currentModel: string
): QuickModelOption[] {
  const seen = new Set<string>()
  const options: QuickModelOption[] = []

  const providers = [...(data?.providers ?? [])].sort((a, b) => {
    if (a.slug === currentProvider) {
      return -1
    }

    if (b.slug === currentProvider) {
      return 1
    }

    if (a.is_current) {
      return -1
    }

    if (b.is_current) {
      return 1
    }

    return 0
  })

  const add = (provider: string, providerName: string, model: string) => {
    const key = `${provider}:${model}`

    if (!model || seen.has(key)) {
      return
    }

    seen.add(key)
    options.push({ provider, providerName, model })
  }

  if (currentProvider && currentModel) {
    add(currentProvider, currentProvider, currentModel)
  }

  for (const provider of providers) {
    const models = [...(provider.models ?? [])].sort((a, b) => {
      if (provider.slug === currentProvider && a === currentModel) {
        return -1
      }

      if (provider.slug === currentProvider && b === currentModel) {
        return 1
      }

      return 0
    })

    for (const model of models) {
      add(provider.slug, provider.name, model)
    }

    if (options.length >= 8) {
      break
    }
  }

  return options.slice(0, 8)
}

// A message's display time. `timestamp` (Unix seconds) is authoritative when
// present. Without it we fall back to *now* rather than digging digits out of
// the id: message ids come in incompatible shapes — `assistant-<ms>`,
// `<seconds>-<i>-<role>`, session-style `20260728_184420_…` — and feeding any
// of them to `new Date()` (which reads ms) lands on the 1970 epoch, rendering
// as an absurd "20663d ago". A timestamp-less message is a freshly created
// optimistic/streaming one, so *now* is the right age anyway.
export function messageCreatedAt(message: Pick<ChatMessage, 'timestamp'>, nowMs = Date.now()): Date {
  return typeof message.timestamp === 'number' && Number.isFinite(message.timestamp) && message.timestamp > 0
    ? new Date(message.timestamp * 1000)
    : new Date(nowMs)
}

function pluginCardMeta(message: ChatMessage): { pluginCard?: ChatMessage['pluginCard'] } {
  return message.pluginCard ? { pluginCard: message.pluginCard } : {}
}

// The safety-refused notice rides metadata.custom on the system row, like
// asyncResult — extracted so toRuntimeMessage keeps its complexity in budget.
function contentRefusedMeta(
  message: ChatMessage
): { contentRefused: NonNullable<ChatMessage['contentRefused']> } | Record<string, never> {
  return message.contentRefused ? { contentRefused: message.contentRefused } : {}
}

function compactionBoundaryMeta(
  message: ChatMessage
): { compactionBoundary: true } | Record<string, never> {
  return message.compactionBoundary ? { compactionBoundary: true } : {}
}

// The failure notice's original-prompt payload rides metadata.custom on the
// system row (the inline retry owns the resend; the row stays the notice).
function failedTurnRetryMeta(
  message: ChatMessage
): { failedTurnRetry: NonNullable<ChatMessage['failedTurnRetry']> } | Record<string, never> {
  return message.failedTurnRetry ? { failedTurnRetry: message.failedTurnRetry } : {}
}

// The thread's stopped mark (AssistantMessage's StoppedNotice). A reply the next
// turn went on with keeps `interrupted` but is not drawn as stopped.
const stoppedMark = (message: ChatMessage) => (message.interrupted && !message.continued ? { interrupted: true } : {})

// Every stored row of the turn and its user rows (prompt, then steers), from its
// completion receipt. The live copy of a turn binds stored ids to few of its
// bubbles (a stopped turn to none), so this is what ties it to the stored copy a
// newest-page re-read brings in its place (thread/row-keys.ts `receiptRows`).
function turnRowsMeta(
  message: ChatMessage
): { turnRowIds: number[]; turnUserRowIds: number[] } | Record<string, never> {
  const receipt = message.persistedTurn
  const rowIds = (values: unknown[]) =>
    values.filter((row): row is number => typeof row === 'number' && Number.isInteger(row))
  const rows = rowIds(receipt?.row_ids ?? [])
  const listed = rowIds(receipt?.user_row_ids ?? [])

  return rows.length
    ? { turnRowIds: rows, turnUserRowIds: listed.length ? listed : rowIds([receipt?.user_row_id]) }
    : {}
}

/** What AssistantMessage's footer gates on: sealed interims drop the footer, and Branch reads the
 *  sessions of the reply's active stored rows (branchableAt). */
function footerGates(message: ChatMessage): { branchRowSessions?: string[]; interim?: true } {
  const sessions = branchRowSessions(message)

  return {
    ...(message.interim ? { interim: true as const } : {}),
    ...(sessions ? { branchRowSessions: sessions } : {})
  }
}

// A prompt's send identity, which outlives its live → stored re-key (voice captions anchor on it),
// and whether the row is words said to Voice Chat while a turn worked (captions said after it
// follow it).
function submissionMeta(message: ChatMessage): { submissionId?: string; voiceAside?: true } {
  return {
    ...(message.submissionId ? { submissionId: message.submissionId } : {}),
    ...(message.voiceAside ? { voiceAside: true as const } : {})
  }
}

/** The prompt row's runtime shape: its text parts, attachments, reactions and send identity. */
function userRuntimeMessage(
  message: ChatMessage,
  parts: ChatMessagePart[],
  createdAt: Date,
  reactionMeta: { reactions?: ChatMessage['reactions']; rowId?: ChatMessage['rowId'] },
  timelineMeta: { timelineTimestamp?: number }
): ThreadMessage {
  return {
    id: message.id,
    role: 'user',
    content: parts.filter((part): part is Extract<ChatMessagePart, { type: 'text' }> => part.type === 'text'),
    attachments: [],
    createdAt,
    metadata: {
      custom: {
        attachmentRefs: message.attachmentRefs ?? [],
        ...reactionMeta,
        ...timelineMeta,
        ...submissionMeta(message),
        ...(message.legacyProcessNotice ? { legacyProcessNotice: true } : {}),
        ...(message.replyTo ? { replyTo: message.replyTo } : {})
      }
    }
  } as ThreadMessage
}

/** The system row's runtime shape: its text plus the notice flags that ride custom. */
function systemRuntimeMessage(
  message: ChatMessage,
  parts: ChatMessagePart[],
  createdAt: Date,
  timelineMeta: { timelineTimestamp?: number }
): ThreadMessage {
  return {
    id: message.id,
    role: 'system',
    content: [textPart(partsText(parts))],
    createdAt,
    metadata: {
      custom: {
        ...timelineMeta,
        ...(message.rowId !== undefined ? { rowId: message.rowId } : {}),
        ...(message.asyncResult ? { asyncResult: message.asyncResult } : {}),
        ...(message.asyncResultKind ? { asyncResultKind: message.asyncResultKind } : {}),
        ...(message.processNotice ? { processNotice: true } : {}),
        ...(message.scheduledReport ? { scheduledReport: message.scheduledReport } : {}),
        ...(message.slashSegments ? { slashSegments: message.slashSegments } : {}),
        ...pluginCardMeta(message),
        ...compactionBoundaryMeta(message),
        ...contentRefusedMeta(message),
        ...failedTurnRetryMeta(message)
      }
    }
  } as ThreadMessage
}

export function toRuntimeMessage(message: ChatMessage): ThreadMessage {
  const role =
    message.role === 'user' || message.role === 'assistant' || message.role === 'system' ? message.role : 'assistant'

  // assistant-ui's conversion calls string methods on every text and reasoning part, above every
  // per-message boundary: one non-string `text` took the whole workspace pane down. Rows are made
  // text where they enter the chat; this covers a row written into the store some other way.
  const parts = withStringText(message.parts)

  const createdAt = messageCreatedAt(message)

  // Reactions and the durable row id ride metadata.custom for every role — the
  // established channel for per-message extras (attachmentRefs below).
  const reactionMeta = {
    ...(message.rowId !== undefined ? { rowId: message.rowId } : {}),
    ...(message.reactionRowId !== undefined ? { reactionRowId: message.reactionRowId } : {}),
    ...(message.reactions?.length ? { reactions: message.reactions } : {})
  }

  const timelineMeta =
    typeof message.timestamp === 'number' && Number.isFinite(message.timestamp) && message.timestamp > 0
      ? { timelineTimestamp: message.timestamp }
      : {}

  if (role === 'user') {
    return userRuntimeMessage(message, parts, createdAt, reactionMeta, timelineMeta)
  }

  if (role === 'system') {
    return systemRuntimeMessage(message, parts, createdAt, timelineMeta)
  }

  return {
    id: message.id,
    role,
    content: parts as Extract<ThreadMessage, { role: 'assistant' }>['content'],
    createdAt,
    status: message.error
      ? { type: 'incomplete', reason: 'error', error: message.error }
      : message.pending
        ? { type: 'running' }
        : { type: 'complete', reason: 'stop' },
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {
        ...footerGates(message),
        ...stoppedMark(message),
        ...timelineMeta,
        ...(message.completedAt !== undefined ? { timelineCompletedAt: message.completedAt } : {}),
        ...(message.durationS !== undefined ? { durationS: message.durationS } : {}),
        ...(message.runtimeFooter ? { runtimeFooter: message.runtimeFooter } : {}),
        // Structured failure layer for the error card (see lib/error-surface).
        ...(message.errorSurface ? { errorSurface: message.errorSurface } : {}),
        // A failure a later reply already got past: painted as a history line, not a card.
        resolvedError: message.resolvedError,
        ...turnRowsMeta(message),
        // A turn behind a hidden prompt: the response's work fold starts a new stretch here.
        ...(message.afterHiddenPrompt ? { afterHiddenPrompt: true } : {}),
        ...reactionMeta
      }
    }
  } as ThreadMessage
}

export type ToolMergeCache = WeakMap<
  ChatMessage,
  { merged: ChatMessage; parts: ChatMessagePart[]; prev: ChatMessage; prevParts: ChatMessagePart[] }
>

export function createToolMergeCache(): ToolMergeCache {
  return new WeakMap()
}

// A settled assistant message with only tool calls — no prose, no reasoning.
// The model routinely emits a follow-up batch of calls as its own text-less
// message; on screen it looks like one continuous run, but assistant-ui can't
// group tool calls across a message boundary.
function isToolOnlyAssistant(message: ChatMessage): boolean {
  return (
    message.role === 'assistant' &&
    !message.pending &&
    !message.error &&
    !message.hidden &&
    message.parts.length > 0 &&
    message.parts.every(part => part.type === 'tool-call')
  )
}

/**
 * Concatenate a tool-only follow-up message's parts onto its predecessor's,
 * dropping any incoming `tool-call` part whose `toolCallId` the predecessor
 * already carries. A repeated id here is the SAME call re-attached (structural
 * carry-over re-adding a cached row's tool calls, or a live-turn projection
 * that also exists as a committed row — #87857): folding both copies into one
 * message manufactures the duplicate key that crashes assistant-ui's
 * `useResources`, and renaming it would render the same call twice. Genuinely
 * new calls in the same follow-up row are preserved.
 */
export function concatToolPartsUnique(
  prevParts: readonly ChatMessagePart[],
  nextParts: readonly ChatMessagePart[]
): ChatMessagePart[] {
  const seen = new Set<string>()

  for (const part of prevParts) {
    if (part.type === 'tool-call' && part.toolCallId) {
      seen.add(part.toolCallId)
    }
  }

  const out = [...prevParts]

  for (const part of nextParts) {
    if (part.type === 'tool-call' && part.toolCallId) {
      if (seen.has(part.toolCallId)) {
        continue
      }

      seen.add(part.toolCallId)
    }

    out.push(part)
  }

  return out
}

/**
 * Fold each settled tool-only assistant message into the preceding assistant
 * message so its calls join that message's tool group (and can collapse into
 * the auto-scrolling window). Render-only — never mutates the `$messages` store
 * — and settle-only: pending messages are left alone, so a live turn is never
 * merged/un-merged mid-stream. `cache` keys merged results by source identity,
 * so a stable turn yields stable merged objects (no re-render churn).
 */
export function coalesceToolOnlyAssistants(messages: ChatMessage[], cache: ToolMergeCache): ChatMessage[] {
  const out: ChatMessage[] = []

  for (const message of messages) {
    const prev = out.at(-1)

    // A bubble that starts another turn (afterHiddenPrompt) keeps its own row: merged, its calls
    // read as the earlier reply's and folded under that reply's "Worked for" line.
    if (
      prev &&
      prev.role === 'assistant' &&
      !prev.pending &&
      !prev.hidden &&
      !message.afterHiddenPrompt &&
      isToolOnlyAssistant(message)
    ) {
      const cached = cache.get(message)

      const merged =
        cached && cached.prev === prev && cached.prevParts === prev.parts && cached.parts === message.parts
          ? cached.merged
          : {
              ...prev,
              // The folded bubble is where the reply ends now, so a stop there is the reply's stop. It is not
              // lost when the bubble above was never stopped, and not hidden by that bubble's `continued`
              // (the reply went on after an earlier stop).
              ...(message.interrupted ? { interrupted: true, continued: message.continued } : {}),
              completedAt: [prev.completedAt, message.completedAt, ...message.parts.map(part => part.completedAt)]
                .filter((value): value is number => value !== undefined)
                .reduce<number | undefined>(
                  (latest, value) => (latest === undefined ? value : Math.max(latest, value)),
                  undefined
                ),
              parts: concatToolPartsUnique(prev.parts, message.parts)
            }

      cache.set(message, { merged, parts: message.parts, prev, prevParts: prev.parts })
      out[out.length - 1] = merged

      continue
    }

    out.push(message)
  }

  return out
}
