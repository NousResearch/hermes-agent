import { skillInvocationText } from '@hermes/shared'

import { formatRefValue } from '@/components/assistant-ui/directive-text'
import {
  splitLeadingAttachmentRefs,
  unquoteReferenceValue,
  unwrapReferenceValue
} from '@/components/assistant-ui/reference-kinds'
import { extractImageRefs } from '@/lib/embedded-images'
import { parseErrorSurface } from '@/lib/error-surface'
import { dedupeGeneratedImageEchoesInParts } from '@/lib/generated-images'
import { splitFencedCode } from '@/lib/markdown-preprocess'
import { liftMediaHints } from '@/lib/media-attachments'
import { isTodoToolName } from '@/lib/todos'
import { parseReplyTo } from '@/store/reply-target'
import type { MessageReaction, SessionMessage } from '@/types/hermes'

import { startsHiddenTurn } from './hidden-turn'
import {
  assistantTextPart,
  chatMessageText,
  dedupeRepeatedTextInParts,
  reasoningPart,
  reasoningTextFromDetails,
  renderMediaTags,
  textPart
} from './parts'
import { parsePluginCard } from './plugin-card'
import { legacyCronReport, scheduledReportField } from './scheduled-report'
import { storedRendererId, storedRowId } from './stored-ids'
import { storedSubmissionIds } from './submission-ids'
import { textFromUnknown } from './text-coerce'
import {
  applyStoredToolResult,
  applyStoredToolResultToParts,
  storedToolMessagePart,
  toolPartFromStoredCall,
  withUniqueToolCallIds
} from './tool-parts'
import type { ChatMessage, ChatMessagePart } from './types'

const ATTACHED_CONTEXT_MARKER_RE = /(?:^|\n)--- Attached Context ---\s*\n/
// A background-process heartbeat wake persisted by a backend older than the
// one that types those rows `display_kind=hidden`. It is model scaffolding,
// not something the user wrote, so it never paints as a bubble.
const LEGACY_HEARTBEAT_ROW_RE = /^\[Background process \S+ heartbeat #\d+ /
// Older sessions persisted these internal user-role prompts before they were typed
// display_kind=hidden. Use exact text except for the dynamically named dropped-tools
// prompt, so an actual user question that merely starts similarly stays visible.
const LEGACY_CONTINUATION_NUDGES = new Set([
  '[System: The previous response was cut off by a network error mid-stream — a transport interruption, NOT a change in your capabilities. Your tools are still fully available; call them as normal and ignore any earlier claim that you lack tool access. Continue the task from where you left off. Do not restart or repeat prior text.]',
  '[System: The previous response was cut off by a network error mid-stream. Continue exactly where you left off. Do not restart or repeat prior text. Finish the answer directly.]',
  '[System: Your previous response was truncated by the output length limit. Continue exactly where you left off. Do not restart or repeat prior text. Finish the answer directly.]',
  '[System: Your previous response contained only internal reasoning and never produced a visible answer or tool call. Do not keep thinking. Produce your final answer as plain text now (or make the tool call you were planning).]',
  '[System: Continue now. Execute the required tool calls and only send your final answer after completing the task.]',
  '[System: Your previous message ended the turn with a fragment that is not a usable answer. If the task is unfinished, continue it and then give the complete answer. If that fragment WAS your complete answer, send it again exactly as before.]',
  'Your previous turn indicated a tool call but none was included. Do not narrate a plan or restate intent — issue the actual tool call now to continue the task.',
  'You just executed tool calls but returned an empty response. Please process the tool results above and continue with the task.',
  "You've reached the maximum number of tool-calling iterations allowed. Please provide a final response summarizing what you've found and accomplished so far, without calling any more tools.",
  'Continue from the compressed conversation context above. This marker exists because no human user turn was available.',
  'Continue from the compressed conversation context above. This marker exists because the compacted transcript contained no preserved user turn.'
])
const LEGACY_DROPPED_TOOLS_NUDGE_RE =
  /^\[System: Your previous tool call \([^)]+\) was too large and the stream timed out before it could be delivered\. Do NOT retry the same tool call with the same large content\. Instead, break the content into multiple smaller tool calls \(e\.g\. use multiple patch calls or write smaller files\)\. Each tool call's arguments must be under ~8K tokens to avoid stream timeouts\. The cut was a transport interruption, not a capability change — your tools remain fully available\.\]$/
const CONTEXT_WARNINGS_MARKER_RE = /(?:^|\n)--- Context Warnings ---[\s\S]*$/
const CONTEXT_REF_RE = /@(file|folder|url|image|tool|terminal):(?:"[^"\n]+"|'[^'\n]+'|`[^`\n]+`|\S+)/g

// Native ingress persists the image-routing hints followed by one placeholder
// per flattened image part. Recognize that suffix only, not quoted caption prose.
function persistedImageRefs(text: string) {
  const suffix = /\n\n((?:\[Image attached(?: at)?: [^\n]+\]\n)+)((?:\[screenshot\](?:\n|$))+)$/.exec(text)

  if (!suffix) { return extractImageRefs(text) }
  const paths = [...suffix[1].matchAll(/^\[Image attached(?: at)?: (.+)\]$/gm)].map(match => match[1])

  if (paths.length !== suffix[2].split('[screenshot]').length - 1) { return extractImageRefs(text) }
  const extracted = extractImageRefs(text.slice(0, suffix.index))

  return { cleanedText: extracted.cleanedText, refs: [...extracted.refs, ...paths.map(path => `@image:${formatRefValue(path)}`)] }
}

const MEDIA_LINE_RE = /^MEDIA:\s*(\S(?:.*\S)?)$/
const FILE_REF_LINE_RE = /^@file:(\S.*)$/
const ABSOLUTE_MEDIA_PATH_RE = /^(?:\/|~\/|[a-z]:[\\/]|\\\\|file:)/i

/**
 * A user turn from the mobile app carries its voice note as a `MEDIA:<absolute path>` line plus
 * an `@file:<relative path>` line naming the same file, after a line of prose. Neither is a
 * leading ref, so the bubble painted the `MEDIA:` line as text and the relative ref's player
 * under the pinned bubble's clamp (#167008). Lift each whole-line absolute `MEDIA:` path into one
 * `@file:` attachment ref, the absolute path that plays on every host, and drop the relative
 * line naming the same file. Fenced code (nested fences included) is left exactly as written.
 */
function persistedMediaRefs(text: string) {
  const segments = splitFencedCode(text)

  const media = segments.flatMap(segment =>
    segment.code
      ? []
      : segment.text.split('\n').flatMap(line => {
          const value = MEDIA_LINE_RE.exec(line.trim())?.[1]
          const path = value ? unquoteReferenceValue(value) : ''

          return path && ABSOLUTE_MEDIA_PATH_RE.test(path) ? [{ line, path }] : []
        })
  )

  if (!media.length) {
    return null
  }

  const lifted = new Set(media.map(({ line }) => line))
  const paths = media.map(({ path }) => path.replace(/\\/g, '/'))

  const namesLiftedFile = (line: string) => {
    const value = FILE_REF_LINE_RE.exec(line.trim())?.[1]
    const relative = value ? unwrapReferenceValue(value).replace(/\\/g, '/').replace(/^\.\//, '') : ''

    return Boolean(relative) && !ABSOLUTE_MEDIA_PATH_RE.test(relative) && paths.some(path => path.endsWith(`/${relative}`))
  }

  const cleanedText = segments
    .map(segment =>
      segment.code
        ? segment.text
        : segment.text
            .split('\n')
            .filter(line => !lifted.has(line) && !namesLiftedFile(line))
            .join('\n')
    )
    .join('')
    .trim()

  return { cleanedText, refs: media.map(({ path }) => `@file:${formatRefValue(path, 'file')}`) }
}

/** A stored user prompt's text minus the refs its bubble shows in the attachment row below it:
 *  the leading `@file:` block, voice notes and other `MEDIA:` files, then `@image:` refs. */
function userTurnAttachmentRefs(text: string, { keepMediaLines = false } = {}) {
  const clips = liftMediaHints(text, formatRefValue)
  const images = persistedImageRefs(clips.text)
  const media = keepMediaLines ? null : persistedMediaRefs(images.cleanedText)
  const files = splitLeadingAttachmentRefs(media?.cleanedText ?? images.cleanedText)
  const refs = [...files.refs, ...(media?.refs ?? []), ...images.refs, ...clips.refs]

  return { refs: refs.length ? refs : undefined, text: files.text }
}

// Gateway routing note for Discord turns (gateway/run_inbound.py::discord_triggering_note).
// Current gateways persist the authored text; this heals rows written before that fix. Only
// the note is model-facing — the `[Replying to: …]` pointer next to it is kept.
const DISCORD_TRIGGERING_NOTE_RE =
  /(^|\n)\[Triggering message id: `[^`\n]*` — use as `message_id` for reply\/react\/pin via the discord tools\.\]\n*/

/**
 * Backend history projection authorizes/sanitizes public commentary before it
 * reaches Desktop. Raw Responses sidecars are used only for final-answer fallback;
 * phase=analysis and raw phase=commentary are never promoted to assistant text.
 */
function codexMessageItemText(message: SessionMessage): { commentary: string[]; reply: string } {
  let items = message.codex_message_items

  const commentary = Array.isArray(message.display_commentary)
    ? message.display_commentary.filter((part): part is string => typeof part === 'string' && Boolean(part.trim()))
    : []

  const replies: string[] = []

  // REST carries SQLite JSON text; RPC history carries the decoded list.
  if (typeof items === 'string') {
    try {
      items = JSON.parse(items)
    } catch {
      return { commentary, reply: '' }
    }
  }

  if (!Array.isArray(items)) {
    return { commentary, reply: '' }
  }

  for (const item of items) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      continue
    }

    const record = item as Record<string, unknown>

    if (record.type !== 'message' || record.role !== 'assistant') {
      continue
    }

    const phase = typeof record.phase === 'string' ? record.phase.trim().toLowerCase() : ''

    if (phase === 'analysis' || phase === 'commentary' || !Array.isArray(record.content)) {
      continue
    }

    const chunks: string[] = []

    for (const part of record.content) {
      if (!part || typeof part !== 'object' || Array.isArray(part)) {
        continue
      }

      const partRecord = part as Record<string, unknown>

      if ((partRecord.type === 'output_text' || partRecord.type === 'text') && typeof partRecord.text === 'string') {
        chunks.push(partRecord.text)
      }
    }

    const text = chunks.join('')

    if (text) {
      replies.push(text)
    }
  }

  return { commentary, reply: replies.join('') }
}

function displayContentForMessage(role: SessionMessage['role'], content: unknown): string {
  const rawText = textFromUnknown(content)

  if (role !== 'user') {
    return rawText
  }

  const textContent = rawText.replace(DISCORD_TRIGGERING_NOTE_RE, '$1')

  // A `/skill` turn is stored expanded (the whole skill body). Current
  // gateways project it to the invocation before it ever reaches us; this is
  // the fallback for an older backend that still ships the raw payload.
  const invocation = skillInvocationText(textContent)

  if (invocation) {
    return invocation
  }

  const marker = textContent.match(ATTACHED_CONTEXT_MARKER_RE)

  if (!marker || marker.index === undefined) {
    return textContent.replace(CONTEXT_WARNINGS_MARKER_RE, '').trim()
  }

  const visibleText = textContent.slice(0, marker.index).replace(CONTEXT_WARNINGS_MARKER_RE, '').trim()
  const attachedContext = textContent.slice(marker.index + marker[0].length)
  const refs = [...new Set(Array.from(attachedContext.matchAll(CONTEXT_REF_RE)).map(match => match[0]))]

  // The prose keeps the `@file:` token the user typed, so it already chips in
  // place. Only hoist a ref the prose is missing — a turn persisted by an older
  // backend that stripped the tokens. Re-listing an inline ref would chip twice.
  const missing = refs.filter(ref => !visibleText.includes(ref))

  return [missing.join('\n'), visibleText].filter(Boolean).join('\n\n') || visibleText
}

function transcriptContent(
  displayKind: SessionMessage['display_kind'],
  role: SessionMessage['role'],
  content: string
): string | null {
  if (displayKind === 'hidden') {
    return null
  }

  // Already typed rows have an authoritative display kind. Fallback detection
  // only applies to historical, untyped user messages.
  if (role !== 'user' || displayKind) {
    return content
  }
  const text = content.trim()
  if (LEGACY_HEARTBEAT_ROW_RE.test(text) || LEGACY_CONTINUATION_NUDGES.has(text) || LEGACY_DROPPED_TOOLS_NUDGE_RE.test(text)) {
    return null
  }
  return content
}

/**
 * Backend-authored transcript notices. The gateway persists these itself and no
 * view "sent" them, so they render as system rows.
 */
const NOTICE_DISPLAY_KINDS = [
  'model_switch',
  'async_delegation_complete',
  'process_complete',
  'auto_continue',
  'personality_switch',
  // Hermes closing a failed turn, not the model speaking.
  'failed_turn',
  // A safety-refused turn retained for display: the user's own message, shown
  // greyed with a notice. Rendered through the system path, never a user bubble.
  'content_refused',
  // A plugin's card (`ctx.post_card`): a note no one typed, rendered by the plugin.
  'plugin_card'
] as const

// agent/turn_failure_copy.py::CONTENT_REFUSED_DISPLAY_KIND. The retained turn
// arrives as a single `user` row carrying the user's original message plus a
// notice in display_metadata.content_refused (CONTENT_REFUSED_METADATA_KEY).
const CONTENT_REFUSED_DISPLAY_KIND = 'content_refused'

function isMachineNotice(displayKind: SessionMessage['display_kind']): boolean {
  return displayKind !== undefined && (NOTICE_DISPLAY_KINDS as readonly string[]).includes(displayKind)
}

// A remote backend older than this app serves display_metadata as raw JSON text,
// and `in` throws on a primitive — which used to fail the whole session resume.
function parseDisplayMetadata(metadata: SessionMessage['display_metadata']): null | Record<string, unknown> {
  let parsed: unknown = metadata

  if (typeof parsed === 'string') {
    try {
      parsed = JSON.parse(parsed)
    } catch {
      return null
    }
  }

  return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null
}

// A micro-compaction merge (`display_metadata.model_only`) is the model's copy of prompts whose originals
// the history shows: the owner's resume snapshot keeps it as an undo target, and it is never painted.
function isPainted(message: SessionMessage): boolean {
  return parseDisplayMetadata(message.display_metadata)?.model_only !== true
}

// `agent/conversation_loop.py::_failed_turn_display_metadata`: the failed turn's error card,
// kept on its boundary row so a reopened session shows it after the live frame is gone.
function failedTurnError(
  metadata: SessionMessage['display_metadata']
): null | Pick<ChatMessage, 'error' | 'errorSurface'> {
  const parsed = parseDisplayMetadata(metadata)
  const rawError = typeof parsed?.error === 'string' && parsed.error.trim() ? parsed.error : ''
  const errorSurface = parseErrorSurface(parsed?.error_surface, rawError)

  if (!errorSurface) {
    return null
  }

  const error = rawError || errorSurface.code

  return { error, errorSurface }
}

const FAILED_TURN_RETRY_PHRASE_RE = /\bSend it again\b/

// The notice's own resend invitation is the phrase the inline button replaces.
// Only the failed-turn boundary carries it, and only when the prompt it closes
// is still on the transcript (the previous user row), so the retry can resubmit
// that exact prompt with its original attachment refs.
function failedTurnRetryField(
  message: SessionMessage,
  notice: string | null | undefined,
  result: ChatMessage[],
  messages: SessionMessage[],
  index: number
): Pick<ChatMessage, 'failedTurnRetry'> | Record<string, never> {
  if (message.display_kind !== 'failed_turn' || !notice?.trim() || !FAILED_TURN_RETRY_PHRASE_RE.test(notice)) {
    return {}
  }

  // A hidden prompt (heartbeat / widget wake) is often dropped from the painted
  // result entirely. Check the source rows first: binding the notice to an
  // earlier visible prompt would rewind a different turn.
  const sourceUser = messages.slice(0, index).findLast(candidate => candidate.role === 'user')

  if (!sourceUser || sourceUser.display_kind === 'hidden') {
    return {}
  }

  const userIndex = result.findLastIndex(candidate => candidate.role === 'user')
  const user = userIndex >= 0 ? result[userIndex] : null

  if (!user || user.hidden) {
    return {}
  }

  // The notice closes the prompt directly: a completed reply after that row
  // means the failure belongs to an older turn, not to this prompt.
  if (result.slice(userIndex + 1).some(candidate => candidate.role === 'assistant' && !candidate.error)) {
    return {}
  }

  const prompt = chatMessageText(user).trim()
  const attachmentRefs = user.attachmentRefs ?? []

  if (!prompt && !attachmentRefs.length) {
    return {}
  }

  return {
    failedTurnRetry: {
      prompt,
      ...(attachmentRefs.length ? { attachmentRefs } : {})
    }
  }
}

function appendFailedTurnCard(result: ChatMessage[], message: SessionMessage, index: number, rowId?: number): boolean {
  const failure = message.display_kind === 'failed_turn' ? failedTurnError(message.display_metadata) : null

  if (!failure) {
    return false
  }

  // The free-limit card already explains why this prompt stopped and offers the
  // resend. It represents the durable boundary itself, not an extra zero-row
  // card followed by a contradictory generic "send it again" notice.
  const replacesNotice = failure.errorSurface?.code === 'free_plan_limit'
  result.push({
    id: storedRendererId(message, 'error') ?? `${message.timestamp || Date.now()}-${index}-failed-turn-error`,
    role: 'assistant',
    parts: [],
    pending: false,
    serverRowSpan: replacesNotice ? 1 : 0,
    ...(replacesNotice && rowId !== undefined ? { rowId } : {}),
    ...failure,
    ...(message.timestamp ? { timestamp: message.timestamp } : {})
  })

  return replacesNotice
}

// agent/turn_failure_copy.py::CONTENT_REFUSED_NOTICE, stored under
// display_metadata.content_refused.notice. Absent on older backends — the
// renderer falls back to an i18n string then.
function contentRefusedNotice(metadata: SessionMessage['display_metadata']): string | undefined {
  const refused = parseDisplayMetadata(metadata)?.content_refused

  if (!refused || typeof refused !== 'object') {
    return undefined
  }

  const notice = (refused as Record<string, unknown>).notice

  return typeof notice === 'string' && notice.trim() ? notice : undefined
}

// The spreadable contentRefused field for a hydrated row: present only on a
// retained safety-refused turn, carrying its notice when the backend supplied
// one. Extracted so toChatMessages keeps its complexity within the ratchet.
function contentRefusedField(
  message: SessionMessage
): { contentRefused: { notice?: string } } | Record<string, never> {
  if (message.display_kind !== CONTENT_REFUSED_DISPLAY_KIND) {
    return {}
  }

  const notice = contentRefusedNotice(message.display_metadata)

  return { contentRefused: notice ? { notice } : {} }
}

function timelineTaskCount(metadata: SessionMessage['display_metadata']): number | undefined {
  const count = parseDisplayMetadata(metadata)?.task_count

  return typeof count === 'number' ? count : undefined
}

function timelineDisplayText(metadata: SessionMessage['display_metadata']): string | undefined {
  const text = parseDisplayMetadata(metadata)?.display_text

  return typeof text === 'string' && text.trim() ? text : undefined
}

function promptSubmission(message: SessionMessage): Pick<ChatMessage, 'submissionId' | 'submissionIds'> {
  const [first, ...rest] = message.role === 'user' ? storedSubmissionIds(message.display_metadata) : []

  return first ? { submissionId: first, ...(rest.length > 0 ? { submissionIds: [first, ...rest] } : {}) } : {}
}

// `session_rules/turns.py::VOICE_ASIDE_DISPLAY_METADATA_KEY`.
// `display_metadata.reply_to` (HADESK-838): the quote a user turn replied to, stored so the
// header renders after reload and compaction even though the original may be gone.
function replyToField(message: SessionMessage): Pick<ChatMessage, 'replyTo'> {
  const replyTo = message.role === 'user' ? parseReplyTo(parseDisplayMetadata(message.display_metadata)?.reply_to) : undefined

  return replyTo ? { replyTo } : {}
}

function voiceAsideField(message: SessionMessage): Pick<ChatMessage, 'voiceAside'> {
  return message.role === 'user' && parseDisplayMetadata(message.display_metadata)?.voice_aside === true
    ? { voiceAside: true }
    : {}
}

function messageInterrupted(metadata: SessionMessage['display_metadata']): boolean {
  return parseDisplayMetadata(metadata)?.interrupted === true
}

function pluginCardField(message: SessionMessage): Pick<ChatMessage, 'pluginCard'> {
  if (message.display_kind !== 'plugin_card') {
    return {}
  }

  const pluginCard = parsePluginCard(parseDisplayMetadata(message.display_metadata)?.plugin_card)

  return pluginCard ? { pluginCard } : {}
}

/** An assistant row read into the tool bubble before it. A reply stopped after a
 *  tool round folds in here, and its row still says the reply was stopped. */
function foldIntoToolBubble(
  bubble: ChatMessage,
  message: SessionMessage,
  parts: ChatMessagePart[],
  durableComplete: boolean | undefined
): void {
  bubble.parts = [...bubble.parts, ...parts]
  bubble.durableComplete = durableComplete

  if (messageInterrupted(message.display_metadata)) {
    bubble.interrupted = true
  }
}

function messageReactions(metadata: SessionMessage['display_metadata']): MessageReaction[] {
  const reactions = parseDisplayMetadata(metadata)?.reactions

  if (!Array.isArray(reactions)) {
    return []
  }

  return reactions.filter(
    (r): r is MessageReaction => Boolean(r) && typeof r === 'object' && typeof (r as MessageReaction).emoji === 'string'
  )
}

// Only parse producer-owned boundaries, never render the model's task preamble.
// Older backends can persist an unwrapped result rather than an envelope.
function asyncResultBody(content: string): string | undefined {
  let bodies = [content]

  if (content.startsWith('[IMPORTANT: ')) {
    // Background-process completion: one `[IMPORTANT: …]` block per process, a batch header first.
    bodies = content
      .split(/\n\n(?=\[IMPORTANT: )/)
      .map(block => block.replace(/^\[IMPORTANT:\s*/, '').replace(/\]$/, ''))
      .filter(block => !/^\d+ background processes completed\./.test(block))
  } else if (content.startsWith('[ASYNC DELEGATION')) {
    if (content.startsWith('[ASYNC DELEGATION BATCH COMPLETE')) {
      // Task goals can span lines; stopping at a newline leaks the next goal and transcript footer.
      bodies = content.split(/^--- [✓✗⚠] TASK \d+\/\d+(?:: [\s\S]*?)? {2}\(status=[^\n]*\) ---\r?\n/gm).slice(1)
    } else {
      const result = content.match(/^--- (?:RESULT|ERROR) ---\r?\n/m)
      bodies = result ? [content.slice(result.index! + result[0].length)] : []
    }
  }

  return (
    bodies
      .map(body => {
        const output = body.startsWith('Cron job ') ? body.match(/^--- JOB OUTPUT ---\r?\n/m) : null
        const result = output ? body.slice(output.index! + output[0].length) : body

        return result.replace(/\nFull live transcript \(complete tool\/assistant trace\): [^\n]*\n*$/, '').trim()
      })
      .filter(Boolean)
      .join('\n\n') || undefined
  )
}

function timelineDisplayContent(message: SessionMessage, content: string): string {
  if (message.display_kind === 'model_switch') {
    return 'model changed'
  }

  if (message.display_kind === 'auto_continue') {
    return 'resumed interrupted turn'
  }

  if (message.display_kind === 'personality_switch') {
    return 'personality changed'
  }

  if (message.display_kind === 'async_delegation_complete') {
    const count = timelineTaskCount(message.display_metadata)

    return (
      timelineDisplayText(message.display_metadata) ??
      (count === undefined
        ? 'background agent work finished'
        : `${count} background agent${count === 1 ? '' : 's'} finished`)
    )
  }

  if (message.display_kind === 'process_complete') {
    return timelineDisplayText(message.display_metadata) ?? 'background process finished'
  }

  if (message.display_kind === 'plugin_card') {
    // The row's content is the model's factual line; people read the card's own text.
    return timelineDisplayText(message.display_metadata) ?? content
  }

  return content
}

/** Each text part keeps the stored row it came from, its session, and whether compaction archived it. */
function stampSourceRow(parts: ChatMessagePart[], message: SessionMessage, rowId: number | undefined) {
  if (rowId === undefined) {
    return
  }

  const archived = Boolean(message.compacted) && !message.active
  const session = typeof message.session_id === 'string' && message.session_id ? message.session_id : undefined

  for (const part of parts) {
    if (part.type === 'text') {
      part.sourceRowId = rowId

      if (archived) {
        part.sourceRowArchived = true
      }

      if (session) {
        part.sourceSessionId = session
      }
    }
  }
}

export function toChatMessages(messages: SessionMessage[]): ChatMessage[] {
  const result: ChatMessage[] = []
  let pendingToolParts: ChatMessagePart[] = []
  let pendingToolTimestamp: number | undefined
  let pendingToolId: string | undefined
  // Backend rows the pending batch stands for. The fold merges a turn's tool
  // rows into one message, and the store's older-page offset is counted in
  // backend rows, so the folded message has to report how many it covers
  // (see ChatMessage.serverRowSpan).
  let pendingToolRows = 0
  let activeAssistantIndex: null | number = null
  // Todo history is stateful. Only a result from the nearest prior assistant
  // call in this turn may update it; a display-only orphan can still render.
  let nearestAssistant: null | SessionMessage = null

  const pairedTodoResult = (toolMessage: SessionMessage): boolean => {
    const id = toolMessage.tool_call_id

    if (!id || !Array.isArray(nearestAssistant?.tool_calls)) {
      return false
    }

    return nearestAssistant.tool_calls.some((call, index) => {
      const part = toolPartFromStoredCall(call, index)

      if (part.type !== 'tool-call' || part.toolCallId !== id) {
        return false
      }

      if (isTodoToolName(part.toolName)) {
        return true
      }

      const args = part.args as { calls?: unknown }

      return (
        part.toolName === 'tool_call' &&
        Array.isArray(args?.calls) &&
        args.calls.some(inner => inner && typeof inner === 'object' && isTodoToolName(inner.name))
      )
    })
  }

  // A tool-only bubble keeps its first row's identity when the answer joins it.
  const queueTools = (message: SessionMessage, parts: ChatMessagePart[]) => {
    pendingToolId ??= storedRendererId(message, 'assistant')
    pendingToolTimestamp ??= message.timestamp
    pendingToolParts.push(...parts)
    pendingToolRows += 1
  }

  const clearPendingTools = () => {
    pendingToolParts = []
    pendingToolTimestamp = undefined
    pendingToolId = undefined
    pendingToolRows = 0
  }

  /** Attribute `rows` backend rows to a folded message (absent field means one). */
  const absorbRows = (message: ChatMessage | undefined, rows: number) => {
    if (message && rows > 0) {
      message.serverRowSpan = (message.serverRowSpan ?? 1) + rows
    }
  }

  const earliestTimestamp = (...values: (number | undefined)[]) => {
    const timestamps = values.filter((value): value is number => value !== undefined)

    return timestamps.length ? Math.min(...timestamps) : undefined
  }

  // A stopped mark says the reply ended there. When the same reply goes on with no visible
  // row between (a host plugin paused the turn to apply a grant and continued it with a hidden
  // prompt), it was not stopped for the reader: the mark comes off. A visible user or system
  // row (the user writing next, the "resumed interrupted turn" notice) keeps it.
  let stoppedBubble: ChatMessage | null = null
  let hiddenTurn = false

  /** `bubble` takes output that continues the reply, so a stopped bubble before it did not end there. */
  const wentOn = (bubble: ChatMessage) => {
    if (stoppedBubble) {
      delete stoppedBubble.interrupted
    }

    if (hiddenTurn) {
      bubble.afterHiddenPrompt = true
    }

    stoppedBubble = bubble.interrupted ? bubble : null
    hiddenTurn = false
  }

  /** A row drawn on its own: assistant output goes on with the reply, anything else stands between. */
  const drawnRow = (bubble: ChatMessage) => {
    if (bubble.role === 'assistant') {
      wentOn(bubble)
    } else {
      stoppedBubble = null
      hiddenTurn = false
    }
  }

  /** A row that draws nothing stands between only when the reader would have seen it. */
  const emptyRow = (message: SessionMessage) => {
    if (message.display_kind !== 'hidden') {
      stoppedBubble = null
    }
  }

  /** The row goes on with the tool bubble; a stopped reply folded in brings its own mark. */
  const foldContinuing = (
    bubble: ChatMessage,
    message: SessionMessage,
    parts: ChatMessagePart[],
    durableComplete: boolean | undefined
  ) => {
    wentOn(bubble)
    foldIntoToolBubble(bubble, message, parts, durableComplete)

    if (bubble.interrupted) {
      stoppedBubble = bubble
    }
  }

  const appendPartsToActiveAssistant = (parts: ChatMessagePart[], timestamp?: number): boolean => {
    if (activeAssistantIndex === null) {
      return false
    }

    const active = result[activeAssistantIndex]

    if (!active || active.role !== 'assistant') {
      activeAssistantIndex = null

      return false
    }

    wentOn(active)
    active.parts = [...active.parts, ...parts]
    active.durableComplete = false
    active.timestamp = earliestTimestamp(active.timestamp, timestamp, ...parts.map(part => part.timestamp))
    absorbRows(active, pendingToolRows)

    return true
  }

  const flushPendingTools = (index: number) => {
    if (!pendingToolParts.length) {
      return
    }

    if (!appendPartsToActiveAssistant(pendingToolParts, pendingToolTimestamp)) {
      result.push({
        id: pendingToolId ?? `${pendingToolTimestamp || Date.now()}-${index}-tools`,
        role: 'assistant',
        parts: pendingToolParts,
        durableComplete: false,
        ...(pendingToolRows > 1 ? { serverRowSpan: pendingToolRows } : {}),
        timestamp: pendingToolTimestamp
      })
      activeAssistantIndex = result.length - 1
      wentOn(result[activeAssistantIndex])
    }

    clearPendingTools()
  }

  // The empty row closing a turn stopped during its tool run draws nothing, but it is
  // the turn's last stored row and the one that says it was stopped: the mark goes on
  // the bubble that row closes, as a folded reply's does (foldIntoToolBubble).
  const lendStoppedMark = (message: SessionMessage, index: number) => {
    if (!messageInterrupted(message.display_metadata)) {
      return
    }

    flushPendingTools(index)
    const bubble = activeAssistantIndex === null ? undefined : result[activeAssistantIndex]

    if (bubble?.role === 'assistant') {
      bubble.interrupted = true
      stoppedBubble = bubble
    }
  }

  // Keep the original index for tool parts and legacy rows with no durable identity.
  const painted = messages.flatMap((message, index) => (isPainted(message) ? [{ index, message }] : []))

  painted.forEach(({ message, index }) => {
    if (message.role === 'assistant') {
      nearestAssistant = message
    } else if (message.role === 'user' || message.role === 'system') {
      nearestAssistant = null
    }

    if (message.role === 'tool') {
      if (isTodoToolName(message.tool_name) && !pairedTodoResult(message)) {
        queueTools(message, [storedToolMessagePart(message, index)])

        return
      }

      const updatedPendingToolParts = applyStoredToolResultToParts(pendingToolParts, message)

      if (updatedPendingToolParts) {
        pendingToolParts = updatedPendingToolParts
        pendingToolRows += 1

        return
      }

      if (applyStoredToolResult(result, message)) {
        return
      }

      queueTools(message, [storedToolMessagePart(message, index)])

      return
    }

    const content =
      message.display_content !== undefined
        ? message.display_content
        : message.content || message.text || message.context || message.name

    const rawDisplayContent = transcriptContent(
      message.display_kind,
      message.role,
      timelineDisplayContent(message, displayContentForMessage(message.role, content))
    )

    const displayRole = isMachineNotice(message.display_kind) ? 'system' : message.role

    // Persisted user turns carry `@image:<path>` directive lines inline in
    // the text (see tui_gateway/server.py's persist-time rewrite). The
    // read-only bubble clamps its body to ~2 lines, and a large inline image
    // thumbnail pushes any caption text below the clamp's visible area — so
    // pull image refs out into `attachmentRefs` (same shape the local
    // optimistic composer already uses) and render them via the dedicated
    // attachments row below the bubble instead. The leading `@file:` block
    // (attached files, large pastes) moves there too, for the same parity.
    const userRefs =
      displayRole === 'user' && rawDisplayContent
        ? userTurnAttachmentRefs(rawDisplayContent, {
            keepMediaLines: Boolean(legacyCronReport(rawDisplayContent, true))
          })
        : null
    const displayContent = userRefs ? userRefs.text : rawDisplayContent
    const extractedAttachmentRefs = userRefs?.refs

    const parts: ChatMessagePart[] = []
    const rowId = storedRowId(message)
    const sourceHasTools = Array.isArray(message.tool_calls) && message.tool_calls.length > 0
    const durableComplete = sourceHasTools ? false : rowId !== undefined ? true : undefined

    const codexText =
      displayRole === 'assistant' && message.display_kind !== 'hidden' ? codexMessageItemText(message) : null

    const commentary = codexText?.commentary ?? []

    const rawReasoning =
      message.reasoning || message.reasoning_content || reasoningTextFromDetails(message.reasoning_details)

    // The gateway passes stored reasoning through as it was written, so it is made text here.
    const reasoning = textFromUnknown(
      message.display_reasoning !== undefined ? message.display_reasoning : rawReasoning
    )

    if (reasoning && message.role === 'assistant') {
      parts.push(reasoningPart(reasoning, message.timestamp))
    }

    const reply = message.display_content !== undefined ? displayContent : displayContent || codexText?.reply
    // Some providers also persist the joined commentary as canonical content.
    // Keep that authoritative copy once, without treating unrelated final text
    // as a reason to discard the earlier public messages.
    const normalized = (value: string) => renderMediaTags(value).replace(/\s+/g, ' ').trim()

    const commentaryIsReply = Boolean(
      reply && commentary.length && normalized(commentary.join('\n\n')) === normalized(reply)
    )

    if (!commentaryIsReply) {
      parts.push(...commentary.map(text => assistantTextPart(text, message.timestamp)))
    }

    if (reply) {
      parts.push(
        displayRole === 'assistant' ? assistantTextPart(reply, message.timestamp) : textPart(reply, message.timestamp)
      )
    }

    if (message.role === 'assistant' && Array.isArray(message.tool_calls)) {
      parts.push(
        ...message.tool_calls.map((call, callIndex) =>
          toolPartFromStoredCall(call, callIndex, message.timestamp, message.tool_call_labels)
        )
      )
    }

    stampSourceRow(parts, message, rowId)

    if (!parts.length && !extractedAttachmentRefs?.length) {
      if (message.role === 'assistant') {
        lendStoppedMark(message, index)
      } else {
        flushPendingTools(index)
        activeAssistantIndex = null
        hiddenTurn = startsHiddenTurn(rawDisplayContent, content, stoppedBubble, hiddenTurn)
        emptyRow(message)
      }

      return
    }

    const isToolOnlyAssistant =
      message.role === 'assistant' && parts.length > 0 && parts.every(part => part.type === 'tool-call')

    if (isToolOnlyAssistant) {
      queueTools(message, parts)

      return
    }

    let pendingAbsorbedRows = 0
    let foldedId: string | undefined

    // A machine notice stored as an assistant row (the failed-turn boundary) is
    // Hermes speaking: it must not join the tool-call reply it follows.
    if (displayRole === 'assistant') {
      if (pendingToolParts.length) {
        if (!appendPartsToActiveAssistant(pendingToolParts, message.timestamp ?? pendingToolTimestamp)) {
          parts.unshift(...pendingToolParts)
          pendingAbsorbedRows = pendingToolRows
          foldedId = pendingToolId
        }

        clearPendingTools()
      }

      const activeAssistant =
        activeAssistantIndex !== null && result[activeAssistantIndex]?.role === 'assistant'
          ? result[activeAssistantIndex]
          : null

      const currentHasToolCall = parts.some(part => part.type === 'tool-call')
      const activeHasToolCall = Boolean(activeAssistant?.parts.some(part => part.type === 'tool-call'))

      if (activeAssistant && (currentHasToolCall || activeHasToolCall)) {
        foldContinuing(activeAssistant, message, parts, durableComplete)
        activeAssistant.timestamp = earliestTimestamp(
          activeAssistant.timestamp,
          message.timestamp,
          ...parts.map(part => part.timestamp)
        )
        absorbRows(activeAssistant, 1)

        return
      }
    } else {
      flushPendingTools(index)
    }

    if (appendFailedTurnCard(result, message, index, rowId)) {
      activeAssistantIndex = null
      emptyRow(message)

      return
    }

    const reactions = messageReactions(message.display_metadata)

    const contentRefused = contentRefusedField(message)

    result.push({
      id:
        foldedId ?? storedRendererId(message, displayRole) ?? `${message.timestamp || Date.now()}-${index}-${displayRole}`,
      role: displayRole,
      parts,
      ...(message.role === 'assistant' && durableComplete !== undefined ? { durableComplete } : {}),
      ...(message.display_kind === 'async_delegation_complete' || message.display_kind === 'process_complete'
        ? { asyncResult: asyncResultBody(displayContentForMessage(message.role, message.content || content)) }
        : {}),
      ...(message.display_kind === 'process_complete' ? { asyncResultKind: 'process' as const } : {}),
      ...scheduledReportField(message),
      ...pluginCardField(message),
      timestamp: earliestTimestamp(message.timestamp, ...parts.map(part => part.timestamp)),
      ...(rowId !== undefined ? { rowId } : {}),
      ...promptSubmission(message),
      ...replyToField(message),
      ...voiceAsideField(message),
      ...(pendingAbsorbedRows > 0 ? { serverRowSpan: pendingAbsorbedRows + 1 } : {}),
      ...(reactions.length ? { reactions } : {}),
      ...(message.role === 'assistant' && messageInterrupted(message.display_metadata) ? { interrupted: true } : {}),
      ...(extractedAttachmentRefs ? { attachmentRefs: extractedAttachmentRefs } : {}),
      ...failedTurnRetryField(message, reply, result, messages, index),
      ...contentRefused
    })

    activeAssistantIndex = message.role === 'assistant' ? result.length - 1 : null
    drawnRow(result[result.length - 1])
  })
  flushPendingTools(messages.length)

  const withoutGeneratedImageEchoes = result.map(message =>
    message.role === 'assistant'
      ? { ...message, parts: dedupeRepeatedTextInParts(dedupeGeneratedImageEchoesInParts(message.parts)) }
      : message
  )

  return withUniqueToolCallIds(
    withoutGeneratedImageEchoes.filter(
      m =>
        chatMessageText(m).trim() ||
        m.parts.some(part => part.type !== 'text') ||
        m.attachmentRefs?.length ||
        m.error ||
        m.contentRefused
    )
  )
}
