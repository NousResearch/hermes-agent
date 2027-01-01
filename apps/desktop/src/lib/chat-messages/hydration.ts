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
import { asyncResultBody, internalNotificationNotice } from './internal-notification'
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
  applyStoredToolResultAt,
  applyStoredToolResultToParts,
  isTurnPrompt,
  storedToolMessagePart,
  toolPartFromStoredCall,
  withUniqueToolCallIds
} from './tool-parts'
import type { ChatMessage, ChatMessagePart } from './types'

// How each block and warning list appended by agent/context_references.py opens, up to
// the reference it is about. A header line over anything else is the user's own text.
const CONTEXT_FOOTER_RE =
  /(?:^|\n)--- (?:Attached Context ---\s*\n(?:📄|🧾|📎|📁|🌐|📌) (\S.*?)(?: \(| — )|Context Warnings ---\s*\n- (\S.*?): )/gu
const ATTACHED_CONTEXT_HEADER_RE = /(?:^|\n)--- Attached Context ---[ \t]*\r?\n/
// How a stored compaction summary opens (session_rules/turns.py::SUMMARY_PREFIX and its older forms).
const COMPACTION_SUMMARY_RE = /^\s*\[(?:PRIOR )?CONTEXT\b/
// A background-process heartbeat wake persisted by a backend older than the
// one that types those rows `display_kind=hidden`. It is model scaffolding,
// not something the user wrote, so it never paints as a bubble.
const LEGACY_HEARTBEAT_ROW_RE = /^\[Background process \S+ heartbeat #\d+ /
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
export function userTurnAttachmentRefs(text: string, { keepMediaLines = false } = {}) {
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

/**
 * Where the generated footer of a stored prompt starts, or undefined when it has none. The headers are
 * plain text, so the user can quote them, and an attached file can contain them. A real footer follows
 * the reference it expands, which tells it from a quote; rows from older gateways lost those references,
 * so outside code the first footer counts either way. Inside code it must name one: that is a real
 * footer below a fence the user never closed.
 */
function contextFooterStart(text: string): number | undefined {
  const footers = [...text.matchAll(CONTEXT_FOOTER_RE)].map(match => {
    const before = text.slice(0, match.index)
    const ref = match[1] ?? match[2]

    return {
      index: match.index,
      inCode: Boolean(splitFencedCode(before).at(-1)?.code),
      expandsRef:
        before.includes(ref) ||
        (ref.startsWith('git ') && /@(?:diff|staged|git:)/.test(before)) ||
        ref.startsWith('@ context injection ')
    }
  })

  const footer =
    footers.find(({ expandsRef, inCode }) => expandsRef && !inCode) ??
    footers.find(({ inCode }) => !inCode) ??
    footers.find(({ expandsRef }) => expandsRef)

  return footer?.index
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

  const start = contextFooterStart(textContent)
  const visibleText = textContent.slice(0, start).trim()
  const footer = start === undefined ? '' : textContent.slice(start)
  const header = ATTACHED_CONTEXT_HEADER_RE.exec(footer)

  if (!header) {
    return visibleText
  }

  const attachedContext = footer.slice(header.index + header[0].length)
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

  return role === 'user' && LEGACY_HEARTBEAT_ROW_RE.test(content.trim()) ? null : content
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

// main's check for a process notice stored as a plain user row, kept for rows written before producers
// declared their presentation (a released standalone TUI stored a single watch match this way).
const LEGACY_PROCESS_NOTICE_RE = /^\[IMPORTANT: Background process [\s\S]*\]$/

/** The presentation a generic or untyped prompt row's producer declared
 *  (`session_rules/display_kinds.py::PRESENTATION_KEY`): `notice` for a delivered background result,
 *  `user` for words a person wrote. A row stored before the declaration existed has none. */
function declaredPresentation(message: SessionMessage): 'notice' | 'user' | undefined {
  if (message.display_kind && message.display_kind !== 'internal_notification') {
    return undefined
  }

  const declared = parseDisplayMetadata(message.display_metadata)?.presentation

  return declared === 'notice' || declared === 'user' ? declared : undefined
}

/** A row renders as a notice by its producer's declaration alone; an undeclared (older) row by its kind,
 *  exactly as before the declaration existed (a generic `internal_notification` stayed a user row). */
export function isNoticeRow(message: SessionMessage | undefined): boolean {
  const declared = message && declaredPresentation(message)

  return declared ? declared === 'notice' : isMachineNotice(message?.display_kind)
}

/** An undeclared user row in main's process-notice shape: rendered as main rendered it. */
function legacyNoticeField(message: SessionMessage, content: unknown): Pick<ChatMessage, 'legacyProcessNotice'> {
  return message.role === 'user' &&
    declaredPresentation(message) === undefined &&
    !isMachineNotice(message.display_kind) &&
    LEGACY_PROCESS_NOTICE_RE.test(displayContentForMessage(message.role, content).trim())
    ? { legacyProcessNotice: true }
    : {}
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

  // A notice-started turn (a delivered result) has no prompt of the user's to resend.
  const noticePrompt = sourceUser?.display_kind !== CONTENT_REFUSED_DISPLAY_KIND && isNoticeRow(sourceUser)

  if (!sourceUser || sourceUser.display_kind === 'hidden' || noticePrompt) {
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

function messageUidField(message: SessionMessage): Pick<ChatMessage, 'messageUid'> {
  const uid = message.message_uid

  if (typeof uid === 'string' && uid) {
    return { messageUid: uid }
  }

  return {}
}

function runtimeFooterField(message: SessionMessage): Pick<ChatMessage, 'runtimeFooter'> {
  const footer = message.role === 'assistant' && parseDisplayMetadata(message.display_metadata)?.runtime_footer

  return typeof footer === 'string' && footer ? { runtimeFooter: footer } : {}
}

function messageInterrupted(metadata: SessionMessage['display_metadata']): boolean {
  return parseDisplayMetadata(metadata)?.interrupted === true
}

const resumesTurnField = (message: SessionMessage): Pick<ChatMessage, 'resumesTurn'> =>
  message.display_kind === 'auto_continue' ? { resumesTurn: true } : {}

function pluginCardField(message: SessionMessage): Pick<ChatMessage, 'pluginCard'> {
  if (message.display_kind !== 'plugin_card') {
    return {}
  }

  const pluginCard = parsePluginCard(parseDisplayMetadata(message.display_metadata)?.plugin_card)

  return pluginCard ? { pluginCard } : {}
}

const reactedByUser = (reactions: MessageReaction[] = []) => reactions.some(reaction => reaction.author === 'user')

/** A folded row's reactions are the bubble's, one per author, and the next one goes to the right row. */
function foldReactions(bubble: ChatMessage, message: SessionMessage, parts: ChatMessagePart[]): void {
  const added = messageReactions(message.display_metadata)
  const authors = new Set(added.map(reaction => reaction.author))

  if (parts.some(part => part.type === 'text') && (reactedByUser(added) || !reactedByUser(bubble.reactions))) {
    bubble.reactionRowId = storedRowId(message) ?? bubble.reactionRowId
  }

  if (added.length) {
    bubble.reactions = [...(bubble.reactions ?? []).filter(reaction => !authors.has(reaction.author)), ...added]
  }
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
  Object.assign(bubble, runtimeFooterField(message))
  foldReactions(bubble, message, parts)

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

  if (declaredPresentation(message) === 'notice') {
    return internalNotificationNotice(content, timelineDisplayText(message.display_metadata)).title
  }

  return content
}

// The collapsible result under a background notice: the producer's envelope parsed out,
// or an internal notification's result without the text addressed to the model.
// An internal notification's result is tool output: it renders verbatim (`log`), never as Markdown.
function asyncResultField(message: SessionMessage, content: unknown): Pick<ChatMessage, 'asyncResult' | 'asyncResultKind'> {
  if (declaredPresentation(message) === 'notice') {
    // The same text the title is parsed from; an empty body still marks the turn a notice started.
    return {
      asyncResult: internalNotificationNotice(
        displayContentForMessage(message.role, content),
        timelineDisplayText(message.display_metadata)
      ).body,
      asyncResultKind: 'log'
    }
  }

  return message.display_kind === 'async_delegation_complete' || message.display_kind === 'process_complete'
    ? {
        asyncResult: asyncResultBody(displayContentForMessage(message.role, message.content || content)),
        asyncResultKind: message.display_kind === 'process_complete' ? ('process' as const) : ('delegation' as const)
      }
    : {}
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

      if (message.role === 'assistant' && message.message_uid) {
        part.sourceMessageUid = message.message_uid
      }

      if (archived) {
        part.sourceRowArchived = true
      }

      if (session) {
        part.sourceSessionId = session
      }
    }
  }
}

/** A hidden row draws nothing: transcriptContent() drops its text; its reasoning and tool calls go here. */
function dropHiddenRowParts(parts: ChatMessagePart[], message: SessionMessage): void {
  if (message.display_kind === 'hidden') {
    parts.length = 0
  }
}

/** A hidden row's tool results are hidden with the rest of its turn. */
function isHiddenToolRow(message: SessionMessage): boolean {
  return message.role === 'tool' && message.display_kind === 'hidden'
}

interface CompactionBoundaryOptions {
  rowId?: number
  serverRowSpan?: number
}

// REST / Desktop session.resume stamp display_metadata.compaction_boundary;
// gateway session.transcript emits standalone rows with row_kind === 'compaction'.
function isCompactionBoundaryRow(message: SessionMessage): boolean {
  return (
    message.row_kind === 'compaction' || parseDisplayMetadata(message.display_metadata)?.compaction_boundary === true
  )
}

function isStandaloneCompactionRow(message: SessionMessage, isCompactionBoundary: boolean): boolean {
  return isCompactionBoundary && (message.row_kind === 'compaction' || message.display_kind === 'hidden')
}

function fnv1a32Hex(input: string): string {
  let hash = 0x811c9dc5

  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }

  return (hash >>> 0).toString(16).padStart(8, '0')
}

function disambiguateId(base: string, used: Set<string>): string {
  if (!used.has(base)) {
    used.add(base)

    return base
  }

  let suffix = 2

  while (used.has(`${base}-${suffix}`)) {
    suffix += 1
  }

  const unique = `${base}-${suffix}`
  used.add(unique)

  return unique
}

// A carrier's message_uid can span multiple compactions when physical row IDs are absent
// (see gateway/session_transcript_rows.py::handoff_occurrence).
function compactionBoundaryRendererId(message: SessionMessage): string | undefined {
  const base = storedRendererId(message, 'compaction-boundary')

  if (base === undefined || storedRowId(message) !== undefined) {
    return base
  }

  const rawContent =
    typeof message.content === 'string' ? message.content : JSON.stringify(message.content ?? message.text ?? '')

  return `${base}-${fnv1a32Hex(`${rawContent}\0${message.timestamp ?? ''}`)}`
}

function buildCompactionBoundaryMessage(
  message: SessionMessage,
  index: number,
  options: CompactionBoundaryOptions,
  usedBoundaryIds: Set<string>
): ChatMessage {
  const baseId =
    compactionBoundaryRendererId(message) ?? `${message.timestamp || Date.now()}-${index}-compaction-boundary`

  return {
    id: disambiguateId(baseId, usedBoundaryIds),
    role: 'system',
    parts: [],
    compactionBoundary: true,
    ...(options.rowId !== undefined ? { rowId: options.rowId } : {}),
    ...(options.serverRowSpan !== undefined ? { serverRowSpan: options.serverRowSpan } : {}),
    ...(message.timestamp ? { timestamp: message.timestamp } : {})
  }
}

function isVisibleHydratedMessage(message: ChatMessage): boolean {
  return Boolean(
    chatMessageText(message).trim() ||
      message.parts.some(part => part.type !== 'text') ||
      message.attachmentRefs?.length ||
      message.error ||
      message.contentRefused ||
      message.compactionBoundary
  )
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
  // Whether that hidden prompt is a compaction summary, which can also sit in the middle of a turn.
  let onlySummary = false

  /** `bubble` takes output that continues the reply, so a stopped bubble before it did not end there. */
  const wentOn = (bubble: ChatMessage) => {
    if (stoppedBubble) {
      delete stoppedBubble.interrupted
    }

    if (hiddenTurn) {
      bubble.afterHiddenPrompt = true

      if (onlySummary) {
        bubble.afterSummary = true
      }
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
      // A notice between a hidden prompt and its reply (a model switch) does not make it the turn before.
      hiddenTurn &&= !isTurnPrompt(bubble) && !bubble.contentRefused && !bubble.resumesTurn
    }
  }

  const undrawnPrompt = (shown: null | string, content: unknown) => {
    onlySummary = (onlySummary || !hiddenTurn) && COMPACTION_SUMMARY_RE.test(String(content ?? ''))
    hiddenTurn = startsHiddenTurn(shown, content, stoppedBubble, hiddenTurn)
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

  const usedBoundaryIds = new Set<string>()

  const createBoundaryMessage = (
    message: SessionMessage,
    index: number,
    options: CompactionBoundaryOptions
  ): ChatMessage => buildCompactionBoundaryMessage(message, index, options, usedBoundaryIds)

  const emitCompactionBoundary = (
    message: SessionMessage,
    index: number,
    options: CompactionBoundaryOptions
  ) => {
    flushPendingTools(index)
    activeAssistantIndex = null
    const boundary = createBoundaryMessage(message, index, options)
    result.push(boundary)
    drawnRow(boundary)
  }

  const emitStandaloneCompactionBoundary = (
    message: SessionMessage,
    index: number,
    isCompactionBoundary: boolean,
    rowId: number | undefined,
    messageRowIds: ReadonlySet<number>
  ): boolean => {
    if (!isStandaloneCompactionRow(message, isCompactionBoundary)) {
      return false
    }

    // Retain upstream hidden-summary grouping for a real hidden user summary.
    // A synthetic gateway marker has no user prompt of its own.
    const summary = message.content ?? message.text
    if (
      message.role === 'user' &&
      message.display_kind === 'hidden' &&
      COMPACTION_SUMMARY_RE.test(String(summary ?? ''))
    ) {
      flushPendingTools(index)
      undrawnPrompt(null, summary)
    }

    const sharedWithMessage = message.row_kind === 'compaction' && rowId !== undefined && messageRowIds.has(rowId)
    emitCompactionBoundary(message, index, sharedWithMessage ? { rowId, serverRowSpan: 0 } : { rowId })

    return true
  }

  // serverRowSpan: 0 keeps paging counts exact because the merged user prompt owns the stored row.
  const emitInlineCompactionBoundary = (
    message: SessionMessage,
    index: number,
    isCompactionBoundary: boolean
  ): void => {
    if (isCompactionBoundary) {
      emitCompactionBoundary(message, index, { serverRowSpan: 0 })
    }
  }

  const handleEmptyRow = (
    message: SessionMessage,
    index: number,
    isCompactionBoundary: boolean,
    rowId: number | undefined,
    rawDisplayContent: string | null,
    content: unknown
  ): void => {
    if (isCompactionBoundary) {
      emitCompactionBoundary(message, index, { rowId })
    } else if (message.role === 'assistant') {
      lendStoppedMark(message, index)
    } else {
      flushPendingTools(index)
      activeAssistantIndex = null
      undrawnPrompt(rawDisplayContent, content)
      emptyRow(message)
    }
  }

  const handleToolRow = (message: SessionMessage, index: number): void => {
    const isBoundary = isCompactionBoundaryRow(message)

    const insertToolCarrierBoundary = (beforeIndex?: number) => {
      if (!isBoundary) {
        return
      }

      const boundary = createBoundaryMessage(message, index, { serverRowSpan: 0 })

      if (beforeIndex !== undefined) {
        result.splice(beforeIndex, 0, boundary)

        if (activeAssistantIndex !== null && activeAssistantIndex >= beforeIndex) {
          activeAssistantIndex += 1
        }
      } else {
        result.push(boundary)
        drawnRow(boundary)
      }
    }

    if (isTodoToolName(message.tool_name) && !pairedTodoResult(message)) {
      if (isBoundary && pendingToolParts.length === 0) {
        insertToolCarrierBoundary()
      }

      queueTools(message, [storedToolMessagePart(message, index)])

      return
    }

    const updatedPendingToolParts = applyStoredToolResultToParts(pendingToolParts, message)

    if (updatedPendingToolParts) {
      if (isBoundary) {
        insertToolCarrierBoundary(activeAssistantIndex ?? undefined)
      }

      pendingToolParts = updatedPendingToolParts
      pendingToolRows += 1

      return
    }

    const matchedIndex = applyStoredToolResultAt(result, message)

    if (matchedIndex >= 0) {
      insertToolCarrierBoundary(matchedIndex)

      return
    }

    if (isBoundary && pendingToolParts.length === 0) {
      insertToolCarrierBoundary()
    }

    queueTools(message, [storedToolMessagePart(message, index)])
  }

  // Keep the original index for tool parts and legacy rows with no durable identity.
  const painted = messages.flatMap((message, index) =>
    isPainted(message) && !isHiddenToolRow(message) ? [{ index, message }] : []
  )

  const messageRowIds = new Set<number>()

  for (const { message } of painted) {
    const id = storedRowId(message)

    if (message.row_kind !== 'compaction' && id !== undefined) {
      messageRowIds.add(id)
    }
  }

  painted.forEach(({ message, index }) => {
    if (message.role === 'assistant') {
      nearestAssistant = message
    } else if (message.role === 'user' || message.role === 'system') {
      nearestAssistant = null
    }

    if (message.role === 'tool') {
      handleToolRow(message, index)

      return
    }

    const isCompactionBoundary = isCompactionBoundaryRow(message)
    const rowId = storedRowId(message)

    if (emitStandaloneCompactionBoundary(message, index, isCompactionBoundary, rowId, messageRowIds)) {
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

    const displayRole = isNoticeRow(message) ? 'system' : message.role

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

    // A hidden row draws nothing — including the reasoning and tool calls stored
    // with it (a muted notification turn, a background wake, a host that hides
    // its prompt). transcriptContent() drops its text; drop the rest here so the
    // transcript cannot end in a bare reasoning block.
    dropHiddenRowParts(parts, message)

    stampSourceRow(parts, message, rowId)

    if (!parts.length && !extractedAttachmentRefs?.length) {
      handleEmptyRow(message, index, isCompactionBoundary, rowId, rawDisplayContent, content)

      return
    }

    emitInlineCompactionBoundary(message, index, isCompactionBoundary)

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
      ...asyncResultField(message, content),
      ...legacyNoticeField(message, content),
      ...scheduledReportField(message),
      ...pluginCardField(message),
      ...resumesTurnField(message),
      timestamp: earliestTimestamp(message.timestamp, ...parts.map(part => part.timestamp)),
      ...(rowId !== undefined ? { rowId } : {}),
      ...messageUidField(message),
      ...promptSubmission(message),
      ...replyToField(message),
      ...voiceAsideField(message),
      ...runtimeFooterField(message),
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

  return withUniqueToolCallIds(withoutGeneratedImageEchoes.filter(isVisibleHydratedMessage))
}
