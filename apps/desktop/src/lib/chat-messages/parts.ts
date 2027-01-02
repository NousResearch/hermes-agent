import { mediaDisplayLabel, mediaMarkdownHref } from '@/lib/media'
import { stripRuntimeStatusLines } from '@/lib/speech-text'

import { runningAnswer, speechPartsText, toolOpen } from './live-answer'
import { textFromUnknown } from './text-coerce'
import type { ChatMessage, ChatMessagePart } from './types'

export function textPart(text: string, timestamp?: number): ChatMessagePart {
  return { type: 'text', text, ...(timestamp !== undefined ? { timestamp } : {}) }
}

export function reasoningPart(text: string, timestamp?: number): ChatMessagePart {
  return { type: 'reasoning', text, ...(timestamp !== undefined ? { timestamp } : {}) }
}

/** Extract display text from a provider reasoning-details envelope. */
export function reasoningTextFromDetails(details: unknown): string {
  let blocks = details

  if (typeof blocks === 'string') {
    const trimmed = blocks.trim()

    // Some persisted rows contain plain reasoning text rather than a JSON envelope.
    if (!trimmed.startsWith('[') && !trimmed.startsWith('{')) {
      return trimmed
    }

    try {
      blocks = JSON.parse(trimmed) as unknown
    } catch {
      // A malformed structured envelope is replay metadata, not display text.
      return ''
    }
  }

  const text: string[] = []

  const push = (value: unknown) => {
    if (typeof value !== 'string') {
      return
    }

    const prose = value.trim()

    if (prose && !text.includes(prose)) {
      text.push(prose)
    }
  }

  // Nested carrier internals: only genuinely readable reasoning kinds. A
  // native `.native_assistant` carrier wraps signed thinking plus the public
  // answer inside `messages[].content[]`; its `text` blocks are the answer, not
  // reasoning, and signatures/projections/data are opaque replay fields.
  const walkNested = (node: unknown): void => {
    if (Array.isArray(node)) {
      for (const item of node) {
        walkNested(item)
      }

      return
    }

    if (!node || typeof node !== 'object') {
      return
    }

    const record = node as Record<string, unknown>
    const kind = typeof record.type === 'string' ? record.type : ''

    if (kind === 'reasoning.summary') {
      push(record.summary)
    } else if (kind === 'reasoning.text') {
      push(record.text)
    } else if (typeof record.thinking === 'string') {
      push(record.thinking)
    }

    for (const [key, value] of Object.entries(record)) {
      if (key === 'signature' || key === 'projection' || key === 'data' || key === 'type') {
        continue
      }

      if (value && typeof value === 'object') {
        walkNested(value)
      }
    }
  }

  for (const block of Array.isArray(blocks) ? blocks : [blocks]) {
    if (typeof block === 'string') {
      push(block)

      continue
    }

    if (!block || typeof block !== 'object') {
      continue
    }

    // Top-level blocks are provider reasoning-detail entries; recognized
    // prose fields (summary, thinking, content, text) are display text.
    const record = block as Record<string, unknown>

    const value = [record.summary, record.thinking, record.content, record.text].find(
      candidate => typeof candidate === 'string' && candidate.trim()
    )

    push(value)

    // A provider-native replay carrier keeps readable reasoning only in
    // nested blocks, never in its own opaque fields.
    walkNested(block)
  }

  return text.join('\n\n').trim()
}

/**
 * Known deliverable file extensions — mirrors the Python-side
 * `MEDIA_DELIVERY_EXTS` in `gateway/platforms/base.py` so the two surfaces
 * agree on which `MEDIA:` paths are valid. Used to anchor the end of an
 * unquoted path that may contain interior spaces (#96657).
 */
const MEDIA_DELIVERY_EXTS = [
  'png',
  'jpg',
  'jpeg',
  'gif',
  'webp',
  'bmp',
  'tiff',
  'svg',
  'mp4',
  'mov',
  'avi',
  'mkv',
  'webm',
  '3gp',
  'mp3',
  'm2a',
  'wav',
  'ogg',
  'opus',
  'm4a',
  'flac',
  'pdf',
  'docx',
  'doc',
  'odt',
  'rtf',
  'txt',
  'md',
  'epub',
  'xlsx',
  'xls',
  'ods',
  'csv',
  'tsv',
  'json',
  'xml',
  'yaml',
  'yml',
  'kmz',
  'kml',
  'geojson',
  'gpx',
  'pptx',
  'ppt',
  'odp',
  'key',
  'zip',
  'tar',
  'gz',
  'tgz',
  'bz2',
  'xz',
  '7z',
  'rar',
  'apk',
  'ipa',
  'html',
  'htm'
] as const

// Sort longest-first so the alternation never matches a shorter ext as a
// prefix of a longer one (e.g. `tar` before a hypothetical `tar.gz`).
const _MEDIA_EXT_ALTERNATION = [...MEDIA_DELIVERY_EXTS].sort((a, b) => b.length - a.length).join('|')

/**
 * Unquoted path branch: starts with a path anchor (`~/`, `/`, `X:\` or `X:/`),
 * allows interior whitespace, and anchors the end on a known deliverable
 * extension. Matches the Python-side `MEDIA_TAG_CLEANUP_RE` behavior where
 * `(?:[^\S\n]+\S+?)*?\.(?:EXT)` permits spaces inside filenames (#96657).
 */
const _MEDIA_PATH_ANCHORED = `(?:~/|/|[A-Za-z]:[/\\\\])\\S+?(?:[^\\S\\n]+\\S+?)*?\\.(?:${_MEDIA_EXT_ALTERNATION})(?=[\\s\`"'*_,;:)\\]}]|MEDIA:|$)`

// Bare-word fallback for paths the anchored branch misses (relative paths,
// unknown extensions). Stop before backtick and double-quote so an inline-code
// closer is not swallowed. Apostrophes stay legal inside the path.
const _MEDIA_PATH_BARE = '[^\\s`"]+'

// Sentence punctuation that can trail a bare capture when the tag sits in
// prose (`open MEDIA:/tmp/a.pdf.`).
const _MEDIA_TRAILING_PUNCTUATION = '.,;:!?'

/**
 * Whether a capture can name a real deliverable: a path separator, or a dot
 * with file content after it (an extension or a dotfile — `report.md`,
 * `.env`, `../a.png`). Anything else (`...`, a lone quote, a bare English
 * word) renders as prose: a dead `#media:` link for a non-path is worse
 * than no link (#84361).
 */
function isPlausibleMediaPath(value: string): boolean {
  return value.includes('/') || value.includes('\\') || /\.[^.]/.test(value)
}

const MEDIA_LINE_RE = new RegExp(
  `(^|\\n)[\\t ]*[\`"']?MEDIA:\\s*(?<line>\`[^\`\n]+\`|"[^"\n]+"|'[^'\n]+'|${_MEDIA_PATH_ANCHORED}|${_MEDIA_PATH_BARE})[\`"']?[\\t ]*(\\n|$)`,
  'g'
)

// A tag a model wrote as a link target: `[label](MEDIA:/path)` or `![alt](MEDIA:/path "title")`.
// The path runs to the closing parenthesis, over spaces and one level of its own parentheses.
const MEDIA_LINK_RE =
  /!?\[(?:[^[\]\n]|\[[^[\]\n]*\])*\]\([\t ]*MEDIA:[\t ]*((?:[^()\n]|\([^()\n]*\))+?)(?:[\t ]+"[^"\n]*")?[\t ]*\)/g

/** Each such link as the plain tag it stands for, its path quoted because the link already said where it ends.
 *  Left alone, the tag's own card link would land inside the outer link's target (#178787). */
function unwrapMediaLinks(text: string): string {
  if (!text.includes('MEDIA:')) {
    return text
  }

  return text.replace(MEDIA_LINK_RE, (match, raw: string) => {
    const path = unquoteMediaPath(raw)

    return isPlausibleMediaPath(path) && !path.includes('`') ? `MEDIA:\`${path}\`` : match
  })
}

const MEDIA_TAG_RE = new RegExp(
  `[\`"']?MEDIA:\\s*(?<inline>\`[^\`\n]+\`|"[^"\n]+"|'[^'\n]+'|${_MEDIA_PATH_ANCHORED}|${_MEDIA_PATH_BARE})[\`"']?`,
  'g'
)

function unquoteMediaPath(value: string): string {
  const trimmed = value.trim()
  const quote = trimmed[0]

  if (quote && quote === trimmed.at(-1) && ['"', "'", '`'].includes(quote)) {
    return trimmed.slice(1, -1)
  }

  // A trailing backtick or double-quote left in the value is formatting residue,
  // not part of the path. Apostrophes are not residue (`john's.md`).
  const last = trimmed.at(-1)

  return last === '`' || last === '"' ? trimmed.slice(0, -1) : trimmed
}

/**
 * Split a bare (unquoted) capture into its path and the sentence punctuation
 * that trailed it in prose: `open MEDIA:/tmp/a.pdf.` captures `/tmp/a.pdf.` —
 * the period belongs to the sentence, not the path. Punctuation is only
 * prose while what precedes it still names a path, so an ellipsis
 * (`MEDIA:...`) is never split into a degenerate capture. Quoted captures are
 * exempt (quotes are the documented escape hatch for odd names:
 * `MEDIA:'/tmp/stop!.md'` keeps its `!`).
 */
function splitTrailingPunctuation(value: string): { path: string; punctuation: string } {
  let end = value.length

  while (end > 0 && _MEDIA_TRAILING_PUNCTUATION.includes(value[end - 1] ?? '')) {
    if (!isPlausibleMediaPath(value.slice(0, end - 1))) {
      break
    }

    end -= 1
  }

  return { path: value.slice(0, end), punctuation: value.slice(end) }
}

function mediaLink(value: string): string | null {
  const raw = value.trim()
  const quote = raw[0]
  const quoted = quote && quote === raw.at(-1) && ['"', "'", '`'].includes(quote)

  // Quoted captures are the escape hatch for odd names — punctuation inside
  // the quotes is part of the path, so only a BARE capture is split.
  const { path, punctuation } = quoted
    ? { path: unquoteMediaPath(raw), punctuation: '' }
    : splitTrailingPunctuation(unquoteMediaPath(raw))

  return isPlausibleMediaPath(path) ? `[${mediaDisplayLabel(path)}](${mediaMarkdownHref(path)})${punctuation}` : null
}

export function renderMediaTags(text: string): string {
  return unwrapMediaLinks(text)
    .replace(MEDIA_LINE_RE, (match, lead: string, value: string, trailer: string) => {
      const link = mediaLink(value)

      return link ? `${lead}${link}${trailer}` : match
    })
    .replace(MEDIA_TAG_RE, (match, value: string) => mediaLink(value) ?? match)
}

/** Raw `MEDIA:` values in `text`, quotes intact — the one parser Artifacts and chat share.
 *  Bare captures shed trailing sentence punctuation (same rule as
 *  {@link renderMediaTags}); degenerate non-path captures are dropped. */
export function mediaTagValues(text: string): string[] {
  return [...unwrapMediaLinks(text).matchAll(MEDIA_TAG_RE)]
    .map(match => match[1] ?? '')
    .flatMap(value => {
      const { path, punctuation } = splitTrailingPunctuation(unquoteMediaPath(value))

      if (!isPlausibleMediaPath(path)) {
        return []
      }

      // Bare captures shed the prose punctuation (it trails the raw value
      // too); quoted captures keep every character inside their quotes.
      return [punctuation ? value.slice(0, -punctuation.length || undefined) : value]
    })
}

/** A reply part with its MEDIA tags rendered; the raw text rides along as `mediaSource`,
 *  as on a streamed part, so a later delta or a live row adopting it re-renders from the source. */
export function assistantTextPart(text: string, timestamp?: number): ChatMessagePart {
  const rendered = renderMediaTags(text)

  return rendered === text ? textPart(text, timestamp) : { ...textPart(rendered, timestamp), mediaSource: text }
}

/** The text parts joined. Each is read as text even when its `text` is not a string: this runs
 *  inside store listeners (auto-speak, branch titles), where a throw fails the store write. */
export function partsText(parts: ChatMessagePart[]): string {
  return parts
    .filter((part): part is Extract<ChatMessagePart, { type: 'text' }> => part.type === 'text')
    .map(part => textFromUnknown(part.text))
    .join('')
}

/** The bubble's last non-empty text part, trimmed. A hydrated tool-call turn
 *  folds several messages into one bubble; this is the newest of them. */
export function lastTextPartText(message: ChatMessage): string {
  for (let index = message.parts.length - 1; index >= 0; index -= 1) {
    const part = message.parts[index]
    const text = part.type === 'text' ? textFromUnknown(part.text).trim() : ''

    if (text) {
      return text
    }
  }

  return ''
}

/**
 * The durable backend rows a bubble shows: its own row (the first it folds) and the row each text
 * part came from. A folded assistant bubble spans several rows, and two reads of one transcript can
 * fold a turn at different rows (a history page cut by its row limit), so a bubble is identified by
 * any row it shows, never by its first row alone.
 */
export function messageRowIds(message: ChatMessage): number[] {
  const ids = [message.rowId, ...message.parts.map(part => (part.type === 'text' ? part.sourceRowId : undefined))]

  return ids.filter((id): id is number => typeof id === 'number' && Number.isInteger(id) && id > 0)
}

/**
 * The sessions of the ACTIVE stored rows a bubble shows text from (`''` when a row names none),
 * or null for a bubble with no stored text row (live, optimistic). Compaction-archived rows are
 * left out, so a pre-compression turn read with `include_compacted` yields `[]`.
 */
export function branchRowSessions(message: ChatMessage): null | string[] {
  const stored = message.parts.filter(part => part.type === 'text' && part.sourceRowId !== undefined)

  if (!stored.length) {
    return null
  }

  return stored.flatMap(part => (part.type === 'text' && !part.sourceRowArchived ? [part.sourceSessionId ?? ''] : []))
}

/** The physical session of a transcript's newest stored row: a rotated lineage's current segment. */
export function transcriptTipSession(messages: readonly ChatMessage[]): null | string {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const parts = messages[index].parts

    for (let partIndex = parts.length - 1; partIndex >= 0; partIndex -= 1) {
      const part = parts[partIndex]

      if (part.type === 'text' && part.sourceSessionId) {
        return part.sourceSessionId
      }
    }
  }

  return null
}

/**
 * Whether a message-level Branch can cut at a bubble (`branchRowSessions`). The authority branches
 * only through an active row of the chat's current physical session (`_branch_boundary`), so a
 * reply made only of compaction-archived rows, or only of an ancestor segment's rows after a
 * rotating compression (`tip` names the current segment), has nothing it can branch through. A
 * live bubble, a row of unknown session, or an unknown tip keeps Branch.
 */
export function branchableAt(sessions: null | readonly string[], tip: null | string): boolean {
  return sessions === null || sessions.some(session => !session || !tip || session === tip)
}

export function chatMessageText(message: ChatMessage): string {
  return partsText(message.parts)
}

export interface UnspokenTurnSpeech {
  /** First unspoken assistant bubble — stable for the turn, the live speech session binds to it. */
  id: string
  /** Whether the newest assistant bubble is still streaming. */
  pending: boolean
  /** Whether the newest assistant bubble was stopped by the user (Stop, not a steer's seal). */
  stopped?: boolean
  /** All unspoken assistant text in message order, bubbles joined on a blank line. */
  text: string
  /** The same text per bubble, in order. */
  bubbles: UnspokenBubble[]
  /** How many `continuesTurn` rows (spoken corrections and asides) the collected window holds. */
  corrections: number
}

export interface UnspokenBubble {
  id: string
  /** When its message began (`ChatMessage.timestamp`, seconds), when the chat knows. */
  startedAt?: number
  text: string
  /** How many of those rows come before this bubble: a bubble after the last one answers it. */
  correction: number
}

const emptySpeech = () => ({
  answers: [] as UnspokenBubble[],
  bubbles: [] as UnspokenBubble[],
  pending: false,
  stopped: false,
  toolsOpen: false
})

/** The answer: the text after the turn's last tool call; all of it when a finished turn wrote none.
 *  While the turn runs, only what is likely the answer by now (live-answer.ts). */
function answerBubbles(speech: ReturnType<typeof emptySpeech>, turnRunning: boolean): UnspokenBubble[] {
  if (turnRunning) {
    return runningAnswer(speech.answers, speech.toolsOpen)
  }

  return speech.answers.length ? speech.answers : speech.bubbles
}

/** Add an assistant bubble to the turn's speech (its text, its answer part, the turn's state). */
function addSpokenBubble(
  speech: ReturnType<typeof emptySpeech>,
  message: ChatMessage,
  correction: number,
  answerOnly: boolean
): void {
  speech.pending = Boolean(message.pending)
  speech.stopped = Boolean(message.interrupted && !message.continued)
  const { answer, afterTool, text, toolsOpen } = spokenBubbleText(message, answerOnly)
  const bubble = { correction, id: message.id, ...(message.timestamp !== undefined && { startedAt: message.timestamp }) }

  // A tool call: what the turn wrote before it was working notes, not its answer.
  speech.answers = afterTool ? [] : speech.answers
  speech.toolsOpen = afterTool ? toolsOpen : speech.toolsOpen
  speech.bubbles.push(...(text ? [{ ...bubble, text }] : []))
  speech.answers.push(...(answer ? [{ ...bubble, text: answer }] : []))
}

/** A bubble's speakable text, and the part of it after its last tool call (`afterTool`) when it has
 *  one. An interrupted turn's "Operation interrupted: …" line is runtime state: never spoken. A live
 *  voice (`answerOnly`) reads stored rows apart (`speechPartsText`). */
function spokenBubbleText(
  message: ChatMessage,
  answerOnly: boolean
): { afterTool: boolean; answer: string; text: string; toolsOpen: boolean } {
  const join = answerOnly ? speechPartsText : partsText
  const speakable = (parts: ChatMessagePart[]) => stripRuntimeStatusLines(join(parts)).trim()
  const toolAt = message.parts.findLastIndex(part => part.type === 'tool-call')
  const text = speakable(message.parts)
  const answer = toolAt < 0 ? text : speakable(message.parts.slice(toolAt + 1))

  return { afterTool: toolAt >= 0, answer, text, toolsOpen: toolOpen(message.parts) }
}

/**
 * Collect every unspoken assistant bubble after `lastSpokenId`, in order.
 *
 * A turn with tool calls produces several assistant bubbles — narration
 * ("Let me check…") sealed as interims, then the final answer as a fresh
 * bubble. Voice conversation speaks a turn through ONE live session bound to
 * one response id, so it needs all of that text as a single growing string;
 * selecting only one bubble silently drops everything after it. The blank-line
 * join is a sentence boundary for the server's cutter, so a sealed bubble's
 * tail is flushed as soon as the next bubble starts.
 *
 * If `lastSpokenId` is missing or stale (session id assigned mid-turn,
 * live-tail rewrite missed), do **not** fall back to index -1 — that replays
 * every earlier assistant turn as one speech string. Bound to the current
 * turn (assistant bubbles after the last user message) instead. Hidden user
 * rows count: a widget intent (`display_kind: hidden`) is a real turn for the
 * agent even though no bubble renders. A slice with no user row (mid-turn
 * interims only) still collects those assistants. A user row `continuesTurn` accepts (a voice
 * aside the gateway ran as its own follow-up turn) is not a boundary, but it supersedes the
 * unheard answer before it: that turn is told the answer was never heard and answers again, in
 * full and changed by what the user said ("swap Paris for Rome" gets the Rome answer, "how far
 * along are you?" the finished one). So the follow-up's reply alone is spoken; until it has
 * text and when it ends with none (`turnRunning` false) the earlier answer is.
 *
 * `answerOnly` (a live voice, which is handed the answer to say): only the text after the turn's
 * last tool call — the working notes written before a tool ran are not the answer — and only once
 * the turn has ended, since a note streams in before its tool call does. A turn that ended with no
 * text after its last tool call is spoken whole, so it is never left unanswered.
 */
export function collectUnspokenTurnSpeech(
  messages: ChatMessage[],
  lastSpokenId: string | null,
  continuesTurn: (message: ChatMessage) => boolean = () => false,
  { answerOnly = false, turnRunning = false }: { answerOnly?: boolean; turnRunning?: boolean } = {}
): UnspokenTurnSpeech | null {
  let spokenIndex = lastSpokenId ? messages.findLastIndex(m => m.id === lastSpokenId) : -1

  if (spokenIndex < 0) {
    const lastUser = messages.findLastIndex(m => m.role === 'user' && !continuesTurn(m))

    if (lastUser >= 0) {
      spokenIndex = lastUser
    }
  }

  let corrections = 0
  let speech = emptySpeech()
  let superseded: null | ReturnType<typeof emptySpeech> = null

  const unspoken = messages.slice(spokenIndex + 1)
  // A live voice reads only the text after the last tool call, so there the re-send is the answer.
  const restated = answerOnly ? [] : restatedTailParts(unspoken)

  for (const message of unspoken) {
    if (message.role === 'user' && continuesTurn(message)) {
      corrections += 1
      superseded = speech.bubbles.length ? speech : superseded
      speech = emptySpeech()

      continue
    }

    if (message.role !== 'assistant' || message.hidden) {
      continue
    }

    const parts = message.parts.filter(part => !restated.includes(part))
    addSpokenBubble(speech, { ...message, parts }, corrections, answerOnly)
  }

  const heard = !speech.bubbles.length && superseded && !turnRunning ? superseded : speech
  const bubbles = answerOnly ? answerBubbles(heard, turnRunning) : heard.bubbles
  const first = bubbles[0]

  if (!first) {
    return null
  }

  const text = bubbles.map(bubble => bubble.text).join('\n\n')

  return { bubbles, corrections, id: first.id, pending: heard.pending, ...(heard.stopped && { stopped: true }), text }
}

export const normalizeWs = (value: string) => value.replace(/\s+/g, ' ').trim()

type TextPart = Extract<ChatMessagePart, { type: 'text' }>
const isTextPart = (part: ChatMessagePart): part is TextPart => part.type === 'text'

/**
 * Each round's trailing text part (a round ends at a user row) when it re-sends
 * the text right before it across a tool call: the stop-row shape
 * `dedupeRepeatedTextInParts` folds on hydration. Chained Voice Chat reads the
 * live turn before any hydration and appends every growth of its text, so
 * without this the re-send is read aloud a second time. A prefix of the earlier
 * text matches too, which covers the re-send while it streams: those words are
 * already spoken. A tail that goes on to say something new stops matching and is
 * spoken from its start, since the text without it is a prefix of the text with it.
 */
function restatedTailParts(messages: ChatMessage[]): ChatMessagePart[] {
  const rounds: ChatMessagePart[][] = [[]]

  for (const message of messages) {
    if (message.role === 'user') {
      rounds.push([])
    } else if (message.role === 'assistant' && !message.hidden) {
      rounds.at(-1)?.push(...message.parts)
    }
  }

  return rounds.flatMap(parts => restatedTailPart(parts) ?? [])
}

function restatedTailPart(parts: ChatMessagePart[]): TextPart | undefined {
  const spoken = (part: TextPart) => normalizeWs(textFromUnknown(part.text))
  const texts = parts.flatMap((part, index) => (isTextPart(part) && spoken(part) ? [{ index, part }] : []))
  const [previous, last] = texts.slice(-2)

  if (
    !previous ||
    !last ||
    parts.slice(last.index + 1).some(part => part.type === 'tool-call') ||
    !parts.slice(previous.index + 1, last.index).some(part => part.type === 'tool-call')
  ) {
    return undefined
  }

  return spoken(previous.part).startsWith(spoken(last.part)) ? last.part : undefined
}

/** The same physical row delivered twice is one occurrence; keep its last copy. */
function dedupeRepeatedRowText(parts: ChatMessagePart[]): ChatMessagePart[] {
  const occurrence = (part: TextPart) => `${part.sourceRowId}:${normalizeWs(part.text)}`
  const lastByOccurrence = new Map<string, number>()

  parts.forEach((part, index) => {
    if (part.type === 'text' && part.sourceRowId !== undefined) {
      lastByOccurrence.set(occurrence(part), index)
    }
  })

  const kept = parts.filter(
    (part, index) =>
      part.type !== 'text' || part.sourceRowId === undefined || lastByOccurrence.get(occurrence(part)) === index
  )

  return kept.length === parts.length ? parts : kept
}

/**
 * Collapse duplicate deliveries of the same text without touching authored
 * repeats. Providers that continue a turn after a tool call sometimes re-send
 * the previous assistant text verbatim as the stop row (tool_calls row, then a
 * stop row with identical prose) — the turn merge then holds the same
 * paragraph twice and everything in it renders twice, most visibly ::preview
 * frames. Only that shape folds across rows: the bubble's final text (no tool
 * call after it) equal to the text directly before it across a tool call.
 * Equal commentary in earlier tool rounds is authored twice and must hydrate
 * in step with the live stream.
 */
export function dedupeRepeatedTextInParts(parts: ChatMessagePart[]): ChatMessagePart[] {
  const rowDeduped = dedupeRepeatedRowText(parts)
  const texts = rowDeduped.flatMap((part, index) => (isTextPart(part) ? [{ index, part }] : []))
  const [previous, last] = texts.slice(-2)

  if (!last || !previous || rowDeduped.slice(last.index + 1).some(part => part.type === 'tool-call')) {
    return rowDeduped
  }

  const key = normalizeWs(last.part.text)

  if (
    !key ||
    key !== normalizeWs(previous.part.text) ||
    !rowDeduped.slice(previous.index + 1, last.index).some(part => part.type === 'tool-call')
  ) {
    return rowDeduped
  }

  return rowDeduped.filter((_, index) => index !== previous.index)
}

/**
 * Merge the final assistant text into a message's parts.
 *
 * - Preserves earlier tool-delimited responses: a missed interim frame must
 *   not make their public text disposable.
 * - Replaces provisional text only in the latest response with its authoritative
 *   final text, retaining confirmed text/reasoning boundaries.
 * - Keeps `reasoning` parts, but drops one that the final text fully covers
 *   (reasoning ⊆ final) — the final restates it. A short final ("Done.") must
 *   NOT swallow a longer reasoning block that merely starts with it (#61447).
 * - Keeps all other part types (tool-call, image, etc.).
 * - Appends the final text as a new text part.
 */
export function mergeFinalAssistantText(
  parts: ChatMessagePart[],
  finalText: string,
  fallbackTimestamp?: number
): ChatMessagePart[] {
  // Empty / whitespace-only completion is not authoritative — keep streamed
  // text, reasoning, and tool parts (#95514).
  if (!finalText.trim()) {
    return parts
  }

  const dedupeReference = normalizeWs(finalText)

  const streamedText = normalizeWs(partsText(parts))

  // An authoritative final that is exactly the concatenation of streamed text
  // confirms the content without erasing text↔reasoning activity boundaries.
  if (streamedText && streamedText === dedupeReference) {
    return parts
  }

  // A tool call is an explicit model-response boundary even when no
  // message.interim frame sealed the earlier text into a separate bubble.
  // Only the suffix after the last call belongs to this authoritative final.
  const lastToolIndex = parts.findLastIndex(part => part.type === 'tool-call')

  if (lastToolIndex >= 0) {
    const earlier = parts.slice(0, lastToolIndex + 1)

    const earlierText = partsText(earlier)

    // Some terminal frames carry cumulative text. Strip only an exact prefix;
    // fuzzy similarity is not proof that two assistant messages are the same.
    const responseText =
      earlierText && finalText.startsWith(earlierText) ? finalText.slice(earlierText.length) : finalText

    const suffix = parts.slice(lastToolIndex + 1)

    // A cumulative final can stop exactly at the pre-tool update. The suffix
    // draft is still provisional; the ordinary empty-final path keeps drafts.
    if (earlierText && finalText === earlierText) {
      return [...earlier, ...suffix.filter(part => part.type !== 'text')]
    }

    return [...earlier, ...mergeFinalAssistantText(suffix, responseText, fallbackTimestamp)]
  }

  const previousText = parts.findLast(part => part.type === 'text')

  const kept = parts.filter(part => {
    if (part.type === 'text') {
      // The tool-delimited prefix was retained above. This suffix is
      // provisional text from the response being finalized.
      return false
    }

    if (part.type !== 'reasoning' || !dedupeReference) {
      return true
    }

    // Reasoning is a restatement only when the final FULLY covers it.
    // The reverse direction is not considered — a short final must not
    // swallow a longer reasoning block (#61447).
    const r = normalizeWs(part.text)

    return !(r && dedupeReference.startsWith(r))
  })

  if (!finalText) {
    return kept
  }

  const finalPart = assistantTextPart(finalText, previousText?.timestamp ?? fallbackTimestamp)

  if (previousText?.completedAt !== undefined) {
    finalPart.completedAt = previousText.completedAt
  }

  return [...kept, finalPart]
}

/** Seal every still-open visible activity when the assistant turn stops. */
export function completeOpenTimelineParts(parts: ChatMessagePart[], completedAt: number): ChatMessagePart[] {
  return parts.map(part =>
    part.timestamp !== undefined && part.completedAt === undefined
      ? ({ ...part, completedAt } as ChatMessagePart)
      : part
  )
}

/** Settle a turn that ended without its terminal message: drop empty
 *  pending/stream placeholders and un-pend the rest. Shared by Stop, the
 *  running=false edge, and the store's silent-turn settle. */
export function finalizeInterruptedMessages(
  messages: ChatMessage[],
  streamId?: null | string,
  occurredAt = Date.now() / 1000
): ChatMessage[] {
  return messages
    .filter(
      message =>
        !(
          (message.pending || message.id === streamId) &&
          message.parts.length === 0 &&
          !chatMessageText(message).trim()
        )
    )
    .map(message =>
      message.pending || message.id === streamId
        ? {
            ...message,
            completedAt: occurredAt,
            parts: completeOpenTimelineParts(message.parts, occurredAt),
            pending: false
          }
        : message
    )
}

// Coalesce only adjacent deltas of the same channel. Switching between text
// and reasoning is a real timeline boundary and must remain visible even when
// both channels arrive inside one batched renderer flush.
function appendStreamPart(
  parts: ChatMessagePart[],
  type: 'reasoning' | 'text',
  delta: string,
  timestamp?: number
): { index: number; parts: ChatMessagePart[] } {
  const next = [...parts]

  const tailIndex = next.length - 1
  const tail = next[tailIndex]

  if (tail?.type === type && tail.completedAt === undefined) {
    next[tailIndex] = { ...tail, text: `${tail.text}${delta}` } as ChatMessagePart

    return { index: tailIndex, parts: next }
  }

  if (
    timestamp !== undefined &&
    (tail?.type === 'text' || tail?.type === 'reasoning') &&
    tail.completedAt === undefined
  ) {
    next[tailIndex] = { ...tail, completedAt: timestamp } as ChatMessagePart
  }

  const STREAM_PART: Record<'reasoning' | 'text', (text: string, timestamp?: number) => ChatMessagePart> = {
    reasoning: reasoningPart,
    text: textPart
  }

  next.push(STREAM_PART[type](delta, timestamp))

  return { index: next.length - 1, parts: next }
}

export function appendReasoningPart(parts: ChatMessagePart[], delta: string, timestamp?: number): ChatMessagePart[] {
  return appendStreamPart(parts, 'reasoning', delta, timestamp).parts
}

function matchStoredTailAtOffset(
  text: string,
  start: number,
  delta: string,
  offset: number
): { delta: string; end: number; rest: string } | null {
  const end = start + text.length

  if (offset >= end || offset + delta.length <= start) {
    return null
  }

  const deltaStart = Math.max(0, start - offset)
  const deltaEnd = Math.min(delta.length, end - offset)
  const tailStart = Math.max(0, offset - start)
  const tailEnd = tailStart + (deltaEnd - deltaStart)

  if (delta.slice(deltaStart, deltaEnd) !== text.slice(tailStart, tailEnd)) {
    return null
  }

  const left = end - (offset + delta.length)

  return { delta: delta.slice(deltaEnd), end, rest: left > 0 ? text.slice(-left) : '' }
}

function consumeStoredTailByText(
  covered: { end: number; text: string },
  delta: string,
  keep: (text: string, end?: number) => ChatMessagePart[]
): { delta: string; parts: ChatMessagePart[] } {
  if (covered.text.startsWith(delta)) {
    return { delta: '', parts: keep(covered.text.slice(delta.length)) }
  }

  if (delta.startsWith(covered.text)) {
    return { delta: delta.slice(covered.text.length), parts: keep('') }
  }

  // When boundary whitespace differs (e.g. stored reply has `\n\n` where the
  // raw stream sent `\n`), still match the non-whitespace tail without ever
  // slicing unmatched leading characters off a new sentence.
  const trimmed = covered.text.trimStart()

  if (trimmed && trimmed.length < covered.text.length) {
    const start = covered.end - covered.text.length

    if (trimmed.startsWith(delta)) {
      return { delta: '', parts: keep(trimmed.slice(delta.length), start + trimmed.length) }
    }

    if (delta.startsWith(trimmed)) {
      return { delta: delta.slice(trimmed.length), parts: keep('') }
    }
  }

  // A delta that diverges from the stored reply is new text: it applies whole.
  return { delta, parts: keep('') }
}

/**
 * `delta` less what the tail part's adopted stored reply already shows, and the
 * parts after that. A stamped delta is placed by its segment `offset`, so a
 * chunk past one the reconnect lost is still recognised as covered — provided
 * the overlapped bytes match `covered.text` (or its whitespace-shifted tail),
 * so a whitespace difference between the stored reply and the raw stream never
 * slices characters off a new sentence or duplicates a post-gap fragment.
 */
function consumeStoredTail(
  parts: ChatMessagePart[],
  delta: string,
  offset?: number
): { delta: string; parts: ChatMessagePart[] } {
  const tail = parts.at(-1)

  if (!delta || tail?.type !== 'text' || !tail.storedTail) {
    return { delta, parts }
  }

  const { storedTail: covered, ...plain } = tail
  const keep = (text: string, end = covered.end) => [
    ...parts.slice(0, -1),
    text ? { ...tail, storedTail: { end, text } } : plain
  ]

  if (offset !== undefined) {
    if (offset >= covered.end) {
      return { delta, parts: keep('') }
    }

    const start = covered.end - covered.text.length
    const direct = matchStoredTailAtOffset(covered.text, start, delta, offset)

    if (direct) {
      return { delta: direct.delta, parts: keep(direct.rest, direct.end) }
    }

    const trimmed = covered.text.trimStart()

    if (trimmed && trimmed.length < covered.text.length) {
      const shifted = matchStoredTailAtOffset(trimmed, start, delta, offset)

      if (shifted) {
        return { delta: shifted.delta, parts: keep(shifted.rest, shifted.end) }
      }
    }

    return consumeStoredTailByText(covered, delta, keep)
  }

  return consumeStoredTailByText(covered, delta, keep)
}

export function appendAssistantTextPart(
  streamParts: ChatMessagePart[],
  streamDelta: string,
  timestamp?: number,
  offset?: number
): ChatMessagePart[] {
  const { delta, parts } = consumeStoredTail(streamParts, streamDelta, offset)

  if (!delta) {
    return parts
  }

  const { index, parts: next } = appendStreamPart(parts, 'text', delta, timestamp)
  const part = next[index]

  if (part?.type !== 'text') {
    return next
  }

  // Re-render from the raw stream, never from the previous render: an unquoted
  // spaced path (`MEDIA:/tmp/AI Brain/report.pdf`) split across deltas would
  // otherwise settle on a card for `/tmp/AI` and keep the rest as prose (#96657).
  const previous = parts[index]
  const source = `${previous?.type === 'text' ? (previous.mediaSource ?? previous.text) : ''}${delta}`

  if (!source.includes('MEDIA:')) {
    return next
  }

  const rendered = renderMediaTags(source)

  next[index] = rendered === source ? { ...part, text: source } : { ...part, mediaSource: source, text: rendered }

  return next
}
