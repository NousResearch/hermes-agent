/**
 * What Voice Chat said out loud that is not Hermes' answer, kept for display only: chained mode's
 * acknowledgements, progress and "Got it, adding that." lines, and a live engine's own words
 * (its "On it, comparing them now.", progress, cancel confirmations, small talk it answered
 * itself). The chat shows each one as a quiet caption row in the turn it was said in.
 *
 * This store is the ONLY place those lines live. Nothing here is sent to a gateway or a model,
 * written into a session's messages, or read by the turn loop, the spoken-reply ledger or the
 * reply-length cut: the voice hooks call `recordVoiceSpokenLine` after the audio played, and the
 * transcript reads `$voiceSpokenLines`. The agent's history, its prompt cache and the turn it is
 * running never see them.
 *
 * Scope: one entry per voice turn of one stored session (`voiceTurnKey`: the chat's stored id plus
 * the prompt's submission id, which survives the live → stored re-key and a reload; a branch
 * copies its parent's prompts with their submission ids, so the chat id is what keeps a branch's
 * new lines out of its parent). A compression rotation carries the entries to the new stored id
 * (`migrateVoiceSpokenLines`). Persisted in this origin's localStorage, shared by every window:
 * each write merges into what storage holds now, so one window never drops another's lines.
 * Bounded to the newest `MAX_TURNS` turns.
 */
import { atom, onMount, type ReadableAtom } from 'nanostores'

import { chatMessageText } from '@/lib/chat-messages'
import { isVoiceAsideNote } from '@/lib/voice-progress'

import { $sessionStates } from './session-states'

export const VOICE_SPOKEN_LINES_STORAGE_KEY = 'hermes.desktop.voice-spoken-lines.v1'

/** `work`: said while the turn worked, before its answer (shown between the prompt and the
 *  reply). `after`: said once the turn had answered (shown after it). */
export type VoiceSpokenLinePlacement = 'after' | 'work'

export interface VoiceSpokenLine {
  at: number
  placement: VoiceSpokenLinePlacement
  /** `user`: words the user said to a live voice that it answered itself (no Hermes turn and so
   *  no prompt bubble for them), shown as a "You said" row above the voice's reply. */
  speaker?: 'user'
  text: string
}

/** Files a finished line where its recorder was bound (`voiceSpokenLineRecorder`). */
export type VoiceSpokenLineSink = (text: string, speaker?: 'user') => void

interface VoiceSpokenTurn {
  at: number
  lines: VoiceSpokenLine[]
}

type VoiceSpokenTurns = Readonly<Record<string, VoiceSpokenTurn>>

const MAX_TURNS = 200
const MAX_LINES_PER_TURN = 24
const MAX_LINE_CHARS = 400

const EMPTY_LINES: readonly VoiceSpokenLine[] = Object.freeze([])

function readStored(): VoiceSpokenTurns {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) || '{}')

    return parsed && typeof parsed === 'object' ? (parsed as VoiceSpokenTurns) : {}
  } catch {
    return {}
  }
}

function writeStored(turns: VoiceSpokenTurns) {
  try {
    window.localStorage.setItem(VOICE_SPOKEN_LINES_STORAGE_KEY, JSON.stringify(turns))
  } catch {
    // A full or unavailable storage keeps the lines for this window only.
  }
}

const hasWindow = typeof window !== 'undefined'

/** Every voice turn's spoken lines, by `voiceTurnKey`. Storage is the truth: it is re-read
 *  whenever the store gains a subscriber, on every other window's write, and before each write. */
export const $voiceSpokenLines = atom<VoiceSpokenTurns>({})

onMount($voiceSpokenLines, () => {
  if (!hasWindow) {
    return undefined
  }

  $voiceSpokenLines.set(readStored())

  // Another window recorded a line (it may show the same chat).
  const onStorage = (event: StorageEvent) => {
    if (event.key === VOICE_SPOKEN_LINES_STORAGE_KEY) {
      $voiceSpokenLines.set(readStored())
    }
  }

  window.addEventListener('storage', onStorage)

  return () => window.removeEventListener('storage', onStorage)
})

/** The identity a prompt row keeps across its live id (`user-<submission id>`), the stored row
 *  that replaces it (`submissionId`) and a reload. */
export function voiceTurnId(id: string, submissionId?: unknown): string {
  if (typeof submissionId === 'string' && submissionId) {
    return submissionId
  }

  return id.startsWith('user-') ? id.slice('user-'.length) : id
}

/** One turn of one chat: a branch shares its parent's prompt submission ids, not its stored id. */
export function voiceTurnKey(storedSessionId: string, turnId: string): string {
  return `${storedSessionId}::${turnId}`
}

/** The spoken lines of one turn, oldest first (a shared empty list when there are none). */
export function voiceSpokenLinesFor(turns: VoiceSpokenTurns, turnId: string): readonly VoiceSpokenLine[] {
  return turns[turnId]?.lines ?? EMPTY_LINES
}

function withoutOldest(turns: Record<string, VoiceSpokenTurn>): Record<string, VoiceSpokenTurn> {
  const ids = Object.keys(turns)

  if (ids.length <= MAX_TURNS) {
    return turns
  }

  const keep = new Set(ids.sort((a, b) => turns[b]!.at - turns[a]!.at).slice(0, MAX_TURNS))

  return Object.fromEntries(Object.entries(turns).filter(([id]) => keep.has(id)))
}

/** Show `text` as said in turn `turnId`. Display only: see the module comment. */
export function recordVoiceSpokenLine(
  turnId: string,
  text: string,
  placement: VoiceSpokenLinePlacement,
  { at = Date.now(), speaker }: { at?: number; speaker?: 'user' } = {}
): void {
  const clean = text.replace(/\s+/g, ' ').trim().slice(0, MAX_LINE_CHARS)

  if (!turnId || !clean) {
    return
  }

  const turns = hasWindow ? readStored() : $voiceSpokenLines.get()
  const line: VoiceSpokenLine = { at, placement, ...(speaker ? { speaker } : {}), text: clean }
  const lines = [...voiceSpokenLinesFor(turns, turnId), line].slice(-MAX_LINES_PER_TURN)
  const next = withoutOldest({ ...turns, [turnId]: { at, lines } })

  $voiceSpokenLines.set(next)

  if (hasWindow) {
    writeStored(next)
  }
}

/** A compression rotated `from` to `to`: its turns' lines follow it (copied, so the old id keeps them). */
export function migrateVoiceSpokenLines(from: string, to: string): void {
  if (!hasWindow || !from || !to || from === to) {
    return
  }

  const turns = readStored()
  const prefix = voiceTurnKey(from, '')
  const moved = Object.entries(turns).flatMap(([key, turn]) =>
    key.startsWith(prefix) && !turns[voiceTurnKey(to, key.slice(prefix.length))]
      ? [[voiceTurnKey(to, key.slice(prefix.length)), turn] as const]
      : []
  )

  if (moved.length) {
    const next = { ...turns, ...Object.fromEntries(moved) }

    $voiceSpokenLines.set(next)
    writeStored(next)
  }
}

interface AnchorMessage {
  hidden?: boolean
  /** A sealed mid-turn commentary bubble: the turn is still working. */
  interim?: boolean
  pending?: boolean
  id: string
  role: string
  submissionId?: string
  text: string
}

/**
 * The turn a line said now belongs to: the newest visible prompt, and whether that turn already
 * shows its finished answer (then the line was said after it; commentary while it works and a
 * reply still streaming do not count). Null before the chat has a prompt.
 */
export function voiceSpokenLineAnchor(
  messages: readonly AnchorMessage[],
  isPrompt: (message: AnchorMessage) => boolean = () => true
): null | { placement: VoiceSpokenLinePlacement; turnId: string } {
  const index = messages.findLastIndex(message => message.role === 'user' && !message.hidden && isPrompt(message))
  const prompt = messages[index]

  if (!prompt) {
    return null
  }

  const answered = messages
    .slice(index + 1)
    .some(
      message =>
        message.role === 'assistant' && !message.hidden && !message.interim && !message.pending && /\S/.test(message.text)
    )

  return { placement: answered ? 'after' : 'work', turnId: voiceTurnId(prompt.id, prompt.submissionId) }
}

function chatMessages(storedSessionId: string) {
  const state = Object.values($sessionStates.get()).find(entry => entry?.storedSessionId === storedSessionId)

  return (state?.messages ?? []).map(message => ({
    hidden: message.hidden,
    id: message.id,
    interim: message.interim,
    pending: message.pending,
    role: message.role,
    submissionId: message.submissionId,
    text: chatMessageText(message),
    timestamp: message.timestamp
  }))
}

const isPrompt = (message: { text: string }) => !isVoiceAsideNote(message.text)

/** File `text` under chat `storedSessionId`'s newest prompt; false when it has none (yet). */
function fileIn(
  storedSessionId: string,
  text: string,
  speaker: 'user' | undefined,
  accepts: (prompt: { id: string; timestamp?: number }) => boolean = () => true
): boolean {
  const messages = chatMessages(storedSessionId)
  const anchor = voiceSpokenLineAnchor(messages, isPrompt)
  const prompt = messages.findLast(message => message.role === 'user' && !message.hidden && isPrompt(message))

  if (!anchor || !prompt || !accepts(prompt)) {
    return false
  }

  recordVoiceSpokenLine(voiceTurnKey(storedSessionId, anchor.turnId), text, anchor.placement, { speaker })

  return true
}

/** How long a line said in a fresh draft waits for the chat that draft becomes. */
const DRAFT_ADOPTION_MS = 30_000

/**
 * Where a line the voice starts saying now will be shown: in chat `storedSessionId` (the chat on
 * screen when it began), under that chat's newest prompt once the line is over. Switching chats
 * mid-line therefore cannot move it into the other chat.
 *
 * A line begun in a fresh draft (`storedSessionId` null: a live voice says "Sure, I'll get on
 * that." while its first request is still creating the chat) waits for `$onScreen` to name the
 * chat that draft becomes. Only a chat that did not exist when the line began, whose newest prompt
 * was sent after it, adopts the line; opening some older chat instead drops it.
 */
export function voiceSpokenLineRecorder(
  storedSessionId: null | string | undefined,
  $onScreen?: ReadableAtom<null | string>
): null | VoiceSpokenLineSink {
  if (storedSessionId) {
    return (text, speaker) => void fileIn(storedSessionId, text, speaker)
  }

  if (!$onScreen) {
    return null
  }

  const began = Date.now()

  const existing = new Set(
    Object.values($sessionStates.get()).flatMap(state =>
      state?.storedSessionId && state.messages.length ? [state.storedSessionId] : []
    )
  )

  const sentSince = (prompt: { id: string; timestamp?: number }) =>
    typeof prompt.timestamp === 'number' ? prompt.timestamp * 1000 >= began - DRAFT_ADOPTION_MS : prompt.id.startsWith('user-')

  return (text, speaker) => {
    const adopt = () => {
      const chat = $onScreen.get()

      return Boolean(chat && !existing.has(chat) && fileIn(chat, text, speaker, sentSince))
    }

    if (adopt()) {
      return
    }

    const stop = () => {
      offScreen()
      offStates()
      clearTimeout(timer)
    }

    const retry = () => adopt() && stop()
    const offScreen = $onScreen.listen(retry)
    const offStates = $sessionStates.listen(retry)
    const timer = setTimeout(stop, DRAFT_ADOPTION_MS)
  }
}

// CJK scripts write no spaces between words: each character is its own token there.
const TOKEN_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]|[\p{L}\p{N}]+/gu

function tokens(text: string): string[] {
  return text.normalize('NFKC').toLowerCase().match(TOKEN_RE) ?? []
}

function pairs(words: readonly string[]): string[] {
  return words.slice(1).map((word, index) => `${words[index]} ${word}`)
}

/** Share of a line's word pairs found in shown text above which the line repeats it. */
const ECHO_SHARE = 0.5

/**
 * Whether a live engine's spoken line is (mostly) text the chat already shows: Hermes' answer it
 * was handed to say, or a card's question. Such a line stays out of the captions, so an answer
 * the voice read out is never drawn twice.
 */
export function echoesShownText(line: string, shown: readonly string[]): boolean {
  const words = tokens(line)

  if (!words.length) {
    return true
  }

  const shownWords = shown.map(tokens)

  if (words.length < 3) {
    const phrase = ` ${words.join(' ')} `

    return shownWords.some(other => ` ${other.join(' ')} `.includes(phrase))
  }

  const shownPairs = new Set(shownWords.flatMap(pairs))
  const linePairs = pairs(words)

  return linePairs.filter(pair => shownPairs.has(pair)).length / linePairs.length >= ECHO_SHARE
}

interface LiveSpokenLineBufferOptions<Context> {
  /** A line starts: capture where it belongs now (the chat on screen), not when it ends. */
  begin: () => Context
  /** The voice is still producing audio: its line is not over yet. */
  isSpeaking: () => boolean
  onLine: (text: string, context: Context) => void
  /** Quiet after the last transcript delta before the line counts as said. */
  settleMs?: number
}

export interface LiveSpokenLineBuffer {
  /** A transcript delta of the voice's own speech. */
  push: (delta: string) => void
  /** The line is over (the user spoke, the voice was handed Hermes' answer, the call ended): hand
   *  it on now, so the next words start a line of their own. */
  flush: () => void
  dispose: () => void
}

/** Joins a live engine's transcript deltas into whole spoken lines. */
export function createLiveSpokenLineBuffer<Context>({
  begin,
  isSpeaking,
  onLine,
  settleMs = 1_200
}: LiveSpokenLineBufferOptions<Context>): LiveSpokenLineBuffer {
  let text = ''
  let context: Context | undefined
  let timer: null | ReturnType<typeof setTimeout> = null

  const clear = () => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }
  }

  const flush = () => {
    clear()
    const line = text.replace(/\s+/g, ' ').trim()
    const owner = context
    text = ''
    context = undefined

    if (line) {
      onLine(line, owner as Context)
    }
  }

  const settle = () => {
    timer = null

    if (isSpeaking()) {
      timer = setTimeout(settle, settleMs)
    } else {
      flush()
    }
  }

  return {
    dispose: () => {
      clear()
      text = ''
      context = undefined
    },
    flush,
    push: delta => {
      if (!text) {
        context = begin()
      }

      text += delta
      clear()
      timer = setTimeout(settle, settleMs)
    }
  }
}
