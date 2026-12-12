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
 * Scope: one entry per voice turn, keyed by the turn's prompt row identity (its submission id,
 * a per-send UUID that belongs to exactly one stored session and survives the live → stored
 * re-key and a reload). Persisted in this origin's localStorage, bounded to the newest
 * `MAX_TURNS` turns, so the lines come back after a reload without touching the agent's history.
 */
import { atom, onMount } from 'nanostores'

export const VOICE_SPOKEN_LINES_STORAGE_KEY = 'hermes.desktop.voice-spoken-lines.v1'

/** `work`: said while the turn worked, before its answer (shown between the prompt and the
 *  reply). `after`: said once the turn had answered (shown after it). */
export type VoiceSpokenLinePlacement = 'after' | 'work'

export interface VoiceSpokenLine {
  at: number
  placement: VoiceSpokenLinePlacement
  text: string
}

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

/** Every voice turn's spoken lines, by turn id (`voiceTurnId`). Read from storage on first use. */
export const $voiceSpokenLines = atom<VoiceSpokenTurns>({})

let loaded = false

function loadOnce() {
  if (!loaded && hasWindow) {
    loaded = true
    $voiceSpokenLines.set(readStored())
  }
}

onMount($voiceSpokenLines, () => {
  if (!hasWindow) {
    return undefined
  }

  loadOnce()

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
  at = Date.now()
): void {
  const clean = text.replace(/\s+/g, ' ').trim().slice(0, MAX_LINE_CHARS)

  if (!turnId || !clean) {
    return
  }

  loadOnce()
  const turns = $voiceSpokenLines.get()
  const lines = [...voiceSpokenLinesFor(turns, turnId), { at, placement, text: clean }].slice(-MAX_LINES_PER_TURN)
  const next = withoutOldest({ ...turns, [turnId]: { at, lines } })

  $voiceSpokenLines.set(next)

  if (hasWindow) {
    writeStored(next)
  }
}

interface AnchorMessage {
  hidden?: boolean
  id: string
  role: string
  submissionId?: string
  text: string
}

/**
 * The turn a line said now belongs to: the newest visible prompt, and whether that turn already
 * shows answer text (then the line was said after it). Null before the chat has a prompt.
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
    .some(message => message.role === 'assistant' && !message.hidden && /\S/.test(message.text))

  return { placement: answered ? 'after' : 'work', turnId: voiceTurnId(prompt.id, prompt.submissionId) }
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

interface LiveSpokenLineBufferOptions {
  /** The voice is still producing audio: its line is not over yet. */
  isSpeaking: () => boolean
  onLine: (text: string) => void
  /** Quiet after the last transcript delta before the line counts as said. */
  settleMs?: number
}

export interface LiveSpokenLineBuffer {
  /** A transcript delta of the voice's own speech. */
  push: (delta: string) => void
  /** The line is over (the user spoke, the call ended): hand it on now. */
  flush: () => void
  dispose: () => void
}

/** Joins a live engine's transcript deltas into whole spoken lines. */
export function createLiveSpokenLineBuffer({
  isSpeaking,
  onLine,
  settleMs = 1_200
}: LiveSpokenLineBufferOptions): LiveSpokenLineBuffer {
  let text = ''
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
    text = ''

    if (line) {
      onLine(line)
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
    },
    flush,
    push: delta => {
      text += delta
      clear()
      timer = setTimeout(settle, settleMs)
    }
  }
}
