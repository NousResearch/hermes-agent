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
 * Placement: a line is filed where the chat stood when it BEGAN to be said (`voiceSpokenLineRecorder`),
 * so a line held back a moment (a "You said" waiting for the voice's reply) still lands before an
 * answer that arrived meanwhile, and one said after a mid-task question (a voice-aside row) lands
 * under that question, never above it (`asides`).
 *
 * Scope: one entry per voice turn of one stored session (`voiceTurnKey`: the chat's stored id plus
 * the prompt's submission id, which survives the live → stored re-key and a reload; lines said in
 * a chat before it has any prompt, as in a call the voice answered itself, are its
 * `VOICE_CALL_TURN`, shown above the first prompt; a branch
 * copies its parent's prompts with their submission ids, so the chat id is what keeps a branch's
 * new lines out of its parent). A compression rotation carries the entries to the new stored id
 * (`migrateVoiceSpokenLines`). Persisted in this origin's localStorage, shared by every window:
 * each write merges into what storage holds now, so one window never drops another's lines.
 * Bounded to the newest `MAX_TURNS` turns.
 */
import { atom, onMount } from 'nanostores'

import { chatMessageText } from '@/lib/chat-messages'

import { $sessionStates } from './session-states'

export const VOICE_SPOKEN_LINES_STORAGE_KEY = 'hermes.desktop.voice-spoken-lines.v1'

/** The turn of the lines said in a chat before its first prompt (a call the voice answered itself):
 *  no prompt row to follow, so they open the chat. */
export const VOICE_CALL_TURN = 'voice-call'

/** `work`: said while the turn worked, before its answer (shown between the prompt and the
 *  reply). `after`: said once the turn had answered (shown after it). */
export type VoiceSpokenLinePlacement = 'after' | 'work'

export interface VoiceSpokenLine {
  /** How many of the turn's voice-aside rows (`ChatMessage.voiceAside`) showed when the line began:
   *  it is shown after that many of them (absent: right under the turn's prompt). */
  asides?: number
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
// A call the voice answers itself is all one turn (`VOICE_CALL_TURN`): a whole conversation, not a
// turn's acknowledgements, so it keeps a real call's worth (300 exchanges) from its first line on.
const MAX_LINES_PER_CALL = 600
const MAX_LINE_CHARS = 400

/** How many of a turn's newest lines are kept. */
const lineCap = (turnKey: string) =>
  turnKey.endsWith(`::${VOICE_CALL_TURN}`) ? MAX_LINES_PER_CALL : MAX_LINES_PER_TURN

const EMPTY_LINES: readonly VoiceSpokenLine[] = Object.freeze([])

function readStored(): VoiceSpokenTurns {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(VOICE_SPOKEN_LINES_STORAGE_KEY) || '{}')

    return parsed && typeof parsed === 'object' ? (parsed as VoiceSpokenTurns) : {}
  } catch {
    return {}
  }
}

// Lines this window could not save (storage full or unavailable), per turn: kept in memory and
// merged line by line into what storage holds, so neither the next read erases them nor they
// erase lines another window added to the same turn meanwhile.
let unsaved: Record<string, VoiceSpokenLine[]> = {}

const sameLine = (a: VoiceSpokenLine, b: VoiceSpokenLine) => a.at === b.at && a.text === b.text

function writeStored(turns: VoiceSpokenTurns, added: ReadonlyArray<readonly [string, VoiceSpokenLine]>) {
  try {
    window.localStorage.setItem(VOICE_SPOKEN_LINES_STORAGE_KEY, JSON.stringify(turns))
    // What was written was read through `readTurns`, so it holds every unsaved line.
    unsaved = {}
  } catch {
    for (const [key, line] of added) {
      unsaved[key] = [...(unsaved[key] ?? []), line].slice(-lineCap(key))
    }

    // Bounded like storage: the newest turns only, while storage stays full.
    const newest = Object.keys(unsaved)
      .sort((a, b) => (unsaved[b]!.at(-1)?.at ?? 0) - (unsaved[a]!.at(-1)?.at ?? 0))
      .slice(0, MAX_TURNS)
    unsaved = Object.fromEntries(newest.map(key => [key, unsaved[key]!]))
  }
}

/** What storage holds now, with this window's unsaved lines merged into their turns. */
function readTurns(): VoiceSpokenTurns {
  const turns: Record<string, VoiceSpokenTurn> = { ...readStored() }

  for (const [key, lines] of Object.entries(unsaved)) {
    const saved = turns[key]?.lines ?? []
    const missing = lines.filter(line => !saved.some(other => sameLine(other, line)))

    if (missing.length) {
      const merged = [...saved, ...missing].sort((a, b) => a.at - b.at).slice(-lineCap(key))
      turns[key] = { at: Math.max(turns[key]?.at ?? 0, ...missing.map(line => line.at)), lines: merged }
    }
  }

  return turns
}

const hasWindow = typeof window !== 'undefined'

/** Every voice turn's spoken lines, by `voiceTurnKey`. Storage is the truth: it is re-read
 *  whenever the store gains a subscriber, on every other window's write, and before each write. */
export const $voiceSpokenLines = atom<VoiceSpokenTurns>({})

onMount($voiceSpokenLines, () => {
  if (!hasWindow) {
    return undefined
  }

  $voiceSpokenLines.set(readTurns())

  // Another window recorded a line (it may show the same chat).
  const onStorage = (event: StorageEvent) => {
    if (event.key === VOICE_SPOKEN_LINES_STORAGE_KEY) {
      $voiceSpokenLines.set(readTurns())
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

/** Where in its turn a line is shown: before or after the answer, after how many voice asides. */
export interface VoiceSpokenLineSlot {
  asides?: number
  placement: VoiceSpokenLinePlacement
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
  slot: VoiceSpokenLinePlacement | VoiceSpokenLineSlot,
  { at = Date.now(), speaker }: { at?: number; speaker?: 'user' } = {}
): void {
  const clean = text.replace(/\s+/g, ' ').trim().slice(0, MAX_LINE_CHARS)

  if (!turnId || !clean) {
    return
  }

  const { asides, placement } = typeof slot === 'string' ? { asides: 0, placement: slot } : slot
  const turns = hasWindow ? readTurns() : $voiceSpokenLines.get()

  const line: VoiceSpokenLine = {
    ...(asides ? { asides } : {}),
    at,
    placement,
    ...(speaker ? { speaker } : {}),
    text: clean
  }
  const lines = [...voiceSpokenLinesFor(turns, turnId), line].slice(-lineCap(turnId))
  const next = withoutOldest({ ...turns, [turnId]: { at, lines } })

  $voiceSpokenLines.set(next)

  if (hasWindow) {
    writeStored(next, [[turnId, line]])
  }
}

/** A compression rotated `from` to `to`: its turns' lines follow it (copied, so the old id keeps them). */
export function migrateVoiceSpokenLines(from: string, to: string): void {
  if (!hasWindow || !from || !to || from === to) {
    return
  }

  const turns = readTurns()
  const prefix = voiceTurnKey(from, '')
  const moved = Object.entries(turns).flatMap(([key, turn]) =>
    key.startsWith(prefix) && !turns[voiceTurnKey(to, key.slice(prefix.length))]
      ? [[voiceTurnKey(to, key.slice(prefix.length)), turn] as const]
      : []
  )

  if (moved.length) {
    const next = { ...turns, ...Object.fromEntries(moved) }

    $voiceSpokenLines.set(next)
    writeStored(
      next,
      moved.flatMap(([key, turn]) => turn.lines.map(line => [key, line] as const))
    )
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
  /** Said to Voice Chat while the turn worked (`ChatMessage.voiceAside`): not a prompt of its own. */
  voiceAside?: true
}

const isPrompt = (message: AnchorMessage) => !message.voiceAside
const isUserRow = (message: AnchorMessage) => message.role === 'user' && !message.hidden

/**
 * Where a line said now goes: the turn of the newest visible prompt, after the voice-aside rows the
 * user said into it since (a mid-task "how far along are you?"), and whether the newest of those
 * rows already shows its finished answer (then the line was said after it; commentary while it
 * works and a reply still streaming do not count). Null before the chat has a prompt.
 */
export function voiceSpokenLineAnchor(
  messages: readonly AnchorMessage[]
): null | ({ turnId: string } & VoiceSpokenLineSlot) {
  const index = messages.findLastIndex(message => isUserRow(message) && isPrompt(message))
  const prompt = messages[index]

  if (!prompt) {
    return null
  }

  const later = messages.slice(index + 1)
  const asides = later.filter(message => isUserRow(message) && message.voiceAside).length
  const newest = later.findLastIndex(isUserRow)

  const answered = later
    .slice(newest + 1)
    .some(
      message =>
        message.role === 'assistant' &&
        !message.hidden &&
        !message.interim &&
        !message.pending &&
        /\S/.test(message.text)
    )

  return {
    ...(asides ? { asides } : {}),
    placement: answered ? 'after' : 'work',
    turnId: voiceTurnId(prompt.id, prompt.submissionId)
  }
}

function chatMessages(runtimeId: null | string, storedSessionId: string) {
  const states = $sessionStates.get()
  const state =
    (runtimeId ? states[runtimeId] : undefined) ??
    Object.values(states).find(entry => entry?.storedSessionId === storedSessionId)

  return {
    chat: state?.storedSessionId ?? storedSessionId,
    messages: (state?.messages ?? []).map(message => ({
      hidden: message.hidden,
      id: message.id,
      interim: message.interim,
      pending: message.pending,
      role: message.role,
      submissionId: message.submissionId,
      text: chatMessageText(message),
      voiceAside: message.voiceAside
    }))
  }
}

/** The runtime that holds chat `storedSessionId` now: it keeps its identity through a compression
 *  rotation, which gives the chat a new stored id mid-line. */
function runtimeOf(storedSessionId: string): null | string {
  return (
    Object.entries($sessionStates.get()).find(([, state]) => state?.storedSessionId === storedSessionId)?.[0] ?? null
  )
}

type Anchor = ReturnType<typeof voiceSpokenLineAnchor>

/** Voice asides sent per chat (by stored id) whose rows may not have shown yet: the turn they
 *  joined, how many aside rows it showed when the first was sent, and one token per aside still
 *  standing. A live aside is a hidden steer: its row arrives once the backend stores it. */
interface PendingAsides {
  sent: Set<symbol>
  shown: number
  turnId: string
}

const pendingAsides = new Map<string, PendingAsides>()

/** Asides sent into `anchor`'s turn whose rows have not shown yet (rows arrive in send order). */
function unshownAsides(anchor: NonNullable<Anchor>, pending: PendingAsides | undefined): number {
  return pending?.turnId === anchor.turnId ? Math.max(0, pending.sent.size - ((anchor.asides ?? 0) - pending.shown)) : 0
}

/** Where a line said now goes in chat `storedSessionId`, counting asides sent but not shown yet. */
function anchorNow(
  runtimeId: null | string,
  storedSessionId: string,
  messages = chatMessages(runtimeId, storedSessionId).messages
): Anchor {
  const anchor = voiceSpokenLineAnchor(messages)
  const unshown = anchor ? unshownAsides(anchor, pendingAsides.get(storedSessionId)) : 0

  return anchor && unshown
    ? { asides: (anchor.asides ?? 0) + unshown, placement: 'work', turnId: anchor.turnId }
    : anchor
}

/**
 * The user's words were just sent into chat `storedSessionId`'s running turn as a voice aside: lines
 * said from now on follow its row, though that row shows only once the backend stores it. Returns
 * the undo for an aside the turn refused.
 */
export function noteVoiceAside(storedSessionId: null | string | undefined): () => void {
  const anchor = storedSessionId
    ? voiceSpokenLineAnchor(chatMessages(runtimeOf(storedSessionId), storedSessionId).messages)
    : null

  if (!storedSessionId || !anchor) {
    return () => undefined
  }

  const previous = pendingAsides.get(storedSessionId)

  // A new run of asides counts from the rows its turn shows now.
  const pending =
    previous && unshownAsides(anchor, previous) > 0
      ? previous
      : { sent: new Set<symbol>(), shown: anchor.asides ?? 0, turnId: anchor.turnId }

  const token = Symbol('voice aside')
  pending.sent.add(token)
  pendingAsides.set(storedSessionId, pending)

  return () => void pending.sent.delete(token)
}

/** Where a line bound at `anchor` (the chat when it began) is filed with the chat at `now`. */
function fileSlot(anchor: Anchor, now: Anchor): Anchor {
  if (!now || anchor?.turnId === now.turnId) {
    return now && anchor
  }

  // A request made while the line was said (the voice's "Sure, on it." begins as the user's words
  // become a prompt row, or before the chat had any prompt) is what the line belongs to. It began
  // before that turn did, so it opens the turn's work even once the answer is in: filed after the
  // answer, it showed below the voice's later lines, out of the order said.
  return { placement: 'work', turnId: now.turnId }
}

/** File `text` in the chat under its stored id as it is NOW: at `anchor` (where the chat stood when
 *  the line began) while that is still its newest turn, else at its newest prompt. With no prompt
 *  (yet), a line said `beforePrompt` opens the chat (`VOICE_CALL_TURN`); otherwise it is not filed
 *  (false): it waits for the prompt its chat is being created with. */
function fileIn(
  runtimeId: null | string,
  storedSessionId: string,
  text: string,
  speaker: 'user' | undefined,
  { anchor = null, beforePrompt = false }: { anchor?: Anchor; beforePrompt?: boolean } = {}
): boolean {
  const { chat, messages } = chatMessages(runtimeId, storedSessionId)
  const now = anchorNow(runtimeId, storedSessionId, messages)
  const slot =
    fileSlot(anchor, now) ?? (beforePrompt && !now ? { placement: 'work' as const, turnId: VOICE_CALL_TURN } : null)

  if (!slot) {
    return false
  }

  recordVoiceSpokenLine(voiceTurnKey(chat, slot.turnId), text, slot, { speaker })

  return true
}

/**
 * Where a line the voice (or the user) starts saying now will be shown: in chat `storedSessionId`
 * (the chat on screen when it began), where that chat stood at that moment (its newest prompt and
 * aside, before or after the answer), filed once the line is over. Switching chats mid-line cannot
 * move it into the other chat, an answer arriving mid-line cannot put it below that answer, and a
 * compression rotation mid-line follows the chat to its new stored id. In a chat with no prompt
 * yet the line opens it (`VOICE_CALL_TURN`). Null in a fresh draft (`createDraftSpokenLines` binds
 * those).
 */
export function voiceSpokenLineRecorder(storedSessionId: null | string | undefined): null | VoiceSpokenLineSink {
  if (!storedSessionId) {
    return null
  }

  const runtimeId = runtimeOf(storedSessionId)
  const anchor = anchorNow(runtimeId, storedSessionId)

  return (text, speaker) => void fileIn(runtimeId, storedSessionId, text, speaker, { anchor, beforePrompt: true })
}

/** How long an adopted draft line waits for its new chat's prompt row to arrive. */
const PROMPT_WAIT_MS = 10_000

/** File a draft's line in the chat it became: a call's own chat (`byVoice`) takes it at once, before
 *  any prompt; a chat a request created waits for that request's prompt row. */
function fileWhenPrompted(chat: string, text: string, speaker: 'user' | undefined, byVoice: boolean) {
  const runtimeId = runtimeOf(chat)

  if (fileIn(runtimeId, chat, text, speaker, { beforePrompt: byVoice })) {
    return
  }

  const off = $sessionStates.listen(() => {
    if (fileIn(runtimeOf(chat), chat, text, speaker, { beforePrompt: byVoice })) {
      stop()
    }
  })

  const timer = setTimeout(() => stop(), PROMPT_WAIT_MS)

  function stop() {
    off()
    clearTimeout(timer)
  }
}

export interface DraftSpokenLines {
  /** A recorder for a line beginning in the draft now. */
  recorder: () => VoiceSpokenLineSink
  /** The draft's own submission (a request, or the call's first exchange: `startChat`) created
   *  chat `storedSessionId`: its lines (said and still being said) are filed there. */
  adopt: (storedSessionId: string) => void
  /** The user left the draft some other way: its lines are dropped, never filed elsewhere. */
  abandon: () => void
  /** The chat the draft's first exchange asked for was not created: the next one asks again. */
  startFailed: () => void
}

/**
 * Lines a voice says in a fresh draft, before the chat exists (a live voice's "Sure, I'll get on
 * that." while its first request creates the chat). They are held until the composer reports
 * that this draft's own submission became a chat (`adopt`), and dropped when the user leaves the
 * draft instead (`abandon`), so they can never land in another chat.
 *
 * A call the voice answers itself makes no request: the first words of the user's it answered (a
 * "You said" line, which a request would have taken instead) ask `startChat` for the chat, with
 * those words as its preview, and the draft's lines open that chat (`VOICE_CALL_TURN`). A request
 * made later continues that chat. Display only, as every spoken line: the chat's messages and
 * the model's history hold none of them.
 */
export function createDraftSpokenLines(startChat?: (said: string) => void): DraftSpokenLines {
  let draft = 0
  let held: Array<{ draft: number; speaker?: 'user'; text: string }> = []
  // The draft whose first exchange asked for its chat.
  let starting: null | number = null
  const adopted = new Map<number, { byVoice: boolean; chat: string }>()

  return {
    abandon: () => {
      held = []
      starting = null
      draft += 1
    },
    adopt: storedSessionId => {
      const byVoice = starting === draft
      adopted.set(draft, { byVoice, chat: storedSessionId })

      for (const line of held) {
        fileWhenPrompted(storedSessionId, line.text, line.speaker, byVoice)
      }

      held = []
      starting = null
      draft += 1
    },
    recorder: () => {
      const mine = draft

      return (text, speaker) => {
        const into = adopted.get(mine)

        if (into) {
          fileWhenPrompted(into.chat, text, speaker, into.byVoice)
        } else if (mine === draft) {
          held.push({ draft: mine, speaker, text })

          if (speaker === 'user' && startChat && starting === null) {
            starting = mine
            startChat(text)
          }
        }
      }
    },
    startFailed: () => {
      starting = null
    }
  }
}
