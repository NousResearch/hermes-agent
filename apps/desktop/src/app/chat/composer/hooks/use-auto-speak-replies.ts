/**
 * useAutoSpeakReplies — the read-aloud path built on the delivery core.
 *
 * Every tick goes to `createDeliveryCore`, which reads the PERSISTED ledger (main process) and
 * emits only the unseen suffix, so the cursor survives a reload/restart and is shared by every
 * window.
 *
 * WHICH turn speaks: `selectTurnToSpeak` (newest-first), and only if the live-turn gate admits
 * it — replies that arrive while you watch, never a session's history. Opening a chat also reads the
 * replies not heard yet when `$readAloudUnheard` is on; off, it only finishes one it had started.
 *
 * WHO speaks it: read-aloud yields to a voice conversation, which speaks its own replies, and starts
 * nothing while the microphone is open for dictation.
 *
 * A browser may refuse sound until the page is tapped. The clip then waits for that tap, and gives way
 * for good to a newer reply, another chat, agent or tab, and a call.
 *
 * WITH WHOSE VOICE: the composer's current owner (connection/profile), read at play time — a
 * pane whose session moves to another profile speaks with that profile's TTS, and the turn's
 * identity is scoped to that owner's database.
 *
 */

import { randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import {
  type ChatMessage,
  collectTurnSpeech,
  selectTurnToSpeak,
  type TurnSpeech
} from '@/lib/chat-messages'
import { continuousSentenceChunker, createDeliveryCore, speechMessages } from '@/lib/speech-delivery'
import type { PreviousTurn, TurnSyncInput } from '@/lib/speech-delivery'
import { createLiveTurnGate } from '@/lib/speech-delivery/live-turn-gate'
import { createVoicePlaybackSink } from '@/lib/speech-delivery/sink'
import { dropBlockedPlayback, haltVoicePlayback, voicePlaybackHaltToken } from '@/lib/voice-playback'
import { unlockSoundOnGesture } from '@/lib/voice-sound-gate'
import { $activeGatewayProfile } from '@/store/profile'
import { $readAloudFinalOnly } from '@/store/read-aloud-final-only'
import { $readAloudStopMode } from '@/store/read-aloud-stop'
import { $readAloudUnheard } from '@/store/read-aloud-unheard'
import { $connection } from '@/store/session'
import { rendererSpeechLedger } from '@/store/speech-ledger'
import { sessionDraftingTool } from '@/store/tool-drafting'
import { $dictating } from '@/store/voice-owner'
import { $voicePlayback } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { useComposerScope } from '../scope'

export interface AutoSpeakRepliesParams {
  sessionId?: null | string
  /** A voice conversation is running: it speaks its own replies, so read-aloud yields. */
  conversationActive: boolean
  /** The session's turn is still running (final-only mode waits for it to end). */
  turnBusy?: boolean
}

/** Final-only mode: where the turn's final reply starts in its text (its last bubble). */
const finalReplyStart = (speech: TurnSpeech): number => speech.finalStart

interface Owner {
  connectionId?: null | string
  profile?: null | string
}

/** `<connection>/<profile>` of the database the composer's turns live in. An undefined scope
 *  owner means "the active connection / gateway profile". */
function identityScopeOf(owner: Owner): string {
  const connection = owner.connectionId || $connection.get()?.connectionId || 'local'

  return `${connection}/${owner.profile || $activeGatewayProfile.get()}`
}

/** One alert per failed span, to the desktop log (and the console in dev). */
function raiseFailedSpanAlert(input: { turnId: string; seq: number; attempts: number; reason: string }): void {
  const line = `auto-speak: span FAILED turn=${input.turnId} seq=${input.seq} attempts=${input.attempts} reason=${input.reason}`

  try {
    window.hermesDesktop?.logLine?.(line)
  } catch {
    // best-effort
  }

  console.warn(line)
}

/** Why a tick spoke nothing, logged once per change, so a silent reader names its gate in the
 *  desktop log. */
function silentTickReporter(): (key: string, reason: string) => void {
  let last = ''

  return (key, reason) => {
    const line = `auto-speak: silent turn=${key} reason=${reason}`

    if (line === last) {
      return
    }

    last = line

    try {
      window.hermesDesktop?.logLine?.(line)
    } catch {
      // best-effort
    }
  }
}

/**
 * Is the turn's text still growing? A streaming turn whose newest assistant part is NOT text (a tool
 * call running, or reasoning before the next reply) has finished its narration, so it is read now
 * rather than when the tool returns. The drafting signal covers the window before the tool-call part
 * exists.
 */
export function textStillStreaming(
  messages: readonly ChatMessage[],
  pending: boolean,
  drafting: boolean,
  text = ''
): boolean {
  if (!pending) {
    return false
  }

  // Drafting is announced while text deltas may still be QUEUED (they flush on tool.start), so it only
  // seals text that already ends a sentence or a lead-in; otherwise the sentence's last words are lost.
  if (drafting && /[.!?…:][\s"'”’)\]*_`]*$/u.test(text)) {
    return false
  }

  const newest = messages.findLast(message => message.role === 'assistant' && !message.hidden)
  const lastPart = newest?.parts?.[newest.parts.length - 1]

  return !lastPart || lastPart.type === 'text'
}

/** `speech` as the delivery core takes it, without its place among earlier turns. */
function syncInputOf(
  view: { drafting: boolean; finalOnly: boolean; messages: ChatMessage[]; sessionId?: null | string },
  speech: TurnSpeech
): TurnSyncInput {
  return {
    sessionId: view.sessionId,
    messages: view.messages,
    assistantId: speech.id,
    currentText: speech.text,
    pending: textStillStreaming(view.messages, Boolean(speech.pending), view.drafting, speech.text),
    segmentStarts: speech.starts,
    ...(view.finalOnly ? { readFrom: finalReplyStart(speech) } : {})
  }
}

/** How far back the catch-up looks for the last heard turn before giving up. */
const CATCH_UP_LOOKBACK = 20

/**
 * The turns after the newest one this chat has HEARD, oldest first: opening a chat reads every reply
 * since the last one you heard. Empty when no heard turn is found within `lookback`, so an old chat
 * never read aloud reads only its newest reply (the gate).
 */
export async function catchUpTurns<T>(
  turns: readonly T[],
  isHeard: (turn: T) => Promise<boolean>,
  lookback = CATCH_UP_LOOKBACK
): Promise<T[]> {
  for (let index = turns.length - 1; index >= Math.max(0, turns.length - lookback); index -= 1) {
    if (await isHeard(turns[index])) {
      return turns.slice(index + 1)
    }
  }

  return []
}

/** The newest turn if reading it had started: opening its chat finishes it. */
export async function startedTurn<T>(turns: readonly T[], isHeard: (turn: T) => Promise<boolean>): Promise<T[]> {
  const newest = turns.slice(-1)

  return newest.length > 0 && (await isHeard(newest[0])) ? newest : []
}

/** Chars a turn's text may gain in one snapshot before its rows are logged. */
const TEXT_JUMP_CHARS = 1500

/** The rows a turn's text is built from, when that text jumped or was rewritten: the log line that
 *  explains old text joining a live turn. */
function textJumpReport(
  messages: Parameters<typeof selectTurnToSpeak>[0],
  speech: { id: string; text: string },
  before: string
): null | string {
  const grew = speech.text.length - before.length

  if (!before || (grew <= TEXT_JUMP_CHARS && speech.text.startsWith(before))) {
    return null
  }

  const at = messages.findIndex(message => message.id === speech.id)
  let from = at

  while (from > 0 && messages[from].role !== 'user') {
    from -= 1
  }

  const rows = messages
    .slice(Math.max(0, from - 1), at + 1)
    .map(message => `${message.role[0]}:${message.id}@${message.timestamp ?? '-'}${message.correction ? '!c' : ''}`)

  return `text-jump from=${before.length} to=${speech.text.length} prefix=${speech.text.startsWith(before)} rows=${rows.join(',')}`
}

/** Every turn with assistant text, oldest first (one per user row). */
function speakableTurns(messages: Parameters<typeof selectTurnToSpeak>[0]): TurnSpeech[] {
  const turns: TurnSpeech[] = []

  messages.forEach(message => {
    if (message.role !== 'user') {
      return
    }

    const turn = collectTurnSpeech(messages, message.id)

    if (turn?.text.trim()) {
      turns.push(turn)
    }
  })

  return turns
}

/** How many turns before `previous` are checked for a reply that moved into the live turn. */
const MOVED_LOOKBACK = 6

/** The user rows up to the one owning `assistantId`, newest first: the owner is [0]. */
function usersUpTo<T extends { id: string; role: string }>(messages: readonly T[], assistantId: string): T[] {
  const at = messages.findIndex(message => message.id === assistantId)

  return messages
    .slice(0, Math.max(at, 0))
    .filter(message => message.role === 'user')
    .reverse()
}

/** Where the turn owning `assistantId` sits among the turns before it: `TurnSyncInput.previous`,
 *  `earlier` and `resurfaced`. A turn's text is '' when it holds no reply any more (its reply
 *  moved under a newer user row). */
function turnContext(
  messages: Parameters<typeof selectTurnToSpeak>[0],
  assistantId: string
): Pick<TurnSyncInput, 'previous' | 'earlier' | 'resurfaced'> {
  const [, prior, ...older] = usersUpTo(messages, assistantId)

  const turnOf = (user: { id: string }): PreviousTurn => ({
    userId: user.id,
    currentText: collectTurnSpeech(messages, user.id)?.text ?? ''
  })

  return {
    previous: prior && turnOf(prior),
    earlier: older.slice(0, MOVED_LOOKBACK).map(turnOf),
    resurfaced: resurfacedTurn(messages, assistantId)
  }
}

/** Is the user row owning `assistantId` older than a user row ahead of it? */
export function resurfacedTurn(
  messages: readonly { id: string; role: string; timestamp?: number }[],
  assistantId: string
): boolean {
  const [owner, ...ahead] = usersUpTo(messages, assistantId)
  const at = owner?.timestamp

  return typeof at === 'number' && ahead.some(user => typeof user.timestamp === 'number' && user.timestamp > at)
}

/** The id of the user row owning `assistantId`, for the deferred log line. */
function owningUserId(messages: Parameters<typeof selectTurnToSpeak>[0], assistantId: string): string {
  const at = messages.findIndex(message => message.id === assistantId)

  return messages.slice(0, Math.max(at, 0)).findLast(message => message.role === 'user')?.id ?? '-'
}

/** ONE speaker identity per mounted pane: the same chat in two split zones is two readers of one
 *  reply, and only one may speak it. A pane that stops showing a chat releases its claims, so the pane
 *  that shows it next does not wait for them to expire. */
const newPaneId = () => `pane-${randomUuid()}`

/** The reply this pane holds for the browser's tap. */
interface WaitingReply {
  /** Its clip was refused and may still wait (`$voicePlayback` says whether it does). */
  blocked: boolean
  /** Replies dropped while they waited: each counts as a Stop, for this pane's turns only. */
  drops: number
  /** The prompt of the newest reply when the pass that waits began. */
  newest: ChatMessage | undefined
  /** Counts the views this pane has shown: a reply belongs to the one it arrived in. */
  view: number
}

const newestOwner = (messages: ChatMessage[]): ChatMessage | undefined => {
  const newest = speakableTurns(messages).at(-1)

  return newest && usersUpTo(messages, newest.id)[0]
}

/** Has a reply to a later prompt than `prompt` arrived? The saved prompt can carry a new id. */
function answeredSince(messages: ChatMessage[], prompt: ChatMessage | undefined): boolean {
  const newest = newestOwner(messages)

  const at = messages.findIndex(
    message =>
      message.role === 'user' &&
      (message.id === prompt?.id ||
        (prompt?.rowId !== undefined && message.rowId === prompt.rowId) ||
        (prompt?.submissionId !== undefined && message.submissionId === prompt.submissionId))
  )

  return newest !== undefined && at >= 0 && messages.indexOf(newest) > at
}

/** Re-drive delay for a sync that left words unread. */
const RETRY_MS = 1500
/** A claim held by another pane frees when that pane finishes, leaves or dies. */
const DENIED_RETRY_MS = 2000
/** Re-drives allowed without the transcript changing, so a sync that never settles cannot loop. A new
 *  snapshot resets the budget. A refused claim does not count: it always frees or expires. */
const MAX_IDLE_RETRIES = 40

export function useAutoSpeakReplies({ conversationActive, sessionId, turnBusy = false }: AutoSpeakRepliesParams): void {
  const enabled = useStore($autoSpeakReplies)
  // Keep-alive keeps every opened tab mounted; only the tab on screen reads aloud.
  const visible = usePaneVisible()
  const finalOnly = useStore($readAloudFinalOnly)
  const { $messages, connectionId, profile } = useComposerScope()
  const transcript = useStore($messages)
  // A mid-turn steer bubble is not a turn: read through it (see speechMessages).
  const messages = useMemo(() => speechMessages(transcript), [transcript])
  // The model is streaming a tool call's arguments: the narration before it is finished, even though the
  // turn still streams, and a large argument payload can take a minute.
  const drafting = Boolean(useStore(useMemo(() => sessionDraftingTool(sessionId ?? null), [sessionId])))

  const latest = useRef({
    connectionId,
    conversationActive,
    drafting,
    enabled,
    finalOnly,
    messages,
    profile,
    sessionId,
    turnBusy,
    visible
  })

  latest.current = {
    connectionId,
    conversationActive,
    drafting,
    enabled,
    finalOnly,
    messages,
    profile,
    sessionId,
    turnBusy,
    visible
  }

  const dictating = useStore($dictating)
  const waiting = useMemo((): WaitingReply => ({ blocked: false, drops: 0, newest: undefined, view: 0 }), [])
  const haltToken = useMemo(() => () => voicePlaybackHaltToken() + waiting.drops, [waiting])

  const dropWaiting = useMemo(
    () => () => {
      if (waiting.blocked && $voicePlayback.get().status === 'blocked') {
        waiting.blocked = false
        waiting.drops += 1
        dropBlockedPlayback()
      }
    },
    [waiting]
  )

  const gate = useMemo(() => createLiveTurnGate(undefined, () => $readAloudUnheard.get()), [])
  const reportSilent = useMemo(silentTickReporter, [])

  const core = useMemo(
    () =>
      createDeliveryCore({
        ledger: rendererSpeechLedger(),
        sink: createVoicePlaybackSink({
          playback: () => {
            const { view } = waiting

            return {
              connectionId: latest.current.connectionId,
              onBlocked: () => {
                waiting.blocked = view === waiting.view
                // The chat may have changed while the browser was still being asked.
                waiting.drops += waiting.blocked ? 0 : 1

                return waiting.blocked
              },
              profile: latest.current.profile,
              source: 'read-aloud'
            }
          }
        }),
        chunk: continuousSentenceChunker,
        alert: raiseFailedSpanAlert,
        // ONE Stop halts EVERYTHING: the user Stop advances this token and the core retires
        // the rest of the turn instead of advancing to the next queued span.
        haltToken,
        // Read at each Stop, so a change in Settings applies to the next Stop.
        stopMode: () => $readAloudStopMode.get(),
        yieldTurn: () => latest.current.conversationActive,
        // A background tab waits until it is shown, and so does a chat switched away from in this pane.
        standBy: turnSession =>
          // Read from the store: a pane that unmounted mid-reply sees no more renders.
          !$autoSpeakReplies.get() ||
          $dictating.get() ||
          !latest.current.visible ||
          turnSession !== latest.current.sessionId,
        identityScope: () => identityScopeOf(latest.current),
        windowId: newPaneId()
      }),
    [haltToken, waiting]
  )

  // Read-aloud on: any tap from here on (Send, the mic) lets later replies start by themselves.
  useEffect(() => (enabled ? unlockSoundOnGesture() : undefined), [enabled])

  // A reply waiting for the browser's tap belongs to the chat it arrived in: a later tap must not speak it.
  useEffect(
    () => () => {
      waiting.view += 1
      dropWaiting()
    },
    [connectionId, conversationActive, dropWaiting, profile, sessionId, visible, waiting]
  )

  // Switching read-aloud off silences the reply it is reading, here and when another window flips
  // the switch. A clip started from a message's own button (it carries that message's id) is not
  // the switch's to stop.
  useEffect(() => {
    if (!enabled && core.speaking() && !$voicePlayback.get().messageId) {
      haltVoicePlayback()
    }
  }, [core, enabled])

  // An unmounted pane finishes the reply it is reading and starts nothing more: its snapshot is frozen.
  const pane = useMemo(() => ({ mounted: true }), [])

  useEffect(() => {
    pane.mounted = true

    return () => void (pane.mounted = false)
  }, [pane])

  // Leaving a chat (another tab, another session, switched off, closed) hands its claims over.
  useEffect(() => () => core.release(), [core, enabled, sessionId, visible])

  // Serialized drive: one sync at a time; a request while one runs re-runs it once more, and
  // every run reads the newest snapshot.
  //
  // RE-DRIVE. A sync can end with words still unread and no transcript change to come (claim held by a
  // remounted pane, turn still deferred, text held while streaming), so it schedules its own retry.
  const drive = useMemo(() => {
    let running = false
    let queued = false
    let retry: ReturnType<typeof setTimeout> | null = null
    let idleRetries = 0
    let snapshot: unknown = null

    const retryIn = (ms: number, counted = true): void => {
      if (latest.current.messages !== snapshot) {
        snapshot = latest.current.messages
        idleRetries = 0
      }

      if (counted && idleRetries >= MAX_IDLE_RETRIES) {
        if (idleRetries === MAX_IDLE_RETRIES) {
          idleRetries += 1
          // Not a failure: a long tool run leaves the transcript unchanged, and its next snapshot
          // drives again. Logged as a silent tick, never as a FAILED span alert.
          reportSilent('-', `redrive-paused-until-new-text after=${MAX_IDLE_RETRIES}`)
        }

        return
      }

      if (retry === null) {
        idleRetries += counted ? 1 : 0
        retry = setTimeout(() => {
          retry = null
          void run()
        }, ms)
      }
    }

    const lastText = new Map<string, string>()

    const noteText = (messages: Parameters<typeof selectTurnToSpeak>[0], speech: { id: string; text: string }) => {
      const jump = textJumpReport(messages, speech, lastText.get(speech.id) ?? '')

      if (jump) {
        reportSilent(speech.id, jump)
      }

      lastText.set(speech.id, speech.text)
    }

    const reportRefused = (messages: Parameters<typeof selectTurnToSpeak>[0]) => {
      const newest = selectTurnToSpeak(messages, null)

      if (newest) {
        reportSilent(newest.id, `gate-refused ${gate.explain(messages, newest.id)}`)
      }
    }

    // The turns this pass reads, oldest first: those left unread before the chat came on screen, then
    // the live one. A turn already heard costs one cursor read.
    const turnsToRead = async ({ messages, sessionId }: typeof latest.current): Promise<TurnSpeech[]> => {
      const all = speakableTurns(messages)

      const isHeard = (turn: TurnSpeech) =>
        core.heard({
          sessionId,
          messages,
          assistantId: turn.id,
          currentText: turn.text,
          pending: Boolean(turn.pending)
        })

      const behind = new Set(await ($readAloudUnheard.get() ? catchUpTurns(all, isHeard) : startedTurn(all, isHeard)))

      return all.filter(turn => behind.has(turn) || gate.admits(messages, turn.id, Boolean(turn.pending)))
    }

    const onScreen = () => pane.mounted && latest.current.visible && !$dictating.get()

    const run = async (): Promise<void> => {
      if (running) {
        queued = true

        return
      }

      if (retry !== null) {
        clearTimeout(retry)
        retry = null
      }

      if (!latest.current.enabled || !onScreen()) {
        return
      }

      running = true

      try {
        do {
          queued = false

          const current = latest.current

          const turns = await turnsToRead(current)

          if (turns.length === 0) {
            reportRefused(current.messages)

            // `continue`, not `break`: in a do-while it re-checks `queued`, so a snapshot that
            // arrived while this pass found nothing is read now instead of waiting for the next one.
            continue
          }

          // One Stop silences every reply already waiting, not just the one speaking: the turns of this
          // pass were all known before any Stop that lands during it.
          const haltAtPass = haltToken()

          waiting.newest = newestOwner(current.messages)

          for (const [index, speech] of turns.entries()) {
            noteText(current.messages, speech)

            if (!onScreen()) {
              break // closed, hidden or dictating: the rest waits until this pane may speak again
            }

            // Final-only: the live turn stays silent until it ends; then only its final reply reads.
            if (current.finalOnly && current.turnBusy && index === turns.length - 1) {
              reportSilent(speech.id, 'final-only-waiting')

              continue
            }

            const input: TurnSyncInput = { ...syncInputOf(current, speech), ...turnContext(current.messages, speech.id) }

            if (haltToken() !== haltAtPass) {
              await core.dismiss(input)
              reportSilent(speech.id, 'stopped-waiting')

              continue
            }

            const outcome = await core.sync(input)

            waiting.blocked = false

            if (outcome.emittedSpans > 0) {
              reportSilent(outcome.turnId ?? speech.id, 'spoke')
            }

            if (outcome.denied) {
              reportSilent(outcome.turnId ?? speech.id, 'claim-denied')
              retryIn(DENIED_RETRY_MS, false)

              break // keep the order: later turns wait for this one
            }

            if (outcome.turnId?.startsWith('turn:pending:')) {
              // Not identifiable yet (its user row has no saved id). Retry later, but never let it hold up a
              // later turn: a row that never gains an id would block the live one.
              reportSilent(outcome.turnId, `deferred-no-durable-row owner=${owningUserId(current.messages, speech.id)}`)
              retryIn(RETRY_MS)

              continue
            }

            if (speech.pending) {
              // Still streaming: the chunker may be holding a tail that no later snapshot touches.
              retryIn(RETRY_MS)
            }
          }
        } while (queued)
      } catch (error) {
        raiseFailedSpanAlert({ turnId: '-', seq: -1, attempts: 0, reason: `sync-error:${String(error)}` })
      } finally {
        running = false
      }
    }

    return run
  }, [core, gate, haltToken, pane, reportSilent, waiting])

  useEffect(() => {
    // Every snapshot feeds the gate — even while read-aloud is off — so the baseline is the
    // transcript as it was when the session was entered.
    gate.observe(sessionId ?? null, messages, !enabled || !visible)

    if (!enabled || !visible || dictating) {
      return
    }

    // A reply waiting for a tap gives way to a newer one.
    if (waiting.blocked && answeredSince(messages, waiting.newest)) {
      dropWaiting()
    }

    // Text that arrives while a clip plays: warm the next clip now, not after this one ends.
    const speech = selectTurnToSpeak(messages, null)

    if (speech && !(finalOnly && turnBusy) && gate.admits(messages, speech.id, Boolean(speech.pending))) {
      core.lookahead(syncInputOf({ drafting, finalOnly, messages, sessionId }, speech))
    }

    void drive()
  }, [
    core,
    dictating,
    drafting,
    drive,
    dropWaiting,
    enabled,
    finalOnly,
    gate,
    messages,
    sessionId,
    turnBusy,
    visible,
    waiting
  ])
}
