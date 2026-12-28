import type { MutableRefObject } from 'react'

import { HistoryReadsUnsupportedError } from '@/api/history-reads'
import type { ClientSessionState, SessionRedirectResponse } from '@/app/types'
import { runtimeTranslations } from '@/i18n/runtime'
import type { ChatMessage } from '@/lib/chat-messages'
import { isUnroutedRestPath } from '@/lib/gateway-rpc'
import { enqueueQueuedPrompt, getQueuedPrompts, serverOwnsComposerQueue } from '@/store/composer-queue'
import { $sessions, resolveComposerSessionKey } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { flushStreamDeltas } from '@/store/stream-delta-flush'

import { sealLiveStream } from './rewind'
import type { createSlashMessage } from './slash-message'
import { asSnapshotRow, isSelectableUserTurn, readRecentStoredRows, type SelectableRow } from './stored-history'
import type { SubmissionDestination } from './submission-destination'
import {
  type GatewayRequest,
  isCompressionBusyError,
  isSessionBusyError,
  isTargetSessionBusy,
  type SubmitTextOptions
} from './utils'

// Typed /undo, /retry, /steer and /queue: one behaviour per command on every surface, mirroring the
// Ink TUI on the same shared gateway (ui-tui/src/app/slash/commands/core.ts +
// canonicalSessionCommands.ts). The owner refuses them as `slash.exec`, so a canonical session runs
// /undo and /retry as the revision-fenced `session.mutate rewind` (Desktop's `session.rewind`),
// /steer as `session.steer`, and /queue on the composer queue the busy composer already uses.

const TEXT_PARTS = new Set(['input_text', 'output_text', 'text'])
const PREVIEW_CHARS = 50

type SnapshotRow = SelectableRow

interface RewindReceipt {
  /** Client-side: the target was derived but not rewound; the resend is a separate turn. */
  deferred?: boolean
  /** Client-side: the snapshot row a freshly derived rewind named (a replayed receipt has none). */
  derivedRowId?: number
  rewound_count?: number
  status?: string
  /** `display_content`: the person's words, when the turn's text also held a background result. */
  target_message?: { content?: unknown; display_content?: unknown; id?: unknown; timestamp?: unknown } | null
}

interface SlashOutput {
  render: (text: string) => void
  sessionId: string
  storedSessionId: null | string
}

export interface SessionCommandEnv<C extends { arg: string }> {
  busyRef: MutableRefObject<boolean>
  destination: SubmissionDestination
  attachments?: SubmitTextOptions['attachments']
  prepareSlashMessage?: ReturnType<typeof createSlashMessage>
  onMessageAccepted?: () => void
  /** Resolve (and adopt) an existing chat's owner when it was not known
   *  synchronously, so rewind/read/submit all name the same backend. */
  resolveOwner?: (runtimeId?: null | string) => Promise<void>
  /** Text the user should have back (a side send whose delivery is unknown, the message /undo removed)
   *  returns, with any unconsumed files, to the draft the command was typed in. */
  returnUnsent?: (text: string) => void
  requestGateway: GatewayRequest
  /** Legacy (non-owner) gateways still serve these through the slash worker. */
  runExec: (ctx: C) => Promise<void>
  submitPromptText: (rawText: string, options?: SubmitTextOptions) => Promise<boolean>
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: null | string
  ) => ClientSessionState
  withSlashOutput: (ctx: C) => Promise<null | SlashOutput>
}

const copy = () => runtimeTranslations().promptNotices.sessionCommands

// The cut (`turnsBack`) of each session's derived rewind still awaiting its reply. A repeat after a
// lost reply replays THAT request, so an unbound view cuts by its count, not the repeat's own.
const pendingRewindCuts = new Map<string, number>()

/** Clip a queued/steered prompt for the confirmation line (Ink's previewOf). */
const previewOf = (text: string) => `${text.slice(0, PREVIEW_CHARS)}${text.length > PREVIEW_CHARS ? '…' : ''}`

const errorText = (err: unknown) => `error: ${err instanceof Error ? err.message : String(err)}`

/** A refused rewind: main's busy text (wait for a running /compress, else stop the reply), or the raw error. */
const rewindErrorText = (err: unknown, command: 'retry' | 'undo') =>
  isCompressionBusyError(err)
    ? copy().busyCompressing(command)
    : isSessionBusyError(err)
      ? copy().busy(command)
      : errorText(err)

/** Lossless /retry text (`retryable_user_text`): '' when the turn has no text, null when it carries
 *  media, unknown or annotated parts (no replay protocol: fail closed). */
export function retryText(content: unknown): null | string {
  const parts = typeof content === 'string' ? [content] : Array.isArray(content) ? content : [null]
  let text = ''

  for (const part of parts) {
    if (typeof part === 'string') {
      text += part
    } else if (
      part &&
      typeof part === 'object' &&
      TEXT_PARTS.has(part.type) &&
      typeof part.text === 'string' &&
      Object.keys(part).length === 2
    ) {
      text += part.text
    } else {
      return null
    }
  }

  return text.trim() ? text : ''
}

/** The Nth newest user turn of the owner's snapshot, or null when there are fewer. */
export function userTurnFromEnd(rows: readonly SnapshotRow[], turnsBack: number): null | SnapshotRow {
  const turns = rows.filter(isSelectableUserTurn)

  return turns.length >= turnsBack ? turns[turns.length - turnsBack] : null
}

/** Drop the rewound rows from the rendered transcript: everything from the first message bound to a
 *  durable row at or after the target. A view bound to durable rows that holds none of them already
 *  shows the cut (a refresh after reconnect): only unbound live bubbles after it fall back to the Nth
 *  newest user bubble, and a wholly unbound view falls back by position. */
export function truncateRewoundMessages(messages: ChatMessage[], rowId: number, turnsBack: number): ChatMessage[] {
  const bound = (message: ChatMessage) =>
    message.rowId !== undefined || message.parts.some(part => part.sourceRowId !== undefined)

  let cut = messages.findIndex(
    message => (message.rowId ?? -1) >= rowId || message.parts.some(part => (part.sourceRowId ?? -1) >= rowId)
  )

  if (cut < 0) {
    const tail = messages.length - [...messages].reverse().findIndex(bound)
    const after = tail > messages.length ? 0 : tail

    const users = messages.flatMap((message, index) =>
      index >= after && message.role === 'user' && !message.hidden ? [index] : []
    )

    cut = users[users.length - turnsBack] ?? -1
  }

  return cut < 0 ? messages : messages.slice(0, cut)
}

export function sessionCommandHandlers<C extends { arg: string }>(env: SessionCommandEnv<C>) {
  // env.destination and env.requestGateway are read at each use: withSlashOutput may create the chat, which moves
  // the command to that chat's owner.
  const { busyRef, submitPromptText, updateSessionState } = env

  // Rewind the Nth newest user turn on the owner. Resolves to the receipt's rewound text, or
  // undefined after it already rendered why nothing was rewound.
  async function rewind(
    out: SlashOutput,
    turnsBack: number,
    intent: 'retry' | 'undo',
    // An attached /retry: derive the target only and never rewind; the resend is a new turn.
    deriveOnly = false
  ): Promise<undefined | { count: number; content: unknown; deferred?: boolean; id?: unknown; timestamp?: unknown }> {
    const { render, sessionId, storedSessionId } = out
    const nothing = intent === 'retry' ? copy().retryNothing : copy().undoNothing

    // An earlier /undo or /retry whose reply was lost is resolved FIRST: the owner already rewound, so
    // the transcript a new target would come from may hold no turn this command accepts. The protocol
    // re-sends that retained rewind (the owner answers with the original receipt), or answers
    // 'nothing' locally, without a request, when none is retained.
    const replayed = await env.requestGateway<RewindReceipt>('session.rewind', {
      session_id: sessionId,
      derived_target: true,
      replay_only: true
    })

    const replay = Number(replayed?.rewound_count ?? 0) > 0
    const receipt = replay ? replayed : await deriveAndRewind(out, turnsBack, intent, deriveOnly)
    const cut = replay ? (pendingRewindCuts.get(sessionId) ?? turnsBack) : turnsBack
    pendingRewindCuts.delete(sessionId)

    if (!receipt) {
      return
    }

    if (receipt.deferred) {
      return { count: 1, content: receipt.target_message?.content, deferred: true, id: receipt.derivedRowId }
    }

    const count = Number(receipt?.rewound_count ?? 0)

    if (receipt?.status === 'nothing' || count <= 0) {
      return void render(nothing)
    }

    // The receipt names the row the owner rewound; a replayed receipt's row is not this snapshot's.
    const receiptRowId = receipt?.target_message?.id
    const rowId = Number.isSafeInteger(receiptRowId) ? (receiptRowId as number) : receipt.derivedRowId

    if (rowId !== undefined) {
      updateSessionState(
        sessionId,
        state => ({ ...state, messages: truncateRewoundMessages(state.messages, rowId, cut) }),
        storedSessionId
      )
    }

    const target = receipt?.target_message

    const content = intent === 'undo' ? (target?.display_content ?? target?.content) : target?.content

    return { count, content, id: target?.id, timestamp: target?.timestamp }
  }

  // The rows a rewind target is derived from, and the CAS fence they were read under.
  async function rewindSource(
    sessionId: string,
    storedSessionId: null | string | undefined,
    turnsBack: number
  ): Promise<{ fence: { expected_generation?: number; expected_revision?: number }; rows: SnapshotRow[] }> {
    if (storedSessionId) {
      // Prime the CAS revision/generation with a metadata-only attach: `omit_messages` keeps the transcript out
      // of the RPC response (#173070). Primed BEFORE the read: a commit (and its WS metadata event) landing
      // while the REST read is in flight must conflict the rewind, not re-stamp the new fence on this older target.
      const resumed = await env.requestGateway<{ execution_generation?: unknown; revision?: unknown }>('session.resume', {
        session_id: sessionId,
        omit_messages: true
      })

      try {
        // Durable row ids from the paginated REST transcript on the owner's connection + profile, widened page
        // by page only until it holds the Nth newest user turn.
        const rows = await readRecentStoredRows(storedSessionId, env.destination.owner, turnsBack)

        return {
          fence: {
            ...(typeof resumed?.revision === 'number' ? { expected_revision: resumed.revision } : {}),
            ...(typeof resumed?.execution_generation === 'number' ? { expected_generation: resumed.execution_generation } : {})
          },
          rows: rows.map(asSnapshotRow) as SnapshotRow[]
        }
      } catch (err) {
        if (!(err instanceof HistoryReadsUnsupportedError) && !isUnroutedRestPath(err)) {
          throw err
        }
      }
    }

    // An older backend: its REST rows can miss a live prompt, so the owner's full snapshot names the target. That
    // resume primes the fence itself.
    const snapshot = await env.requestGateway<{ messages?: SnapshotRow[] }>('session.resume', { session_id: sessionId })

    return { fence: {}, rows: Array.isArray(snapshot?.messages) ? snapshot.messages : [] }
  }

  // Derive the Nth newest user turn from the owner's snapshot and rewind it. Resolves undefined after
  // it rendered why nothing was rewound.
  async function deriveAndRewind(
    out: SlashOutput,
    turnsBack: number,
    intent: 'retry' | 'undo',
    deferred = false
  ): Promise<RewindReceipt | undefined> {
    const { render, sessionId, storedSessionId } = out
    const nothing = intent === 'retry' ? copy().retryNothing : copy().undoNothing
    const { fence, rows } = await rewindSource(sessionId, storedSessionId, turnsBack)
    const target = userTurnFromEnd(rows, turnsBack)

    if (!target) {
      return void render(nothing)
    }

    if (intent === 'retry') {
      const text = retryText(target.content)

      if (text === null) {
        return void render(copy().retryUnsupported)
      }

      if (!text) {
        return void render(nothing)
      }
    }

    if (deferred) {
      return { deferred: true, derivedRowId: target.row_id as number, target_message: { content: target.content } }
    }

    // A derived target: retained by operation alone, so a repeat after a lost reply re-sends it.
    pendingRewindCuts.set(sessionId, turnsBack)

    const receipt = await env.requestGateway<RewindReceipt>('session.rewind', {
      session_id: sessionId,
      target_message_id: target.row_id,
      derived_target: true,
      ...fence
    })

    return { ...receipt, derivedRowId: target.row_id as number }
  }

  // Main's /undo never touches files: the owner names the files the undone turns changed and points at /rollback.
  // The rewound row's id pins the span to the rewind's own boundary: a turn started since cannot move it.
  async function undoRollbackHint(out: SlashOutput, target: { id?: unknown; timestamp?: unknown }): Promise<string> {
    if (typeof target.timestamp !== 'number') {
      return ''
    }

    const listed = await env.requestGateway<{ undo_hint?: { text?: string } | null }>('rollback.list', {
      session_id: out.sessionId,
      undo_since: target.timestamp,
      ...(typeof target.id === 'number' ? { undo_message_id: target.id } : {})
    }).catch(() => undefined) // advisory: an older owner refuses `undo_since`, and main printed nothing

    return listed?.undo_hint?.text ?? ''
  }

  // The next-turn queue the composer uses while busy: the owner's durable FIFO for a canonical
  // session (a `queued` admission), the local composer queue otherwise.
  async function enqueue(out: SlashOutput, text: string): Promise<boolean> {
    const { sessionId, storedSessionId } = out

    const accepted = serverOwnsComposerQueue(storedSessionId ?? sessionId)
      ? await submitPromptText(text, {
          destination: env.destination,
          fromQueue: true,
          sessionId,
          storedSessionId,
          ...(env.attachments?.length ? { attachments: env.attachments } : {})
        })
      : Boolean(enqueueQueuedPrompt(queueKeyFor(out), { attachments: env.attachments ?? [], text }))

    if (accepted) {
      env.onMessageAccepted?.()
    }

    return accepted
  }

  // Nothing took the words: hand the command back to its draft, then show why.
  const unsent = (command: string, notice: string) => {
    env.returnUnsent?.(command)

    return notice
  }

  const canonical = (out: SlashOutput) => serverOwnsComposerQueue(out.storedSessionId ?? out.sessionId)

  return {
    undo: async (ctx: C) => {
      const out = await env.withSlashOutput(ctx)

      if (!out) {
        return
      }

      if (!canonical(out)) {
        return env.runExec(ctx)
      }

      const arg = ctx.arg.trim()

      if (arg && !/^[1-9]\d*$/.test(arg)) {
        return out.render(copy().undoUsage)
      }

      try {
        await env.resolveOwner?.(out.sessionId)
        const rewound = await rewind(out, Number(arg || 1), 'undo')

        if (!rewound) {
          return
        }

        // Main's /undo: the removed message goes back into the composer it was typed in, which may be a
        // split pane's or a chat the user has since left, so the foreground session is not consulted.
        const text = typeof rewound.content === 'string' ? rewound.content : (retryText(rewound.content) ?? '')

        if (text.trim()) {
          env.returnUnsent?.(text)
        }

        const undid = rewound.count === 1 ? copy().undidOne('1') : copy().undidOther(String(rewound.count))
        const hint = await undoRollbackHint(out, rewound)
        out.render(hint ? `${undid}\n${hint}` : undid)
      } catch (err) {
        out.render(rewindErrorText(err, 'undo'))
      }
    },
    retry: async (ctx: C) => {
      const out = await env.withSlashOutput(ctx)

      if (!out) {
        return
      }

      if (!canonical(out)) {
        return env.runExec(ctx)
      }

      try {
        await env.resolveOwner?.(out.sessionId)
        const attached = Boolean(env.attachments?.length)
        const rewound = await rewind(out, 1, 'retry', attached)

        if (!rewound) {
          return
        }

        // Main's /retry: the rewound turn's own text, not whatever this view typed last.
        const text = retryText(rewound.content)

        if (!text) {
          return out.render(copy().retryNothing)
        }

        // Attached: the canonical owner has no atomic rewind+admit (its closed `prompt.submit` takes no
        // truncation keys, and the client would split one into `session.mutate rewind` THEN submit, so
        // a refused upload or admission would already have destroyed the turn). The resend is therefore
        // a plain, non-destructive new turn: the old turn stays, and a refusal loses nothing.
        const accepted = await submitPromptText(text, {
          destination: env.destination,
          sessionId: out.sessionId,
          storedSessionId: out.storedSessionId,
          ...(env.attachments?.length ? { attachments: env.attachments } : {})
        })

        if (accepted) {
          env.onMessageAccepted?.()
        }
      } catch (err) {
        out.render(rewindErrorText(err, 'retry'))
      }
    },
    steer: async (ctx: C) => {
      const out = await env.withSlashOutput(ctx)

      if (!out) {
        return
      }

      const text = ctx.arg.trim()

      if (!text) {
        return out.render(copy().steerUsage)
      }

      // No running turn: queue the words as the next turn so they are not lost (Ink, gateway).
      if (!isTargetSessionBusy($sessionStates.get(), out.sessionId, busyRef.current)) {
        return out.render(
          (await enqueue(out, text)) ? copy().steerNoActiveTurn(previewOf(text)) : unsent(`/steer ${text}`, copy().queueFailed)
        )
      }

      let accepted = false

      try {
        const params = env.prepareSlashMessage
          ? await env.prepareSlashMessage(text, out.sessionId, out.storedSessionId, env.requestGateway)
          : { session_id: out.sessionId, text }
        const result = await env.requestGateway<SessionRedirectResponse>('session.steer', params)

        accepted = result?.status === 'queued'
      } catch (err) {
        // A failed upload or a lost receipt is not a refused steer: the words may already be in the
        // live turn, so they are never queued as a second copy. The command and its files go back
        // to the draft they were typed in for the user to resend or drop.
        env.returnUnsent?.(`/steer ${text}`)

        return out.render(errorText(err))
      }

      if (accepted) {
        env.onMessageAccepted?.()
        // The notice marks where the steer arrived: seal the live reply above it so the
        // output the model writes after reading the steer streams below, not above it.
        flushStreamDeltas(out.sessionId)
        updateSessionState(out.sessionId, state => sealLiveStream(state, { keepRunningTools: true }))

        return out.render(copy().steerQueued(previewOf(text)))
      }

      // The owner answered that it did not take the steer: the turn ended before it landed
      // (#64578). Definitively undelivered, so the words and files become the next turn.
      out.render((await enqueue(out, text)) ? copy().steerRejected : unsent(`/steer ${text}`, copy().queueFailed))
    },
    queue: async (ctx: C) => {
      const out = await env.withSlashOutput(ctx)

      if (!out) {
        return
      }

      const text = ctx.arg.trim()

      if (!text) {
        const count = getQueuedPrompts(queueKeyFor(out)).length

        return out.render(count === 1 ? copy().countOne('1') : copy().countOther(String(count)))
      }

      out.render((await enqueue(out, text)) ? copy().queued(previewOf(text)) : unsent(`/queue ${text}`, copy().queueFailed))
    }
  }
}

/** The composer queue key for the target session (queue-if-busy.ts's resolution). */
function queueKeyFor({ sessionId, storedSessionId }: SlashOutput): string {
  const stored = storedSessionId ?? $sessionStates.get()[sessionId]?.storedSessionId ?? null

  return resolveComposerSessionKey(stored, $sessions.get()) || stored || sessionId
}
