import { randomUuid } from '@hermes/shared'
import { useEffect, useRef } from 'react'

import { observeCanonicalAdmissions } from '@/api/canonical-protocol'
import type { GatewayRequester } from '@/app/contrib/types'
import type { ClientSessionState } from '@/app/types'
import { type ChatMessage, chatMessageText, collectUnspokenTurnSpeech, lastTextPartText } from '@/lib/chat-messages'
import { assistantTurnKey, markAssistantIdSpoken, resolveSpokenReply } from '@/lib/spoken-reply'
import { requestForSessionProfile, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates, knownOwnerForSession } from '@/store/session-states'

/** Where a turn begins: the last message on screen when its `message.start` arrived. `rowId` is that
 *  message's durable row, learned as soon as it is bound, so the boundary survives the chat being
 *  re-read from the transcript (new message ids, same rows). */
export interface TurnAnchor {
  id: string
  rowId?: number
}

/** A turn the chat's owner started: the admission stamped on its `message.start` and its anchor
 *  (`turnAnchorAdmissionId` / `turnAnchorId`, set together there). Everything after the anchor,
 *  up to the next start's anchor, is that turn's. */
export interface TurnStart {
  admissionId: string
  anchor: null | TurnAnchor
}

/** One turn's messages: after `after` (null: the chat's start), through `through` (null: the end). */
export interface TurnWindow {
  after: null | TurnAnchor
  through: null | TurnAnchor
}

/** What a live delegation's submit came back with: refused (`false`), or the owner admission it got
 *  (null: accepted by a gateway whose ack names none). */
export type LiveAdmission = false | { admissionId: null | string }

/** Where `admission`'s turn stands among the session's observed `starts`. */
export function admissionTurn(
  starts: readonly TurnStart[],
  admission: null | string | undefined
): { over: boolean; started: boolean; window?: TurnWindow } {
  const index = admission ? starts.findIndex(start => start.admissionId === admission) : -1

  if (index < 0) {
    return { over: false, started: false }
  }

  const next = starts[index + 1]

  return { over: Boolean(next), started: true, window: { after: starts[index].anchor, through: next?.anchor ?? null } }
}

const sourceRows = (message: ChatMessage) =>
  message.parts.map(part => (part as { sourceRowId?: number }).sourceRowId).filter(row => row !== undefined)

/** `anchor`'s index in `messages` (by id, else by its durable row), or null when it is not there. */
function locate(messages: ChatMessage[], anchor: TurnAnchor): null | number {
  const byId = messages.findIndex(message => message.id === anchor.id)

  if (byId >= 0) {
    anchor.rowId ??= messages[byId].rowId

    return byId
  }

  const row = anchor.rowId

  if (row === undefined) {
    return null
  }

  const byRow = messages.findLastIndex(message => message.rowId === row || sourceRows(message).includes(row))

  return byRow < 0 ? null : byRow
}

/** `messages` inside `window` (absent: the whole chat, a legacy gateway's read). A boundary that can
 *  no longer be found yields nothing, never more; a next turn's anchor that is its own prompt row is
 *  that turn's, not this one's. */
export function inTurnWindow(messages: ChatMessage[], window: TurnWindow | undefined): ChatMessage[] {
  if (!window) {
    return messages
  }

  const after = window.after ? locate(messages, window.after) : -1
  const through = window.through ? locate(messages, window.through) : messages.length

  if (after === null || through === null) {
    return []
  }

  const end = through < messages.length && messages[through].role === 'user' ? through : through + 1

  return messages.slice(after + 1, Math.min(end, messages.length))
}

/** The earliest start a request may still need: its own once recorded, else any recorded after
 *  `after` (the newest start when it was sent; none then, or one since pruned: all of them). */
export function neededFrom(
  starts: readonly TurnStart[],
  admission: null | string | undefined,
  after: null | TurnStart | undefined
): number {
  const own = admission ? starts.findIndex(start => start.admissionId === admission) : -1

  if (own >= 0) {
    return own
  }

  return after ? starts.indexOf(after) + 1 : 0
}

/** Drop the starts no outstanding request needs (`needed`: each one's `neededFrom`). A request's
 *  own start and every later one (its window's end) stay; with none outstanding only the newest
 *  does. */
export function pruneTurnStarts(starts: TurnStart[], needed: readonly number[]): void {
  const keepFrom = needed.length ? Math.min(...needed) : starts.length - 1

  if (keepFrom > 0) {
    starts.splice(0, keepFrom)
  }
}

/** Record every turn start of runtime session `sessionId` into `starts` until the returned stop,
 *  beginning with the one already stamped (a fresh draft's chat gets its id after its first send,
 *  whose start may land before this watch attaches). */
export function watchTurnStarts(sessionId: string, starts: TurnStart[]): () => void {
  const anchorOf = (state: ClientSessionState | undefined): null | TurnAnchor => {
    const id = state?.turnAnchorId

    return id ? { id, rowId: state?.messages.find(message => message.id === id)?.rowId } : null
  }

  const current = $sessionStates.get()[sessionId]
  let last = current?.turnAnchorAdmissionId ?? null

  if (last && !starts.some(start => start.admissionId === last)) {
    starts.push({ admissionId: last, anchor: anchorOf(current) })
  }

  return $sessionStates.listen(states => {
    const state = states[sessionId]
    const admission = state?.turnAnchorAdmissionId ?? null

    // A re-sent start of the same admission (a reconnect replay) is the turn already recorded.
    if (admission && admission !== last) {
      starts.push({ admissionId: admission, anchor: anchorOf(state) })
    }

    last = admission ?? last
  })
}

/** Send under a fresh `submission_id` and resolve the owner admission it got (the receipt names the
 *  submission it was sent under); `false` when the send was refused. */
export async function sendForAdmission(send: (submissionId: string) => Promise<boolean | void>): Promise<LiveAdmission> {
  const submissionId = randomUuid()
  let admissionId: null | string = null

  const stop = observeCanonicalAdmissions((admission, _status, submission) => {
    if (submission === submissionId) {
      admissionId = admission
    }
  })

  const accepted = await send(submissionId).finally(stop)

  return accepted === true ? { admissionId } : false
}

/** Where a live request's admission lives: the chat it was sent in and that chat's owner route as the
 *  send resolved it (a split tile's chat may be on another connection than the focused one). */
interface AdmissionRoute {
  owner: SessionOwnerScope
  sessionId: string
}

/** A live call's owner-admission plumbing for chat `sessionId`: each request's send (`send`, which
 *  keeps the route its admission went out on), the turn starts the call records while it is up
 *  (`active`), and each request's receipt read (`prompt.receipt`) and cancel (`prompt.cancel`; a
 *  started admission is interrupted in the same call), both on that same route, retries included. */
export function useLiveVoiceAdmissions(
  sessionId: null | string | undefined,
  requestGateway: GatewayRequester | undefined,
  active: boolean
) {
  const turnStartsRef = useRef<TurnStart[]>([])
  const routesRef = useRef(new Map<string, AdmissionRoute>())

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a log of turn starts the listener fills, not an atom mirror
  useEffect(() => {
    const starts: TurnStart[] = []
    turnStartsRef.current = starts
    const routes = routesRef.current
    const stop = active && sessionId ? watchTurnStarts(sessionId, starts) : undefined

    // The call ended or moved to another chat: none of its requests is read or cancelled any more.
    return () => {
      stop?.()
      routes.clear()
    }
  }, [active, sessionId])

  const routeNow = (): AdmissionRoute | null => (sessionId ? { owner: knownOwnerForSession(sessionId), sessionId } : null)

  /** Send under a fresh `submission_id`; the admission it got keeps the route it was sent on. */
  const send = async (deliver: (submissionId: string) => Promise<boolean | void>): Promise<LiveAdmission> => {
    const route = routeNow()
    const admitted = await sendForAdmission(deliver)

    if (route && admitted && admitted.admissionId) {
      routesRef.current.set(admitted.admissionId, route)
    }

    return admitted
  }

  const requestFor = (admissionId: string, method: 'prompt.cancel' | 'prompt.receipt') => {
    const route = routesRef.current.get(admissionId) ?? routeNow()

    return requestGateway && route
      ? requestForSessionProfile<unknown>(
          route.owner,
          (rpc, params) => requestGateway(rpc, params),
          method,
          { admission_id: admissionId, session_id: route.sessionId }
        )
      : undefined
  }

  /** Retired: its route is released. A failed cancel keeps it, so a Retry goes the same way. */
  const cancelAdmission = (admissionId: string) =>
    requestFor(admissionId, 'prompt.cancel')?.then(result => {
      routesRef.current.delete(admissionId)

      return result
    })

  /** The owner's receipt status of `admissionId`, null when it cannot be read. Settled (terminal or
   *  unknown to the owner), its route is released; an unreadable receipt keeps it. */
  const admissionStatus = async (admissionId: string): Promise<null | string> => {
    const receipt = await (requestFor(admissionId, 'prompt.receipt') ?? Promise.resolve(null)).catch(() => null)
    const status = (receipt as null | { status?: unknown })?.status

    if (status === 'terminal' || status === 'unknown') {
      routesRef.current.delete(admissionId)
    }

    return typeof status === 'string' ? status : null
  }

  return { admissionStatus, cancelAdmission, send, turnStarts: () => turnStartsRef.current }
}

// A voice aside or steer row joins the running turn; any other user row starts a turn.
const continuesTurn = (message: ChatMessage) => message.voiceAside === true

/** A chat's reply readers for voice: `messages()` reads its rows now, `sessionId` names whose
 *  spoken-reply ledger, `turnRunning()` whether a turn runs. */
export function voiceReplyReaders(
  messages: () => ChatMessage[],
  sessionId: null | string | undefined,
  turnRunning: () => boolean
) {
  /** Auto-speak selector: the latest unspoken reply only — a backlog collapses to the newest. */
  const pendingResponse = () => {
    const all = messages()
    const last = all.findLast(m => m.role === 'assistant' && !m.hidden)
    const spoken = resolveSpokenReply(sessionId, all)

    if (!last || last.id === spoken?.id) {
      return null
    }

    const text = chatMessageText(last).trim()

    if (!text) {
      return null
    }

    return {
      id: last.id,
      pending: Boolean(last.pending),
      segmentText: lastTextPartText(last),
      text,
      turnKey: assistantTurnKey(sessionId, all, last.id)
    }
  }

  /**
   * Voice-conversation selector: every unspoken assistant bubble of the turn, in order — narration
   * interims AND the final answer, not just whichever bubble happens to be last. See
   * `collectUnspokenTurnSpeech`. An aside the turn could not take any more (it was already
   * finishing) runs as its own follow-up turn; the backend flags that row (`voiceAside`): it
   * continues the turn. `turn`: only that admission's turn (a live request queued behind it has its own).
   */
  const pendingTurnResponse = (turn?: TurnWindow) => {
    const all = messages()

    return collectUnspokenTurnSpeech(inTurnWindow(all, turn), resolveSpokenReply(sessionId, all)?.id ?? null, continuesTurn, {
      turnRunning: turnRunning()
    })
  }

  const consumePendingResponse = (turn?: TurnWindow) => {
    const all = messages()
    const last = inTurnWindow(all, turn).findLast(m => m.role === 'assistant' && !m.hidden)

    if (last) {
      markAssistantIdSpoken(sessionId, all, last.id)
    }
  }

  return { consumePendingResponse, pendingResponse, pendingTurnResponse }
}
