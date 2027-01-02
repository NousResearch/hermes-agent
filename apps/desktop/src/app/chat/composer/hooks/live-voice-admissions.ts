import { randomUuid } from '@hermes/shared'
import { useEffect, useRef } from 'react'

import { observeCanonicalAdmissions } from '@/api/canonical-protocol'
import type { GatewayRequester } from '@/app/contrib/types'
import type { ClientSessionState } from '@/app/types'
import { type ChatMessage, chatMessageText, collectUnspokenTurnSpeech, lastTextPartText } from '@/lib/chat-messages'
import { assistantTurnKey, markAssistantIdSpoken, resolveSpokenReply, spokenUid, unspokenParts } from '@/lib/spoken-reply'
import { requestForSessionProfile, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates, knownOwnerForSession } from '@/store/session-states'

/** Where a turn begins: the last message on screen when its `message.start` arrived. `rowId` is that
 *  message's durable row, learned as soon as it is bound, so the boundary survives the chat being
 *  re-read from the transcript (new message ids, same rows). A compaction during the call stores
 *  the rows it keeps again as new rows: `messageUid` and a prompt's `submissionId` still name them. */
export interface TurnAnchor {
  id: string
  messageUid?: string
  rowId?: number
  submissionId?: string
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

/** Where a live request's admission lives: the session its submit went to (a fresh draft's is the
 *  one the send created) and that session's owner route as the submit path resolved it once acked.
 *  It travels with the request: its receipt reads, cancels and Retries all go this way. */
export interface AdmissionRoute {
  owner: SessionOwnerScope
  sessionId: string
}

/** What a live delegation's submit came back with: refused (`false`), or the owner admission it got
 *  (null: accepted by a gateway whose ack names none) and, when known, the route it lives on. */
export type LiveAdmission = false | { admissionId: null | string; route?: AdmissionRoute }

/** A live request that failed and is held in its chat: no connection, turned down, or possibly received. */
export interface LiveUndelivered {
  undelivered: 'offline' | 'refused' | 'unconfirmed'
}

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

/** What names `message` across a re-read of the chat. */
const storedIdentity = (message: ChatMessage | undefined): Omit<TurnAnchor, 'id'> => ({
  ...(message?.rowId !== undefined && { rowId: message.rowId }),
  ...(spokenUid(message) && { messageUid: spokenUid(message) }),
  ...(message?.submissionId && { submissionId: message.submissionId })
})

/** `anchor`'s index in `messages` (by id, else by its stored identity), or null when it is not there. */
function locate(messages: ChatMessage[], anchor: TurnAnchor): null | number {
  const byId = messages.findIndex(message => message.id === anchor.id)

  if (byId >= 0) {
    Object.assign(anchor, { ...storedIdentity(messages[byId]), ...anchor })

    return byId
  }

  const { messageUid: uid, rowId: row, submissionId: send } = anchor

  const byRow =
    row === undefined
      ? -1
      : messages.findLastIndex(message => message.rowId === row || sourceRows(message).includes(row))

  const found =
    byRow >= 0
      ? byRow
      : messages.findLastIndex(
          message => (uid && spokenUid(message) === uid) || (send && message.submissionId === send)
        )

  return found < 0 ? null : found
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

    return id ? { id, ...storedIdentity(state?.messages.find(message => message.id === id)) } : null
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

/** Send under a fresh `submission_id` and resolve the owner admission it got (the ack names the
 *  submission it was sent under and the session it went to); `false` when the send was refused. The
 *  route is resolved at the ack, by the resolver the submit path used (knownOwnerForSession): an
 *  exact route learned during the submit wins over whatever was known before it, and nothing that
 *  happens after the ack moves it. */
export async function sendForAdmission(
  send: (submissionId: string) => Promise<boolean | void>,
  sessionAtSend?: null | string
): Promise<LiveAdmission> {
  const submissionId = randomUuid()
  let admissionId: null | string = null
  let route: AdmissionRoute | undefined

  // Resolved at the ack itself: what the submit does after it (journal retirement) may move the
  // chat's owner, and the admission stays where it was acked.
  const stop = observeCanonicalAdmissions((admission, _status, submission, session) => {
    const sessionId = session ?? sessionAtSend

    if (submission === submissionId) {
      admissionId = admission
      route = sessionId ? { owner: knownOwnerForSession(sessionId), sessionId } : undefined
    }
  })

  const accepted = await send(submissionId).finally(stop)

  // A send that ends refused keeps nothing it saw.
  if (accepted !== true) {
    return false
  }

  return admissionId && route ? { admissionId, route } : { admissionId }
}

/** A live call's owner-admission plumbing for chat `sessionId`: each request's send (`send`), the
 *  turn starts the call records while it is up (`active`), and each request's receipt read
 *  (`prompt.receipt`) and cancel (`prompt.cancel`; a started admission is interrupted in the same
 *  call), both on the route that request carries. No route (no gateway, a refused or unadmitted
 *  send): no receipt read or cancel at all. */
export function useLiveVoiceAdmissions(
  sessionId: null | string | undefined,
  requestGateway: GatewayRequester | undefined,
  active: boolean
) {
  const turnStartsRef = useRef<TurnStart[]>([])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a log of turn starts the listener fills, not an atom mirror
  useEffect(() => {
    const starts: TurnStart[] = []
    turnStartsRef.current = starts

    return active && sessionId ? watchTurnStarts(sessionId, starts) : undefined
  }, [active, sessionId])

  const send = (deliver: (submissionId: string) => Promise<boolean | void>) => sendForAdmission(deliver, sessionId)

  const requestOn = (route: AdmissionRoute | undefined, admissionId: string, method: 'prompt.cancel' | 'prompt.receipt') =>
    requestGateway && route
      ? requestForSessionProfile<unknown>(route.owner, (rpc, params) => requestGateway(rpc, params), method, {
          admission_id: admissionId,
          session_id: route.sessionId
        })
      : undefined

  const cancelAdmission = (admissionId: string, route?: AdmissionRoute) => requestOn(route, admissionId, 'prompt.cancel')

  /** The owner's receipt status of `admissionId`, null when it cannot be read. */
  const admissionStatus = async (admissionId: string, route?: AdmissionRoute): Promise<null | string> => {
    const receipt = await (requestOn(route, admissionId, 'prompt.receipt') ?? Promise.resolve(null)).catch(() => null)
    const status = (receipt as null | { status?: unknown })?.status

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

    if (!last) {
      return null
    }

    const text = chatMessageText({ ...last, parts: unspokenParts(spoken, last) }).trim()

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
  // A closed window (a later admission's turn began) is judged by its own admission: that turn is
  // over, whatever the chat's busy flag says about the turn after it.
  const turnSpeech = (answerOnly: boolean, turn?: TurnWindow) => {
    const all = messages()

    return collectUnspokenTurnSpeech(inTurnWindow(all, turn), resolveSpokenReply(sessionId, all)?.id ?? null, continuesTurn, {
      answerOnly,
      turnRunning: !turn?.through && turnRunning()
    })
  }

  const pendingTurnResponse = (turn?: TurnWindow) => turnSpeech(false, turn)
  /** A live voice's answer to say: within the admission's turn, its text after the last tool call
   *  (`collectUnspokenTurnSpeech` answerOnly; the working notes before it are never spoken). */
  const pendingLiveAnswer = (turn?: TurnWindow) => turnSpeech(true, turn)

  const consumePendingResponse = (turn?: TurnWindow) => {
    const all = messages()
    const last = inTurnWindow(all, turn).findLast(m => m.role === 'assistant' && !m.hidden)

    if (last) {
      markAssistantIdSpoken(sessionId, all, last.id)
    }
  }

  return { consumePendingResponse, pendingLiveAnswer, pendingResponse, pendingTurnResponse }
}
