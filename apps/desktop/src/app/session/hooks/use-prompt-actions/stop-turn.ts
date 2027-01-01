import { USER_STOP } from '@/api/pending-stops'
import { measuredTurnSeconds } from '@/app/session/hooks/use-message-stream/turn-length'
import { updateAboveWaitingSends } from '@/app/session/hooks/use-message-stream/waiting-sends'
import type { ClientSessionState } from '@/app/types'
import { type ChatMessage, isTurnPrompt } from '@/lib/chat-messages'
import { clearClarifyRequest } from '@/store/clarify'
import { setSessionCompacting } from '@/store/compaction'
import { ownerHoldsQueueOf } from '@/store/composer-queue'
import { clearAllPrompts } from '@/store/prompts'
import { $sessions, resolveComposerSessionKey } from '@/store/session'
import { pruneFinishedSessionSubagents } from '@/store/subagents'
import { clearSessionTodos } from '@/store/todos'
import { setSessionDraftingTool } from '@/store/tool-drafting'

import { finalizeStoppedMessages } from './rewind'

/** The stopped turn's last reply carries how long the turn ran, as a finished one's does. A turn stopped before it
 *  wrote anything has no reply: with no prompt on screen either, the last one there is an earlier turn's. */
function withStoppedTurnLength(state: ClientSessionState, messages: ChatMessage[]): ChatMessage[] {
  const durationS = state.streamId || state.sawAssistantPayload ? measuredTurnSeconds(state) : undefined
  const at = messages.findLastIndex(message => message.role === 'assistant' && !message.hidden)

  const earlier = Math.max(
    messages.findLastIndex(isTurnPrompt),
    state.turnLive ? messages.findIndex(message => message.id === state.turnAnchorId) : -1
  )

  return durationS === undefined || at <= earlier ? messages : messages.with(at, { ...messages[at], durationS })
}

/**
 * Stop, shared by the main chat and every split-pane tile so the two can never drift apart again.
 *
 * Stop ends the TURN. Background work is not the turn: terminal(background=true) processes keep running
 * (the gateway's session.interrupt leaves them alone, tools/AGENTS.md "Stop fan-out") and background
 * subagents keep their rows. Only an explicit `/stop`, a rewind or a session close/reset ends them.
 *
 * The turn reads stopped at once (the gateway's wind-down can lag, #83855), and reads running again if
 * the interrupt fails: the agent is still working, so the chat must not claim otherwise.
 */
export function stoppedTurnState(state: ClientSessionState): ClientSessionState {
  return updateAboveWaitingSends(state, stopTurn)
}

function stopTurn(state: ClientSessionState): ClientSessionState {
  return {
    ...state,
    messages: withStoppedTurnLength(state, finalizeStoppedMessages(state.messages, state.streamId)),
    busy: false,
    awaitingResponse: false,
    streamId: null,
    pendingBranchGroup: null,
    needsInput: false,
    interrupted: true,
    turnStartedAt: null,
    turnLive: false
  }
}

/** One Stop of one session: the state it replaced and the state it wrote. */
export interface StopAttempt {
  sessionId: string
  before?: ClientSessionState
  stopped?: ClientSessionState
}

// The Stop that still owns each session's optimistic stopped state, by runtime id. The turn's own
// settlement retires it, so a Stop refused after the turn finished cannot read it running again.
const pendingStops = new Map<string, StopAttempt>()

// The refused Stop whose Retry is still on offer, by runtime id: the turn it rolled back. The Retry
// names that turn, never the chat: the turn settling or a newer Stop withdraws it, so a later click
// cannot reach the next turn (the gateway's interrupt targets whichever generation runs then).
const retryableStops = new Map<string, StopAttempt>()

/** Write the stopped state through `update` and own it until the gateway answers or the turn settles. */
export function beginStop(
  sessionId: string,
  update: (updater: (state: ClientSessionState) => ClientSessionState) => unknown
): StopAttempt {
  const attempt: StopAttempt = { sessionId }

  update(state => {
    attempt.before = state
    attempt.stopped = stoppedTurnState(state)

    return attempt.stopped
  })
  pendingStops.set(sessionId, attempt)
  retryableStops.delete(sessionId)

  return attempt
}

/** The session's turn settled (`message.complete`): no Stop still in flight may roll it back, and no
 *  refused Stop's Retry may stop the turn that follows. */
export function retireStop(sessionId: string): void {
  pendingStops.delete(sessionId)
  retryableStops.delete(sessionId)
}

/** A refusal rolled `attempt`'s turn back to `current`: whether its Retry is on offer. Only for a
 *  turn that still runs; the Retry then stays bound to that turn ({@link claimStopRetry}). */
export function offerStopRetry(attempt: StopAttempt, current: ClientSessionState | undefined): boolean {
  if (!current?.busy) {
    return false
  }

  retryableStops.set(attempt.sessionId, attempt)

  return true
}

/** The Retry of `attempt` was clicked: true, once, while the turn it was offered for still runs (not
 *  settled, not superseded by another Stop, and `current` is still that turn). A no-op otherwise. */
export function claimStopRetry(attempt: StopAttempt, current: ClientSessionState | undefined): boolean {
  if (retryableStops.get(attempt.sessionId) !== attempt) {
    return false
  }

  retryableStops.delete(attempt.sessionId)

  // A turn that ended by a path with no `message.complete` (a settling `session.info`) cleared its
  // start; the next turn stamps its own.
  return Boolean(current?.busy) && current?.turnStartedAt === attempt.before?.turnStartedAt
}

/** The gateway answered `attempt`. True when it still owns the session's stopped state: no settle,
 *  no newer Stop, and no new turn since (`current` is not busy). Only then may a refusal roll that
 *  state back, or an acceptance clear the turn's panels: either would otherwise hit newer work. */
export function finishStop(attempt: StopAttempt, current: ClientSessionState | undefined): boolean {
  if (pendingStops.get(attempt.sessionId) !== attempt) {
    return false
  }

  pendingStops.delete(attempt.sessionId)

  return !current?.busy
}

/**
 * Undo {@link stoppedTurnState} after a failed interrupt. `before` is the state Stop replaced and
 * `stopped` what it wrote. Anything that moved the session on since (a new send) wins: the session
 * is returned untouched. Callers roll back only a Stop {@link finishStop} says still owns the state,
 * since a settled turn reads exactly like a stopped one here.
 */
export function revertStoppedTurn(
  current: ClientSessionState,
  before: ClientSessionState,
  stopped: ClientSessionState
): ClientSessionState {
  if (current.busy || current.interrupted !== true || current.streamId !== null) {
    return current
  }

  return {
    ...current,
    messages: current.messages === stopped.messages ? before.messages : current.messages,
    busy: before.busy,
    awaitingResponse: before.awaitingResponse,
    streamId: before.streamId,
    pendingBranchGroup: before.pendingBranchGroup,
    needsInput: before.needsInput,
    interrupted: before.interrupted,
    turnStartedAt: before.turnStartedAt,
    turnLive: before.turnLive
  }
}

/** The per-session panels a stopped turn leaves behind, cleared once the gateway took the Stop. */
export function clearStoppedTurnPanels(sessionId: string): void {
  clearSessionTodos(sessionId)
  // The stopped turn's own finished children drop out; running background subagents stay.
  pruneFinishedSessionSubagents(sessionId)
  setSessionDraftingTool(sessionId, '')
  // A hung auto-compaction emits no settle event, so Stop must dismiss its "Summarizing" panel.
  setSessionCompacting(sessionId, false)
  // The gateway no longer waits on any prompt the turn raised: drop its cards and "needs input" dot.
  clearAllPrompts(sessionId)
  clearClarifyRequest(undefined, sessionId)
}

/**
 * `session.interrupt` params for a Stop. A Stop / Esc halt parks the session's queue first (send-now
 * unparks it, since that interrupt exists to reach the queue); an owner that holds its own queue is
 * asked to (`hold_queue`) so it does not run the next queued message the panel shows paused.
 * `USER_STOP` lets the gateway client fence it to the run that was clicked (api/pending-stops.ts).
 * An `advance` interrupt (Send now) is not a person's Stop: it is never held, bound or replayed.
 */
export function stopInterruptParams(
  liveId: string,
  queueKeys: (null | string | undefined)[],
  intent?: 'advance' | 'slash'
): Record<string, unknown> {
  if (intent === 'advance') {
    return { session_id: liveId }
  }

  // The composer parks a queue under its lineage root: after compression the selected id is the tip.
  const sessions = $sessions.get()
  const keys = queueKeys.flatMap(key => [key, resolveComposerSessionKey(key, sessions)])
  // An explicit false still identifies a person's Stop to an owner that supports holds. Older
  // owners reject the field. /stop neither parks the queue nor replays its process cleanup.
  // A transferred card disappears before the agent reads it. Only the owner knows what is left.
  const capable = keys.some(ownerHoldsQueueOf)
  const params = {
    session_id: liveId,
    ...(capable ? { hold_queue: intent !== 'slash' } : {})
  }

  return intent === 'slash' ? params : { ...params, [USER_STOP]: true }
}

/**
 * A Stop the owner served but whose queue hold it could not store (`session.interrupt` answered
 * `hold_stored: false`): the turn stopped and this owner keeps the queue paused, but an owner restart
 * would run the queued messages. Not a failed Stop: the busy state stays cleared.
 */
export function stopHoldNotStored(reply: unknown): boolean {
  return (reply as null | { hold_stored?: unknown })?.hold_stored === false
}
