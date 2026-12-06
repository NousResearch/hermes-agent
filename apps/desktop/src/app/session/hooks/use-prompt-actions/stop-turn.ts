import type { ClientSessionState } from '@/app/types'
import { clearClarifyRequest } from '@/store/clarify'
import { setSessionCompacting } from '@/store/compaction'
import { isQueueParked, ownerHoldsQueueOf } from '@/store/composer-queue'
import { clearAllPrompts } from '@/store/prompts'
import { pruneFinishedSessionSubagents } from '@/store/subagents'
import { clearSessionTodos } from '@/store/todos'
import { setSessionDraftingTool } from '@/store/tool-drafting'

import { finalizeStoppedMessages } from './rewind'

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
  return {
    ...state,
    messages: finalizeStoppedMessages(state.messages, state.streamId),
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

/**
 * Undo {@link stoppedTurnState} after a failed interrupt. `before` is the state Stop replaced and
 * `stopped` what it wrote. Anything that moved the session on since (the turn's own settle, a new
 * send) wins: the session is returned untouched.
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
 */
export function stopInterruptParams(liveId: string, queueKeys: (null | string | undefined)[]): Record<string, unknown> {
  const hold = queueKeys.some(key => isQueueParked(key) && ownerHoldsQueueOf(key))

  return hold ? { session_id: liveId, hold_queue: true } : { session_id: liveId }
}
