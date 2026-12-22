import { translateNow } from '@/i18n'
import { cachedModelCapabilities } from '@/lib/model-options'
import { stepReasoningEffort, writeSessionReasoningEffort } from '@/lib/reasoning-step'
import type { GatewayRequester } from '@/lib/yolo-session'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { notifyError } from '@/store/notifications'
import { $defaultReasoningEffort } from '@/store/session'
import {
  $focusedRuntimeId,
  $focusedSessionState,
  requestForOwnedSession,
  sessionTileDelegate
} from '@/store/session-states'

/** The reasoning step shortcut for a chat in front that is not the first tab: the same step, written to that
 *  chat's own state and session. A no-op while the tab is still loading. */
export function stepTileReasoning(direction: 1 | -1, requestGateway: GatewayRequester): void {
  const sessionId = $focusedRuntimeId.get()
  const state = $focusedSessionState.get()

  if (!sessionId || !state) {
    return
  }

  const owner = $focusedAgentOwner.get()
  const previous = state.reasoningEffort

  const caps = cachedModelCapabilities(
    { ownerConnectionId: owner?.connectionId, profile: owner?.profile, sessionId },
    state.provider,
    state.model
  )

  const fallback = caps?.configured_effort || $defaultReasoningEffort.get() || undefined
  const next = stepReasoningEffort(previous, direction, fallback, caps?.reasoning_efforts ?? undefined)

  if (next === previous.trim().toLowerCase()) {
    return
  }

  // Settle only our own level, so a slow reply cannot revert a newer press.
  const settle = (from: string, to: string) =>
    sessionTileDelegate()?.updateSession(sessionId, current =>
      current.reasoningEffort === from ? { ...current, reasoningEffort: to, reasoningEffortWire: '' } : current
    )

  settle(previous, next)

  void writeSessionReasoningEffort(
    (method, params) => requestForOwnedSession(sessionId, requestGateway, method, params),
    sessionId,
    next
  )
    .then(value => settle(next, value))
    .catch(error => {
      settle(next, previous)
      notifyError(error, translateNow('shell.modelOptions.updateFailed'))
    })
}
