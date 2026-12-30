import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { translateNow } from '@/i18n/runtime'
import { cachedModelCapabilities } from '@/lib/model-options'
import { stepReasoningEffort } from '@/lib/reasoning-step'
import type { GatewayRequester } from '@/lib/yolo-session'
import { $activeConnectionId } from '@/store/connections'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { applyModelPreset, optionOwner } from '@/store/model-presets'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $defaultReasoningEffort, markComposerSelectionManual } from '@/store/session'
import { $focusedRuntimeId, $focusedSessionState, requestForOwnedSession } from '@/store/session-states'

interface SteppedChat {
  effort: string
  model: string
  ownerConnectionId?: null | string
  primary: boolean
  profile: string
  provider: string
  request: GatewayRequester
  sessionId: null | string
}

function step(direction: 1 | -1, chat: SteppedChat): void {
  const { effort, model, ownerConnectionId, primary, profile, provider, request, sessionId } = chat
  // The same owner key the composer's reasoning menu reads, never another profile's catalog.
  const caps = cachedModelCapabilities({ ownerConnectionId, profile, sessionId }, provider, model)
  const fallback = caps?.configured_effort || $defaultReasoningEffort.get() || undefined
  const next = stepReasoningEffort(effort, direction, fallback, caps?.reasoning_efforts ?? undefined)

  if (next === effort.trim().toLowerCase()) {
    return
  }

  if (primary) {
    markComposerSelectionManual()
  }

  void applyModelPreset(
    { effort: next },
    {
      failMessage: translateNow('shell.modelOptions.updateFailed'),
      primary,
      request,
      scope: optionOwner(ownerConnectionId, profile),
      sessionId
    }
  )
}

/** The reasoning step shortcut (#71627) in the first tab: its open chat, or the draft's pick. */
export function stepComposerReasoning(direction: 1 | -1, request: GatewayRequester): void {
  step(direction, {
    effort: PRIMARY_SESSION_VIEW.$reasoningEffort.get(),
    model: PRIMARY_SESSION_VIEW.$model.get(),
    ownerConnectionId: $activeConnectionId.get(),
    primary: true,
    profile: $activeGatewayProfile.get(),
    provider: PRIMARY_SESSION_VIEW.$provider.get(),
    request,
    sessionId: $activeSessionId.get()
  })
}

/** The same step for a chat in front that is not the first tab, written to that chat's own state and session.
 *  A no-op while the tab is still loading. */
export function stepTileReasoning(direction: 1 | -1, requestGateway: GatewayRequester): void {
  const sessionId = $focusedRuntimeId.get()
  const state = $focusedSessionState.get()

  if (!sessionId || !state) {
    return
  }

  const owner = $focusedAgentOwner.get()

  step(direction, {
    effort: state.reasoningEffort,
    model: state.model,
    ownerConnectionId: owner?.connectionId,
    primary: false,
    profile: owner?.profile ?? 'default',
    provider: state.provider,
    request: (method, params) => requestForOwnedSession(sessionId, requestGateway, method, params),
    sessionId
  })
}
