import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { ParsedSessionRouteOwner } from '@/app/routes'
import { beginProfilePick } from '@/store/default-profile'
import { $committedDraftOwner, hasPendingDraftPick, noteCommittedDraftOwner } from '@/store/draft-url-sync'
import { activeGatewayConnectionId } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $gatewaySwapTarget,
  $newChatProfile,
  $newChatRoute,
  currentNewChatIntent,
  ensureGatewayAgent,
  normalizeProfileKey,
  pinNewChatRoute
} from '@/store/profile'
import { exitProjectScope } from '@/store/project-scope'
import { $activeSessionId, $freshDraftKey, $selectedStoredSessionId } from '@/store/session'

function matchesOwner(
  route: null | { connectionId: string; profile: string; targetProfile?: string },
  owner: ParsedSessionRouteOwner
): boolean {
  if (!route) {
    return false
  }

  return (
    route.connectionId === owner.connectionId &&
    normalizeProfileKey(route.targetProfile ?? route.profile) === normalizeProfileKey(owner.profile)
  )
}

export function isRoutedDraftOwnerActive(owner: ParsedSessionRouteOwner): boolean {
  const pinned = $newChatRoute.get()

  return (
    (!pinned || matchesOwner(pinned, owner)) &&
    activeGatewayConnectionId() === owner.connectionId &&
    normalizeProfileKey($activeGatewayProfile.get()) === normalizeProfileKey(owner.profile) &&
    $gatewaySwapTarget.get() === null
  )
}

export function isRoutedDraftSupersededByPick(owner: ParsedSessionRouteOwner): boolean {
  const intent = currentNewChatIntent()

  if (hasPendingDraftPick(intent)) {
    return true
  }

  const committed = $committedDraftOwner.get()

  return Boolean(committed && committed.intent === intent && !matchesOwner(committed.route, owner))
}

export function adoptRoutedNewChatOwner(owner: ParsedSessionRouteOwner): void {
  const commitPick = beginProfilePick()
  const captured = pinNewChatRoute({ connectionId: owner.connectionId, profile: owner.profile })

  if (
    captured.profile !== normalizeProfileKey($activeGatewayProfile.get()) ||
    captured.connectionId !== activeGatewayConnectionId()
  ) {
    exitProjectScope()
  }

  const intent = currentNewChatIntent()
  const activation = new AbortController()
  const abort = () => activation.abort()
  const stopDraft = $freshDraftKey.listen(abort)
  const stopFreshRequest = $freshSessionRequest.listen(abort)
  const stopRoute = $newChatRoute.listen(abort)
  const stopProfile = $newChatProfile.listen(abort)
  const stopSession = $selectedStoredSessionId.listen(sessionId => {
    if (sessionId) {
      activation.abort()
    }
  })
  const stopActiveSession = $activeSessionId.listen(sessionId => {
    if (sessionId) {
      activation.abort()
    }
  })

  void ensureGatewayAgent(captured.connectionId, captured.profile, {
    beforeActivate: () =>
      currentNewChatIntent() === intent && !$selectedStoredSessionId.get() && !$activeSessionId.get(),
    rejectIfNotActivated: true,
    signal: activation.signal
  })
    .then(() => {
      if (activation.signal.aborted || currentNewChatIntent() !== intent) {
        return
      }

      commitPick()

      if (captured.connectionId === LOCAL_CONNECTION_ID) {
        noteCommittedDraftOwner(captured, intent)
      }
    })
    .catch((error: unknown) => {
      if (!activation.signal.aborted && currentNewChatIntent() === intent) {
        notifyError(error, `Failed to open profile "${captured.profile}"`)
      }
    })
    .finally(() => {
      stopDraft()
      stopFreshRequest()
      stopRoute()
      stopProfile()
      stopSession()
      stopActiveSession()
    })
}
