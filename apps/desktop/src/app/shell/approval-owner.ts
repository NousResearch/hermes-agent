import { useStore } from '@nanostores/react'
import { useCallback } from 'react'

import { useStoresSelector } from '@/lib/use-session-slice'
import type { ApprovalModeRequester, ApprovalOwner } from '@/store/approval-mode'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { $activeGatewayRoute, $gateway, activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $focusedStoredSessionId } from '@/store/session-focus'

/** The owner named by `connectionId` + `profile`, completed from the window's active route: a
 *  missing profile is the active agent, a missing connection the active connection. */
export function approvalOwnerOf(
  connectionId: null | string | undefined,
  profile: null | string | undefined,
  activeConnectionId: null | string,
  activeProfile: string
): ApprovalOwner {
  const named = profile?.trim()

  return named
    ? { connectionId: connectionId?.trim() || activeConnectionId, profile: named }
    : { connectionId: activeConnectionId, profile: activeProfile.trim() || 'default' }
}

/** The connection the window's active route is on, re-read whenever the route moves. */
export function useActiveRouteConnectionId(): null | string {
  return useStoresSelector([$gateway, $activeGatewayRoute], activeGatewayConnectionId)
}

/** The status bar's agent: the focused chat's owner (#166589). The window's active route serves
 *  every agent's chats without moving, so it describes the focused chat only when no owner is
 *  known: a draft, or a chat whose owner is unresolved or ambiguous. */
export function useFocusedApprovalOwner(): ApprovalOwner {
  const chatOwner = useStore($focusedAgentOwner)
  const focused = useStore($focusedStoredSessionId) ? chatOwner : null
  const activeConnectionId = useActiveRouteConnectionId()
  const activeProfile = useStore($activeGatewayProfile)

  return approvalOwnerOf(focused?.connectionId, focused?.profile, activeConnectionId, activeProfile)
}

/** Reads and writes `owner`'s `approvals.mode` on `owner`'s own gateway. */
export function useApprovalOwnerRequester(owner: ApprovalOwner): ApprovalModeRequester {
  const connectionId = owner.connectionId ?? null
  const profile = owner.profile

  return useCallback<ApprovalModeRequester>(
    (method, params) => requestGatewayForAgent(connectionId, profile, method, params),
    [connectionId, profile]
  )
}
