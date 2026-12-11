import { useStore } from '@nanostores/react'
import { useCallback, useEffect } from 'react'

import { useStoresSelector } from '@/lib/use-session-slice'
import { type ApprovalModeRequester, type ApprovalOwner, syncApprovalModeForOwner } from '@/store/approval-mode'
import { $focusedAgentOwner } from '@/store/focused-agent'
import {
  $activeGatewayRoute,
  $gateway,
  activeGatewayConnectionId,
  gatewayRouteState,
  requestGatewayForAgent
} from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessionOwnerHintsVersion, getSessionOwnerHints } from '@/store/session'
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

/** The backend profile the focused chat's owner hint routes to, when a remote override serves its
 *  Desktop-side profile under another name (the name a tile's composer scope carries). */
function focusedTargetProfile(): string | undefined {
  const focused = $focusedStoredSessionId.get()
  const owner = $focusedAgentOwner.get()
  const hints = focused && owner ? getSessionOwnerHints(focused) : []
  const hint = hints.length === 1 ? hints[0] : undefined

  return hint && hint.connectionId === owner?.connectionId ? hint.targetProfile?.trim() || undefined : undefined
}

/** The status bar's agent: the focused chat's owner (#166589). The window's active route serves
 *  every agent's chats without moving, so it describes the focused chat only when no owner is
 *  known: a draft, or a chat whose owner is unresolved or ambiguous. */
export function useFocusedApprovalOwner(): ApprovalOwner {
  const chatOwner = useStore($focusedAgentOwner)
  const focused = useStore($focusedStoredSessionId) ? chatOwner : null

  const targetProfile = useStoresSelector(
    [$focusedStoredSessionId, $focusedAgentOwner, $sessionOwnerHintsVersion],
    focusedTargetProfile
  )

  const activeConnectionId = useActiveRouteConnectionId()
  const activeProfile = useStore($activeGatewayProfile)
  const owner = approvalOwnerOf(focused?.connectionId, focused?.profile, activeConnectionId, activeProfile)

  return focused && targetProfile ? { ...owner, targetProfile } : owner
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

/**
 * Read `owner`'s mode while `enabled`, again whenever `routeIdentity` moves, and again when the
 * owner's OWN socket drops and reopens: a gateway other than the window's active one reconnects
 * without moving the window's gateway state or route, and its session.info never reconciles here.
 */
export function useApprovalOwnerSync(owner: ApprovalOwner, enabled: boolean, routeIdentity?: unknown): void {
  const requestGateway = useApprovalOwnerRequester(owner)
  const connectionId = owner.connectionId ?? null
  const profile = owner.profile
  const targetProfile = owner.targetProfile

  useEffect(() => {
    if (!enabled) {
      return
    }

    let live = true
    let unwatch = () => {}
    const target = { connectionId, profile, targetProfile }
    const sync = () => syncApprovalModeForOwner(requestGateway, target).catch(() => undefined)

    // Watch the socket the first read reached (that read may be what dialled it).
    void sync().then(() => {
      const { gateway } = gatewayRouteState(connectionId, profile)

      if (!live || !gateway) {
        return
      }

      // A socket that was down for that read (the read failed) re-reads on its first open.
      let dropped = gateway.connectionState !== 'open'

      unwatch = gateway.onState(state => {
        if (state !== 'open') {
          dropped = true
        } else if (dropped) {
          dropped = false
          void sync()
        }
      })
    })

    return () => {
      live = false
      unwatch()
    }
  }, [connectionId, enabled, profile, requestGateway, routeIdentity, targetProfile])
}
