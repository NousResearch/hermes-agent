import { useStore } from '@nanostores/react'
import { useCallback, useEffect } from 'react'

import { useStoresSelector } from '@/lib/use-session-slice'
import {
  $approvalModes,
  type ApprovalMode,
  approvalModeForOwner,
  approvalModeKey,
  approvalModeRead,
  type ApprovalModeRequester,
  approvalModeRevision,
  type ApprovalOwner,
  forgetApprovalModeForOwner,
  setApprovalModeForOwner,
  syncApprovalModeForOwner
} from '@/store/approval-mode'
import { $focusedAgentOwner } from '@/store/focused-agent'
import {
  $activeGatewayRoute,
  $gateway,
  activeGatewayConnectionId,
  gatewayRouteState,
  requestGatewayForAgent
} from '@/store/gateway'
import { $gatewaySocketStates } from '@/store/gateway-socket-states'
import { dismissNotification, notify, notifyError } from '@/store/notifications'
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

/** Write `mode` for `owner` and surface rejections or unchanged effective values unless superseded. */
export function selectApprovalModeForOwner(
  requestGateway: ApprovalModeRequester,
  owner: ApprovalOwner,
  mode: ApprovalMode,
  labels: Record<ApprovalMode, string>,
  copy: {
    title: string
    unchangedMessage: (mode: string) => string
    unchangedTitle: string
    updateFailed: (mode: string) => string
  }
): Promise<void> {
  const noticeId = `approval-mode:${approvalModeKey(owner)}`
  const write = setApprovalModeForOwner(requestGateway, owner, mode)
  const writeRevision = approvalModeRevision(owner)

  return write.then(
    async authoritative => {
      if (approvalModeRevision(owner) !== writeRevision) {
        return
      }

      if (authoritative === mode) {
        dismissNotification(noticeId)

        return
      }

      const refresh = syncApprovalModeForOwner(requestGateway, owner)
      const refreshRevision = approvalModeRevision(owner)
      const refreshed = await refresh.catch(() => undefined)

      if (approvalModeRevision(owner) !== refreshRevision) {
        return
      }

      notify({
        id: noticeId,
        kind: 'warning',
        message: copy.unchangedMessage(labels[refreshed ?? authoritative]),
        title: copy.unchangedTitle
      })
    },
    async error => {
      if (approvalModeRevision(owner) !== writeRevision) {
        return
      }

      const refresh = syncApprovalModeForOwner(requestGateway, owner)
      const refreshRevision = approvalModeRevision(owner)
      const refreshed = await refresh.catch(() => undefined)

      if (approvalModeRevision(owner) !== refreshRevision) {
        return
      }

      const effective =
        refreshed !== undefined
          ? labels[refreshed]
          : approvalModeRead($approvalModes.get(), owner)
            ? labels[approvalModeForOwner(owner)]
            : undefined

      notifyError(error, effective ? copy.updateFailed(effective) : copy.title, { id: noticeId })
    }
  )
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

/** Whether `owner`'s gateway socket is open now. Follows every socket's state reports, so a route
 *  other than the window's active one (whose state `$gatewayState` does not carry) is tracked too. */
export function useApprovalOwnerOpen(owner: ApprovalOwner): boolean {
  const connectionId = owner.connectionId ?? null
  const profile = owner.profile

  return useStoresSelector(
    [$gatewaySocketStates, $gateway, $activeGatewayRoute],
    () => gatewayRouteState(connectionId, profile).open
  )
}

/**
 * Read `owner`'s mode while `enabled`, again whenever `routeIdentity` moves, and again each time
 * the owner's OWN socket comes up: a gateway other than the window's active one connects or
 * reconnects without moving the window's gateway state or route, and its session.info never
 * reconciles here. A read on an owner with no socket yet dials it; one that fails while the
 * gateway is down is retried by that gateway's next open. Returns whether the socket is open.
 */
export function useApprovalOwnerSync(owner: ApprovalOwner, enabled: boolean, routeIdentity?: unknown): boolean {
  const requestGateway = useApprovalOwnerRequester(owner)
  const ownerOpen = useApprovalOwnerOpen(owner)
  const connectionId = owner.connectionId ?? null
  const profile = owner.profile
  const targetProfile = owner.targetProfile

  const sync = useCallback(
    () =>
      void syncApprovalModeForOwner(requestGateway, { connectionId, profile, targetProfile }).catch(() => undefined),
    [connectionId, profile, requestGateway, targetProfile]
  )

  // A gateway that went away no longer has a known mode: drop the cached one, so the chip and
  // composer never show it again before the next read on that gateway lands.
  useEffect(() => {
    if (!ownerOpen) {
      forgetApprovalModeForOwner({ connectionId, profile, targetProfile })
    }
  }, [connectionId, ownerOpen, profile, targetProfile])

  // An owner with no open socket: this read dials it. If its gateway is down the read fails and
  // the effect below reads once that socket opens.
  useEffect(() => {
    if (enabled && !gatewayRouteState(connectionId, profile).open) {
      sync()
    }
  }, [connectionId, enabled, profile, routeIdentity, sync])

  useEffect(() => {
    if (enabled && ownerOpen) {
      sync()
    }
  }, [enabled, ownerOpen, routeIdentity, sync])

  return ownerOpen
}
