import { jsonRpcErrorReason, type JsonRpcGatewayError } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect } from 'react'

import { gatewayRefusalDetail } from '@/lib/gateway-rpc'
import { useStoresSelector } from '@/lib/use-session-slice'
import { type GatewayRequester, syncSessionYolo } from '@/lib/yolo-session'
import {
  $approvalModes,
  type ApprovalMode,
  approvalModeForOwner,
  approvalModeKey,
  approvalModeRead,
  type ApprovalModeRequester,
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
import { $focusedRuntimeId, $focusedSessionState } from '@/store/session-states'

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

export interface ApprovalSaveCopy {
  managedDescription: string
  notSaved: string
  unchangedMessage: (mode: string) => string
  unchangedTitle: string
  updateFailed: (mode: string) => string
}

/** The user's latest pick per agent: an earlier one that fails late has nothing left to say. */
const latestPick = new Map<string, symbol>()

/** Why the gateway refused the save, in words: its own message can be a bare reason code. */
function refusalMessage(error: unknown, copy: ApprovalSaveCopy): string | undefined {
  const reason = jsonRpcErrorReason(error)

  if (!reason) {
    return undefined
  }

  // SAFETY: a refusal that carries a reason carries the gateway's own `data` object.
  const { field } = (error as JsonRpcGatewayError).data as { field?: unknown }

  // The same code without the key is a missing right to change settings, not a pinned mode.
  return reason === 'permission_denied' && field === 'approvals.mode' ? copy.managedDescription : copy.notSaved
}

/** Write `mode` for `owner`; one that did not take effect says so, naming the mode still in force. */
export async function selectApprovalModeForOwner(
  requestGateway: ApprovalModeRequester,
  owner: ApprovalOwner,
  mode: ApprovalMode,
  labels: Record<ApprovalMode, string>,
  copy: ApprovalSaveCopy
): Promise<void> {
  const id = `approval-mode:${approvalModeKey(owner)}`
  const pick = Symbol(id)
  latestPick.set(id, pick)
  dismissNotification(id)

  const failure = await setApprovalModeForOwner(requestGateway, owner, mode).then(
    saved => (saved === mode ? null : { error: undefined }),
    (error: unknown) => ({ error })
  )

  if (!failure || latestPick.get(id) !== pick) {
    return
  }

  // The refusal may be news (a policy pinned since the last read), so read what is in force now.
  await syncApprovalModeForOwner(requestGateway, owner).catch(() => undefined)

  if (latestPick.get(id) !== pick) {
    return
  }

  const read = approvalModeRead($approvalModes.get(), owner)
  const effective = approvalModeForOwner(owner)

  if (read && effective === mode) {
    return // It landed after all: only the reply was lost.
  }

  const title = read ? copy.updateFailed(labels[effective]) : copy.unchangedTitle

  if (failure.error === undefined) {
    notify({ id, kind: 'warning', message: copy.unchangedMessage(labels[effective]), title: copy.unchangedTitle })

    return
  }

  const message = refusalMessage(failure.error, copy)

  if (message) {
    notify({ detail: gatewayRefusalDetail(failure.error) || undefined, id, kind: 'error', message, title })
  } else {
    notifyError(failure.error, title, { id })
  }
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

/** Read the front chat's own bypass when it is attached, when its gateway comes back, when its cached
 *  value moves (a late snapshot can put an older one back), and on return to the window. */
function useFrontChatYoloSync(requestGateway: ApprovalModeRequester, enabled: boolean): void {
  const sessionId = useStore($focusedRuntimeId)
  const shown = useStoresSelector([$focusedSessionState], () => $focusedSessionState.get()?.yolo)

  useEffect(() => {
    if (!enabled || !sessionId) {
      return
    }

    // SAFETY: the requester returns the gateway's untyped answer; the read checks the value it uses.
    const sync = () => void syncSessionYolo(requestGateway as GatewayRequester, sessionId).catch(() => undefined)

    const onReturn = () => {
      if (document.visibilityState === 'visible') {
        sync()
      }
    }

    sync()
    window.addEventListener('focus', onReturn)
    document.addEventListener('visibilitychange', onReturn)

    return () => {
      window.removeEventListener('focus', onReturn)
      document.removeEventListener('visibilitychange', onReturn)
    }
  }, [enabled, requestGateway, sessionId, shown])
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

  useFrontChatYoloSync(requestGateway, enabled && ownerOpen)

  return ownerOpen
}
