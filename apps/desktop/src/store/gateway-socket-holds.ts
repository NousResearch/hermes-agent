import { agentUserDeviceMode } from '@hermes/shared'

import { isKeptRoute } from '@/store/gateway-kept-routes'
import { gatewayState } from '@/store/gateway-registry-state'
import { isOpen, type Secondary } from '@/store/gateway-socket-entry'
import { backgroundReadProfile } from '@/store/gateway-ssh-home'
import { hasTurnLeaseForScope } from '@/store/gateway-turn-leases'
import { $userDevice } from '@/store/user-device'

// What holds one secondary socket open, or lets an idle dispose close it (store/gateway.ts owns the sockets).
const g = gatewayState()

/**
 * True when a foreground surface (mounted tile / primary thread) is bound to
 * this entry's scope (#93892). Registry-scoped entries match on their
 * composite key only; local/legacy entries also match on the bare profile —
 * the same key language pruneSecondaryGateways' keep-set speaks.
 */
export function foregroundPinned(entry: Secondary): boolean {
  const scopes = g.config?.foregroundScopes?.()

  if (!scopes) {
    return false
  }

  return scopes.has(entry.scope) || (!entry.connectionId && scopes.has(entry.profile))
}

/** The bot relay holds a lease on this socket (retainGatewayForRelay); a kept route is not a lease. */
export const relayLeased = (entry: Secondary): boolean => entry.relayRetainCount > 0

/** Only the relay's pin holds this never-opened entry, and its machine's default agent answers for it. */
export const relayPinOnly = (entry: Secondary): boolean =>
  relayLeased(entry) &&
  entry.lastOpenedAt === 0 &&
  entry.activeRequests === 0 &&
  g.activeKey !== entry.scope &&
  !foregroundPinned(entry) &&
  backgroundReadProfile(entry.connectionId, entry.profile) !== entry.profile

/** Pinned open against idle dispose: a relay lease or a kept route (gateway-kept-routes). Edits use relayLeased. */
export function pinnedOpen(entry: Secondary): boolean {
  return relayLeased(entry) || isKeptRoute(entry.connectionId, entry.profile)
}

/** Record a one-off request's outcome (*answered* undefined = not a one-off) on its socket; returns whether its
 *  close is routine: answered, and no earlier request on this dial went unanswered (a later success on a
 *  shared socket must not hide an earlier failure from the close line). */
export function noteOneOff(entry: Secondary, answered: boolean | undefined): boolean {
  entry.unansweredRequest ||= answered === false

  return answered === true && !entry.unansweredRequest
}

/** No request, retain, pin, foreground surface or active route holds this socket: idle dispose may close it. */
export const idleDisposable = (entry: Secondary): boolean =>
  entry.activeRequests === 0 && !entry.retained && !pinnedOpen(entry) && !foregroundPinned(entry) && g.activeKey !== entry.scope

/** A running turn whose agent may use this computer: its device requests travel over this socket. */
export function deviceTurnHeld(entry: Secondary): boolean {
  const device = $userDevice.get()

  return Boolean(
    device &&
      entry.connectionId &&
      entry.connection?.mode === 'remote' &&
      isOpen(entry.gateway) &&
      agentUserDeviceMode(device, { connectionId: entry.connectionId, profile: entry.profile }) === 'on' &&
      hasTurnLeaseForScope(entry.scope)
  )
}
