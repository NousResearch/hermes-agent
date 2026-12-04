import { backendScopePrefix, LOCAL_CONNECTION_ID } from '@hermes/shared'

import { $sessions, lineageAliases } from './session'
import { $sessionStates, sessionEventScopeFor } from './session-states'

/** Every id (compression lineage aliases included) of sessions whose turn —
 *  running or just finished — was delivered by a backend OTHER than
 *  `connectionId`.
 *
 *  A gateway pick is a live activation, not a switch: the outgoing backend
 *  keeps its socket, its turns keep publishing into `$sessionStates`, and the
 *  fleet rail and agents panel are meant to show them there. The sidebar,
 *  though, pages ONE backend per refresh — so liveness alone must never claim
 *  a row for the list on screen, or the other backend's conversation is
 *  painted into this backend's sidebar as if it lived here. A turn that
 *  finishes while the new backend's page is in flight lands in the settle
 *  grace set instead, so the settled state counts too. The keep set holds
 *  every alias of a live chat and the merge matches a row by its lineage
 *  root, so excluding only the current stored id would keep a compressed
 *  chat through its root.
 *
 *  Untagged events are the local primary's; a bare profile scope is the legacy
 *  local secondary pool. Both belong to this device. No published route yet
 *  (boot, reconnect blip) has no opinion and keeps everything.
 */
export function sessionIdsOutsideSource(connectionId: null | string | undefined): string[] {
  const active = String(connectionId ?? '').trim()

  if (!active) {
    return []
  }

  // `registryBackendScopeKey` tags a registry route `conn:<id>::<profile>`;
  // anything else is a local route (untagged primary events, profile-only pool).
  const activePrefix = backendScopePrefix(active)

  const onActiveSource = (scope: string | undefined): boolean =>
    scope?.startsWith('conn:') ? scope.startsWith(activePrefix) : active === LOCAL_CONNECTION_ID

  const sessions = $sessions.get()
  const ids = new Set<string>()

  for (const [runtimeId, state] of Object.entries($sessionStates.get())) {
    if (!state || onActiveSource(sessionEventScopeFor(runtimeId))) {
      continue
    }

    for (const alias of lineageAliases(state.storedSessionId ?? runtimeId, sessions)) {
      ids.add(alias)
    }
  }

  return [...ids]
}
