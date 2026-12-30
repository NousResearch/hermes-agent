import { backendScopePrefix } from '@hermes/shared'

export type ReconcileBusyReconnectScope =
  | string
  | {
      /** Registry connection id served by the primary socket (`local` or a remote host). */
      connectionId: string
      /** Open secondary gateway scopes to spare even if they share `connectionId`. */
      liveSecondaryScopes?: ReadonlySet<string>
      primary: true
    }

/** `focused`: the runtime the user is looking at. A primary reconnect leaves a focused tagged
 *  runtime to that chat's own reconnect resume (session.activate, the recovery barrier), which
 *  re-attaches a live turn and clears one that ended while detached (#159809). Retiring it blind
 *  first dropped a live turn's busy, and its open stream row stayed beside the saved reply. */
export function matchesReconnectScope(
  recorded: string | undefined,
  scope: ReconcileBusyReconnectScope | undefined,
  focused = false
): boolean {
  if (typeof scope === 'string') {
    return recorded === scope
  }

  if (recorded === undefined) {
    return true
  }

  if (!scope || focused) {
    return false
  }

  const primaryPrefix = backendScopePrefix(scope.connectionId)

  return recorded.startsWith(primaryPrefix) && !scope.liveSecondaryScopes?.has(recorded)
}
