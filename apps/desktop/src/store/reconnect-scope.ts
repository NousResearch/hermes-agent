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

export function matchesReconnectScope(
  recorded: string | undefined,
  scope: ReconcileBusyReconnectScope | undefined
): boolean {
  if (typeof scope === 'string') {
    return recorded === scope
  }

  if (recorded === undefined) {
    return true
  }

  if (!scope) {
    return false
  }

  const primaryPrefix = backendScopePrefix(scope.connectionId)

  return recorded.startsWith(primaryPrefix) && !scope.liveSecondaryScopes?.has(recorded)
}
