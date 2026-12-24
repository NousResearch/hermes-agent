/**
 * Registry-connection teardown for the Electron main process.
 *
 * A connection row can be removed, re-pointed, or turn agent-tools-only while
 * its backend pool entries, SSH scopes, in-flight bootstrap claims, and pinned
 * window routes still reference it. Teardown tears down exactly the scopes
 * that belong to that connection (or its retired SSH target), republishes
 * pinned windows onto an eligible fallback route before awaiting the slow
 * teardown, and invalidates the primary only when it was owned by the row.
 */

// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { isAgentToolsOnlyConnection } from '../../shared/src/connection-role'

import { sshDiscoveryTarget } from './agent-tools-main-connection-policy'
import { backendScopePrefix, sameSshTarget } from './connection-registry'

export interface RegistryConnectionTeardownDeps {
  appliedPrimaryWindowRoute: (registry: any, profile: any) => any
  backendConnectionState: { invalidate: () => void }
  backendPool: any
  readRegistry: () => { connections: any[] }
  resetPreviewReach: (webContentsId: any) => any
  sshBootstrapCoordinator: {
    active: Iterable<any>
    cancelAndWait: (scope: any, teardown: () => Promise<any>) => Promise<any>
  }
  sshConnections: any
  stopPoolBackend: (key: string) => Promise<any>
  teardownSshConnection: (scope: any) => Promise<any>
  windowConnectionRoutes: any
}

export function createRegistryConnectionTeardown(deps: RegistryConnectionTeardownDeps) {
  // Stop every pooled backend and ssh scope owned by a registry connection —
  // called when the connection is removed from the registry.
  return async function stopRegistryConnectionBackends(connectionId: string) {
    const prefix = backendScopePrefix(connectionId)
    const beforeRegistry = deps.readRegistry()
    const beforeSource = beforeRegistry.connections.find(connection => connection.id === connectionId)
    const sourceTarget = beforeSource?.kind === 'ssh' ? sshDiscoveryTarget(beforeSource) : null
    const matchesRetiredTarget = (target: any) =>
      Boolean(sourceTarget && target && sameSshTarget(sourceTarget, target))
    const activeEntries = [...deps.sshBootstrapCoordinator.active]
    const ownedActive = activeEntries.filter(
      entry =>
        String(entry.scope).startsWith(prefix) ||
        entry.metadata?.registryConnectionId === connectionId ||
        matchesRetiredTarget(entry.metadata?.discoveryTarget)
    )
    const ownedActiveScopes = new Set(ownedActive.map(entry => String(entry.scope)))
    const poolKeys = new Set<string>()

    for (const key of [...deps.backendPool.keys()]) {
      const state = deps.sshConnections.get(key)

      if (
        String(key).startsWith(prefix) ||
        state?.registryConnectionId === connectionId ||
        matchesRetiredTarget(state?.discoveryTarget) ||
        ownedActiveScopes.has(String(key))
      ) {
        poolKeys.add(String(key))
      }
    }

    for (const key of poolKeys) {
      await deps.stopPoolBackend(key)
    }

    const sshScopes = new Set([
      ...[...deps.sshConnections.entries()]
        .filter(
          ([scope, state]) =>
            String(scope).startsWith(prefix) ||
            state.registryConnectionId === connectionId ||
            matchesRetiredTarget(state.discoveryTarget) ||
            ownedActiveScopes.has(String(scope))
        )
        .map(([scope]) => String(scope)),
      ...ownedActiveScopes
    ])

    const hadPrimary =
      [...sshScopes].some(scope => {
        const state = deps.sshConnections.get(scope)

        return (
          Boolean(state) &&
          (state.registryConnectionId === connectionId || matchesRetiredTarget(state.discoveryTarget)) &&
          (state.primaryBackendRole === true || state.primaryRegistryScope === true)
        )
      }) ||
      ownedActive.some(
        entry =>
          (entry.metadata?.registryConnectionId === connectionId ||
            matchesRetiredTarget(entry.metadata?.discoveryTarget)) &&
          (entry.metadata?.primaryBackendRole === true || entry.metadata?.primaryRegistryScope === true)
      )

    const movePinnedWindows = (registry: any) => {
      // A window pinned to a removed/tool-only row must re-dial an eligible route
      // on its next request, never keep asking for the undialable connection id.
      for (const [webContentsId, route] of deps.windowConnectionRoutes.entries()) {
        if (route.connectionId !== connectionId) {
          continue
        }

        const next = deps.appliedPrimaryWindowRoute(registry, route.profile)
        deps.windowConnectionRoutes.set(webContentsId, {
          connectionId: next.connectionId,
          profile: next.profile,
          registryScoped: next.connectionId !== null
        })
        void deps.resetPreviewReach(webContentsId)
      }
    }

    // Republish the fallback route BEFORE awaiting teardown, so a renderer
    // reacting immediately to the tool-only event never asks main for the
    // retired id through its now-stale window route.
    if (!beforeSource || isAgentToolsOnlyConnection(beforeSource)) {
      movePinnedWindows(beforeRegistry)
    }

    await Promise.all(
      [...sshScopes].map(scope =>
        deps.sshBootstrapCoordinator.cancelAndWait(scope, () => deps.teardownSshConnection(scope))
      )
    )

    const registry = deps.readRegistry()
    const source = registry.connections.find(connection => connection.id === connectionId)

    if (hadPrimary) {
      deps.backendConnectionState.invalidate()
    }

    if (!source || isAgentToolsOnlyConnection(source)) {
      movePinnedWindows(registry)
    }
  }
}
