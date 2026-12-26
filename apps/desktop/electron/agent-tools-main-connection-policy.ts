/**
 * Agent-tools-only connection policy for the Electron main process.
 *
 * An SSH machine saved for agent tools only has no Hermes gateway: it must not
 * be dialed, managed-updated, selected as the default route, or reported as a
 * healthy backend. This module owns the registry verdict checks and the
 * probe-owned `agentToolsOnly` annotation so every main-process entry point
 * applies the same rule and the same user-facing copy.
 */

// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { isAgentToolsOnlyConnection } from '../../shared/src/connection-role'

import { evictConnectionCaches } from './connection-caches'
import { normalizeSshConfig } from './connection-config'
import { type RegistryConnection, sameSshRouteTarget, sameSshTarget, upsertConnection } from './connection-registry'

export interface AgentToolsConnectionPolicyDeps {
  broadcastConnectionsChanged: (change: { connectionId: string; reason: string }) => void
  gatewayConnectionsStore: {
    mutate: (updater: (current: any) => any) => any
  }
  readConnections: () => any[]
  stopRegistryConnectionBackends: (connectionId: string) => Promise<void>
}

export function agentToolsOnlyGatewayMessage(label: string): string {
  return `"${label}" is an SSH machine saved for agent tools only; it does not run a Hermes gateway. Retest it in Settings → Machines if Hermes was installed later.`
}

function agentToolsOnlyGatewayError(label: string): Error {
  const error: any = new Error(agentToolsOnlyGatewayMessage(label))
  error.kind = 'tool-only'
  error.code = 'managed-ssh-source-obsolete'

  return error
}

export function managedSshSourceObsoleteError(message: string): Error {
  const error: any = new Error(message)
  error.code = 'managed-ssh-source-obsolete'
  return error
}

export function sshDiscoveryTarget(config: any) {
  const normalized = normalizeSshConfig({
    mode: 'ssh',
    host: config?.host,
    user: config?.user,
    port: config?.port,
    remoteHermesPath: config?.remoteHermesPath
  })

  return normalized
    ? {
        host: normalized.host || '',
        user: normalized.user || '',
        port: normalized.port ?? 22,
        remoteHermesPath: normalized.remoteHermesPath || ''
      }
    : null
}

function sshBootstrapRouteKey(config: any): null | string {
  const normalized = normalizeSshConfig({
    mode: 'ssh',
    host: config?.host,
    user: config?.user,
    port: config?.port,
    keyPath: config?.keyPath,
    remoteHermesPath: config?.remoteHermesPath,
    remoteProfile: config?.remoteProfile
  })

  return normalized
    ? JSON.stringify([
        normalized.host || '',
        normalized.user || '',
        normalized.port ?? 22,
        normalized.keyPath || '',
        normalized.remoteHermesPath || '',
        normalized.remoteProfile || ''
      ])
    : null
}

/** A gateway dial must refuse a source that is already known to be tool-only. */
export function assertRegistryConnectionDialable(source: any, id: string): void {
  if (isAgentToolsOnlyConnection(source)) {
    throw new Error(agentToolsOnlyGatewayMessage(source.label || id))
  }
}

export function createAgentToolsConnectionPolicy(deps: AgentToolsConnectionPolicyDeps) {
  function assertSshDiscoveryEligible(target: any): void {
    if (!target) {
      return
    }

    const match = deps.readConnections().find(
      connection =>
        connection.kind === 'ssh' &&
        isAgentToolsOnlyConnection(connection) &&
        sameSshTarget(connection, target)
    )

    if (!match) {
      return
    }

    throw agentToolsOnlyGatewayError(match.label || match.id)
  }

  /** Persist the host's tool-only annotation (probe-derived) and publish the registry change. */
  async function setConnectionAgentToolsOnly(
    connectionId: string,
    value: boolean,
    expected?: RegistryConnection
  ): Promise<boolean> {
    let matched = false
    const changed = deps.gatewayConnectionsStore.mutate(current => {
      const existing = current.connections.find(c => c.id === connectionId)

      if (!existing || existing.kind !== 'ssh' || (expected && !sameSshRouteTarget(existing, expected))) {
        return null
      }

      matched = true

      if ((existing.agentToolsOnly === true) === value) {
        return null
      }

      // Edit the stored row under the store lock: keeping token/ownerTokens and
      // any concurrent target edit another writer made while the probe was in flight.
      const entry = { ...existing, ...(value ? { agentToolsOnly: true } : {}) }
      if (!value) {
        delete entry.agentToolsOnly
      }

      return upsertConnection(current, entry)
    })

    if (!matched) {
      return false
    }

    if (changed) {
      await deps
        .stopRegistryConnectionBackends(connectionId)
        .finally(() => evictConnectionCaches(connectionId))
      // Becoming tool-only is a dispose-without-redial transition; clearing it can redial.
      deps.broadcastConnectionsChanged({ connectionId, reason: value ? 'tool-only' : 'updated' })
    }

    return true
  }

  /** A saved default is usable only while its registry row still exists and is a gateway. */
  function usableDefaultProfileRoute<T extends { connectionId?: null | string }>(route: T | null): T | null {
    if (!route) {
      return null
    }

    if (route.connectionId) {
      const source = deps
        .readConnections()
        .find((entry: { id: string }) => entry.id === route.connectionId)

      if (!source || isAgentToolsOnlyConnection(source)) {
        return null
      }
    }

    return route
  }

  function connectionIsToolOnlyNow(connectionId: string): boolean {
    const current = deps.readConnections().find(connection => connection.id === connectionId)

    return Boolean(current && isAgentToolsOnlyConnection(current))
  }

  function assertManagedSshSourceCurrent(source: any): void {
    const current = deps.readConnections().find(connection => connection.id === source?.id)
    const label = source?.label || source?.id || 'connection'

    if (!current) {
      throw managedSshSourceObsoleteError(`Connection "${label}" was removed during the managed update.`)
    }

    if (isAgentToolsOnlyConnection(current)) {
      throw agentToolsOnlyGatewayError(current.label || label)
    }

    const expected = sshBootstrapRouteKey(source)
    const actual = sshBootstrapRouteKey(current)

    if (!expected || !actual || expected !== actual) {
      throw managedSshSourceObsoleteError(
        `Connection "${current.label || label}" changed during the managed update; try again.`
      )
    }
  }

  function assertSshBootstrapTargetEligible(metadata: any, sshConfig: any, discoveryTarget: any): void {
    const registryId = String(metadata?.registryConnectionId || '').trim()

    if (!registryId) {
      assertSshDiscoveryEligible(discoveryTarget)
      return
    }

    const current = deps.readConnections().find(connection => connection.id === registryId)

    if (!current || current.kind !== 'ssh') {
      throw managedSshSourceObsoleteError(`Connection "${registryId}" was removed or changed while connecting.`)
    }

    if (isAgentToolsOnlyConnection(current)) {
      throw agentToolsOnlyGatewayError(current.label || current.id)
    }

    const expected = sshBootstrapRouteKey(sshConfig)
    const actual = sshBootstrapRouteKey(current)

    if (!expected || !actual || expected !== actual) {
      throw managedSshSourceObsoleteError(
        `Connection "${current.label || registryId}" changed while connecting; refusing to use the stale target.`
      )
    }

    assertSshDiscoveryEligible(discoveryTarget)
  }

  return {
    assertManagedSshSourceCurrent,
    assertSshBootstrapTargetEligible,
    connectionIsToolOnlyNow,
    setConnectionAgentToolsOnly,
    usableDefaultProfileRoute
  }
}
